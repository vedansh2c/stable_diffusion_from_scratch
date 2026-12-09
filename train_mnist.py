"""Train and compare two text-conditioned MNIST denoisers on one device."""

import argparse
import csv
import json
import time
from pathlib import Path

import torch
from diffusers import AutoencoderKL, StableDiffusionPipeline, UNet2DConditionModel
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig, get_peft_model_state_dict
from torch import nn
from torch.nn import functional as F
from torchvision.datasets import MNIST
from torchvision.utils import save_image
from transformers import CLIPTextModel, CLIPTokenizer

from diffusion_core import DDPMSampler, SmallDenoiser

SD15 = "stable-diffusion-v1-5/stable-diffusion-v1-5"
DIGITS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
PROMPTS = [f"a single handwritten digit {digit}, white ink on a black background" for digit in DIGITS]


def scratch_context(contexts, pooled, center):
    # Emphasize the differences between digit prompts over their shared caption.
    pooled_context = F.normalize(pooled - center) * pooled.shape[-1] ** 0.5
    return torch.cat((contexts, pooled_context[:, None]), dim=1)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=("scratch", "lora", "both"), default="both")
    parser.add_argument("--model", default=SD15, help="Hub ID or local Diffusers directory")
    parser.add_argument("--variant", default="fp16", help="Use an empty string for standard weights")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("runs/mnist"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--per-digit", type=int, default=100)
    parser.add_argument("--resolution", type=int, default=128)
    parser.add_argument("--scratch-steps", type=int, default=4000)
    parser.add_argument("--scratch-batch-size", type=int, default=32)
    parser.add_argument("--lora-steps", type=int, default=500)
    parser.add_argument("--lora-batch-size", type=int, default=8)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--lora-attention", choices=("cross", "all"), default="cross")
    parser.add_argument("--lora-baseline", type=Path, help="Saved LoRA to score on the same samples")
    parser.add_argument("--sample-steps", type=int, default=30)
    parser.add_argument("--samples-per-digit", type=int, default=5)
    args = parser.parse_args()
    if not 1 <= args.per_digit <= 500:
        parser.error("--per-digit must be between 1 and 500")
    if args.resolution < 64 or args.resolution % 64:
        parser.error("--resolution must be a positive multiple of 64")
    if not 2 <= args.sample_steps <= 1000:
        parser.error("--sample-steps must be between 2 and 1000")
    for name in ("scratch_steps", "scratch_batch_size", "lora_steps", "lora_batch_size",
                 "rank", "samples_per_digit"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    args.variant = args.variant or None
    if args.lora_baseline is not None:
        if not (args.lora_baseline / "pytorch_lora_weights.safetensors").is_file():
            parser.error("--lora-baseline must point to a directory containing saved LoRA weights")
        if args.lora_baseline.resolve() == (args.output / "lora").resolve():
            parser.error("use a separate --output directory to preserve the baseline adapter")
    return args


def split_mnist(data, per_digit, seed):
    generator = torch.Generator().manual_seed(seed)
    digit_indices = [(data.targets == digit).nonzero().flatten() for digit in range(10)]
    shuffled = [indices[torch.randperm(len(indices), generator=generator)]
                for indices in digit_indices]
    generation = torch.cat([indices[:per_digit] for indices in shuffled])
    # Reserve the first 500 images of each digit for all generation experiments.
    classifier = torch.cat([indices[500:1500] for indices in shuffled])
    return generation, classifier


def train_classifier(train, indices, test, device, seed):
    torch.manual_seed(seed)
    classifier = nn.Sequential(
        nn.Conv2d(1, 24, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(24, 48, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(48 * 7 * 7, 10),
    ).to(device)
    optimizer = torch.optim.Adam(classifier.parameters(), lr=1e-3)
    for _ in range(3):
        shuffled = indices[torch.randperm(len(indices))]
        for batch in shuffled.split(128):
            pixels = train.data[batch, None].to(device) / 255
            loss = F.cross_entropy(classifier(pixels), train.targets[batch].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

    classifier.eval().requires_grad_(False)
    with torch.inference_mode():
        predictions = torch.cat([
            classifier(pixels[:, None].to(device) / 255).argmax(dim=1).cpu()
            for pixels in test.data.split(256)
        ])
    accuracy = (predictions == test.targets).float().mean().item()
    return classifier, accuracy


@torch.no_grad()
def encode_mnist(args, train, selected, device, dtype):
    tokenizer = CLIPTokenizer.from_pretrained(args.model, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(
        args.model, subfolder="text_encoder", variant=args.variant, torch_dtype=dtype,
    ).to(device).eval().requires_grad_(False)
    input_ids = tokenizer(
        PROMPTS + [""], padding="max_length", max_length=tokenizer.model_max_length,
        truncation=True, return_tensors="pt",
    ).input_ids.to(device)
    text_output = text_encoder(input_ids)
    contexts = text_output.last_hidden_state.float()
    pooled = text_output.pooler_output.float()
    scratch_contexts = scratch_context(contexts, pooled, pooled.mean(dim=0))
    del text_encoder

    vae = AutoencoderKL.from_pretrained(
        args.model, subfolder="vae", variant=args.variant, torch_dtype=dtype,
    ).to(device).eval().requires_grad_(False)
    cached_latents = []
    for batch in selected.split(32):
        pixels = train.data[batch, None].to(device).float() / 127.5 - 1
        pixels = F.interpolate(
            pixels, (args.resolution, args.resolution), mode="bilinear", align_corners=False,
        ).repeat(1, 3, 1, 1)
        distribution = vae.encode(pixels.to(dtype)).latent_dist
        cached_latents.append(distribution.mode().float() * vae.config.scaling_factor)
    return (
        vae, {"scratch": scratch_contexts, "lora": contexts},
        torch.cat(cached_latents), train.targets[selected].to(device),
    )


def predict_noise(model, track, latents, timesteps, context):
    if track == "scratch":
        return model(latents, timesteps, context)
    return model(latents, timesteps, encoder_hidden_states=context).sample


def sample_latents(model, track, latents, context, sampler, dtype, guidance_scale=3.0):
    device = latents.device
    for step in sampler.timesteps.tolist():
        timesteps = torch.full((2 * len(latents),), step, device=device, dtype=torch.long)
        with torch.autocast(device.type, dtype=dtype, enabled=device.type == "cuda"):
            cond, uncond = predict_noise(
                model, track, torch.cat((latents, latents)), timesteps, context,
            ).float().chunk(2)
        latents = sampler.step(step, latents, uncond + guidance_scale * (cond - uncond))
    return latents


@torch.inference_mode()
def evaluate(model, track, args, vae, contexts, classifier, directory):
    model.eval()
    device = contexts.device
    # The VAE downsamples between blocks, for an overall factor of eight in SD 1.5.
    side = args.resolution // (2 ** (len(vae.config.block_out_channels) - 1))
    generator = torch.Generator(device=device).manual_seed(args.seed + 1)
    sampler = DDPMSampler(generator)
    sampler.set_inference_timesteps(args.sample_steps)
    labels = torch.arange(10).repeat_interleave(args.samples_per_digit)
    images = []
    for batch in labels.split(10):
        latents = torch.randn((len(batch), 4, side, side), generator=generator, device=device)
        context = torch.cat((contexts[batch.to(device)], contexts[-1:].expand(len(batch), -1, -1)))
        latents = sample_latents(model, track, latents, context, sampler, vae.dtype)
        decoded = vae.decode((latents / vae.config.scaling_factor).to(vae.dtype)).sample
        images.append(decoded.float().clamp(-1, 1).add(1).div(2))
    images = torch.cat(images)
    save_image(images.cpu(), directory / "samples.png", nrow=args.samples_per_digit)
    classifier_input = F.interpolate(
        images.mean(dim=1, keepdim=True), (28, 28), mode="area",
    )
    predictions = classifier(classifier_input).argmax(dim=1).cpu()
    with (directory / "predictions.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["requested", "predicted"])
        writer.writerows(zip(labels.tolist(), predictions.tolist()))
    return {
        "correct": (predictions == labels).sum().item(),
        "samples": len(labels),
        "accuracy": (predictions == labels).float().mean().item(),
    }


def train_denoiser(model, track, steps, batch_size, learning_rate, args,
                   latent_cache, labels, contexts, directory, dtype):
    device = latent_cache.device
    generator = torch.Generator(device=device).manual_seed(args.seed)
    sampler = DDPMSampler(generator)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate)
    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    print(f"{track}: training {sum(p.numel() for p in parameters):,} parameters", flush=True)
    with (directory / "loss.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["step", "noise_mse"])
        for step in range(1, steps + 1):
            indices = torch.randint(len(labels), (batch_size,), generator=generator, device=device)
            condition = labels[indices]
            drop = torch.rand(batch_size, generator=generator, device=device) < 0.1
            condition = condition.masked_fill(drop, len(DIGITS))
            latents = latent_cache[indices]
            noise = torch.randn(latents.shape, generator=generator, device=device)
            timesteps = torch.randint(1000, (batch_size,), generator=generator, device=device)
            noisy_latents = sampler.add_noise(latents, timesteps, noise=noise)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=dtype, enabled=device.type == "cuda"):
                prediction = predict_noise(model, track, noisy_latents, timesteps, contexts[condition])
            loss = F.mse_loss(prediction.float(), noise)
            loss.backward()
            nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            loss_value = loss.item()
            writer.writerow([step, loss_value])
            if step == 1 or step % 100 == 0 or step == steps:
                print(f"{track}: step {step}/{steps}, noise MSE {loss_value:.4f}", flush=True)

    return {
        "trainable_parameters": sum(p.numel() for p in parameters),
        "training_steps": steps,
        "batch_size": batch_size,
        "train_seconds": round(time.perf_counter() - start, 2),
        "peak_gpu_memory_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 1)
        if device.type == "cuda" else None,
    }


def run_track(track, args, vae, contexts, classifier, latent_cache, labels):
    device = contexts.device
    dtype = vae.dtype
    directory = args.output / track
    directory.mkdir(exist_ok=True)
    torch.manual_seed(args.seed)
    if track == "scratch":
        model = SmallDenoiser().to(device)
        steps, batch_size, learning_rate = args.scratch_steps, args.scratch_batch_size, 3e-4
    else:
        model = UNet2DConditionModel.from_pretrained(
            args.model, subfolder="unet", variant=args.variant, torch_dtype=dtype,
        ).to(device).requires_grad_(False)
        steps, batch_size, learning_rate = args.lora_steps, args.lora_batch_size, 2e-4

    before_dir = directory / "before"
    before_dir.mkdir(exist_ok=True)
    before = evaluate(model, track, args, vae, contexts, classifier, before_dir)
    print(f"{track}: before training {before['correct']}/{before['samples']}", flush=True)
    comparison = {}
    if track == "lora" and args.lora_baseline is not None:
        state, alphas = StableDiffusionPipeline.lora_state_dict(str(args.lora_baseline))
        StableDiffusionPipeline.load_lora_into_unet(state, alphas, model, adapter_name="baseline")
        baseline_dir = directory / "baseline"
        baseline_dir.mkdir(exist_ok=True)
        baseline = evaluate(model, track, args, vae, contexts, classifier, baseline_dir)
        comparison["baseline"] = {"adapter": str(args.lora_baseline), **baseline}
        print(f"{track}: previous adapter {baseline['correct']}/{baseline['samples']}", flush=True)
        model.delete_adapters("baseline")

    if track == "lora":
        attention = "attn2" if args.lora_attention == "cross" else "attn[12]"
        model.add_adapter(LoraConfig(
            r=args.rank, lora_alpha=args.rank,
            target_modules=rf".*\.{attention}\.(to_[qkv]|to_out\.0)",
            init_lora_weights="gaussian",
        ))
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.data = parameter.data.float()

    training = train_denoiser(
        model, track, steps, batch_size, learning_rate, args,
        latent_cache, labels, contexts, directory, dtype,
    )
    if track == "scratch":
        weights = {name: tensor.cpu() for name, tensor in model.state_dict().items()}
        torch.save(weights, directory / "denoiser.pt")
    else:
        state = convert_state_dict_to_diffusers(get_peft_model_state_dict(model))
        StableDiffusionPipeline.save_lora_weights(directory, unet_lora_layers=state)

    after_dir = directory / "after"
    after_dir.mkdir(exist_ok=True)
    after = evaluate(model, track, args, vae, contexts, classifier, after_dir)
    print(f"{track}: after training {after['correct']}/{after['samples']}", flush=True)
    if track == "lora":
        training.update(rank=args.rank, attention=args.lora_attention)
    return {"before": before, "after": after, **comparison, **training}


def main():
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Use a CUDA-enabled PyTorch or pass --device cpu.")
    dtype = torch.float32
    if device.type == "cuda":
        torch.cuda.set_device(device)
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.allow_tf32 = True

    args.output.mkdir(parents=True, exist_ok=True)
    train = MNIST(args.data, train=True, download=True)
    test = MNIST(args.data, train=False, download=True)
    selected, classifier_indices = split_mnist(train, args.per_digit, args.seed)
    classifier, classifier_accuracy = train_classifier(train, classifier_indices, test, device, args.seed)
    print(f"Evaluator accuracy on official MNIST test set: {classifier_accuracy:.2%}", flush=True)
    vae, contexts, latent_cache, labels = encode_mnist(args, train, selected, device, dtype)

    summary = {
        "model": args.model, "seed": args.seed, "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "train_images": len(selected), "resolution": args.resolution,
        "sampling_steps": args.sample_steps, "classifier_test_accuracy": classifier_accuracy,
        "tracks": {},
    }
    tracks = ("scratch", "lora") if args.track == "both" else (args.track,)
    for track in tracks:
        summary["tracks"][track] = run_track(
            track, args, vae, contexts[track], classifier, latent_cache, labels,
        )
        (args.output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
