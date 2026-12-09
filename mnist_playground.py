"""Load the trained MNIST models and sample from a text prompt."""

import re
from pathlib import Path

import torch
from diffusers import AutoencoderKL, StableDiffusionPipeline, UNet2DConditionModel
from PIL import Image
from transformers import CLIPTextModel, CLIPTokenizer

from diffusion_core import DDPMSampler, SmallDenoiser
from train_mnist import DIGITS, PROMPTS, SD15, sample_latents, scratch_context


def digit_caption(prompt):
    prompt = prompt.strip()
    if not prompt:
        raise ValueError("Enter a digit or a text prompt.")
    shorthand = re.fullmatch(r"(?:a )?(?:handwritten )?(?:(?:digit|number) )?(\w+)", prompt.lower())
    if shorthand:
        digit = shorthand.group(1)
        if digit in DIGITS:
            return PROMPTS[DIGITS.index(digit)]
        if digit in "0123456789" and len(digit) == 1:
            return PROMPTS[int(digit)]
    return prompt


class MNISTPlayground:
    def __init__(self, run_dir="runs/mnist", model_source=None, device=None, resolution=128,
                 lora_dir=None):
        self.run_dir = Path(run_dir)
        self.lora_dir = Path(lora_dir) if lora_dir is not None else self.run_dir / "lora"
        local_model = Path("data/sd15")
        self.model_source = model_source or (str(local_model) if local_model.is_dir() else SD15)
        self.device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        self.dtype = torch.float32
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        if resolution < 64 or resolution % 64:
            raise ValueError("Resolution must be a positive multiple of 64.")
        self.resolution = resolution
        self.models = {}

    def _load(self, track):
        if track in self.models:
            return
        if track == "scratch":
            weights = self.run_dir / "scratch" / "denoiser.pt"
            if not weights.is_file():
                raise FileNotFoundError(f"Missing {weights}. Train the scratch model or set run_dir.")
            model = SmallDenoiser()
            model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        elif track == "lora":
            weights = self.lora_dir / "pytorch_lora_weights.safetensors"
            if not weights.is_file():
                raise FileNotFoundError(f"Missing {weights}. Train the LoRA model or set run_dir.")
            model = UNet2DConditionModel.from_pretrained(
                self.model_source, subfolder="unet", variant="fp16", torch_dtype=self.dtype,
            )
            state, alphas = StableDiffusionPipeline.lora_state_dict(str(self.lora_dir))
            StableDiffusionPipeline.load_lora_into_unet(state, alphas, model, adapter_name="mnist")
        else:
            raise ValueError("Choose the scratch or LoRA model.")

        if not self.models:
            tokenizer = CLIPTokenizer.from_pretrained(self.model_source, subfolder="tokenizer")
            text_encoder = CLIPTextModel.from_pretrained(
                self.model_source, subfolder="text_encoder", variant="fp16", torch_dtype=self.dtype,
            ).to(self.device).eval()
            vae = AutoencoderKL.from_pretrained(
                self.model_source, subfolder="vae", variant="fp16", torch_dtype=self.dtype,
            ).to(self.device).eval()
            self.tokenizer, self.text_encoder, self.vae = tokenizer, text_encoder, vae
            self.pooled_center = self._encode(PROMPTS + [""]).pooler_output.float().mean(dim=0)
        self.models[track] = model.to(self.device).eval()

    def _encode(self, prompts):
        tokens = self.tokenizer(
            prompts, padding="max_length", max_length=self.tokenizer.model_max_length,
            truncation=True, return_tensors="pt",
        ).input_ids.to(self.device)
        return self.text_encoder(tokens)

    @torch.inference_mode()
    def generate(self, prompt, track="scratch", seed=42, steps=30, guidance_scale=3.0):
        caption = digit_caption(prompt)
        if not 0 <= seed < 2**63:
            raise ValueError("Seed must be a whole number from 0 to 9223372036854775807.")
        if not 2 <= steps <= 1000:
            raise ValueError("Choose between 2 and 1000 steps.")
        self._load(track)
        text = self._encode([caption, ""])
        context = text.last_hidden_state.float()
        if track == "scratch":
            context = scratch_context(context, text.pooler_output.float(), self.pooled_center)

        generator = torch.Generator(device=self.device).manual_seed(seed)
        sampler = DDPMSampler(generator)
        sampler.set_inference_timesteps(steps)
        side = self.resolution // (2 ** (len(self.vae.config.block_out_channels) - 1))
        latents = torch.randn((1, 4, side, side), generator=generator, device=self.device)
        latents = sample_latents(
            self.models[track], track, latents, context, sampler, self.dtype, guidance_scale,
        )
        pixels = self.vae.decode((latents / self.vae.config.scaling_factor).to(self.dtype)).sample
        rgb = ((pixels[0].float().clamp(-1, 1) + 1) * 127.5).round().byte()
        return Image.fromarray(rgb.permute(1, 2, 0).cpu().numpy())
