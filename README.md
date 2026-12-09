# Stable Diffusion from scratch

This repository contains a hand-written PyTorch implementation of Stable Diffusion 1.5 and two text-to-image training experiments on MNIST. Both experiments run sequentially on one GPU.

## Play with the trained models

Open [`mnist_playground.ipynb`](mnist_playground.ipynb), select **Stable Diffusion MNIST (.venv)** in the kernel picker, and run both code cells. Type a single digit or a short text prompt, choose a model, and click **Generate**. The notebook displays the image and saves an original-size PNG to `runs/mnist-playground/`. Leave the seed blank for a new variation or enter a seed to repeat a result.

The playground reads the trained checkpoints in `runs/mnist/`. It uses one GPU when CUDA is available and falls back to CPU otherwise. To register the named kernel on another machine, install the project dependencies into `.venv` and run:

```bash
.venv/bin/python -m ipykernel install --user --name stable-diffusion-mnist --display-name "Stable Diffusion MNIST (.venv)"
```

## Training tracks

| Track | What trains |
| --- | --- |
| Scratch | A small U-Net initialized from random weights. It reuses the notebook's residual blocks, timestep embedding, cross-attention, and DDPM sampler. |
| LoRA | Rank-4 adapters on the cross-attention projections of the pretrained SD 1.5 U-Net. |

Both tracks use frozen pretrained SD 1.5 CLIP and VAE weights, the same balanced MNIST subset, and the same sampling and evaluation settings. They cache the VAE latent and CLIP contexts before training.

## Train on one GPU

Install a compatible CUDA build of PyTorch and torchvision for your machine, then install the project dependencies in the same environment.

```bash
python -m pip install -r requirements.txt
CUDA_VISIBLE_DEVICES=0 python train_mnist.py --track both
```

The default run downloads MNIST and the needed SD 1.5 components. It trains with 100 images per digit at 128×128 and evaluates five images per digit before and after training. The default budgets are 4,000 scratch updates and 500 LoRA updates, with different batch sizes. Use `--track scratch` or `--track lora` to run a track by itself. If the Diffusers weights are available locally, pass `--model data/sd15` or the relevant directory. Run `python train_mnist.py --help` for training and sampling options.

The output directory `runs/mnist/` contains the following files.

- `metrics.json` with per-track digit accuracy, trainable parameter count, training time, and peak allocated training memory.
- `scratch/` and `lora/` with loss curves as CSV, before/after image grids, and each requested and predicted digit. Grid rows correspond to digits 0–9.
- `scratch/denoiser.pt` with the small U-Net weights and `lora/pytorch_lora_weights.safetensors` with the adapter weights.

The evaluator is a small classifier trained on MNIST examples disjoint from the generator's training subset. The run reports its accuracy on the official test set. For generated images, the classifier provides an estimate of prompt adherence. Inspect the grids for artifacts, diversity, and ambiguous digits.

In the 1,000-image demo on one RTX A6000, the scratch model went from 6 to 45 correct digits out of 50 generated images. LoRA went from 5 to 21 out of 50. The evaluator scored about 95% on the official MNIST test set.

To measure data efficiency, repeat each track with `--per-digit 10`, `--per-digit 50`, and `--per-digit 100`, saving each run to a separate `--output` directory. With a fixed seed, the smaller training subsets are contained in the larger ones.

## Refine the pretrained model

After training the original LoRA, train a rank-8 adapter on self-attention and cross-attention with 300 images per digit. The pretrained SD 1.5 weights stay frozen. The trainer scores the original adapter and the new one on the same 100 generation inputs.

```bash
CUDA_VISIBLE_DEVICES=0 python train_mnist.py --track lora --per-digit 300 \
  --rank 8 --lora-attention all --lora-steps 1400 --samples-per-digit 10 \
  --lora-baseline runs/mnist/lora --output runs/mnist-lora-refined
```

On the matched 100-image test, the original adapter scored 42 correct digits and the refined adapter scored 97. The playground loads the refined adapter by default when its checkpoint is available at `runs/mnist-lora-refined/lora/`.

## Run the original notebook

Open `stable_diffusion.ipynb` in the project environment. Its original full SD 1.5 inference cells use the CompVis-format checkpoint.

```bash
hf download stable-diffusion-v1-5/stable-diffusion-v1-5 \
  v1-5-pruned-emaonly.safetensors --local-dir data
```

The notebook reads `SD15_CHECKPOINT` for a different checkpoint path and `SD15_MODEL` for a local Diffusers tokenizer directory or Hub model ID. The MNIST training script uses the Diffusers components and can run independently of the original notebook inference cells.
