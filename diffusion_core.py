"""PyTorch denoising blocks and DDPM schedule shared with the notebook."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def get_time_embedding(timesteps, width=320):
    timesteps = torch.as_tensor(timesteps).reshape(-1).float()
    half = width // 2
    frequencies = torch.exp(
        -math.log(10000) * torch.arange(half, device=timesteps.device) / half
    )
    angles = timesteps[:, None] * frequencies
    return torch.cat((angles.cos(), angles.sin()), dim=-1)


class TimeEmbedding(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.linear_1 = nn.Linear(width, 4 * width)
        self.linear_2 = nn.Linear(4 * width, 4 * width)

    def forward(self, embedding):
        return self.linear_2(F.silu(self.linear_1(embedding)))


class UNET_ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, n_time=1280):
        super().__init__()
        self.groupnorm_feature = nn.GroupNorm(32, in_channels)
        self.conv_feature = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.linear_time = nn.Linear(n_time, out_channels)
        self.groupnorm_merged = nn.GroupNorm(32, out_channels)
        self.conv_merged = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.residual_layer = (
            nn.Identity() if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1)
        )

    def forward(self, feature, time):
        hidden = self.conv_feature(F.silu(self.groupnorm_feature(feature)))
        hidden = hidden + self.linear_time(F.silu(time))[:, :, None, None]
        hidden = self.conv_merged(F.silu(self.groupnorm_merged(hidden)))
        return hidden + self.residual_layer(feature)


class CrossAttention(nn.Module):
    def __init__(self, n_heads, d_embed, d_cross, in_proj_bias=True, out_proj_bias=True):
        super().__init__()
        self.q_proj = nn.Linear(d_embed, d_embed, bias=in_proj_bias)
        self.k_proj = nn.Linear(d_cross, d_embed, bias=in_proj_bias)
        self.v_proj = nn.Linear(d_cross, d_embed, bias=in_proj_bias)
        self.out_proj = nn.Linear(d_embed, d_embed, bias=out_proj_bias)
        self.n_heads = n_heads
        self.d_head = d_embed // n_heads

    def forward(self, hidden, context):
        shape = (hidden.shape[0], -1, self.n_heads, self.d_head)
        query = self.q_proj(hidden).reshape(shape).transpose(1, 2)
        key = self.k_proj(context).reshape(shape).transpose(1, 2)
        value = self.v_proj(context).reshape(shape).transpose(1, 2)
        attended = F.scaled_dot_product_attention(query, key, value)
        return self.out_proj(attended.transpose(1, 2).reshape_as(hidden))


class Upsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, hidden):
        return self.conv(F.interpolate(hidden, scale_factor=2, mode="nearest"))


class UNET_OutputLayer(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.groupnorm = nn.GroupNorm(32, in_channels)
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)

    def forward(self, hidden):
        return self.conv(F.silu(self.groupnorm(hidden)))


class SmallDenoiser(nn.Module):
    """Two-resolution U-Net using the notebook's residual and attention blocks."""

    def __init__(self):
        super().__init__()
        self.time = TimeEmbedding(64)
        self.text = nn.Linear(768, 256)
        self.input = nn.Conv2d(4, 64, 3, padding=1)
        self.encoder = UNET_ResidualBlock(64, 64, 256)
        self.downsample = nn.Conv2d(64, 128, 3, stride=2, padding=1)
        self.middle_in = UNET_ResidualBlock(128, 128, 256)
        self.norm = nn.LayerNorm(128)
        self.attention = CrossAttention(4, 128, 768)
        self.middle_out = UNET_ResidualBlock(128, 128, 256)
        self.upsample = Upsample(128)
        self.decoder = UNET_ResidualBlock(192, 64, 256)
        self.output = UNET_OutputLayer(64, 4)

    def forward(self, latents, timesteps, context):
        time = self.time(get_time_embedding(timesteps, 64)) + self.text(context[:, -1])
        skip = self.encoder(self.input(latents), time)
        hidden = self.middle_in(self.downsample(skip), time)
        tokens = hidden.flatten(2).transpose(1, 2)
        attended = self.attention(self.norm(tokens), context)
        hidden = hidden + attended.transpose(1, 2).reshape_as(hidden)
        hidden = self.middle_out(hidden, time)
        hidden = self.decoder(torch.cat((self.upsample(hidden), skip), dim=1), time)
        return self.output(hidden)


class DDPMSampler:
    def __init__(self, generator, num_training_steps=1000,
                 beta_start=0.00085, beta_end=0.0120):
        self.generator = generator
        self.num_training_steps = num_training_steps
        betas = torch.linspace(
            beta_start ** 0.5, beta_end ** 0.5, num_training_steps,
            device=generator.device, dtype=torch.float32,
        ).square()
        self.alpha_cumprod = (1 - betas).cumprod(0)
        self.final_alpha = self.alpha_cumprod.new_ones(())
        self.set_inference_timesteps(num_training_steps)

    def set_inference_timesteps(self, num_inference_steps=50):
        if not 1 <= num_inference_steps <= self.num_training_steps:
            raise ValueError("Inference step count must be between 1 and the training step count")
        self.timesteps = torch.linspace(
            self.num_training_steps - 1, 0, num_inference_steps, device="cpu",
        ).round().long()
        steps = self.timesteps.tolist()
        self.previous = dict(zip(steps, steps[1:] + [-1]))

    def set_strength(self, strength=1):
        if not 0 < strength <= 1:
            raise ValueError("Image-to-image strength must be in (0, 1]")
        kept = max(1, int(strength * len(self.timesteps)))
        self.timesteps = self.timesteps[-kept:]

    def add_noise(self, original, timesteps, noise=None):
        timesteps = torch.as_tensor(timesteps, device=original.device).reshape(-1)
        alpha = self.alpha_cumprod[timesteps].view(-1, 1, 1, 1)
        if noise is None:
            noise = torch.randn(
                original.shape, generator=self.generator, device=original.device,
                dtype=original.dtype,
            )
        return alpha.sqrt() * original + (1 - alpha).sqrt() * noise

    def step(self, timestep, latents, model_output):
        current = int(timestep)
        previous = self.previous[current]
        alpha_t = self.alpha_cumprod[current]
        alpha_prev = self.alpha_cumprod[previous] if previous >= 0 else self.final_alpha
        beta_t = 1 - alpha_t
        beta_prev = 1 - alpha_prev
        alpha_ratio = alpha_t / alpha_prev
        beta_ratio = 1 - alpha_ratio

        predicted_clean = (latents - beta_t.sqrt() * model_output) / alpha_t.sqrt()
        predicted_previous = (
            alpha_prev.sqrt() * beta_ratio / beta_t * predicted_clean
            + alpha_ratio.sqrt() * beta_prev / beta_t * latents
        )
        if previous >= 0:
            variance = (beta_prev / beta_t * beta_ratio).clamp_min(0)
            noise = torch.randn(
                latents.shape, generator=self.generator, device=latents.device,
                dtype=latents.dtype,
            )
            predicted_previous = predicted_previous + variance.sqrt() * noise
        return predicted_previous
