"""Frozen VAE-decoder map at image stride 4 (the P4 source of the Road-Decoder).

The U-Net up-blocks of both backbones end at image stride 8. The first up-sampling block of the
frozen VAE decoder, applied to the clean latent z0, yields a map at stride 4 (512 channels) with the
spatial detail that the U-Net features lack. It is computed on the fly from z0 (real image: scaled
VAE posterior mean; generated image: final latent of the sampler) because caching it would cost
16-64 MB per image.
"""
from __future__ import annotations

import torch

from . import config as C


def vae_dir(bb_key: str):
    cfg = C.BACKBONES[bb_key]
    if cfg["family"] == "sdxl":
        v = C.MODELS / cfg["vae"]
        if v.exists():
            return v
    return C.bb_dir(bb_key) / "vae"


class VAEHighRes(torch.nn.Module):
    """conv_in -> mid block -> first up block of the frozen VAE decoder: (B,4,h,w) -> (B,512,2h,2w)."""

    def __init__(self, bb_key: str, device: str, dtype=None):
        super().__init__()
        from diffusers import AutoencoderKL
        dtype = dtype or (torch.float16 if torch.device(device).type == "cuda" else torch.float32)
        d = vae_dir(bb_key)
        kw = {"torch_dtype": dtype, "use_safetensors": True}
        if not (d / "diffusion_pytorch_model.safetensors").exists() and \
                (d / "diffusion_pytorch_model.fp16.safetensors").exists():
            kw["variant"] = "fp16"
        vae = AutoencoderKL.from_pretrained(d, **kw)
        self.scale = float(vae.config.scaling_factor)
        self.pq = vae.post_quant_conv if getattr(vae.config, "use_post_quant_conv", True) else None
        dec = vae.decoder
        self.conv_in, self.mid, self.up0 = dec.conv_in, dec.mid_block, dec.up_blocks[0]
        self.out_ch = int(self.up0.resnets[-1].conv2.out_channels)
        self.dtype = dtype
        self.to(device).eval().requires_grad_(False)

    def _run(self, z):
        if self.pq is not None:
            z = self.pq(z)
        x = self.conv_in(z)
        x = self.mid(x, None)
        return self.up0(x, None)

    @torch.no_grad()
    def forward(self, z0: torch.Tensor) -> torch.Tensor:
        dev = next(self.parameters()).device
        x = self._run((z0.to(dev).float() / self.scale).to(self.dtype))
        if not torch.isfinite(x).all() and self.dtype != torch.float32:
            self.float()                      # fp16 overflow on this device: stay in fp32 from now on
            self.dtype = torch.float32
            x = self._run(z0.to(dev).float() / self.scale)
        if not torch.isfinite(x).all():
            raise RuntimeError("non-finite VAE-decoder features")
        return x.to(torch.float16)


def attach(batch: dict, vhr) -> dict:
    """Add the stride-4 VAE map to a batch that carries z0 (no-op when vhr is None)."""
    if vhr is not None:
        if "z0" not in batch:
            raise KeyError("batch has no z0; re-run the cache job (z0 files missing)")
        batch["hr"] = vhr(batch["z0"])
    return batch
