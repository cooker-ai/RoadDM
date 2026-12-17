"""Frozen diffusion backbones: loading, prompt encoding, generation and feature taps.

Tap protocol (Section 3.3 of the revision):
  real image  -> VAE posterior mean z0 -> z_t = add_noise(z0, eps, t_tap) -> one U-Net pass
  generated   -> final latent z0 of the sampler -> the same re-noising and pass
The pass is conditioned on the category tap prompt. Features: outputs of every U-Net
decoder (up) block. Attention: cross-attention probabilities of the up blocks,
averaged over heads and layers of a block; `attn_p` keeps the category-phrase
tokens (min-max normalised per image), `attn_all` keeps all 77 tokens.
"""
from __future__ import annotations

import math
import os
from contextlib import contextmanager
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

from . import config as C

LOWVRAM = os.environ.get("RDM_LOWVRAM", "0") == "1"


class _AttnStore:
    def __init__(self):
        self.maps: Dict[str, torch.Tensor] = {}
        self.active = False


class StoreCrossAttn:
    """Cross-attention processor that records head-averaged probabilities (B, HW, S)."""

    def __init__(self, store: _AttnStore, key: str):
        self.store, self.key = store, key

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, **kw):
        residual = hidden_states
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)
        ndim = hidden_states.ndim
        if ndim == 4:
            b, c, h, w = hidden_states.shape
            hidden_states = hidden_states.view(b, c, h * w).transpose(1, 2)
        b = hidden_states.shape[0]
        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)
        ctx = encoder_hidden_states if encoder_hidden_states is not None else hidden_states
        if attn.norm_cross and encoder_hidden_states is not None:
            ctx = attn.norm_cross(ctx)
        q = attn.to_q(hidden_states)
        k = attn.to_k(ctx)
        v = attn.to_v(ctx)
        hd = q.shape[-1] // attn.heads
        q = q.view(b, -1, attn.heads, hd).transpose(1, 2)
        k = k.view(b, -1, attn.heads, hd).transpose(1, 2)
        v = v.view(b, -1, attn.heads, hd).transpose(1, 2)
        logits = torch.matmul(q.float(), k.float().transpose(-1, -2)) * (1.0 / math.sqrt(hd))
        probs = logits.softmax(dim=-1)
        if self.store.active:
            self.store.maps.setdefault(self.key, []).append(probs.mean(dim=1).to(torch.float16))
        out = torch.matmul(probs.to(v.dtype), v)
        out = out.transpose(1, 2).reshape(b, -1, attn.heads * hd)
        out = attn.to_out[0](out)
        out = attn.to_out[1](out)
        if ndim == 4:
            out = out.transpose(-1, -2).reshape(b, c, h, w)
        if attn.residual_connection:
            out = out + residual
        return out / attn.rescale_output_factor


class Backbone:
    def __init__(self, key: str, device: str = None, dtype=None):
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = dtype or (torch.float16 if device == "cuda" else torch.float32)
        from diffusers import (AutoencoderKL, DDIMScheduler, EulerDiscreteScheduler,
                               StableDiffusionPipeline, StableDiffusionXLPipeline)
        self.key, self.cfg = key, C.BACKBONES[key]
        self.device, self.dtype = device, dtype
        path = C.bb_dir(key)
        kw = dict(torch_dtype=dtype, variant="fp16", use_safetensors=True)
        if os.environ.get("RDM_NO_VARIANT") == "1":
            kw.pop("variant")
        if self.cfg["family"] == "sd":
            pipe = StableDiffusionPipeline.from_pretrained(path, safety_checker=None,
                                                           requires_safety_checker=False, **kw)
            pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
        else:
            vdir = C.MODELS / self.cfg["vae"]
            vae = AutoencoderKL.from_pretrained(vdir, torch_dtype=dtype) if vdir.exists() else None
            pipe = (StableDiffusionXLPipeline.from_pretrained(path, vae=vae, **kw) if vae is not None
                    else StableDiffusionXLPipeline.from_pretrained(path, **kw))
            pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config)
        pipe.set_progress_bar_config(disable=True)
        self.pipe = pipe
        if LOWVRAM and self.cfg["family"] == "sdxl":
            pipe.unet.enable_layerwise_casting(storage_dtype=torch.float8_e4m3fn, compute_dtype=dtype)
            pipe.enable_model_cpu_offload()
            pipe.vae.enable_tiling()
        else:
            pipe.to(device)
        self.unet, self.vae = pipe.unet, pipe.vae
        self.tok = pipe.tokenizer
        for m in (pipe.unet, pipe.vae, pipe.text_encoder, getattr(pipe, "text_encoder_2", None)):
            if m is not None:
                m.requires_grad_(False)
                m.eval()
        self.store = _AttnStore()
        self._install_processors()
        self.ddpm_ac = pipe.scheduler.alphas_cumprod.to(torch.float32)

    # ---------------------------------------------------------------- setup
    def _install_processors(self):
        procs = {}
        for name, proc in self.unet.attn_processors.items():
            if name.startswith("up_blocks") and name.endswith("attn2.processor"):
                procs[name] = StoreCrossAttn(self.store, name.split(".attentions")[0])
            else:
                procs[name] = proc
        self.up_keys = sorted({n.split(".attentions")[0] for n in procs if n.startswith("up_blocks")
                               and n.endswith("attn2.processor")}, key=lambda s: int(s.split(".")[1]))
        self.unet.set_attn_processor(dict(procs))  # diffusers pops entries from the dict it receives

    @property
    def exec_device(self):
        return self.pipe._execution_device

    # ---------------------------------------------------------------- text
    @torch.no_grad()
    def encode(self, prompts: List[str]):
        dev = self.exec_device
        if self.cfg["family"] == "sd":
            emb, _ = self.pipe.encode_prompt(prompts, dev, 1, False)
            return {"emb": emb}
        emb, _, pooled, _ = self.pipe.encode_prompt(prompts, device=dev, num_images_per_prompt=1,
                                                    do_classifier_free_guidance=False)
        return {"emb": emb, "pooled": pooled}

    def phrase_tokens(self, prompt: str, phrase: str) -> List[int]:
        ids = self.tok(prompt, padding="max_length", max_length=77, truncation=True).input_ids
        sub = self.tok(phrase, add_special_tokens=False).input_ids
        for i in range(1, 77 - len(sub) + 1):
            if ids[i:i + len(sub)] == sub:
                return list(range(i, i + len(sub)))
        return [1]

    # ---------------------------------------------------------------- latents
    @torch.no_grad()
    def encode_images(self, x: torch.Tensor) -> torch.Tensor:
        """x in [-1,1], (B,3,R,R) -> scaled posterior mean latents (fp32)."""
        vae = self.vae
        x = x.to(self.exec_device, dtype=vae.dtype)
        z = vae.encode(x).latent_dist.mean
        return (z * vae.config.scaling_factor).float()

    @torch.no_grad()
    def decode_latents(self, z: torch.Tensor) -> torch.Tensor:
        vae = self.vae
        img = vae.decode((z / vae.config.scaling_factor).to(vae.dtype)).sample
        return ((img.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)

    # ---------------------------------------------------------------- taps
    @torch.no_grad()
    def tap(self, z0: torch.Tensor, prompts: List[str], phrase: str, seeds: List[int],
            t_tap: int = C.T_TAP, keep_all: bool = False) -> Dict[str, list]:
        dev = self.exec_device
        b = z0.shape[0]
        noise = torch.stack([torch.randn(z0.shape[1:], generator=torch.Generator().manual_seed(int(s)))
                             for s in seeds]).to(dev)
        ac = self.ddpm_ac[t_tap].to(dev)
        z_t = (ac.sqrt() * z0.to(dev) + (1 - ac).sqrt() * noise).to(self.unet.dtype)
        tt = torch.full((b,), t_tap, device=dev, dtype=torch.long)
        cond = self.encode(prompts)
        feats: List[torch.Tensor] = []
        hooks = [blk.register_forward_hook(lambda m, i, o: feats.append(o.detach()))
                 for blk in self.unet.up_blocks]
        self.store.maps.clear()
        self.store.active = True
        try:
            kw = {}
            if self.cfg["family"] == "sdxl":
                r = z0.shape[-1] * 8
                tid = torch.tensor([[r, r, 0, 0, r, r]], device=dev, dtype=cond["emb"].dtype).repeat(b, 1)
                kw["added_cond_kwargs"] = {"text_embeds": cond["pooled"], "time_ids": tid}
            self.unet(z_t, tt, encoder_hidden_states=cond["emb"], **kw)
        finally:
            self.store.active = False
            for h in hooks:
                h.remove()
        tok = [self.phrase_tokens(p, phrase) for p in prompts]
        attn_p, attn_all = [], []
        for li, f in enumerate(feats):
            key = f"up_blocks.{li}"
            maps = self.store.maps.get(key)
            if maps is None:  # level without cross-attention: borrow the nearest level
                cand = [k for k in self.up_keys]
                near = min(cand, key=lambda k: abs(int(k.split(".")[1]) - li))
                maps = self.store.maps[near]
            a = torch.stack(maps).float().mean(0)          # (B, HW, 77)
            side = int(round(math.sqrt(a.shape[1])))
            a = a.transpose(1, 2).reshape(b, 77, side, side)
            a = F.interpolate(a, size=f.shape[-2:], mode="bilinear", align_corners=False)
            p = torch.stack([a[i, tok[i]].mean(0, keepdim=True) for i in range(b)])
            lo = p.flatten(1).amin(1).view(b, 1, 1, 1)
            hi = p.flatten(1).amax(1).view(b, 1, 1, 1)
            attn_p.append(((p - lo) / (hi - lo + 1e-6)).to(torch.float16))
            if keep_all:
                attn_all.append(a.to(torch.float16))
        out = {"feats": [f.to(torch.float16) for f in feats], "attn_p": attn_p}
        if keep_all:
            out["attn_all"] = attn_all
        return out

    # ---------------------------------------------------------------- generation
    @torch.no_grad()
    def generate(self, prompts: List[str], res: int, seeds: List[int], steps: int = C.STEPS,
                 cfg: Optional[float] = None, negative: Optional[List[str]] = None):
        """Returns (uint8 images (B,3,R,R) on CPU, final latents (B,4,R/8,R/8) fp32 on CPU)."""
        g = [torch.Generator(device="cpu").manual_seed(int(s)) for s in seeds]
        if negative is None:
            negative = [C.NEGATIVE] * len(prompts)
        kw = dict(prompt=prompts, height=res, width=res, num_inference_steps=steps,
                  guidance_scale=self.cfg["cfg"] if cfg is None else cfg, generator=g,
                  output_type="latent", negative_prompt=negative)
        lat = self.pipe(**kw).images
        img = self.decode_latents(lat)
        return img.cpu(), lat.float().cpu()


def free(bb: Optional[Backbone]):
    if bb is not None:
        del bb.pipe
    torch.cuda.empty_cache()
