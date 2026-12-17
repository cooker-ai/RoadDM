"""Label branches compared under one protocol (same tapped features, data and budget).

  RoadDecoder(dfpq, hrca)  RoadDM label branch (Fig. 3): adapter + FPN, text-conditioned queries,
                           9 masked-attention blocks over strides 32/16/8, DFPQ positional
                           queries, HRCA top-k cross-attention on the stride-4 map, deep supervision.
                           The stride-4 map fuses the up-sampled stride-8 level with the frozen
                           VAE-decoder map (p4='vae', default) or is the up-sampled level alone (p4='up').
  DatasetDMDecoder         re-implementation of the DatasetDM semantic label branch:
                           multi-scale features + all-token cross-attention, SN-conv fusion,
                           3-layer decoder whose queries are the prompt token embeddings, BCE.
  FireDMDecoder            Mask2Former-style decoder (FireDM Fire-Decoder): round-robin
                           multi-scale masked cross-attention, queries initialised from the
                           text embedding, Hungarian-matched CE + BCE + Dice with deep supervision.
  DiffuMaskBaseline        training-free: phrase cross-attention + calibrated threshold.
All return a foreground probability map at stride 4 via `predict`.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

STRIDES = (32, 16, 8, 4)


# ============================================================ shared blocks
class Adapter(nn.Module):
    """Branch adapter: per level concat(feature, phrase attention) -> 1x1 conv to C, assign to
    the nearest of strides {32,16,8}; equal strides fused; missing stride 32 (SDXL) pooled from
    stride 16; stride 4 = upsampled stride 8, fused with the frozen VAE-decoder map when hr_ch
    is given (P4 source 'vae') or used alone (P4 source 'up')."""

    def __init__(self, in_ch: Sequence[int], strides_in: Sequence[int], c: int = 256, hr_ch: Optional[int] = None):
        super().__init__()
        self.c = c
        self.strides_in = [min((32, 16, 8), key=lambda t: abs(t - s)) for s in strides_in]
        self.proj = nn.ModuleList([nn.Sequential(nn.Conv2d(ci + 1, c, 1, bias=False), nn.GroupNorm(32, c), nn.GELU())
                                   for ci in in_ch])
        dup = sorted({s for s in self.strides_in if self.strides_in.count(s) > 1})
        self.fuse = nn.ModuleDict({str(s): nn.Conv2d(2 * c, c, 1) for s in dup})   # only where levels share a stride
        self.hr = None
        if hr_ch:
            self.hr = nn.Sequential(nn.Conv2d(hr_ch, c, 1, bias=False), nn.GroupNorm(32, c), nn.GELU())
            self.fuse4 = nn.Conv2d(2 * c, c, 1)

    def forward(self, feats, attn_p, img: int, hr: Optional[torch.Tensor] = None) -> List[torch.Tensor]:
        buckets: Dict[int, torch.Tensor] = {}
        for f, a, p, s in zip(feats, attn_p, self.proj, self.strides_in):
            y = p(torch.cat([f.float(), a.float()], 1))
            size = (img // s, img // s)
            if y.shape[-2:] != size:
                y = F.interpolate(y, size=size, mode="bilinear", align_corners=False)
            buckets[s] = self.fuse[str(s)](torch.cat([buckets[s], y], 1)) if s in buckets else y
        if 32 not in buckets:
            buckets[32] = F.avg_pool2d(buckets[16], 2, ceil_mode=True)
        if 16 not in buckets:
            buckets[16] = F.avg_pool2d(buckets[8], 2, ceil_mode=True)
        up = F.interpolate(buckets[8], scale_factor=2, mode="bilinear", align_corners=False)
        if self.hr is not None:
            if hr is None:
                raise ValueError("this decoder needs the stride-4 VAE map (batch['hr'])")
            h = self.hr(hr.float())
            if h.shape[-2:] != up.shape[-2:]:
                h = F.interpolate(h, size=up.shape[-2:], mode="bilinear", align_corners=False)
            up = self.fuse4(torch.cat([up, h], 1))
        buckets[4] = up
        return [buckets[s] for s in STRIDES]


class PixelDecoder(nn.Module):
    def __init__(self, c: int = 256):
        super().__init__()
        self.lat = nn.ModuleList([nn.Conv2d(c, c, 1) for _ in STRIDES])
        self.out = nn.ModuleList([nn.Sequential(nn.Conv2d(c, c, 3, padding=1, bias=False), nn.GroupNorm(32, c), nn.GELU())
                                  for _ in STRIDES])

    def forward(self, xs):
        lat = [l(x) for l, x in zip(self.lat, xs)]          # coarse -> fine
        for i in range(1, len(lat)):
            lat[i] = lat[i] + F.interpolate(lat[i - 1], size=lat[i].shape[-2:], mode="nearest")
        return [o(x) for o, x in zip(self.out, lat)]       # P32, P16, P8, P4


def sine_pos(h: int, w: int, d: int, device) -> torch.Tensor:
    y, x = torch.meshgrid(torch.linspace(0, 1, h, device=device), torch.linspace(0, 1, w, device=device), indexing="ij")
    dim_t = 10000 ** (2 * (torch.arange(d // 4, device=device) // 1) / (d // 2))
    px = x.flatten()[:, None] * 2 * math.pi / dim_t
    py = y.flatten()[:, None] * 2 * math.pi / dim_t
    return torch.cat([px.sin(), px.cos(), py.sin(), py.cos()], 1)  # (HW, d)


def dice_loss_prob(p, t, eps=1e-6):
    num = 2 * (p * t).flatten(1).sum(1) + eps
    den = (p * p).flatten(1).sum(1) + (t * t).flatten(1).sum(1) + eps
    return (1 - num / den).mean()


@torch.no_grad()
def match_one(cls_logits, masks, gt):
    """Index of the query matched to the single GT region (Hungarian with one target)."""
    cls_logits, masks, gt = cls_logits.float(), masks.float(), gt.float()
    prob = cls_logits.softmax(-1)[:, 0]
    m = masks.sigmoid().flatten(1)
    g = gt.flatten()[None]
    dice = 2 * (m * g).sum(1) / (m.sum(1) + g.sum(1) + 1e-6)
    bce = F.binary_cross_entropy_with_logits(masks.flatten(1), g.expand_as(m), reduction="none").mean(1)
    return int(torch.argmin(-2.0 * prob + 5.0 * bce - 5.0 * dice))


def semantic_prob(cls_logits, masks):
    """Mask2Former semantic inference for one class: sum_q p_q(anomaly) * sigmoid(m_q)."""
    p = cls_logits.float().softmax(-1)[..., 0]
    return torch.einsum("bq,bqhw->bhw", p, masks.float().sigmoid()).clamp(0, 1).unsqueeze(1)


# ============================================================ RoadDM
class DFPQ(nn.Module):
    def __init__(self, d, n):
        super().__init__()
        self.B = nn.Parameter(torch.zeros(n, d))
        self.h = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.norm = nn.LayerNorm(d)

    def forward(self, attn_prev, pos):            # (B,N,HW), (HW,D)
        return self.norm(self.h(torch.einsum("bnh,hd->bnd", attn_prev, pos) + self.B))


class XAttn(nn.Module):
    """Cross-attention; with rho < 1 keys/values are restricted to the top-k positions (HRCA)."""

    def __init__(self, d, heads, rho=1.0):
        super().__init__()
        self.d, self.h, self.rho = d, heads, rho
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))

    def forward(self, q, mem, mem_pos, attn_prev=None, attn_mask=None):
        b, n, d = q.shape
        hw = mem.shape[1]
        hd = d // self.h
        Q = self.q(q).view(b, n, self.h, hd).transpose(1, 2)                     # B,H,N,hd
        K = self.k(mem + mem_pos).view(b, hw, self.h, hd).transpose(1, 2)        # B,H,HW,hd
        V = self.v(mem).view(b, hw, self.h, hd).transpose(1, 2)
        if self.rho < 1.0 and attn_prev is not None:
            k = max(1, int(math.ceil(self.rho * hw)))
            idx = attn_prev.detach().topk(k, dim=-1).indices                     # B,N,k
            ii = idx[:, None, :, :, None].expand(b, self.h, n, k, hd)
            Ks = torch.gather(K[:, :, None].expand(b, self.h, n, hw, hd), 3, ii)
            Vs = torch.gather(V[:, :, None].expand(b, self.h, n, hw, hd), 3, ii)
            w = torch.einsum("bhnd,bhnkd->bhnk", Q, Ks) / math.sqrt(hd)
            w = w.softmax(-1)
            out = torch.einsum("bhnk,bhnkd->bhnd", w, Vs)
            full = torch.zeros(b, self.h, n, hw, device=q.device, dtype=w.dtype)
            full.scatter_(3, idx[:, None].expand(b, self.h, n, k), w)
            att = full.mean(1)
        else:
            w = torch.einsum("bhnd,bhkd->bhnk", Q, K) / math.sqrt(hd)
            if attn_mask is not None:
                w = w.masked_fill(attn_mask[:, None], float("-inf"))
            w = torch.nan_to_num(w.softmax(-1))
            out = torch.einsum("bhnk,bhkd->bhnd", w, V)
            att = w.mean(1)
        return self.o(out.transpose(1, 2).reshape(b, n, d)), att


class Block(nn.Module):
    def __init__(self, d, heads, rho=1.0):
        super().__init__()
        self.cross = XAttn(d, heads, rho)
        self.self_attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)

    def forward(self, q, qpos, mem, mem_pos, attn_prev=None, attn_mask=None):
        c, att = self.cross(q + qpos, mem, mem_pos, attn_prev, attn_mask)
        q = self.n1(q + c)
        s, _ = self.self_attn(q + qpos, q + qpos, q, need_weights=False)
        q = self.n2(q + s)
        q = self.n3(q + self.ffn(q))
        return q, att


class HRCA(nn.Module):
    """High-resolution cross-attention (FASeg): the queries attend to the stride-4 map, but only at
    the top-k positions of the preceding block's low-resolution attention upsampled to stride 4."""

    def __init__(self, d, heads, rho):
        super().__init__()
        self.attn = XAttn(d, heads, rho)
        self.norm = nn.LayerNorm(d)

    def forward(self, q, qpos, P4, pos4, attn_low, hw_low):
        b, n, _ = q.shape
        H, W = P4.shape[-2:]
        a = F.interpolate(attn_low.float().reshape(b * n, 1, *hw_low), size=(H, W), mode="bilinear",
                          align_corners=False).reshape(b, n, H * W)
        c, _ = self.attn(q + qpos, P4.flatten(2).transpose(1, 2), pos4, attn_prev=a)
        return self.norm(q + c)


class RoadDecoder(nn.Module):
    """Road-Decoder (Fig. 3): adapter + FPN pixel decoder; N text-conditioned learnable queries;
    9 Mask2Former blocks (masked cross-attention -> self-attention -> FFN) over strides 32/16/8 in
    round robin; DFPQ positional queries Q_p^l = h(A^{l-1} K_p^{l-1} + B); after every round of three
    scales an HRCA layer on the stride-4 map; deep supervision on every block."""
    kind = "road"

    def __init__(self, in_ch, strides_in, text_dim, dfpq=True, hrca=True, d=256, n=16, layers=9,
                 heads=8, rho=0.10, lam=(1.0, 1.0, 1.0), p4="vae", hr_ch=512):
        super().__init__()
        self.dfpq_on, self.hrca_on, self.lam, self.n, self.d = dfpq, hrca, lam, n, d
        if p4 not in ("vae", "up"):
            raise ValueError(p4)
        self.p4 = p4
        self.needs_hr = p4 == "vae"
        self.adapter = Adapter(in_ch, strides_in, d, hr_ch if self.needs_hr else None)
        self.pixel = PixelDecoder(d)
        self.query = nn.Embedding(n, d)
        self.text_proj = nn.Linear(text_dim, d)
        self.q_init = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d))
        self.query_pos = None if dfpq else nn.Embedding(n, d)   # static positional queries (replaced by DFPQ)
        self.level_embed = nn.Embedding(3, d)
        self.pos_proj = nn.Linear(d, d)
        self.dfpq = DFPQ(d, n) if dfpq else None
        self.blocks = nn.ModuleList([Block(d, heads, 1.0) for _ in range(layers)])
        self.hrca = nn.ModuleList([HRCA(d, heads, rho) for _ in range(layers // 3)]) if hrca else None
        self.norm = nn.LayerNorm(d)
        self.mask_embed = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.cls = nn.Linear(d, 2)                     # anomaly / no-object

    def _heads(self, q, P4):
        qn = self.norm(q)
        return self.cls(qn), torch.einsum("bnd,bdhw->bnhw", self.mask_embed(qn), P4)

    def forward(self, batch, img):
        P32, P16, P8, P4 = self.pixel(self.adapter(batch["feats"], batch["attn_p"], img, batch.get("hr")))
        mems = [P32, P16, P8]
        b, d = P8.shape[:2]
        tm = batch["tok_mask"].float()
        tm = tm if tm.dim() == 2 else tm[None].expand(b, -1)
        phrase = (batch["text"].float() * tm[..., None]).sum(1) / tm.sum(1, keepdim=True).clamp(min=1)
        q = self.q_init(torch.cat([self.query.weight[None].expand(b, -1, -1),
                                   self.text_proj(phrase)[:, None].expand(-1, self.n, -1)], -1))
        qpos = self.query_pos.weight[None].expand(b, -1, -1) if self.query_pos is not None else None
        pos_l = [self.pos_proj(sine_pos(m.shape[-2], m.shape[-1], d, m.device)) for m in mems]
        pos4 = self.pos_proj(sine_pos(P4.shape[-2], P4.shape[-1], d, P4.device))[None]
        # A^0: diffusion phrase-attention prior on the first memory (stride 32)
        h0, w0 = P32.shape[-2:]
        prior = F.interpolate(batch["attn_p"][-1].float(), size=(h0, w0), mode="bilinear", align_corners=False).flatten(1)
        attn_prev = (prior / (prior.sum(1, keepdim=True) + 1e-6))[:, None].expand(b, self.n, h0 * w0)
        pos_prev, hw_prev = pos_l[0], (h0, w0)
        cls, masks = self._heads(q, P4)
        outs = [(cls, masks)]
        for l, blk in enumerate(self.blocks):
            lev = l % 3
            m = mems[lev]
            h, w = m.shape[-2:]
            mem = m.flatten(2).transpose(1, 2) + self.level_embed.weight[lev]
            if self.dfpq is not None:
                qpos = self.dfpq(attn_prev.to(pos_prev.dtype), pos_prev)
            am = F.interpolate(masks.float(), size=(h, w), mode="bilinear", align_corners=False).sigmoid().flatten(2) < 0.5
            am[am.all(-1)] = False                     # empty mask -> attend everywhere (Mask2Former)
            q, attn_prev = blk(q, qpos, mem, pos_l[lev][None], attn_mask=am.detach())
            pos_prev, hw_prev = pos_l[lev], (h, w)
            if self.hrca is not None and lev == 2:
                q = self.hrca[l // 3](q, qpos, P4, pos4, attn_prev, hw_prev)
            cls, masks = self._heads(q, P4)
            outs.append((cls, masks))
        return {"aux": outs, "cls": cls, "masks": masks}

    def _loss_one(self, cls, masks, gt):
        p = semantic_prob(cls, masks)
        g = F.interpolate(gt, size=p.shape[-2:], mode="area")
        l_dice = dice_loss_prob(p, g)
        l_bce = F.binary_cross_entropy(p.clamp(1e-6, 1 - 1e-6), g)
        tgt = torch.ones(cls.shape[:2], dtype=torch.long, device=p.device)
        for i in range(p.shape[0]):
            if g[i].sum() > 0:
                tgt[i, match_one(cls[i], masks[i], g[i, 0])] = 0
        l_ce = F.cross_entropy(cls.float().flatten(0, 1), tgt.flatten(), weight=torch.tensor([1.0, 0.1], device=p.device))
        return self.lam[0] * l_dice + self.lam[1] * l_bce + self.lam[2] * l_ce, (l_dice, l_bce, l_ce)

    def loss(self, out, gt):
        tot, last = 0.0, None
        for cls, masks in out["aux"]:                  # deep supervision: Eq. (7) on every prediction, averaged
            l, last = self._loss_one(cls, masks, gt)
            tot = tot + l
        tot = tot / len(out["aux"])
        return tot, {"dice": last[0].item(), "bce": last[1].item(), "ce": last[2].item()}

    def predict(self, out):
        return semantic_prob(out["cls"], out["masks"])


# ============================================================ DatasetDM
class SNBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        sn = nn.utils.parametrizations.spectral_norm
        self.c1 = sn(nn.Conv2d(c, c, 3, padding=1))
        self.c2 = sn(nn.Conv2d(c, c, 3, padding=1))
        self.b1, self.b2 = nn.BatchNorm2d(c), nn.BatchNorm2d(c)

    def forward(self, x):
        h = self.c1(F.relu(self.b1(x)))
        h = self.c2(F.relu(self.b2(h)))
        return x + h


class DatasetDMDecoder(nn.Module):
    kind = "datasetdm"

    def __init__(self, in_ch, strides_in, text_dim, n_tok=77, d=512, layers=3, heads=8, ffn=2048):
        super().__init__()
        order = sorted(range(len(in_ch)), key=lambda i: -strides_in[i])      # coarse -> fine
        widths = [16, 32, 64, 128][-len(in_ch):]
        self.order = order
        self.reduce = nn.ModuleList([nn.Conv2d(in_ch[i] + n_tok, w, 1, bias=False) for i, w in zip(order, widths)])
        cum, self.mix = 0, nn.ModuleList()
        for w in widths:
            cum += w
            self.mix.append(SNBlock(cum))
        self.cf = cum
        self.to_q = nn.Linear(text_dim, d, bias=False)
        self.to_k = nn.Linear(cum * 16, d, bias=False)
        layer = nn.TransformerDecoderLayer(d, heads, ffn, dropout=0.0, batch_first=True)
        self.dec = nn.TransformerDecoder(layer, layers)
        self.mlp = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU(), nn.Linear(d, cum))

    def forward(self, batch, img):
        feats, attn = batch["feats"], batch["attn_all"]
        x = None
        for j, i in enumerate(self.order):
            y = self.reduce[j](torch.cat([feats[i].float(), attn[i].float()], 1))
            if x is not None:
                x = F.interpolate(x, size=y.shape[-2:], mode="bilinear", align_corners=False)
                y = torch.cat([x, y], 1)
            x = self.mix[j](y)
        b = x.shape[0]
        patches = F.unfold(x, 4, stride=4).transpose(1, 2)                    # B, HW/16, cf*16
        q = self.to_q(batch["text"].float())
        out = self.dec(q, self.to_k(patches))
        emb = self.mlp(out)                                                    # B, 77, cf
        fmap = F.interpolate(x, size=(img // 4, img // 4), mode="bilinear", align_corners=False)
        logits = torch.einsum("bdhw,bnd->bnhw", fmap, emb)
        sel = batch["tok_mask"].float()                                        # B,77 phrase tokens
        return {"logit": (logits * sel[:, :, None, None]).sum(1, keepdim=True) / sel.sum(1).view(b, 1, 1, 1)}

    def loss(self, out, gt):
        logit = out["logit"].float()
        g = F.interpolate(gt, size=logit.shape[-2:], mode="area")
        l = F.binary_cross_entropy_with_logits(logit, g)
        return l, {"bce": l.item()}

    def predict(self, out):
        return out["logit"].float().sigmoid()


# ============================================================ FireDM (Mask2Former-style)
class FireDMDecoder(nn.Module):
    kind = "firedm"

    def __init__(self, in_ch, strides_in, text_dim, d=256, layers=9, heads=8, n_tok=77):
        super().__init__()
        self.adapter = Adapter(in_ch, strides_in, d)
        self.pixel = PixelDecoder(d)
        self.q_from_text = nn.Linear(text_dim, d)
        self.query_pos = nn.Embedding(n_tok, d)
        self.level_embed = nn.Embedding(3, d)
        self.blocks = nn.ModuleList([Block(d, heads, 1.0) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.mask_embed = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.cls = nn.Linear(d, 2)

    def _heads(self, q, P4):
        qn = self.norm(q)
        return self.cls(qn), torch.einsum("bnd,bdhw->bnhw", self.mask_embed(qn), P4)

    def forward(self, batch, img):
        P32, P16, P8, P4 = self.pixel(self.adapter(batch["feats"], batch["attn_p"], img))
        mems = [P32, P16, P8]
        b, d = P8.shape[:2]
        q = self.q_from_text(batch["text"].float())
        qpos = self.query_pos.weight[None].expand(b, -1, -1)
        cls, masks = self._heads(q, P4)
        outs = [(cls, masks)]
        for l, blk in enumerate(self.blocks):
            lev = l % 3
            m = mems[lev]
            h, w = m.shape[-2:]
            mem = m.flatten(2).transpose(1, 2) + self.level_embed.weight[lev]
            pos = sine_pos(h, w, d, m.device)[None]
            am = F.interpolate(masks, size=(h, w), mode="bilinear", align_corners=False).sigmoid().flatten(2) < 0.5
            am[am.all(-1)] = False                     # Mask2Former: empty mask -> attend everywhere
            q, _ = blk(q, qpos, mem, pos, attn_mask=am.detach())
            cls, masks = self._heads(q, P4)
            outs.append((cls, masks))
        return {"aux": outs, "cls": cls, "masks": masks}

    def loss(self, out, gt):
        total, parts = 0.0, {}
        for cls, masks in out["aux"]:
            cls, masks = cls.float(), masks.float()
            g = F.interpolate(gt, size=masks.shape[-2:], mode="area")
            tgt = torch.ones(cls.shape[:2], dtype=torch.long, device=cls.device)
            lm = cls.new_zeros(())
            for i in range(cls.shape[0]):
                if g[i].sum() > 0:
                    j = match_one(cls[i], masks[i], g[i, 0])
                    tgt[i, j] = 0
                    mi = masks[i, j:j + 1]
                    lm = lm + 5.0 * F.binary_cross_entropy_with_logits(mi, g[i]) + \
                        5.0 * dice_loss_prob(mi.sigmoid()[None], g[i][None])
            lc = 2.0 * F.cross_entropy(cls.flatten(0, 1), tgt.flatten(), weight=torch.tensor([1.0, 0.1], device=cls.device))
            total = total + lc + lm / cls.shape[0]
        parts["total"] = float(total)
        return total, parts

    def predict(self, out):
        return semantic_prob(out["cls"], out["masks"])


# ============================================================ DiffuMask-style (training-free)
class DiffuMaskBaseline(nn.Module):
    kind = "diffumask"

    def __init__(self, *a, **k):
        super().__init__()
        self.register_buffer("tau", torch.tensor(0.5))

    def forward(self, batch, img):
        maps = [F.interpolate(a.float(), size=(img // 4, img // 4), mode="bilinear", align_corners=False)
                for a in batch["attn_p"]]
        return {"prob": torch.stack(maps).mean(0)}

    def predict(self, out):
        return out["prob"]


def build(name: str, in_ch, strides_in, text_dim, p4: str = "vae"):
    """p4 applies to the Road-Decoder only; the re-implemented baselines keep their published inputs
    (U-Net features and cross-attention; their stride-4 map is up-sampled)."""
    if name.startswith("road"):
        v = name.split("_", 1)[1] if "_" in name else "full"
        return RoadDecoder(in_ch, strides_in, text_dim, dfpq=v in ("dfpq", "full"), hrca=v in ("hrca", "full"), p4=p4)
    if name == "datasetdm":
        return DatasetDMDecoder(in_ch, strides_in, text_dim)
    if name == "firedm":
        return FireDMDecoder(in_ch, strides_in, text_dim)
    if name == "diffumask":
        return DiffuMaskBaseline()
    raise ValueError(name)
