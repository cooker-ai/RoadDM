"""Readable Road-Decoder with multi-scale fusion, DFPQ, and top-k HRCA."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .attention import DynamicFocusAwarePositionalQuery, HighResolutionCrossAttention


def _sinusoidal_2d(
    batch: int,
    height: int,
    width: int,
    hidden_dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """Return a [B,H*W,D] 2D sine/cosine positional encoding."""

    quarter = max(1, hidden_dim // 4)
    omega = torch.arange(quarter, device=device, dtype=dtype)
    omega = 1.0 / (10000 ** (omega / max(quarter - 1, 1)))

    y = torch.linspace(0, 1, height, device=device, dtype=dtype)
    x = torch.linspace(0, 1, width, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(y, x, indexing="ij")

    parts = [
        torch.sin(yy.reshape(-1, 1) * omega.reshape(1, -1) * 2 * math.pi),
        torch.cos(yy.reshape(-1, 1) * omega.reshape(1, -1) * 2 * math.pi),
        torch.sin(xx.reshape(-1, 1) * omega.reshape(1, -1) * 2 * math.pi),
        torch.cos(xx.reshape(-1, 1) * omega.reshape(1, -1) * 2 * math.pi),
    ]
    position = torch.cat(parts, dim=-1)
    if position.shape[-1] < hidden_dim:
        position = F.pad(position, (0, hidden_dim - position.shape[-1]))
    position = position[:, :hidden_dim]
    return position.unsqueeze(0).expand(batch, -1, -1)


class _RoadDecoderBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_queries: int,
        num_heads: int,
        topk_ratio: float,
        use_dfpq: bool,
        use_hrca: bool,
    ) -> None:
        super().__init__()
        self.use_dfpq = use_dfpq
        self.use_hrca = use_hrca
        self.self_attention = nn.MultiheadAttention(
            hidden_dim, num_heads=num_heads, batch_first=True
        )
        self.dfpq = (
            DynamicFocusAwarePositionalQuery(hidden_dim, num_queries)
            if use_dfpq
            else None
        )
        self.hrca = (
            HighResolutionCrossAttention(hidden_dim, topk_ratio=topk_ratio)
            if use_hrca
            else None
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        position: Tensor,
        previous_attention: Tensor,
    ) -> tuple[Tensor, Tensor]:
        self_attended, _ = self.self_attention(query, query, query, need_weights=False)
        query = self.norm1(query + self_attended)

        positional_query = (
            self.dfpq(previous_attention, position)
            if self.dfpq is not None
            else torch.zeros_like(query)
        )
        conditioned_query = query + positional_query

        if self.hrca is not None:
            context, new_attention = self.hrca(
                conditioned_query,
                key + position,
                value,
                previous_attention=previous_attention,
            )
        else:
            logits = torch.matmul(conditioned_query, (key + position).transpose(-2, -1))
            logits = logits / math.sqrt(query.shape[-1])
            new_attention = logits.softmax(dim=-1)
            context = torch.matmul(new_attention, value)

        query = self.norm2(query + context)
        query = self.norm3(query + self.ffn(query))
        return query, new_attention


class RoadDecoder(nn.Module):
    """Mask/category decoder over frozen diffusion features.

    Inputs:
        features: sequence of [B,C_i,H_i,W_i] tensors
        attention_maps: optional [B,T,H,W], [B,H,W], or a sequence of maps

    Outputs:
        `mask_logits`: [B,N,H,W]
        `class_logits`: [B,N,K+1] (last index is no-object)
        `attention`: [B,N,H*W]
        `pixel_features`: [B,D,H,W]
    """

    def __init__(
        self,
        in_channels: Sequence[int],
        hidden_dim: int = 256,
        num_queries: int = 100,
        num_classes: int = 7,
        num_layers: int = 9,
        num_heads: int = 8,
        topk_ratio: float = 0.10,
        use_dfpq: bool = True,
        use_hrca: bool = True,
    ) -> None:
        super().__init__()
        if not in_channels:
            raise ValueError("in_channels cannot be empty")
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.in_channels = tuple(int(c) for c in in_channels)
        self.hidden_dim = int(hidden_dim)
        self.num_queries = int(num_queries)
        self.num_classes = int(num_classes)

        self.projectors = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(channel, hidden_dim, kernel_size=1),
                    nn.GroupNorm(1, hidden_dim),
                    nn.GELU(),
                )
                for channel in self.in_channels
            ]
        )
        self.attention_projector = nn.Sequential(
            nn.Conv2d(1, hidden_dim, kernel_size=1),
            nn.GroupNorm(1, hidden_dim),
            nn.GELU(),
        )
        self.pixel_fuse = nn.Sequential(
            nn.Conv2d(hidden_dim * (len(self.in_channels) + 1), hidden_dim, 3, padding=1),
            nn.GroupNorm(1, hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
        )
        self.object_queries = nn.Parameter(torch.randn(num_queries, hidden_dim) * 0.02)
        self.blocks = nn.ModuleList(
            [
                _RoadDecoderBlock(
                    hidden_dim=hidden_dim,
                    num_queries=num_queries,
                    num_heads=num_heads,
                    topk_ratio=topk_ratio,
                    use_dfpq=use_dfpq,
                    use_hrca=use_hrca,
                )
                for _ in range(num_layers)
            ]
        )
        self.mask_embedding = nn.Linear(hidden_dim, hidden_dim)
        self.class_head = nn.Linear(hidden_dim, num_classes + 1)

    @staticmethod
    def _normalize_attention(
        attention_maps: Tensor | Sequence[Tensor] | None,
        batch: int,
        target_size: tuple[int, int],
        reference: Tensor,
    ) -> Tensor:
        if attention_maps is None:
            return reference.new_zeros(batch, 1, *target_size)

        maps = (
            list(attention_maps)
            if isinstance(attention_maps, Sequence) and not isinstance(attention_maps, Tensor)
            else [attention_maps]
        )
        normalized: list[Tensor] = []
        for item in maps:
            if not isinstance(item, Tensor):
                raise TypeError("attention maps must be tensors")
            if item.ndim == 3:
                item = item.unsqueeze(1)
            if item.ndim != 4 or item.shape[0] != batch:
                raise ValueError("attention map must have shape [B,T,H,W] or [B,H,W]")
            item = item.mean(dim=1, keepdim=True)
            item = F.interpolate(item, size=target_size, mode="bilinear", align_corners=False)
            normalized.append(item)
        return torch.stack(normalized, dim=0).mean(dim=0)

    def _fuse_features(
        self,
        features: Sequence[Tensor],
        attention_maps: Tensor | Sequence[Tensor] | None,
    ) -> Tensor:
        if len(features) != len(self.projectors):
            raise ValueError(
                f"expected {len(self.projectors)} feature maps, received {len(features)}"
            )
        if any(feature.ndim != 4 for feature in features):
            raise ValueError("every feature must have shape [B,C,H,W]")

        batch = features[0].shape[0]
        if any(feature.shape[0] != batch for feature in features):
            raise ValueError("feature batch dimensions do not match")
        target_height = max(feature.shape[-2] for feature in features)
        target_width = max(feature.shape[-1] for feature in features)
        target_size = (target_height, target_width)

        projected = []
        for feature, projector, expected_channels in zip(
            features, self.projectors, self.in_channels, strict=True
        ):
            if feature.shape[1] != expected_channels:
                raise ValueError(
                    f"expected {expected_channels} channels, received {feature.shape[1]}"
                )
            tensor = projector(feature)
            if tensor.shape[-2:] != target_size:
                tensor = F.interpolate(
                    tensor, size=target_size, mode="bilinear", align_corners=False
                )
            projected.append(tensor)

        attention = self._normalize_attention(
            attention_maps, batch=batch, target_size=target_size, reference=features[0]
        )
        projected.append(self.attention_projector(attention))
        return self.pixel_fuse(torch.cat(projected, dim=1))

    def forward(
        self,
        features: Sequence[Tensor],
        attention_maps: Tensor | Sequence[Tensor] | None = None,
    ) -> dict[str, Tensor]:
        pixel_features = self._fuse_features(features, attention_maps)
        batch, hidden, height, width = pixel_features.shape
        key = pixel_features.flatten(2).transpose(1, 2)
        value = key
        position = _sinusoidal_2d(
            batch, height, width, hidden, pixel_features.device, pixel_features.dtype
        )
        query = self.object_queries.unsqueeze(0).expand(batch, -1, -1)
        previous_attention = (
            torch.matmul(query, (key + position).transpose(-2, -1)) / math.sqrt(hidden)
        ).softmax(dim=-1)

        for block in self.blocks:
            query, previous_attention = block(
                query, key, value, position, previous_attention
            )

        mask_embedding = self.mask_embedding(query)
        mask_logits = torch.einsum("bnd,bdhw->bnhw", mask_embedding, pixel_features)
        class_logits = self.class_head(query)
        return {
            "mask_logits": mask_logits,
            "class_logits": class_logits,
            "attention": previous_attention,
            "pixel_features": pixel_features,
        }

    @torch.no_grad()
    def predict_mask(
        self,
        features: Sequence[Tensor],
        attention_maps: Tensor | Sequence[Tensor] | None = None,
    ) -> tuple[Tensor, Tensor]:
        outputs = self(features, attention_maps)
        class_prob = outputs["class_logits"].softmax(dim=-1)[..., :-1]
        query_score, query_class = class_prob.max(dim=-1)
        best_query = query_score.argmax(dim=-1)
        batch_indices = torch.arange(best_query.shape[0], device=best_query.device)
        mask = outputs["mask_logits"][batch_indices, best_query].sigmoid()
        category = query_class[batch_indices, best_query]
        return mask, category
