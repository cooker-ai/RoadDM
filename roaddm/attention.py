"""Reference implementations of DFPQ and High-Resolution Cross-Attention."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class DynamicFocusAwarePositionalQuery(nn.Module):
    """Eq. 5: Q_p^t = h(A^{t-1} K_p^{t-1} + B)."""

    def __init__(self, hidden_dim: int, num_queries: int) -> None:
        super().__init__()
        if hidden_dim <= 0 or num_queries <= 0:
            raise ValueError("hidden_dim and num_queries must be positive")
        self.hidden_dim = hidden_dim
        self.num_queries = num_queries
        self.bias = nn.Parameter(torch.zeros(1, num_queries, hidden_dim))
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, previous_attention: Tensor, positional_encoding: Tensor) -> Tensor:
        if previous_attention.ndim != 3:
            raise ValueError("previous_attention must have shape [B,N,L]")
        if positional_encoding.ndim == 2:
            positional_encoding = positional_encoding.unsqueeze(0)
        if positional_encoding.ndim != 3:
            raise ValueError("positional_encoding must have shape [B,L,D] or [L,D]")

        batch, queries, locations = previous_attention.shape
        if queries != self.num_queries:
            raise ValueError(f"expected {self.num_queries} queries, received {queries}")
        if positional_encoding.shape[-2:] != (locations, self.hidden_dim):
            raise ValueError(
                "positional_encoding location/hidden dimensions do not match attention"
            )
        if positional_encoding.shape[0] == 1 and batch > 1:
            positional_encoding = positional_encoding.expand(batch, -1, -1)
        if positional_encoding.shape[0] != batch:
            raise ValueError("batch dimensions do not match")

        weights = previous_attention.softmax(dim=-1)
        focused_position = torch.bmm(weights, positional_encoding)
        return self.mlp(focused_position + self.bias)


class HighResolutionCrossAttention(nn.Module):
    """Top-k attention over salient high-resolution locations (Eq. 6)."""

    def __init__(self, hidden_dim: int, topk_ratio: float = 0.10, min_topk: int = 8) -> None:
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if not 0 < topk_ratio <= 1:
            raise ValueError("topk_ratio must be in (0, 1]")
        if min_topk <= 0:
            raise ValueError("min_topk must be positive")
        self.hidden_dim = hidden_dim
        self.topk_ratio = float(topk_ratio)
        self.min_topk = int(min_topk)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        previous_attention: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        if query.ndim != 3 or key.ndim != 3 or value.ndim != 3:
            raise ValueError("query/key/value must be [B,N,D], [B,L,D], [B,L,D]")
        batch, queries, dim = query.shape
        if dim != self.hidden_dim or key.shape != value.shape:
            raise ValueError("hidden dimensions or key/value shapes do not match")
        if key.shape[0] != batch or key.shape[2] != dim:
            raise ValueError("query and key batch/hidden dimensions do not match")

        locations = key.shape[1]
        if locations == 0:
            raise ValueError("key/value sequence cannot be empty")
        scores = (
            previous_attention
            if previous_attention is not None
            else torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(dim)
        )
        if scores.shape != (batch, queries, locations):
            raise ValueError("previous_attention must have shape [B,N,L]")

        topk = min(locations, max(self.min_topk, math.ceil(locations * self.topk_ratio)))
        indices = scores.topk(topk, dim=-1).indices

        expanded_index = indices.unsqueeze(-1).expand(-1, -1, -1, dim)
        key_per_query = key.unsqueeze(1).expand(-1, queries, -1, -1)
        value_per_query = value.unsqueeze(1).expand(-1, queries, -1, -1)
        selected_key = torch.gather(key_per_query, 2, expanded_index)
        selected_value = torch.gather(value_per_query, 2, expanded_index)

        logits = torch.einsum("bnd,bnkd->bnk", query, selected_key) / math.sqrt(dim)
        weights = logits.softmax(dim=-1)
        context = torch.einsum("bnk,bnkd->bnd", weights, selected_value)

        sparse_attention = query.new_zeros(batch, queries, locations)
        sparse_attention.scatter_(2, indices, weights)
        return context, sparse_attention
