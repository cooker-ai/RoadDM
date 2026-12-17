"""Dice, BCE, and category CE objective from the RoadDM manuscript."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def dice_loss(mask_logits: Tensor, target_masks: Tensor, eps: float = 1e-6) -> Tensor:
    if mask_logits.shape != target_masks.shape:
        raise ValueError("mask_logits and target_masks must have identical shapes")
    probabilities = mask_logits.sigmoid()
    probabilities = probabilities.flatten(start_dim=-2)
    targets = target_masks.float().flatten(start_dim=-2)
    numerator = 2 * (probabilities * targets).sum(dim=-1) + eps
    denominator = probabilities.square().sum(dim=-1) + targets.square().sum(dim=-1) + eps
    return (1 - numerator / denominator).mean()


class RoadDMLoss(nn.Module):
    def __init__(
        self,
        dice_weight: float = 1.0,
        bce_weight: float = 1.0,
        ce_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.dice_weight = float(dice_weight)
        self.bce_weight = float(bce_weight)
        self.ce_weight = float(ce_weight)

    def forward(
        self,
        outputs: dict[str, Tensor],
        target_masks: Tensor,
        target_classes: Tensor,
    ) -> dict[str, Tensor]:
        mask_logits = outputs["mask_logits"]
        class_logits = outputs["class_logits"]

        if target_masks.ndim == 3:
            target_masks = target_masks.unsqueeze(1).expand(
                -1, mask_logits.shape[1], -1, -1
            )
        if target_masks.shape != mask_logits.shape:
            raise ValueError("target_masks must be [B,H,W] or [B,N,H,W]")

        if target_classes.ndim == 1:
            target_classes = target_classes.unsqueeze(1).expand(
                -1, class_logits.shape[1]
            )
        if target_classes.shape != class_logits.shape[:2]:
            raise ValueError("target_classes must be [B] or [B,N]")

        loss_dice = dice_loss(mask_logits, target_masks)
        loss_bce = F.binary_cross_entropy_with_logits(mask_logits, target_masks.float())
        loss_ce = F.cross_entropy(
            class_logits.reshape(-1, class_logits.shape[-1]),
            target_classes.reshape(-1).long(),
        )
        total = (
            self.dice_weight * loss_dice
            + self.bce_weight * loss_bce
            + self.ce_weight * loss_ce
        )
        return {
            "loss": total,
            "loss_dice": loss_dice,
            "loss_bce": loss_bce,
            "loss_ce": loss_ce,
        }
