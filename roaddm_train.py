#!/usr/bin/env python3
"""Algorithm 1-style Road-Decoder reference training entry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from roaddm.config import load_config
from roaddm.decoder import RoadDecoder
from roaddm.losses import RoadDMLoss


def build_decoder(config: dict, smoke_test: bool) -> RoadDecoder:
    decoder = config["decoder"]
    hidden_dim = 64 if smoke_test else int(decoder["hidden_dim"])
    num_layers = 2 if smoke_test else int(decoder["num_layers"])
    num_heads = 4 if smoke_test else int(decoder["num_heads"])
    return RoadDecoder(
        in_channels=decoder["in_channels"],
        hidden_dim=hidden_dim,
        num_queries=int(decoder["num_queries"]),
        num_classes=int(decoder["num_classes"]),
        num_layers=num_layers,
        num_heads=num_heads,
        topk_ratio=float(decoder["topk_ratio"]),
        use_dfpq=bool(decoder.get("use_dfpq", True)),
        use_hrca=bool(decoder.get("use_hrca", True)),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/decoder.yaml")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    if args.steps <= 0 or args.batch_size <= 0:
        raise SystemExit("--steps and --batch-size must be positive")

    config = load_config(args.config)
    device = torch.device(args.device)
    decoder = build_decoder(config, smoke_test=args.smoke_test).to(device)
    objective = config["loss"]
    criterion = RoadDMLoss(
        dice_weight=objective["dice_weight"],
        bce_weight=objective["bce_weight"],
        ce_weight=objective["ce_weight"],
    )
    optimizer = torch.optim.AdamW(
        decoder.parameters(), lr=float(config["training"]["learning_rate"])
    )

    channels = config["decoder"]["in_channels"]
    queries = int(config["decoder"]["num_queries"])
    classes = int(config["decoder"]["num_classes"])
    batch = args.batch_size
    history = []

    decoder.train()
    for step in range(args.steps):
        features = [
            torch.randn(batch, channels[0], 24, 24, device=device),
            torch.randn(batch, channels[1], 12, 12, device=device),
            torch.randn(batch, channels[2], 6, 6, device=device),
        ]
        attention = torch.randn(batch, 12, 24, 24, device=device)
        target_masks = torch.randint(
            0, 2, (batch, queries, 24, 24), device=device
        ).float()
        target_classes = torch.randint(
            0, classes, (batch, queries), device=device
        )

        optimizer.zero_grad(set_to_none=True)
        outputs = decoder(features, attention)
        losses = criterion(outputs, target_masks, target_classes)
        losses["loss"].backward()
        optimizer.step()
        history.append(
            {
                "step": step + 1,
                **{name: round(float(value.detach().cpu()), 6) for name, value in losses.items()},
            }
        )

    report = {
        "mode": "synthetic CPU/GPU smoke training" if args.smoke_test else "reference training",
        "config": str(Path(args.config)),
        "device": str(device),
        "steps": args.steps,
        "history": history,
        "output_shapes": {
            name: list(value.shape)
            for name, value in outputs.items()
            if hasattr(value, "shape")
        },
        "claim_boundary": "This validates code paths; it does not reproduce manuscript metrics.",
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
