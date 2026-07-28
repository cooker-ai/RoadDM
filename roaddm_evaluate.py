#!/usr/bin/env python3
"""Evaluate binary masks with PA, precision, recall, F1, AP, and IoU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from roaddm.metrics import evaluate_binary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", help="NPZ with arrays named target and probability")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()

    if args.demo:
        target = np.array([[0, 0, 1, 1], [0, 1, 1, 0]], dtype=np.uint8)
        probability = np.array(
            [[0.05, 0.20, 0.90, 0.80], [0.10, 0.70, 0.65, 0.30]],
            dtype=np.float64,
        )
    elif args.npz:
        path = Path(args.npz)
        data = np.load(path)
        target = data["target"]
        probability = data["probability"]
    else:
        parser.error("use --demo or provide --npz")

    metrics = evaluate_binary(target, probability, threshold=args.threshold)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
