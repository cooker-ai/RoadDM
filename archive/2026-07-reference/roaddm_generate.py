#!/usr/bin/env python3
"""Algorithm 2-style routing, prompt planning, and optional image generation."""

from __future__ import annotations

import argparse
import json

from roaddm.pipeline import RoadDMPipeline
from roaddm.prompts import PromptRequest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True)
    parser.add_argument("--category", required=True)
    parser.add_argument("--resolution", type=int, choices=[512, 768, 1024], required=True)
    parser.add_argument("--style", default="highway photo")
    parser.add_argument("--content-word-budget", type=int, default=15)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", default="outputs/sample.png")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--generate-image", action="store_true")
    args = parser.parse_args()

    if args.plan_only and args.generate_image:
        parser.error("--plan-only and --generate-image are mutually exclusive")

    request = PromptRequest(
        request=args.request,
        category=args.category,
        resolution=args.resolution,
        style=args.style,
        content_word_budget=args.content_word_budget,
    )
    pipeline = RoadDMPipeline(args.steps)
    plan = pipeline.plan(request)
    print(json.dumps(plan.to_dict(), indent=2, ensure_ascii=False))

    if args.generate_image:
        output = pipeline.generate_image(
            plan, output=args.output, device=args.device, seed=args.seed
        )
        print(f"image: {output}")
        print(
            "mask: not produced without trained Road-Decoder weights and verified "
            "feature/attention taps"
        )


if __name__ == "__main__":
    main()
