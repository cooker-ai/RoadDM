"""Console entry point for producing a RoadDM generation plan."""

from __future__ import annotations

import argparse
import json

from .pipeline import RoadDMPipeline
from .prompts import PromptRequest


def plan_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True)
    parser.add_argument("--category", required=True)
    parser.add_argument("--resolution", type=int, choices=[512, 768, 1024], required=True)
    parser.add_argument("--style", default="highway photo")
    parser.add_argument("--content-word-budget", type=int, default=15)
    parser.add_argument("--steps", type=int, default=60)
    args = parser.parse_args()

    request = PromptRequest(
        request=args.request,
        category=args.category,
        resolution=args.resolution,
        style=args.style,
        content_word_budget=args.content_word_budget,
    )
    plan = RoadDMPipeline(args.steps).plan(request)
    print(json.dumps(plan.to_dict(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    plan_main()
