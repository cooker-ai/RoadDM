"""RoadDM planning plus an optional Diffusers image-generation path."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from .prompts import PromptRequest, build_structured_prompt, normalize_category
from .router import DiffusionBranch, route_resolution


@dataclass(frozen=True)
class RoadDMPlan:
    request: str
    category: str
    prompt: str
    resolution: int
    sampling_steps: int
    branch: DiffusionBranch

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["branch"] = asdict(self.branch)
        return result


class RoadDMPipeline:
    def __init__(self, sampling_steps: int = 60) -> None:
        if sampling_steps <= 0:
            raise ValueError("sampling_steps must be positive")
        self.sampling_steps = int(sampling_steps)
        self._generators: dict[str, Any] = {}

    def plan(self, request: PromptRequest, sampling_steps: int | None = None) -> RoadDMPlan:
        steps = self.sampling_steps if sampling_steps is None else int(sampling_steps)
        if steps <= 0:
            raise ValueError("sampling_steps must be positive")
        branch = route_resolution(request.resolution)
        category = normalize_category(request.category)
        prompt = build_structured_prompt(request)
        return RoadDMPlan(
            request=request.request,
            category=category,
            prompt=prompt,
            resolution=branch.resolution,
            sampling_steps=steps,
            branch=branch,
        )

    def _load_generator(self, branch: DiffusionBranch, device: str) -> Any:
        try:
            from diffusers import AutoPipelineForText2Image
        except ImportError as exc:
            raise RuntimeError(
                'Diffusers is not installed. Run: pip install -e ".[diffusion]"'
            ) from exc

        key = f"{branch.model_id}:{device}"
        if key not in self._generators:
            dtype = torch.float16 if device.startswith("cuda") else torch.float32
            pipe = AutoPipelineForText2Image.from_pretrained(
                branch.model_id, torch_dtype=dtype
            )
            self._generators[key] = pipe.to(device)
        return self._generators[key]

    def generate_image(
        self,
        plan: RoadDMPlan,
        output: str | Path,
        device: str = "cuda",
        seed: int = 0,
    ) -> Path:
        pipe = self._load_generator(plan.branch, device)
        generator = torch.Generator(device=device).manual_seed(seed)
        result = pipe(
            prompt=plan.prompt,
            height=plan.resolution,
            width=plan.resolution,
            num_inference_steps=plan.sampling_steps,
            generator=generator,
        )
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        result.images[0].save(output)
        return output
