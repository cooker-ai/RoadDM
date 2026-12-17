"""Resolution-aware diffusion routing disclosed by the RoadDM manuscript."""

from __future__ import annotations

from dataclasses import dataclass

SUPPORTED_RESOLUTIONS = (512, 768, 1024)


@dataclass(frozen=True)
class DiffusionBranch:
    """Configuration returned by the deterministic resolution router."""

    resolution: int
    family: str
    model_id: str
    native_resolution: int
    text_encoder_count: int

    @property
    def is_sdxl(self) -> bool:
        return self.family.lower().startswith("sdxl")


_BRANCHES = {
    512: DiffusionBranch(
        resolution=512,
        family="Stable Diffusion 2.1",
        model_id="stabilityai/stable-diffusion-2-1",
        native_resolution=768,
        text_encoder_count=1,
    ),
    768: DiffusionBranch(
        resolution=768,
        family="Stable Diffusion 2.1",
        model_id="stabilityai/stable-diffusion-2-1",
        native_resolution=768,
        text_encoder_count=1,
    ),
    1024: DiffusionBranch(
        resolution=1024,
        family="SDXL 1.0 Base",
        model_id="stabilityai/stable-diffusion-xl-base-1.0",
        native_resolution=1024,
        text_encoder_count=2,
    ),
}


def route_resolution(resolution: int) -> DiffusionBranch:
    """Select SD 2.1 for 512/768 and SDXL 1.0 Base for 1024.

    The checkpoint identifiers are configurable practical defaults. The paper
    specifies the model families and resolution routing.
    """

    try:
        normalized = int(resolution)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"resolution must be one of {SUPPORTED_RESOLUTIONS}") from exc

    if normalized not in _BRANCHES:
        raise ValueError(
            f"unsupported resolution {normalized}; expected one of {SUPPORTED_RESOLUTIONS}"
        )
    return _BRANCHES[normalized]
