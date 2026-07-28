"""RoadDM paper-aligned reference modules."""

from .attention import DynamicFocusAwarePositionalQuery, HighResolutionCrossAttention
from .decoder import RoadDecoder
from .losses import RoadDMLoss
from .prompts import PromptRequest, build_structured_prompt
from .router import DiffusionBranch, route_resolution

__all__ = [
    "DiffusionBranch",
    "DynamicFocusAwarePositionalQuery",
    "HighResolutionCrossAttention",
    "PromptRequest",
    "RoadDecoder",
    "RoadDMLoss",
    "build_structured_prompt",
    "route_resolution",
]

__version__ = "0.2.0"
