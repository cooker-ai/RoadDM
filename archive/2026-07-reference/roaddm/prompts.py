"""Structured highway prompt generation for the seven RoadDM categories."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

from .router import route_resolution

CATEGORY_ALIASES: Final[dict[str, str]] = {
    "pothole": "pavement_pothole",
    "pavement pothole": "pavement_pothole",
    "pavement_pothole": "pavement_pothole",
    "crack": "pavement_crack",
    "pavement crack": "pavement_crack",
    "pavement_crack": "pavement_crack",
    "stone": "stones",
    "stones": "stones",
    "traffic cone": "traffic_cones",
    "traffic cones": "traffic_cones",
    "traffic_cones": "traffic_cones",
    "accident": "traffic_accident",
    "traffic accident": "traffic_accident",
    "traffic_accident": "traffic_accident",
    "throw things": "thrown_objects",
    "thrown object": "thrown_objects",
    "thrown objects": "thrown_objects",
    "thrown_objects": "thrown_objects",
    "fog": "fog",
}

DISPLAY_NAMES: Final[dict[str, str]] = {
    "pavement_pothole": "pavement pothole",
    "pavement_crack": "pavement crack",
    "stones": "stones",
    "traffic_cones": "traffic cones",
    "traffic_accident": "traffic accident",
    "thrown_objects": "thrown objects",
    "fog": "fog",
}

REPRESENTATIVE_DESCRIPTIONS: Final[dict[str, tuple[str, ...]]] = {
    "pavement_pothole": (
        "a shallow alligator-cracked pavement pothole on the asphalt road surface",
        "a loose-shaped pavement pothole with cracked irregular boundaries",
        "multiple adjacent pavement potholes across the driving lane",
    ),
    "pavement_crack": (
        "a conspicuous wide crack across the asphalt road surface",
        "a network of interconnected fine cracks forming a web pattern",
        "a long longitudinal crack parallel to the road direction",
    ),
    "stones": (
        "a large solitary rock dropped in the center of the lane",
        "multiple small stones and gravel scattered across the driving area",
        "a cluster of jagged stones of varying sizes on the road",
    ),
    "traffic_cones": (
        "a damaged traffic cone lying on the asphalt road surface",
        "three dilapidated traffic cones blocking part of the lane",
        "two traffic cones aligned horizontally on the asphalt road",
    ),
    "traffic_accident": (
        "an overturned truck stopped on the asphalt road surface",
        "a truck collision with another vehicle in the highway lane",
        "vehicles involved in a rear-end collision on the road",
    ),
    "thrown_objects": (
        "a squashed aluminum can discarded on the asphalt road surface",
        "a broken construction helmet lying in the driving lane",
        "a fallen blue road sign creating a highway obstacle",
    ),
    "fog": (
        "heavy fog reducing highway visibility to unsafe levels",
        "extremely low visibility fog hiding the middle distance",
        "dense fog with visibility decreasing rapidly over distance",
    ),
}

_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)?")


@dataclass(frozen=True)
class PromptRequest:
    """Input to the deterministic ChatGPT5-Road-style schema."""

    request: str
    category: str
    resolution: int
    style: str = "highway photo"
    content_word_budget: int = 15


def normalize_category(category: str) -> str:
    key = category.strip().lower().replace("-", " ")
    key = re.sub(r"\s+", " ", key)
    normalized = CATEGORY_ALIASES.get(key) or CATEGORY_ALIASES.get(key.replace(" ", "_"))
    if normalized is None:
        choices = ", ".join(sorted(DISPLAY_NAMES))
        raise ValueError(f"unknown category {category!r}; expected one of: {choices}")
    return normalized


def count_content_words(text: str) -> int:
    return len(_WORD_RE.findall(text))


def _truncate_words(text: str, budget: int) -> str:
    if budget <= 0:
        raise ValueError("content_word_budget must be positive")
    words = _WORD_RE.findall(text)
    if len(words) <= budget:
        return text.strip(" ,.")
    return " ".join(words[:budget])


def build_structured_prompt(request: PromptRequest) -> str:
    """Build `[description], [resolution], [category], [style]`.

    The manuscript reports approximately 15 content words as the best tested
    prompt length. This function applies the budget to the description field,
    while preserving the required resolution/category/style fields.
    """

    branch = route_resolution(request.resolution)
    category = normalize_category(request.category)
    description = request.request.strip()
    if not description:
        description = REPRESENTATIVE_DESCRIPTIONS[category][0]

    description = _truncate_words(description, request.content_word_budget)
    prompt = (
        f"{description}, {branch.resolution}x{branch.resolution}, "
        f"{DISPLAY_NAMES[category]}, {request.style.strip() or 'highway photo'}"
    )

    required = (
        description.lower(),
        f"{branch.resolution}x{branch.resolution}",
        DISPLAY_NAMES[category],
        (request.style.strip() or "highway photo").lower(),
    )
    lower = prompt.lower()
    if not all(field in lower for field in required):
        raise RuntimeError("structured prompt validation failed")
    return prompt
