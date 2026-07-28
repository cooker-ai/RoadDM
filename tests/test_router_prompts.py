import pytest

from roaddm.prompts import PromptRequest, build_structured_prompt, count_content_words
from roaddm.router import route_resolution


@pytest.mark.parametrize(
    ("resolution", "family"),
    [
        (512, "Stable Diffusion 2.1"),
        (768, "Stable Diffusion 2.1"),
        (1024, "SDXL 1.0 Base"),
    ],
)
def test_resolution_router(resolution, family):
    branch = route_resolution(resolution)
    assert branch.family == family
    assert branch.resolution == resolution


def test_invalid_resolution():
    with pytest.raises(ValueError):
        route_resolution(640)


def test_structured_prompt_contains_all_fields():
    request = PromptRequest(
        request="a broken traffic cone near the center of the highway lane",
        category="traffic_cones",
        resolution=768,
        style="documentary highway photo",
        content_word_budget=15,
    )
    prompt = build_structured_prompt(request)
    assert "768x768" in prompt
    assert "traffic cones" in prompt
    assert "documentary highway photo" in prompt
    description = prompt.split(",")[0]
    assert count_content_words(description) <= 15
