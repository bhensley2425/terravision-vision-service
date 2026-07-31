import pytest

from app.prompts import (
    PromptSetNotFoundError,
    get_prompt_set,
    list_prompt_sets,
    resolve_prompts,
)


def test_registered_rooftop_prompt_set():
    prompt_set = get_prompt_set(
        "rooftop_obstructions_v1"
    )

    assert prompt_set.version == "1.0.0"
    assert "water tank" in prompt_set.prompts
    assert "hvac unit" in prompt_set.prompts


def test_prompt_set_names_are_case_insensitive():
    prompt_set = get_prompt_set(
        "  ROOFTOP_OBSTRUCTIONS_V1  "
    )

    assert (
        prompt_set.name
        == "rooftop_obstructions_v1"
    )


def test_unknown_prompt_set_is_rejected():
    with pytest.raises(
        PromptSetNotFoundError,
        match="Unknown prompt set",
    ):
        get_prompt_set("does_not_exist")


def test_custom_prompts_take_precedence():
    resolution = resolve_prompts(
        custom_prompts=[
            "custom tank",
            "custom vent",
        ],
        prompt_set_name=(
            "rooftop_obstructions_v1"
        ),
    )

    assert resolution.prompts == [
        "custom tank",
        "custom vent",
    ]
    assert resolution.metadata["source"] == (
        "request"
    )
    assert resolution.metadata["name"] == (
        "custom"
    )


def test_registry_prompt_resolution():
    resolution = resolve_prompts(
        custom_prompts=[],
        prompt_set_name=(
            "commercial_rooftops_v1"
        ),
    )

    assert "hvac unit" in resolution.prompts
    assert resolution.metadata["source"] == (
        "registry"
    )
    assert resolution.metadata["version"] == (
        "1.0.0"
    )


def test_empty_prompt_resolution_preserves_old_behaviour():
    resolution = resolve_prompts(
        custom_prompts=[],
        prompt_set_name=None,
    )

    assert resolution.prompts == []
    assert resolution.metadata["source"] == (
        "none"
    )


def test_prompt_set_listing():
    names = [
        prompt_set.name
        for prompt_set in list_prompt_sets()
    ]

    assert names == sorted(names)
    assert "rooftop_obstructions_v1" in names
    assert "residential_rooftops_v1" in names
    assert "commercial_rooftops_v1" in names

def test_roof_intelligence_prompt_set() -> None:
    prompt_set = get_prompt_set(
        "roof_intelligence_v1"
    )

    assert prompt_set.version == "1.0.0"
    assert "building roof" in prompt_set.prompts
    assert "roof surface" in prompt_set.prompts
    assert "water tank" in prompt_set.prompts

