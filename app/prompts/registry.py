from dataclasses import dataclass
from typing import Any


class PromptSetNotFoundError(ValueError):
    """Raised when a requested prompt set is not registered."""


@dataclass(frozen=True)
class PromptSet:
    name: str
    version: str
    description: str
    prompts: tuple[str, ...]

    def metadata(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "source": "registry",
            "prompt_count": len(self.prompts),
        }


@dataclass(frozen=True)
class PromptResolution:
    prompts: list[str]
    metadata: dict[str, Any]


_PROMPT_SETS: dict[str, PromptSet] = {
    "roof_intelligence_v1": PromptSet(
        name="roof_intelligence_v1",
        version="1.0.0",
        description=(
            "Combined roof-boundary and rooftop-obstruction prompts "
            "for TerraVision roof intelligence."
        ),
        prompts=(
            "building",
            "building rooftop",
            "building roof",
            "house",
            "warehouse",
            "shed",
            "garage",
            "roof face",
            "roof",
            "rooftop",
            "roof top",
            "roof surface",
            "flat roof",
            "pitched roof",
            "commercial building",
            "commercial roof",
            "industrial building",
            "industrial roof",
            "warehouse roof",
            "residential building",
            "residential roof",
            "house roof",
            "water tank",
            "lift room",
            "staircase headroom",
            "hvac unit",
            "skylight",
            "solar hot water system",
            "chimney",
            "roof hatch",
            "satellite dish",
            "ventilation equipment",
        ),
    ),
    "rooftop_obstructions_v1": PromptSet(
        name="rooftop_obstructions_v1",
        version="1.0.0",
        description=(
            "General rooftop obstruction prompts for "
            "residential and commercial solar design."
        ),
        prompts=(
            "water tank",
            "lift room",
            "staircase headroom",
            "hvac unit",
            "skylight",
            "solar hot water system",
            "chimney",
            "roof hatch",
            "satellite dish",
            "ventilation equipment",
        ),
    ),
    "residential_rooftops_v1": PromptSet(
        name="residential_rooftops_v1",
        version="1.0.0",
        description=(
            "Residential rooftop objects likely to affect "
            "solar-panel placement."
        ),
        prompts=(
            "water tank",
            "staircase headroom",
            "skylight",
            "solar hot water system",
            "chimney",
            "roof hatch",
            "satellite dish",
        ),
    ),
    "commercial_rooftops_v1": PromptSet(
        name="commercial_rooftops_v1",
        version="1.0.0",
        description=(
            "Commercial rooftop equipment and structures "
            "likely to affect solar-panel placement."
        ),
        prompts=(
            "water tank",
            "lift room",
            "hvac unit",
            "air conditioning equipment",
            "skylight",
            "ventilation equipment",
            "roof hatch",
            "service structure",
        ),
    ),
}


def list_prompt_sets() -> list[PromptSet]:
    return sorted(
        _PROMPT_SETS.values(),
        key=lambda item: item.name,
    )


def get_prompt_set(name: str) -> PromptSet:
    key = name.strip().lower()

    try:
        return _PROMPT_SETS[key]
    except KeyError as exc:
        available = ", ".join(
            item.name
            for item in list_prompt_sets()
        )

        raise PromptSetNotFoundError(
            f"Unknown prompt set: {name}. "
            f"Available prompt sets: {available}"
        ) from exc


def resolve_prompts(
    custom_prompts: list[str],
    prompt_set_name: str | None,
) -> PromptResolution:
    if custom_prompts:
        return PromptResolution(
            prompts=list(custom_prompts),
            metadata={
                "name": "custom",
                "version": None,
                "description": (
                    "Prompts supplied directly in the request."
                ),
                "source": "request",
                "prompt_count": len(custom_prompts),
            },
        )

    if prompt_set_name:
        prompt_set = get_prompt_set(
            prompt_set_name
        )

        return PromptResolution(
            prompts=list(prompt_set.prompts),
            metadata=prompt_set.metadata(),
        )

    return PromptResolution(
        prompts=[],
        metadata={
            "name": None,
            "version": None,
            "description": (
                "No custom prompts or prompt set supplied."
            ),
            "source": "none",
            "prompt_count": 0,
        },
    )
