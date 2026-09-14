
# Sprint 12.3A rooftop-object intelligence foundation.
from app.obstruction_intelligence.object_prompts import (
    ROOF_OBJECT_PROMPT_VERSION,
    ROOF_OBJECT_PROMPTS,
    RoofObjectPrompt,
    confidence_threshold_for,
    get_roof_object_prompts,
    normalise_roof_object_label,
)
from app.obstruction_intelligence.object_service import (
    RoofObjectEngineConfig,
    build_empty_roof_object_collection,
    build_roof_object_intelligence,
)
from app.obstruction_intelligence.plane_assignment import (
    RoofPlaneAssignment,
    assign_object_to_roof_plane,
    assign_objects_to_roof_planes,
)
from app.obstruction_intelligence.roof_objects import (
    RoofObject,
    RoofObjectCollection,
    RoofObjectType,
)
