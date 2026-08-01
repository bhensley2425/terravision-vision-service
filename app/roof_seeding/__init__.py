"""Panel-seeded roof intelligence primitives."""

from app.roof_seeding.coordinate_mapping import (
    ImageBounds,
    PixelPoint,
    geographic_points_to_pixels,
    geographic_to_pixel,
    pixel_polygon_to_geographic,
    pixel_to_geographic,
)
from app.roof_seeding.panel_grouping import (
    GeographicPoint,
    PanelSeedGroup,
    build_panel_seed_groups,
    extract_solar_panels,
    group_panels_by_segment,
)
from app.roof_seeding.plane_extractor import (
    ExtractedRoofPlane,
    PanelSeededPlaneExtractor,
    SAM2PredictorProtocol,
)
from app.roof_seeding.polygon_utils import (
    PolygonExtractionResult,
    keep_components_containing_points,
    mask_to_polygon,
    normalise_binary_mask,
)
from app.roof_seeding.service import (
    PanelSeededRoofResult,
    build_panel_seeded_roof_planes,
)
from app.roof_seeding.prompt_generation import (
    RoofPlanePrompt,
    generate_roof_plane_prompts,
    image_corner_negatives,
)

__all__ = [
    "ExtractedRoofPlane",
    "GeographicPoint",
    "ImageBounds",
    "PanelSeedGroup",
    "PanelSeededPlaneExtractor",
    "PanelSeededRoofResult",
    "PixelPoint",
    "PolygonExtractionResult",
    "RoofPlanePrompt",
    "SAM2PredictorProtocol",
    "build_panel_seed_groups",
    "build_panel_seeded_roof_planes",
    "extract_solar_panels",
    "generate_roof_plane_prompts",
    "geographic_points_to_pixels",
    "geographic_to_pixel",
    "group_panels_by_segment",
    "image_corner_negatives",
    "keep_components_containing_points",
    "mask_to_polygon",
    "normalise_binary_mask",
    "pixel_polygon_to_geographic",
    "pixel_to_geographic",
]
