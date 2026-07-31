from collections.abc import Sequence
from math import isfinite


Point = tuple[float, float]
Polygon = list[Point]
Bounds = tuple[float, float, float, float]


def _is_valid_number(value: float) -> bool:
    return isinstance(value, (int, float)) and isfinite(float(value))


def validate_polygon(
    polygon: Sequence[Sequence[float]],
    *,
    minimum_points: int = 3,
) -> bool:
    """
    Return True when the polygon has valid finite coordinates and area.
    """
    if len(polygon) < minimum_points:
        return False

    for point in polygon:
        if len(point) != 2:
            return False

        if not _is_valid_number(point[0]):
            return False

        if not _is_valid_number(point[1]):
            return False

    return polygon_area(polygon) > 0


def normalized_to_pixels(
    point: Sequence[float],
    width: int,
    height: int,
) -> Point:
    """
    Convert a normalized point in the range 0..1 to image pixels.
    """
    if len(point) != 2:
        raise ValueError("Point must contain exactly two coordinates.")

    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive.")

    x = max(0.0, min(1.0, float(point[0])))
    y = max(0.0, min(1.0, float(point[1])))

    return x * width, y * height


def pixels_to_normalized(
    point: Sequence[float],
    width: int,
    height: int,
) -> Point:
    """
    Convert an image-pixel point to normalized coordinates.
    """
    if len(point) != 2:
        raise ValueError("Point must contain exactly two coordinates.")

    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive.")

    x = max(0.0, min(1.0, float(point[0]) / width))
    y = max(0.0, min(1.0, float(point[1]) / height))

    return x, y


def polygon_area(
    polygon: Sequence[Sequence[float]],
) -> float:
    """
    Calculate polygon area using the shoelace formula.
    """
    if len(polygon) < 3:
        return 0.0

    total = 0.0

    for index, point in enumerate(polygon):
        next_point = polygon[(index + 1) % len(polygon)]

        total += (
            float(point[0]) * float(next_point[1])
            - float(next_point[0]) * float(point[1])
        )

    return abs(total) / 2.0


def polygon_bounds(
    polygon: Sequence[Sequence[float]],
) -> Bounds:
    """
    Return polygon bounds as min_x, min_y, max_x, max_y.
    """
    if not polygon:
        raise ValueError("Polygon cannot be empty.")

    xs = [float(point[0]) for point in polygon]
    ys = [float(point[1]) for point in polygon]

    return min(xs), min(ys), max(xs), max(ys)


def clip_point(
    point: Sequence[float],
    bounds: Bounds,
) -> Point:
    """
    Clamp a point to the supplied rectangular bounds.
    """
    if len(point) != 2:
        raise ValueError("Point must contain exactly two coordinates.")

    min_x, min_y, max_x, max_y = bounds

    if max_x < min_x or max_y < min_y:
        raise ValueError("Bounds are invalid.")

    x = max(min_x, min(max_x, float(point[0])))
    y = max(min_y, min(max_y, float(point[1])))

    return x, y


def clip_polygon_to_bounds(
    polygon: Sequence[Sequence[float]],
    bounds: Bounds,
) -> Polygon:
    """
    Clamp each polygon point to rectangular bounds.

    This is suitable for detector-output sanitation. It is not a full
    polygon-intersection algorithm.
    """
    return [clip_point(point, bounds) for point in polygon]


def bbox_to_polygon(
    bbox: Sequence[float],
) -> Polygon:
    """
    Convert x1, y1, x2, y2 into a four-point polygon.
    """
    if len(bbox) != 4:
        raise ValueError("Bounding box must contain four coordinates.")

    x1, y1, x2, y2 = map(float, bbox)

    if x2 < x1 or y2 < y1:
        raise ValueError("Bounding box coordinates are invalid.")

    return [
        (x1, y1),
        (x2, y1),
        (x2, y2),
        (x1, y2),
    ]


def polygon_to_bbox(
    polygon: Sequence[Sequence[float]],
) -> list[float]:
    """
    Convert a polygon into x1, y1, x2, y2 bounds.
    """
    min_x, min_y, max_x, max_y = polygon_bounds(polygon)

    return [min_x, min_y, max_x, max_y]


def normalized_bbox_to_pixels(
    bbox: Sequence[float],
    width: int,
    height: int,
) -> list[float]:
    """
    Convert a normalized bounding box into image pixels.
    """
    if len(bbox) != 4:
        raise ValueError("Bounding box must contain four coordinates.")

    x1, y1 = normalized_to_pixels(
        (bbox[0], bbox[1]),
        width,
        height,
    )
    x2, y2 = normalized_to_pixels(
        (bbox[2], bbox[3]),
        width,
        height,
    )

    return [x1, y1, x2, y2]


def pixel_bbox_to_normalized(
    bbox: Sequence[float],
    width: int,
    height: int,
) -> list[float]:
    """
    Convert an image-pixel bounding box into normalized coordinates.
    """
    if len(bbox) != 4:
        raise ValueError("Bounding box must contain four coordinates.")

    x1, y1 = pixels_to_normalized(
        (bbox[0], bbox[1]),
        width,
        height,
    )
    x2, y2 = pixels_to_normalized(
        (bbox[2], bbox[3]),
        width,
        height,
    )

    return [x1, y1, x2, y2]


def normalized_polygon_to_pixels(
    polygon: Sequence[Sequence[float]],
    width: int,
    height: int,
) -> Polygon:
    """
    Convert all normalized polygon points into image pixels.
    """
    return [
        normalized_to_pixels(point, width, height)
        for point in polygon
    ]


def pixel_polygon_to_normalized(
    polygon: Sequence[Sequence[float]],
    width: int,
    height: int,
) -> Polygon:
    """
    Convert all image-pixel polygon points into normalized coordinates.
    """
    return [
        pixels_to_normalized(point, width, height)
        for point in polygon
    ]


def pixel_to_geographic(
    point: Sequence[float],
    width: int,
    height: int,
    geographic_bounds: Bounds,
) -> Point:
    """
    Convert an image pixel into longitude and latitude.

    Geographic bounds are west, south, east, north.
    """
    if len(point) != 2:
        raise ValueError("Point must contain exactly two coordinates.")

    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive.")

    west, south, east, north = geographic_bounds

    if east == west or north == south:
        raise ValueError("Geographic bounds are invalid.")

    x = float(point[0])
    y = float(point[1])

    longitude = west + (x / width) * (east - west)
    latitude = north - (y / height) * (north - south)

    return longitude, latitude


def geographic_to_pixel(
    point: Sequence[float],
    width: int,
    height: int,
    geographic_bounds: Bounds,
) -> Point:
    """
    Convert longitude and latitude into image pixels.
    """
    if len(point) != 2:
        raise ValueError("Point must contain exactly two coordinates.")

    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive.")

    west, south, east, north = geographic_bounds

    if east == west or north == south:
        raise ValueError("Geographic bounds are invalid.")

    longitude = float(point[0])
    latitude = float(point[1])

    x = ((longitude - west) / (east - west)) * width
    y = ((north - latitude) / (north - south)) * height

    return x, y


def geographic_polygon_from_pixels(
    polygon: Sequence[Sequence[float]],
    width: int,
    height: int,
    geographic_bounds: Bounds,
) -> Polygon:
    """
    Convert an image-pixel polygon into longitude/latitude coordinates.
    """
    return [
        pixel_to_geographic(
            point,
            width,
            height,
            geographic_bounds,
        )
        for point in polygon
    ]


def bbox_area(
    bbox: Sequence[float],
) -> float:
    """
    Calculate the area of x1, y1, x2, y2 bounds.
    """
    if len(bbox) != 4:
        raise ValueError("Bounding box must contain four coordinates.")

    x1, y1, x2, y2 = map(float, bbox)

    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def bbox_intersection(
    first: Sequence[float],
    second: Sequence[float],
) -> list[float] | None:
    """
    Return the intersection of two bounding boxes.
    """
    if len(first) != 4 or len(second) != 4:
        raise ValueError(
            "Each bounding box must contain four coordinates."
        )

    x1 = max(float(first[0]), float(second[0]))
    y1 = max(float(first[1]), float(second[1]))
    x2 = min(float(first[2]), float(second[2]))
    y2 = min(float(first[3]), float(second[3]))

    if x2 <= x1 or y2 <= y1:
        return None

    return [x1, y1, x2, y2]


def bbox_iou(
    first: Sequence[float],
    second: Sequence[float],
) -> float:
    """
    Calculate intersection-over-union for two bounding boxes.
    """
    intersection = bbox_intersection(first, second)

    if intersection is None:
        return 0.0

    intersection_area = bbox_area(intersection)
    union_area = (
        bbox_area(first)
        + bbox_area(second)
        - intersection_area
    )

    if union_area <= 0:
        return 0.0

    return intersection_area / union_area
