from parkline.spaces import space_from_raw
from parkline.vision import (
    EXAMPLE_MISS_MESSAGE,
    NO_STALLS_MESSAGE,
    _coerce_payload,
    _corrected_count,
    _fit_box,
    _fit_quad,
    _renumber_spaces,
    _split_model_row,
    _usable_quad,
)

SYSTEM_PROMPT = (
    "You map painted parking stalls in angled lot photos. "
    "Return JSON only. Coordinates are integer pixels. "
    "The origin is the top-left of the image; x increases right and y increases down. "
    "This camera is off to the side. Painted stalls are parallelograms, not rectangles. "
    "A row is one strip about one car tall along the painted stall line. "
    "Do not wrap a whole parking island or column of cars as a single row. "
    "quad is four corners of that strip, clockwise from the most top-left stall corner. "
    "Follow the painted edges even when they are diagonal. Do not force axis-aligned boxes. "
    "count is how many individual parking spaces sit along that strip, usually 2 to 10. "
    "Skip driving aisles, sidewalks, grass, curb islands, roads, and cars that are not in a stall. "
    "Include empty painted stalls."
)

SEEDED_SYSTEM_PROMPT = (
    SYSTEM_PROMPT
    + " Two example stalls are already drawn on the photo. "
    "Copy those parallelograms. Return one quad per stall, not a row."
)


def spaces_from_angled_payload(payload, width, height, frame=None, examples=None):
    payload = _coerce_payload(payload)
    if not isinstance(payload, dict):
        raise ValueError(NO_STALLS_MESSAGE)

    example_quads = [quad for quad in (examples or []) if quad]
    row_spaces = _angled_row_spaces(payload, width, height)
    if example_quads:
        stall_spaces = _stalls_if_any(payload, width, height)
        return _seed_examples(example_quads, stall_spaces or row_spaces)

    cleaned = _renumber_spaces(row_spaces)
    if cleaned:
        return cleaned
    return _stalls_from_payload(payload, width, height)


def _angled_row_spaces(payload, width, height):
    spaces = []
    for item in payload.get("rows") or []:
        if not isinstance(item, dict):
            continue
        try:
            count = int(item.get("count", 0))
        except (TypeError, ValueError):
            continue
        if count < 1:
            continue
        quad = _usable_quad(item.get("quad"), width, height)
        if quad is None:
            continue
        count = _corrected_count(quad, count)
        spaces.extend(_split_model_row(quad, count, width, height))
    return spaces


def _seed_examples(example_quads, spaces):
    kept = []
    for space in spaces:
        quad = space.get("quad") if isinstance(space, dict) else None
        if isinstance(quad, list) and _near_example(quad, example_quads):
            continue
        kept.append(space)
    seeded = [
        {"id": index, "quad": quad}
        for index, quad in enumerate(example_quads, start=1)
    ]
    cleaned = _renumber_spaces(seeded + kept)
    if len(cleaned) <= len(example_quads):
        raise ValueError(EXAMPLE_MISS_MESSAGE)
    return cleaned


def _near_example(quad, examples):
    for example in examples:
        if _aabb_iou(quad, example) >= 0.3:
            return True
    return False


def _aabb_iou(first, second):
    ax1 = min(point[0] for point in first)
    ay1 = min(point[1] for point in first)
    ax2 = max(point[0] for point in first)
    ay2 = max(point[1] for point in first)
    bx1 = min(point[0] for point in second)
    by1 = min(point[1] for point in second)
    bx2 = max(point[0] for point in second)
    by2 = max(point[1] for point in second)
    overlap_w = min(ax2, bx2) - max(ax1, bx1)
    overlap_h = min(ay2, by2) - max(ay1, by1)
    if overlap_w <= 0 or overlap_h <= 0:
        return 0.0
    intersection = overlap_w * overlap_h
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - intersection
    if union <= 0:
        return 0.0
    return intersection / float(union)


def _stalls_if_any(payload, width, height):
    spaces = []
    for index, item in enumerate(payload.get("stalls") or payload.get("spaces") or [], start=1):
        try:
            if isinstance(item, dict) and item.get("quad"):
                raw = {"id": index, "quad": _fit_quad(item.get("quad"), width, height)}
            else:
                raw = _fit_box(item, width, height)
                raw["id"] = index
            spaces.append(space_from_raw(raw, index))
        except (TypeError, ValueError, KeyError):
            continue
    return spaces


def _stalls_from_payload(payload, width, height):
    spaces = _stalls_if_any(payload, width, height)
    if len(spaces) < 1:
        raise ValueError(NO_STALLS_MESSAGE)
    return spaces
