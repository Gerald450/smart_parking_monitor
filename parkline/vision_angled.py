from parkline.spaces import space_from_raw
from parkline.vision import (
    MAX_ROW_STALLS,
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


def spaces_from_angled_payload(payload, width, height, frame=None):
    payload = _coerce_payload(payload)
    if not isinstance(payload, dict):
        raise ValueError(NO_STALLS_MESSAGE)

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

    cleaned = _renumber_spaces(spaces)
    if cleaned:
        return cleaned
    return _stalls_from_payload(payload, width, height)


def _stalls_from_payload(payload, width, height):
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
    if len(spaces) < 1:
        raise ValueError(NO_STALLS_MESSAGE)
    return spaces
