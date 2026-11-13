import cv2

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
    "You map painted parking stalls in overhead lot photos. "
    "Return JSON only. Coordinates are integer pixels. "
    "The origin is the top-left of the image; x increases right and y increases down. "
    "This camera looks straight down. Stalls are axis-aligned rectangles, not parallelograms. "
    "A row is one horizontal strip about one car tall, left to right. "
    "Do not wrap a whole parking island or column of cars as a single row. "
    "quad is four corners of that short rectangular strip, clockwise from the top-left stall corner. "
    "count is how many individual parking spaces sit left-to-right in that strip, usually 2 to 6. "
    "Skip driving aisles, sidewalks, grass, curb islands, roads, and cars that are not in a stall. "
    "Include empty painted stalls."
)


def spaces_from_straight_payload(payload, width, height, frame=None):
    payload = _coerce_payload(payload)
    if not isinstance(payload, dict):
        raise ValueError(NO_STALLS_MESSAGE)

    peaks_x, peaks_y, typical = (
        _paint_guides(frame) if frame is not None else ([], [], 70.0)
    )
    column_blocks = (
        _column_blocks(frame, peaks_x, typical, width) if frame is not None else []
    )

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
        quad = _snap_quad(quad, peaks_x, peaks_y, typical)
        quad = _usable_quad(quad, width, height) or quad
        count = _corrected_count(quad, count, typical)
        painted = _spaces_along_paint(quad, column_blocks, typical)
        if len(painted) >= max(2, count):
            spaces.extend(painted)
            continue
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


def _paint_guides(frame):
    from parkline.detector import (
        MIN_STALL_WIDTH,
        _line_paint_mask,
        _profile_peaks,
        _raw_paint_mask,
        _typical_stall_width,
    )

    height, width = frame.shape[:2]
    raw = _raw_paint_mask(frame)
    paint = _line_paint_mask(frame)
    horizontal = cv2.morphologyEx(
        raw,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (17, 1)),
    )
    vertical = cv2.morphologyEx(
        paint,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, 21)),
    )
    top = int(height * 0.06)
    bottom = int(height * 0.94)
    left = int(width * 0.04)
    right = int(width * 0.96)
    column_profile = vertical[top:bottom, left:right].sum(axis=0) / 255.0
    if column_profile.max() < 8:
        column_profile = paint[top:bottom, left:right].sum(axis=0) / 255.0
    peaks_x = [
        left + peak
        for peak in _profile_peaks(
            column_profile,
            max(8, column_profile.max() * 0.18),
            36,
        )
    ]
    row_profile = horizontal[top:bottom, left:right].sum(axis=1) / 255.0
    peaks_y = [
        top + peak
        for peak in _profile_peaks(
            row_profile,
            max(10, row_profile.max() * 0.18),
            24,
        )
    ]
    typical = _typical_stall_width(peaks_x)
    if typical < MIN_STALL_WIDTH:
        typical = 70.0
    return peaks_x, peaks_y, typical


def _column_blocks(frame, peaks_x, typical, frame_width):
    from parkline.detector import _grid_columns_for_block, _parking_blocks

    blocks = []
    for block in _parking_blocks(frame, typical):
        columns = _grid_columns_for_block(
            block[0], block[1], peaks_x, typical, frame_width
        )
        if columns:
            blocks.append((block, columns))
    return blocks


def _spaces_along_paint(quad, column_blocks, typical):
    if not column_blocks:
        return []
    xs = [point[0] for point in quad]
    ys = [point[1] for point in quad]
    left, right = min(xs), max(xs)
    top, bottom = min(ys), max(ys)
    if right - left < 24 or bottom - top < 16:
        return []

    best = None
    best_overlap = 0
    for block, columns in column_blocks:
        overlap = min(right, block[1]) - max(left, block[0])
        if overlap > best_overlap:
            best_overlap = overlap
            best = columns
    if best is None or best_overlap < (right - left) * 0.35:
        return []

    spaces = []
    for x1, x2 in best:
        if x2 - x1 < 45:
            continue
        spaces.append(
            {
                "quad": [
                    [x1, top],
                    [x2, top],
                    [x2, bottom],
                    [x1, bottom],
                ]
            }
        )
    return spaces


def _snap_value(value, peaks, limit):
    if not peaks:
        return value
    nearest = min(peaks, key=lambda peak: abs(peak - value))
    if abs(nearest - value) <= limit:
        return nearest
    return value


def _snap_quad(quad, peaks_x, peaks_y, typical):
    xs = [point[0] for point in quad]
    ys = [point[1] for point in quad]
    left, right = min(xs), max(xs)
    top, bottom = min(ys), max(ys)
    orig_width = right - left
    orig_height = bottom - top
    snapped_left = _snap_value(left, peaks_x, max(12.0, typical * 0.35))
    snapped_right = _snap_value(right, peaks_x, max(12.0, typical * 0.35))
    snapped_top = _snap_value(top, peaks_y, max(10.0, typical * 0.25))
    snapped_bottom = _snap_value(bottom, peaks_y, max(10.0, typical * 0.25))
    if orig_width > 0 and abs((snapped_right - snapped_left) - orig_width) <= orig_width * 0.2:
        left, right = snapped_left, snapped_right
    if orig_height > 0 and abs((snapped_bottom - snapped_top) - orig_height) <= orig_height * 0.2:
        top, bottom = snapped_top, snapped_bottom
    if right - left < 24 or bottom - top < 16:
        return quad
    rebuilt = []
    for x, y in quad:
        nx = left if abs(x - left) <= abs(x - right) else right
        ny = top if abs(y - top) <= abs(y - bottom) else bottom
        rebuilt.append([int(nx), int(ny)])
    return rebuilt
