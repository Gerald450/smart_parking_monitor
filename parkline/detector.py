import math
import os
import threading
import time
from datetime import datetime

import cv2
import numpy as np

from parkline import config
from parkline.files import save_image_safely
from parkline.spaces import (
    current_spaces_revision,
    ensure_reference_dimensions,
    load_latest_space_document,
    load_space_document,
    quad_from_rect,
    save_space_document,
    scale_spaces,
    spaces_file_signature,
    split_rows_into_spaces,
)

EDGE_THRESHOLD = config.DEFAULT_EDGE_THRESHOLD
UPDATE_EVERY_N_FRAMES = 10

AVAILABLE = "AVAILABLE"
OCCUPIED = "OCCUPIED"
UNKNOWN = "UNKNOWN"

STATUS_COLORS = {
    AVAILABLE: (0, 255, 0),
    OCCUPIED: (0, 0, 255),
    UNKNOWN: (160, 160, 160),
}


class StatusSmoother:
    """Hold a video status until the same raw prediction repeats."""

    def __init__(self, required):
        self.required = max(1, int(required))
        self._streak = {}
        self._stable = {}

    def reset(self):
        self._streak.clear()
        self._stable.clear()

    def seed(self, space_id, status):
        self._streak[space_id] = (status, self.required)
        self._stable[space_id] = status

    def forget(self, space_id):
        self._streak.pop(space_id, None)
        self._stable.pop(space_id, None)

    def update(self, space_id, raw_status):
        previous, count = self._streak.get(space_id, (None, 0))
        count = count + 1 if previous == raw_status else 1
        self._streak[space_id] = (raw_status, count)
        if count >= self.required:
            self._stable[space_id] = raw_status
        return self._stable.get(space_id, UNKNOWN)


_runtime_lock = threading.Lock()
_live_stable_frames = None
_latest_frame = None


def clear_live_stable_frames():
    global _live_stable_frames
    with _runtime_lock:
        _live_stable_frames = None


def set_live_stable_frames(value):
    global _live_stable_frames
    with _runtime_lock:
        _live_stable_frames = max(1, int(value))


def live_stable_frames():
    with _runtime_lock:
        return _live_stable_frames


def note_latest_frame(frame):
    global _latest_frame
    if frame is None or getattr(frame, "size", 0) == 0:
        return
    with _runtime_lock:
        _latest_frame = frame.copy()


def copy_latest_frame():
    with _runtime_lock:
        if _latest_frame is None:
            return None
        return _latest_frame.copy()


def clear_latest_frame():
    global _latest_frame
    with _runtime_lock:
        _latest_frame = None


def layout_key(document):
    """Identity of stall geometry, ignoring thresholds."""

    if not document:
        return None
    spaces = []
    for space in document.get("spaces") or []:
        quad = space.get("quad")
        if isinstance(quad, (list, tuple)):
            quad_key = tuple(tuple(point) for point in quad)
        else:
            quad_key = None
        spaces.append(
            (
                space.get("id"),
                space.get("x"),
                space.get("y"),
                space.get("w"),
                space.get("h"),
                quad_key,
            )
        )
    return (
        document.get("reference_width"),
        document.get("reference_height"),
        tuple(spaces),
    )


def seed_threshold_change(smoother, spaces):
    """Show a threshold change immediately, then keep smoothing from there."""

    for item in spaces:
        status = item.get("status")
        if status in (AVAILABLE, OCCUPIED):
            smoother.seed(item["id"], status)
        else:
            smoother.forget(item["id"])


def score_saved_document(frame, document, source_type, processing_state, replay):
    note_latest_frame(frame)
    return analyze_frame(
        frame,
        document["spaces"],
        _document_threshold(document, None),
        source_type,
        processing_state,
        replay,
        document.get("reference_width"),
        document.get("reference_height"),
        smoother=None,
    )


def close_opencv_windows():
    try:
        cv2.destroyAllWindows()
    except Exception:
        pass


ANGLED_LOT_MESSAGE = (
    "Auto-detect could not read this angled lot. "
    "Draw a box around each parking row instead."
)

MIN_STALL_WIDTH = 45
MAX_STALL_WIDTH = 220
MIN_STALL_HEIGHT = 28
MAX_STALL_HEIGHT = 130


def auto_detect_spaces(frame, layout="straight"):
    layout = config.normalize_lot_layout(layout)
    if layout == "angled":
        return auto_detect_angled_spaces(frame)
    return auto_detect_straight_spaces(frame)


def auto_detect_straight_spaces(frame):
    scored = []
    last_error = None

    # Overhead lots have faint/occluded dividers, so recover columns from
    # parking blocks instead of requiring every paint line to be visible.
    try:
        scored.append(_finalize_spaces(_overhead_block_spaces(frame)))
    except ValueError as error:
        last_error = error

    try:
        candidates = _grid_spaces_from_paint(frame, _line_paint_mask(frame))
        scored.append(_finalize_spaces(candidates))
    except ValueError as error:
        last_error = error

    best = max(scored, key=len, default=[])
    if len(best) < 6 or _boxes_overlap_too_much(best):
        if last_error is not None and not best:
            raise last_error
        raise ValueError(
            "Auto-detect found too few stalls. Draw them manually instead."
        )
    return best


def auto_detect_angled_spaces(frame):
    paint = _raw_paint_mask(frame)
    angle = _dominant_horizontal_paint_angle(paint)
    scored = []
    last_error = None
    height, width = frame.shape[:2]
    attempts = [(frame, None)]
    if abs(angle) >= 4:
        rotated, matrix = _rotate_image(frame, angle)
        attempts.insert(0, (rotated, matrix))

    for working, matrix in attempts:
        try:
            candidates = _grid_spaces_from_paint(working, _line_paint_mask(working))
        except ValueError as error:
            last_error = error
            continue
        if matrix is not None:
            projected = [_project_box(box, matrix, width, height) for box in candidates]
            candidates = [box for box in projected if box is not None]
        try:
            scored.append(_finalize_spaces(candidates))
        except ValueError as error:
            last_error = error

    best = max(scored, key=len, default=[])
    if len(best) < 6 or _boxes_overlap_too_much(best):
        if last_error is not None and not best:
            raise last_error
        raise ValueError(ANGLED_LOT_MESSAGE)
    return best


def _finalize_spaces(candidates):
    spaces = _keep_typical_stalls(_nms_boxes(candidates))
    if len(spaces) < 6:
        raise ValueError(
            "Auto-detect found too few stalls. Draw them manually instead."
        )
    return spaces


def _overhead_block_spaces(frame):
    height, width = frame.shape[:2]
    top = int(height * 0.06)
    bottom = int(height * 0.94)
    left = int(width * 0.04)
    right = int(width * 0.96)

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

    row_profile = horizontal[top:bottom, left:right].sum(axis=1) / 255.0
    stall_rows = [
        top + peak
        for peak in _profile_peaks(
            row_profile,
            max(10, row_profile.max() * 0.18),
            24,
        )
    ]
    if len(stall_rows) < 3:
        raise ValueError("Could not find painted stall rows in this lot photo.")

    column_profile = vertical[top:bottom, left:right].sum(axis=0) / 255.0
    if column_profile.max() < 8:
        column_profile = paint[top:bottom, left:right].sum(axis=0) / 255.0
    paint_columns = [
        left + peak
        for peak in _profile_peaks(
            column_profile,
            max(8, column_profile.max() * 0.18),
            36,
        )
    ]
    typical = _typical_stall_width(paint_columns)
    columns = []
    for block_x1, block_x2 in _parking_blocks(frame, typical):
        columns.extend(
            _grid_columns_for_block(block_x1, block_x2, paint_columns, typical, width)
        )
    if len(columns) < 2:
        raise ValueError("Could not find parking columns in this lot photo.")

    candidates = []
    for x1, x2 in columns:
        x1 = max(0, x1 + 2)
        x2 = min(width, x2 - 2)
        for y1, y2 in _stall_row_pairs(stall_rows):
            box_width = x2 - x1
            box_height = y2 - y1
            if box_width < MIN_STALL_WIDTH or box_width > 170:
                continue
            if box_height < MIN_STALL_HEIGHT or box_height > MAX_STALL_HEIGHT:
                continue
            crop = frame[y1:y2, x1:x2]
            if _looks_like_background(crop):
                continue
            candidates.append([int(x1), int(y1), int(box_width), int(box_height)])
    return candidates


def _typical_stall_width(peaks):
    gaps = [
        right - left
        for left, right in zip(peaks, peaks[1:])
        if MIN_STALL_WIDTH <= right - left <= 170
    ]
    if not gaps:
        return 70.0
    return float(np.median(np.array(gaps, dtype=np.float32)))


def _parking_blocks(frame, typical_width):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 120)
    height = gray.shape[0]
    profile = edges[int(height * 0.12) : int(height * 0.88), :].sum(axis=0)
    profile = np.convolve(profile.astype(np.float32), np.ones(17) / 17.0, mode="same")
    bands = _high_bands(
        profile,
        np.percentile(profile, 36),
        max(70, int(typical_width * 0.9)),
    )
    return _merge_close_bands(bands, int(typical_width * 0.45))


def _high_bands(profile, minimum, min_width, low=0.65):
    bands = []
    index = 0
    length = len(profile)
    while index < length:
        if profile[index] >= minimum:
            end = index
            while end < length and profile[end] >= minimum * low:
                end += 1
            if end - index >= min_width:
                bands.append((index, end))
            index = end
        else:
            index += 1
    return bands


def _merge_close_bands(bands, max_gap):
    if not bands:
        return []
    merged = [list(bands[0])]
    for start, end in bands[1:]:
        if start - merged[-1][1] <= max_gap:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def _grid_columns_for_block(block_x1, block_x2, seeds, typical, frame_width):
    span = block_x2 - block_x1
    count = max(1, int(round(span / typical)))
    while count > 1 and span / count < MIN_STALL_WIDTH:
        count -= 1
    while span / count > 170:
        count += 1

    width = float(typical)
    usable = [
        seed
        for seed in seeds
        if block_x1 - width * 0.5 <= seed <= block_x2 + width * 0.5
    ]
    origins = {float(block_x1)}
    for seed in usable:
        for index in range(count + 1):
            origins.add(float(seed - index * width))

    best = None
    best_score = -1e18
    for origin in origins:
        lines = [origin + index * width for index in range(count + 1)]
        if lines[0] > block_x2 - width * 0.5 or lines[-1] < block_x1 + width * 0.5:
            continue
        if lines[0] < -10 or lines[-1] > frame_width + 10:
            continue
        cover = min(lines[-1], block_x2) - max(lines[0], block_x1)
        snap = 0.0
        for seed in usable:
            distance = min(abs(seed - line) for line in lines)
            snap += 1.0 if distance <= width * 0.22 else -0.25
        left_overflow = max(0.0, block_x1 - lines[0])
        right_overflow = max(0.0, lines[-1] - block_x2)
        score = (
            snap * 3.0
            + cover / width
            - 1.2 * left_overflow / width
            - 0.45 * right_overflow / width
        )
        if lines[0] < block_x1 - 8:
            score -= 2.0
        if score > best_score:
            best_score = score
            best = [
                (int(round(lines[index])), int(round(lines[index + 1])))
                for index in range(count)
            ]
    if not best:
        return [(block_x1, block_x2)]

    kept = []
    for x1, x2 in best:
        overlap = min(x2, block_x2) - max(x1, block_x1)
        if overlap < width * 0.5:
            continue
        if x2 - x1 < MIN_STALL_WIDTH or x2 - x1 > 170:
            continue
        kept.append((x1, x2))
    return kept or best


def _paint_color_mask(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    white = (saturation < 50) & (value > 155)
    yellow = (hue >= 15) & (hue <= 40) & (saturation >= 60) & (value >= 80)
    return np.where(white | yellow, 255, 0).astype(np.uint8)


def _raw_paint_mask(frame):
    color = _paint_color_mask(frame)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    highpass = cv2.subtract(gray, cv2.GaussianBlur(gray, (21, 21), 0))
    _, highpass = cv2.threshold(highpass, 14, 255, cv2.THRESH_BINARY)
    paint = cv2.bitwise_and(color, highpass)
    return cv2.morphologyEx(
        paint,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
    )


def _line_paint_mask(frame):
    paint = _raw_paint_mask(frame)
    horizontal = cv2.morphologyEx(
        paint,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (21, 1)),
    )
    vertical = cv2.morphologyEx(
        paint,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, 21)),
    )
    return cv2.bitwise_or(horizontal, vertical)


def _dominant_horizontal_paint_angle(paint):
    lines = cv2.HoughLinesP(
        paint,
        1,
        np.pi / 180,
        threshold=36,
        minLineLength=36,
        maxLineGap=14,
    )
    if lines is None or len(lines) == 0:
        return 0.0

    weighted = []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        length = float(np.hypot(x2 - x1, y2 - y1))
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        while angle > 90:
            angle -= 180
        while angle < -90:
            angle += 180
        if abs(angle) <= 45:
            weighted.append((angle, length))

    if not weighted:
        return 0.0

    total = sum(weight for _angle, weight in weighted)
    if total <= 0:
        return 0.0
    return float(sum(angle * weight for angle, weight in weighted) / total)


def _rotate_image(frame, angle):
    if abs(angle) < 8:
        return frame, None

    height, width = frame.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    cosine = abs(matrix[0, 0])
    sine = abs(matrix[0, 1])
    new_width = int(height * sine + width * cosine)
    new_height = int(height * cosine + width * sine)
    matrix[0, 2] += new_width / 2.0 - center[0]
    matrix[1, 2] += new_height / 2.0 - center[1]
    rotated = cv2.warpAffine(
        frame,
        matrix,
        (new_width, new_height),
        flags=cv2.INTER_LINEAR,
        borderValue=(40, 40, 40),
    )
    return rotated, matrix


def _project_box(box, matrix, width, height):
    x, y, box_width, box_height = box
    corners = np.float32(
        [
            [x, y],
            [x + box_width, y],
            [x + box_width, y + box_height],
            [x, y + box_height],
        ]
    )
    inverse = cv2.invertAffineTransform(matrix)
    mapped = cv2.transform(corners.reshape(1, -1, 2), inverse)[0]
    x1 = int(np.clip(np.floor(mapped[:, 0].min()), 0, width - 1))
    y1 = int(np.clip(np.floor(mapped[:, 1].min()), 0, height - 1))
    x2 = int(np.clip(np.ceil(mapped[:, 0].max()), 1, width))
    y2 = int(np.clip(np.ceil(mapped[:, 1].max()), 1, height))
    projected_width = x2 - x1
    projected_height = y2 - y1
    if projected_width < 24 or projected_height < 20:
        return None
    if projected_width > width * 0.45 or projected_height > height * 0.45:
        return None
    return [x1, y1, projected_width, projected_height]


def _grid_spaces_from_paint(frame, paint):
    height, width = frame.shape[:2]
    top = int(height * 0.06)
    bottom = int(height * 0.94)
    left = int(width * 0.04)
    right = int(width * 0.96)

    horizontal = cv2.morphologyEx(
        paint,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (21, 1)),
    )
    vertical = cv2.morphologyEx(
        paint,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, 21)),
    )

    row_profile = horizontal[top:bottom, left:right].sum(axis=1) / 255.0
    stall_rows = [
        top + peak
        for peak in _profile_peaks(
            row_profile,
            max(10, row_profile.max() * 0.18),
            24,
        )
    ]
    if len(stall_rows) < 3:
        raise ValueError("Could not find painted stall rows in this lot photo.")

    column_profile = vertical[top:bottom, left:right].sum(axis=0) / 255.0
    if column_profile.max() < 8:
        column_profile = paint[top:bottom, left:right].sum(axis=0) / 255.0
    paint_columns = [
        left + peak
        for peak in _profile_peaks(
            column_profile,
            max(8, column_profile.max() * 0.18),
            36,
        )
    ]
    if len(paint_columns) < 3:
        raise ValueError("Could not find parking columns in this lot photo.")

    columns = list(zip(paint_columns, paint_columns[1:]))

    candidates = []
    for x1, x2 in columns:
        x1 += 2
        x2 -= 2
        for y1, y2 in _stall_row_pairs(stall_rows):
            box_width = x2 - x1
            box_height = y2 - y1
            if box_width < MIN_STALL_WIDTH or box_width > MAX_STALL_WIDTH:
                continue
            if box_height < MIN_STALL_HEIGHT or box_height > MAX_STALL_HEIGHT:
                continue
            crop = frame[y1:y2, x1:x2]
            if _looks_like_non_stall(crop):
                continue
            candidates.append([int(x1), int(y1), int(box_width), int(box_height)])
    return candidates


def _iou(first, second):
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    overlap = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - overlap
    return overlap / union if union else 0.0


def _nms_boxes(boxes, threshold=0.45):
    remaining = sorted(boxes, key=lambda box: box[2] * box[3], reverse=True)
    kept = []
    while remaining:
        current = remaining.pop(0)
        kept.append(current)
        remaining = [box for box in remaining if _iou(current, box) < threshold]
    return kept


def _boxes_overlap_too_much(boxes):
    if len(boxes) < 3:
        return False
    overlaps = 0
    for index, first in enumerate(boxes):
        for second in boxes[index + 1 :]:
            if _iou(first, second) > 0.25:
                overlaps += 1
    return overlaps >= max(3, len(boxes) * 0.25)


def _profile_peaks(profile, minimum, separation):
    found = []
    index = 0
    length = len(profile)

    while index < length:
        if profile[index] >= minimum:
            end = index
            while end < length and profile[end] >= minimum * 0.55:
                end += 1

            peak = index + int(np.argmax(profile[index:end]))

            if not found or peak - found[-1] >= separation:
                found.append(peak)
            elif profile[peak] > profile[found[-1]]:
                found[-1] = peak

            index = end
        else:
            index += 1

    return found


def _stall_row_pairs(stall_rows):
    """Keep stall-height gaps and skip the wider driving aisle between rows."""
    if len(stall_rows) < 2:
        return []

    gaps = [stall_rows[index + 1] - stall_rows[index] for index in range(len(stall_rows) - 1)]
    stall_gaps = [
        gap for gap in gaps if MIN_STALL_HEIGHT <= gap <= MAX_STALL_HEIGHT
    ]
    if not stall_gaps:
        return []

    typical = float(np.median(np.array(stall_gaps, dtype=np.float32)))
    allowed = max(14.0, typical * 0.4)
    pairs = []
    for y1, y2, gap in zip(stall_rows, stall_rows[1:], gaps):
        if abs(gap - typical) <= allowed:
            pairs.append((y1, y2))
    return pairs


def _keep_typical_stalls(candidates):
    if len(candidates) < 3:
        return candidates

    widths = np.array([box[2] for box in candidates], dtype=np.float32)
    heights = np.array([box[3] for box in candidates], dtype=np.float32)
    median_width = float(np.median(widths))
    median_height = float(np.median(heights))
    kept = []

    for box in candidates:
        width, height = box[2], box[3]
        if abs(width - median_width) > max(18.0, median_width * 0.35):
            continue
        if abs(height - median_height) > max(12.0, median_height * 0.35):
            continue
        kept.append(box)

    return kept or candidates


def _has_stall_paint(crop):
    if crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 8:
        return False

    color = _paint_color_mask(crop) > 0
    band_h = max(3, crop.shape[0] // 8)
    band_w = max(3, crop.shape[1] // 8)
    border = np.zeros(color.shape, dtype=bool)
    border[:band_h, :] = True
    border[-band_h:, :] = True
    border[:, :band_w] = True
    border[:, -band_w:] = True
    interior = ~border
    border_frac = color[border].mean() if np.any(border) else 0
    interior_frac = color[interior].mean() if np.any(interior) else 0
    return border_frac > 0.04 and interior_frac < 0.28


def _looks_like_vegetation(crop):
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    green = (hue >= 35) & (hue <= 85) & (saturation >= 40) & (value >= 40)
    return green.mean() > 0.28


def _looks_like_sky_or_wall(crop):
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    blue_sky = (hue >= 90) & (hue <= 130) & (value >= 140) & (saturation >= 30)
    if blue_sky.mean() > 0.35:
        return True

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return gray.mean() > 170 and gray.std() < 18


def _looks_like_curb(crop):
    if crop.size == 0:
        return True

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    edge_ratio = cv2.countNonZero(edges) / float(gray.size)
    return gray.mean() > 135 and edge_ratio < 0.045


def _looks_like_background(crop):
    if crop.size == 0:
        return True
    if _looks_like_curb(crop):
        return True
    if _looks_like_vegetation(crop):
        return True
    if _looks_like_sky_or_wall(crop):
        return True
    return False


def _looks_like_non_stall(crop):
    if crop.size == 0:
        return True
    if not _has_stall_paint(crop):
        return True
    return _looks_like_background(crop)


def generate_spaces_from_rows(frame):
    print("Draw one rectangle around each parking row, excluding the driving aisle.")
    print("Press ENTER after each row. Press ESC when all rows are selected.")

    selected_rows = cv2.selectROIs(
        "Select Parking Rows", frame, showCrosshair=True, fromCenter=False
    )
    cv2.destroyWindow("Select Parking Rows")

    rows = [[int(value) for value in row] for row in selected_rows]
    if not rows:
        raise ValueError("No parking rows were selected.")

    counts = []
    for index in range(len(rows)):
        entered = input(f"How many spaces are in row {index + 1}? ")
        counts.append(int(entered))

    height, width = frame.shape[:2]
    return split_rows_into_spaces(rows, counts, width, height)


def preview_spaces(frame, spaces):
    preview = frame.copy()

    for space in spaces:
        points = np.array(_space_quad(space), dtype=np.int32)
        cv2.polylines(preview, [points], True, (0, 255, 0), 2)
        cv2.putText(
            preview,
            str(space["id"]),
            (int(points[0][0]) + 5, int(points[0][1]) + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2,
        )

    cv2.imshow("Generated Parking Spaces", preview)
    print(f"Generated {len(spaces)} total parking spaces.")
    print("Press S to save, or press any other key to cancel.")

    key = cv2.waitKey(0) & 0xFF
    cv2.destroyWindow("Generated Parking Spaces")
    return key in (ord("s"), ord("S"))


def cache_reference_frame(frame):
    save_image_safely(frame, config.FRAME_PATH)
    return frame


def _threshold_for(space, default_threshold):
    if space.get("threshold") is not None:
        return float(space["threshold"])
    return float(default_threshold)


def _space_quad(space):
    quad = space.get("quad")
    if isinstance(quad, (list, tuple)) and len(quad) == 4:
        try:
            return [[int(point[0]), int(point[1])] for point in quad]
        except (TypeError, ValueError, IndexError):
            pass
    return quad_from_rect(int(space["x"]), int(space["y"]), int(space["w"]), int(space["h"]))


def _warp_space_crop(frame, quad):
    width = max(
        8,
        int(
            round(
                max(
                    math.hypot(quad[1][0] - quad[0][0], quad[1][1] - quad[0][1]),
                    math.hypot(quad[2][0] - quad[3][0], quad[2][1] - quad[3][1]),
                )
            )
        ),
    )
    height = max(
        8,
        int(
            round(
                max(
                    math.hypot(quad[3][0] - quad[0][0], quad[3][1] - quad[0][1]),
                    math.hypot(quad[2][0] - quad[1][0], quad[2][1] - quad[1][1]),
                )
            )
        ),
    )
    source = np.float32(quad)
    destination = np.float32(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]]
    )
    matrix = cv2.getPerspectiveTransform(source, destination)
    return cv2.warpPerspective(frame, matrix, (width, height))


def classify_space(frame, space, default_threshold):
    frame_height, frame_width = frame.shape[:2]
    x = int(space["x"])
    y = int(space["y"])
    width = int(space["w"])
    height = int(space["h"])
    quad = _space_quad(space)
    result = {
        "id": int(space["id"]),
        "status": UNKNOWN,
        "edge_ratio": None,
        "x": x,
        "y": y,
        "w": width,
        "h": height,
        "quad": quad,
    }

    if width <= 0 or height <= 0:
        return result

    for point_x, point_y in quad:
        if point_x < 0 or point_y < 0 or point_x > frame_width or point_y > frame_height:
            return result

    try:
        crop = _warp_space_crop(frame, quad)
    except cv2.error:
        if (
            x < 0
            or y < 0
            or x + width > frame_width
            or y + height > frame_height
        ):
            return result
        crop = frame[y : y + height, x : x + width]
    if crop is None or getattr(crop, "size", 0) == 0:
        return result

    try:
        threshold = _threshold_for(space, default_threshold)
    except (TypeError, ValueError):
        return result

    if not 0 <= threshold <= 1:
        return result

    try:
        if crop.ndim == 2:
            gray = crop
        elif crop.ndim == 3 and crop.shape[2] == 1:
            gray = crop[:, :, 0]
        else:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)
        total_pixels = gray.shape[0] * gray.shape[1]
        if total_pixels <= 0:
            return result
        edge_ratio = cv2.countNonZero(edges) / float(total_pixels)
    except cv2.error:
        return result

    result["edge_ratio"] = round(float(edge_ratio), 4)
    result["status"] = OCCUPIED if edge_ratio > threshold else AVAILABLE
    return result


def _count_statuses(results):
    return {
        "available": sum(1 for item in results if item["status"] == AVAILABLE),
        "occupied": sum(1 for item in results if item["status"] == OCCUPIED),
        "unknown": sum(1 for item in results if item["status"] == UNKNOWN),
        "total": len(results),
    }


def analyze_frame(
    frame,
    spaces,
    default_threshold,
    source_type,
    processing_state,
    replay,
    reference_width,
    reference_height,
    smoother=None,
):
    observed_at = datetime.now().isoformat(timespec="seconds")
    frame_height, frame_width = frame.shape[:2]
    scaled = scale_spaces(
        spaces,
        reference_width,
        reference_height,
        frame_width,
        frame_height,
    )
    display = frame.copy()
    results = []

    for space in scaled:
        raw = classify_space(frame, space, default_threshold)
        status = raw["status"]
        if smoother is not None:
            status = smoother.update(raw["id"], raw["status"])
        raw["status"] = status
        raw["observed_at"] = observed_at
        results.append(raw)

        color = STATUS_COLORS.get(status, STATUS_COLORS[UNKNOWN])
        points = np.array(raw.get("quad") or _space_quad(raw), dtype=np.int32)
        cv2.polylines(display, [points], True, color, 2)
        label_x = int(points[:, 0].min())
        label_y = int(points[:, 1].min())
        cv2.putText(
            display,
            f"{raw['id']}: {status}",
            (label_x, max(label_y - 7, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            2,
        )

    counts = _count_statuses(results)
    cv2.putText(
        display,
        f"Available {counts['available']}  Occupied {counts['occupied']}  Unknown {counts['unknown']}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )

    status_data = {
        "available": counts["available"],
        "occupied": counts["occupied"],
        "unknown": counts["unknown"],
        "total": counts["total"],
        "source_type": source_type,
        "processing_state": processing_state,
        "replay": bool(replay),
        "observed_at": observed_at,
        "frame_width": frame_width,
        "frame_height": frame_height,
        "reference_width": reference_width,
        "reference_height": reference_height,
        "spaces": results,
    }
    return display, status_data


def _document_threshold(document, fallback):
    if fallback is not None:
        return float(fallback)
    if document.get("default_threshold") is not None:
        return float(document["default_threshold"])
    return float(EDGE_THRESHOLD)


def _saved_threshold(document, fallback):
    if document.get("default_threshold") is not None:
        return float(document["default_threshold"])
    return _document_threshold(document, fallback)


def _frame_size(path):
    if not path or not os.path.exists(path):
        return None

    image = cv2.imread(path)
    if image is None or getattr(image, "size", 0) == 0:
        return None
    return int(image.shape[1]), int(image.shape[0])


def infer_reference_document(document, frame, previous_image_path, save_path, default_threshold):
    """Keep the setup frame size before a new input overwrites the cached photo."""

    if document is None or (
        document.get("reference_width") and document.get("reference_height")
    ):
        return document

    previous = _frame_size(previous_image_path)
    if previous is not None:
        return ensure_reference_dimensions(
            document,
            previous[0],
            previous[1],
            save_path,
            default_threshold,
        )

    if frame is not None:
        return ensure_reference_dimensions(
            document,
            int(frame.shape[1]),
            int(frame.shape[0]),
            save_path,
            default_threshold,
        )

    return document


def _error_status(source_type, replay, message):
    return {
        "available": None,
        "occupied": None,
        "unknown": None,
        "total": 0,
        "spaces": [],
        "source_type": source_type,
        "processing_state": "error",
        "replay": bool(replay),
        "observed_at": None,
        "error": message,
    }


def analyze_still(
    frame,
    publisher=None,
    source_type="image",
    processing_state="snapshot",
    replay=False,
    default_threshold=None,
    document=None,
):
    if document is None:
        document = load_space_document(config.SPACES_PATH)
    if document is None or not document.get("spaces"):
        raise RuntimeError("No parking spaces saved. Mark the stalls first.")

    note_latest_frame(frame)
    threshold = _document_threshold(document, default_threshold)
    display, status_data = analyze_frame(
        frame,
        document["spaces"],
        threshold,
        source_type,
        processing_state,
        replay,
        document.get("reference_width"),
        document.get("reference_height"),
        smoother=None,
    )
    save_image_safely(frame, config.LIVE_PATH)
    if publisher is not None:
        publisher.publish(status_data)
    return display, status_data


def _wait_or_stop(show_window, delay_ms, stop_event):
    if show_window:
        key = cv2.waitKey(max(int(delay_ms), 1)) & 0xFF
        return key in (ord("q"), ord("Q"))

    timeout = max(int(delay_ms), 0) / 1000.0
    if stop_event is not None:
        return stop_event.wait(timeout)
    if timeout:
        time.sleep(timeout)
    return False


def _publish(publisher, document):
    if publisher is not None and document is not None:
        publisher.publish(document)


def run_detector(
    show_window=False,
    stop_event=None,
    input_path=None,
    replay=False,
    publisher=None,
    stable_frames=None,
    default_threshold=None,
    update_every=UPDATE_EVERY_N_FRAMES,
    delay_ms=None,
    on_frame=None,
    on_state=None,
):
    clear_live_stable_frames()
    path = input_path
    if not path:
        settings = config.load_settings()
        path = settings.get("input_path")
    if not path:
        raise FileNotFoundError("Choose an image or video file before processing.")

    capture = cv2.VideoCapture(path)
    outcome = "running"
    error_message = None
    last_document = None
    last_frame = None
    frames_read = 0
    just_rewound = False
    fallback_threshold = (
        EDGE_THRESHOLD if default_threshold is None else default_threshold
    )

    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video: {path}")

        success, first_frame = capture.read()
        if not success or first_frame is None:
            raise RuntimeError("Could not read the first video frame.")

        document, _signature, _revision = load_latest_space_document(config.SPACES_PATH)
        if document is not None:
            document = infer_reference_document(
                document,
                first_frame,
                config.FRAME_PATH,
                config.SPACES_PATH,
                fallback_threshold,
            )

        cache_reference_frame(first_frame)
        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)

        if document is None:
            if not show_window:
                raise RuntimeError(
                    "No parking spaces saved. Open the dashboard to mark stalls."
                )
            document = {
                "reference_width": first_frame.shape[1],
                "reference_height": first_frame.shape[0],
                "default_threshold": fallback_threshold,
                "spaces": generate_spaces_from_rows(first_frame),
            }
            if not preview_spaces(first_frame, document["spaces"]):
                raise RuntimeError("Generated spaces were not saved.")
            save_space_document(document, config.SPACES_PATH)

        document, seen_signature, seen_revision = load_latest_space_document(
            config.SPACES_PATH
        )
        if document is None or not document.get("spaces"):
            raise RuntimeError("No parking spaces saved. Open the dashboard to mark stalls.")

        threshold = _document_threshold(document, default_threshold)
        required = (
            config.DEFAULT_STABLE_FRAMES if stable_frames is None else stable_frames
        )
        smoother = StatusSmoother(required)
        fps = capture.get(cv2.CAP_PROP_FPS) or 24
        frame_delay = delay_ms if delay_ms is not None else max(1, int(1000 / fps))
        publish_every = max(1, int(update_every))

        if show_window:
            print("Press Q in the video window to stop.")

        while True:
            if stop_event is not None and stop_event.is_set():
                outcome = "stopped"
                break

            success, frame = capture.read()
            if not success or frame is None:
                if frames_read == 0:
                    raise RuntimeError("Could not read the first video frame.")
                if replay:
                    if just_rewound:
                        raise RuntimeError("Could not replay the video.")
                    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    smoother.reset()
                    just_rewound = True
                    continue
                outcome = "completed"
                break

            reloaded = _reload_spaces(seen_signature, seen_revision)
            threshold_only = False
            if reloaded is not None:
                previous_document = document
                document, seen_signature, seen_revision = reloaded
                threshold = _saved_threshold(document, default_threshold)
                if layout_key(document) == layout_key(previous_document):
                    threshold_only = True
                else:
                    smoother.reset()

            required_now = live_stable_frames()
            if required_now is not None and required_now != smoother.required:
                smoother.required = required_now

            just_rewound = False
            frames_read += 1
            last_frame = frame
            note_latest_frame(frame)
            _display, status_data = analyze_frame(
                frame,
                document["spaces"],
                threshold,
                "video",
                "running",
                replay,
                document.get("reference_width"),
                document.get("reference_height"),
                smoother=None if threshold_only else smoother,
            )
            if threshold_only:
                seed_threshold_change(smoother, status_data["spaces"])
            last_document = status_data

            if reloaded is not None or frames_read == 1 or frames_read % publish_every == 0:
                save_image_safely(frame, config.LIVE_PATH)
                _publish(publisher, status_data)

            if show_window:
                cv2.imshow("Parking Monitor", _display)

            if on_frame is not None:
                on_frame(frames_read)

            if _wait_or_stop(show_window, frame_delay, stop_event):
                outcome = "stopped"
                break
    except Exception as error:
        outcome = "error"
        error_message = str(error)
        raise
    finally:
        capture.release()
        if show_window:
            close_opencv_windows()

        if last_document is not None:
            final_document = dict(last_document)
            final_document["processing_state"] = outcome
            final_document["replay"] = bool(replay)
            if error_message:
                final_document["error"] = error_message
            if last_frame is not None and outcome in {"stopped", "completed", "error"}:
                try:
                    save_image_safely(last_frame, config.LIVE_PATH)
                except OSError:
                    pass
            _publish(publisher, final_document)
        elif outcome == "error":
            _publish(
                publisher,
                _error_status("video", replay, error_message or "Video processing failed."),
            )

        if on_state is not None:
            on_state(outcome)

    return {"frames": frames_read, "state": outcome}


def _reload_spaces(seen_signature, seen_revision):
    signature = spaces_file_signature(config.SPACES_PATH)
    revision = current_spaces_revision()
    if signature == seen_signature and revision == seen_revision:
        return None

    updated, signature, revision = load_latest_space_document(config.SPACES_PATH)
    if updated is None or not updated.get("spaces"):
        return None
    if signature == seen_signature and revision == seen_revision:
        return None
    return updated, signature, revision


if __name__ == "__main__":
    run_detector(show_window=True)
