import hashlib
import json
import math
import os
import threading

from parkline import config
from parkline.files import save_json_safely

_revision_lock = threading.Lock()
_revision = 0


def _as_int(value, label):
    try:
        return int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be a whole number.") from error


def _as_float(value, label):
    try:
        return float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be a number.") from error


def normalize_rect(value):
    if isinstance(value, dict):
        x = value.get("x")
        y = value.get("y")
        width = value.get("w", value.get("width"))
        height = value.get("h", value.get("height"))
    elif isinstance(value, (list, tuple)) and len(value) == 4:
        x, y, width, height = value
    else:
        raise ValueError("Each region needs x, y, width, and height.")

    return (
        _as_int(x, "x"),
        _as_int(y, "y"),
        _as_int(width, "width"),
        _as_int(height, "height"),
    )


def normalize_point(value, label="Corner"):
    if isinstance(value, dict):
        x = value.get("x")
        y = value.get("y")
    elif isinstance(value, (list, tuple)) and len(value) >= 2:
        x, y = value[0], value[1]
    else:
        raise ValueError(f"{label} needs x and y.")
    return [_as_int(x, "x"), _as_int(y, "y")]


def _turn(origin, end, point):
    return (end[0] - origin[0]) * (point[1] - origin[1]) - (end[1] - origin[1]) * (
        point[0] - origin[0]
    )


def _edges_cross(start, end, other_start, other_end):
    first = _turn(start, end, other_start) * _turn(start, end, other_end)
    second = _turn(other_start, other_end, start) * _turn(other_start, other_end, end)
    return first < 0 and second < 0


def quad_crosses(quad):
    """True when the corner order draws an X instead of a stall."""

    if not isinstance(quad, (list, tuple)) or len(quad) != 4:
        return False
    return _edges_cross(quad[0], quad[1], quad[2], quad[3]) or _edges_cross(
        quad[1], quad[2], quad[3], quad[0]
    )


def uncross_quad(quad):
    """Keep the same corners, connected around the stall instead of across it."""

    if not quad_crosses(quad):
        return quad

    center_x = sum(point[0] for point in quad) / 4.0
    center_y = sum(point[1] for point in quad) / 4.0
    ordered = sorted(
        quad,
        key=lambda point: math.atan2(point[1] - center_y, point[0] - center_x),
    )
    start = min(range(4), key=lambda index: (ordered[index][1], ordered[index][0]))
    ordered = ordered[start:] + ordered[:start]
    return [list(point) for point in ordered]


def normalize_quad(value):
    if isinstance(value, dict) and value.get("quad") is not None:
        value = value.get("quad")
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError("Each parallelogram needs four corners.")
    if value and not isinstance(value[0], (list, tuple, dict)):
        raise ValueError("Each parallelogram needs four corners.")
    return uncross_quad([normalize_point(item) for item in value])


def quad_from_rect(x, y, width, height):
    return [
        [int(x), int(y)],
        [int(x + width), int(y)],
        [int(x + width), int(y + height)],
        [int(x), int(y + height)],
    ]


def aabb_from_quad(quad):
    xs = [point[0] for point in quad]
    ys = [point[1] for point in quad]
    x = min(xs)
    y = min(ys)
    return x, y, max(xs) - x, max(ys) - y


def quad_area(quad):
    area = 0.0
    for index, (x1, y1) in enumerate(quad):
        x2, y2 = quad[(index + 1) % 4]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def _dist(first, second):
    return math.hypot(first[0] - second[0], first[1] - second[1])


def _lerp(first, second, amount):
    return [
        first[0] + (second[0] - first[0]) * amount,
        first[1] + (second[1] - first[1]) * amount,
    ]


def _rounded_point(point):
    return [int(round(point[0])), int(round(point[1]))]


def split_quad(quad, count):
    p0, p1, p2, p3 = quad
    along_row = (_dist(p0, p1) + _dist(p3, p2)) / 2.0
    along_depth = (_dist(p1, p2) + _dist(p0, p3)) / 2.0
    if along_row >= along_depth:
        start_a, end_a, start_b, end_b = p0, p1, p3, p2
    else:
        start_a, end_a, start_b, end_b = p1, p2, p0, p3

    stalls = []
    for index in range(count):
        t0 = index / float(count)
        t1 = (index + 1) / float(count)
        stalls.append(
            [
                _rounded_point(_lerp(start_a, end_a, t0)),
                _rounded_point(_lerp(start_a, end_a, t1)),
                _rounded_point(_lerp(start_b, end_b, t1)),
                _rounded_point(_lerp(start_b, end_b, t0)),
            ]
        )
    return stalls


def space_from_quad(space_id, quad, threshold=None):
    if space_id <= 0:
        raise ValueError("Space ids must be positive.")
    if quad_area(quad) <= 0:
        raise ValueError(f"Space {space_id} must have a positive size.")
    x, y, width, height = aabb_from_quad(quad)
    if width <= 0 or height <= 0:
        raise ValueError(f"Space {space_id} must have a positive size.")
    space = {
        "id": space_id,
        "x": x,
        "y": y,
        "w": width,
        "h": height,
        "quad": quad,
    }
    if threshold is not None and threshold != "":
        score = _as_float(threshold, "Threshold")
        if not 0 <= score <= 1:
            raise ValueError("Threshold must be between 0 and 1.")
        space["threshold"] = score
    return space


def space_from_raw(raw, fallback_id):
    quad = None
    if isinstance(raw, dict):
        if raw.get("id") is None:
            space_id = fallback_id
        else:
            space_id = _as_int(raw.get("id"), "Space id")
        threshold = raw.get("threshold", None)
        if raw.get("quad"):
            quad = normalize_quad(raw["quad"])
    else:
        space_id = fallback_id
        threshold = None

    if quad is None:
        x, y, width, height = normalize_rect(raw)
        quad = quad_from_rect(x, y, width, height)

    return space_from_quad(space_id, quad, threshold)


def validate_spaces(spaces, image_width, image_height):
    image_width = _as_int(image_width, "Image width")
    image_height = _as_int(image_height, "Image height")
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Reference image dimensions are missing.")
    if not isinstance(spaces, list) or not spaces:
        raise ValueError("Add at least one parking space.")

    cleaned = []
    seen = set()

    for index, raw in enumerate(spaces, start=1):
        space = space_from_raw(raw, index)
        if space["id"] in seen:
            raise ValueError(f"Duplicate space id: {space['id']}")
        seen.add(space["id"])

        if space["w"] <= 0 or space["h"] <= 0:
            raise ValueError(f"Space {space['id']} must have a positive size.")
        for point in space["quad"]:
            if point[0] < 0 or point[1] < 0 or point[0] > image_width or point[1] > image_height:
                raise ValueError(f"Space {space['id']} is outside the image.")

        cleaned.append(space)

    return cleaned


def split_rows_into_spaces(rows, counts, image_width, image_height):
    image_width = _as_int(image_width, "Image width")
    image_height = _as_int(image_height, "Image height")
    if image_width <= 0 or image_height <= 0:
        raise ValueError("Reference image dimensions are missing.")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Draw at least one parking row.")
    if not isinstance(counts, list) or len(counts) != len(rows):
        raise ValueError("Enter a space count for every row.")

    spaces = []
    next_id = 1

    for row_number, (row, count) in enumerate(zip(rows, counts), start=1):
        try:
            count = int(count)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Row {row_number} needs a positive space count.") from error
        if count <= 0:
            raise ValueError(f"Row {row_number} needs a positive space count.")

        if isinstance(row, dict) and row.get("quad"):
            quad = normalize_quad(row["quad"])
        else:
            x, y, width, height = normalize_rect(row)
            if width <= 0 or height <= 0:
                raise ValueError(f"Row {row_number} must have a positive size.")
            quad = quad_from_rect(x, y, width, height)

        for point in quad:
            if point[0] < 0 or point[1] < 0 or point[0] > image_width or point[1] > image_height:
                raise ValueError(f"Row {row_number} is outside the image.")
        if quad_area(quad) <= 0:
            raise ValueError(f"Row {row_number} must have a positive size.")

        for stall_quad in split_quad(quad, count):
            if quad_area(stall_quad) <= 0:
                raise ValueError(
                    f"Row {row_number} could not be split into {count} spaces."
                )
            spaces.append(space_from_quad(next_id, stall_quad))
            next_id += 1

    return validate_spaces(spaces, image_width, image_height)


def scale_spaces(spaces, reference_width, reference_height, frame_width, frame_height):
    if not reference_width or not reference_height:
        return [dict(space) for space in spaces]

    reference_width = int(reference_width)
    reference_height = int(reference_height)
    frame_width = int(frame_width)
    frame_height = int(frame_height)

    if reference_width == frame_width and reference_height == frame_height:
        return [dict(space) for space in spaces]

    scale_x = frame_width / float(reference_width)
    scale_y = frame_height / float(reference_height)
    scaled = []

    for space in spaces:
        updated = dict(space)
        if space.get("quad"):
            updated["quad"] = [
                [int(round(point[0] * scale_x)), int(round(point[1] * scale_y))]
                for point in space["quad"]
            ]
            x, y, width, height = aabb_from_quad(updated["quad"])
            updated["x"] = x
            updated["y"] = y
            updated["w"] = width
            updated["h"] = height
        else:
            updated["x"] = int(round(space["x"] * scale_x))
            updated["y"] = int(round(space["y"] * scale_y))
            updated["w"] = int(round(space["w"] * scale_x))
            updated["h"] = int(round(space["h"] * scale_y))
            updated["quad"] = quad_from_rect(
                updated["x"], updated["y"], updated["w"], updated["h"]
            )
        scaled.append(updated)

    return scaled


def current_spaces_revision():
    with _revision_lock:
        return _revision


def note_spaces_revision(value):
    global _revision

    try:
        value = int(value)
    except (TypeError, ValueError):
        return

    with _revision_lock:
        if value > _revision:
            _revision = value


def bump_spaces_revision():
    global _revision

    with _revision_lock:
        _revision += 1
        return _revision


def spaces_file_signature(path):
    try:
        stat = os.stat(path)
    except OSError:
        return None

    modified = getattr(stat, "st_mtime_ns", stat.st_mtime)
    return (modified, stat.st_size)


def spaces_fit(spaces, image_width, image_height):
    try:
        image_width = int(image_width)
        image_height = int(image_height)
    except (TypeError, ValueError):
        return False

    if image_width <= 0 or image_height <= 0:
        return False
    if not spaces:
        return False

    for space in spaces:
        quad = space.get("quad") or quad_from_rect(
            int(space["x"]),
            int(space["y"]),
            int(space["w"]),
            int(space["h"]),
        )
        for point in quad:
            if point[0] < 0 or point[1] < 0:
                return False
            if point[0] > image_width or point[1] > image_height:
                return False

    return True


def ensure_reference_dimensions(document, image_width, image_height, path=None, default_threshold=0.08):
    """Record the frame size a legacy layout was drawn on, when every space fits it."""

    if document is None:
        return None
    if document.get("reference_width") and document.get("reference_height"):
        return document
    if not spaces_fit(document.get("spaces") or [], image_width, image_height):
        return document

    updated = dict(document)
    updated["reference_width"] = int(image_width)
    updated["reference_height"] = int(image_height)
    updated["legacy"] = False
    if updated.get("default_threshold") is None:
        updated["default_threshold"] = float(default_threshold)

    if path:
        save_space_document(updated, path)
    return updated


def load_latest_space_document(path):
    """Load a space file, retrying once if it is replaced mid-read."""

    document = None
    signature = None
    revision = current_spaces_revision()

    for _ in range(2):
        before = spaces_file_signature(path)
        document = load_space_document(path)
        signature = spaces_file_signature(path)
        revision = current_spaces_revision()
        if before == signature:
            break

    return document, signature, revision


def document_from_request(spaces, reference_width, reference_height, default_threshold):
    threshold = _as_float(default_threshold, "Threshold")
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")

    return {
        "reference_width": _as_int(reference_width, "Image width"),
        "reference_height": _as_int(reference_height, "Image height"),
        "default_threshold": threshold,
        "spaces": validate_spaces(spaces, reference_width, reference_height),
    }


def load_space_document(path):
    if not path or not os.path.exists(path):
        return None

    try:
        with open(path, "r", encoding="utf-8") as file:
            raw = json.load(file)
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return None

    if isinstance(raw, list):
        spaces = []
        for index, item in enumerate(raw, start=1):
            try:
                spaces.append(space_from_raw(item, index))
            except ValueError:
                continue
        if not spaces:
            return None
        return {
            "reference_width": None,
            "reference_height": None,
            "default_threshold": None,
            "spaces": spaces,
            "legacy": True,
        }

    if not isinstance(raw, dict):
        return None

    spaces = []
    for index, item in enumerate(raw.get("spaces") or [], start=1):
        try:
            spaces.append(space_from_raw(item, index))
        except ValueError:
            continue
    if not spaces:
        return None

    reference_width = raw.get("reference_width")
    reference_height = raw.get("reference_height")
    threshold = raw.get("default_threshold")

    try:
        reference_width = int(reference_width) if reference_width else None
        reference_height = int(reference_height) if reference_height else None
    except (TypeError, ValueError):
        reference_width = None
        reference_height = None

    try:
        threshold = float(threshold) if threshold is not None else None
    except (TypeError, ValueError):
        threshold = None

    note_spaces_revision(raw.get("revision"))

    return {
        "reference_width": reference_width,
        "reference_height": reference_height,
        "default_threshold": threshold,
        "spaces": spaces,
        "legacy": not reference_width or not reference_height,
    }


def save_space_document(document, path):
    payload = {
        "reference_width": int(document["reference_width"]),
        "reference_height": int(document["reference_height"]),
        "default_threshold": float(document["default_threshold"]),
        "spaces": document["spaces"],
        "revision": bump_spaces_revision(),
    }
    save_json_safely(payload, path)
    return payload


def stall_memory_path(input_path):
    normalized = os.path.normcase(os.path.abspath(input_path))
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return os.path.join(config.RUNTIME_DIR, "stall_memory", digest + ".json")


def remember_stalls(input_path, document):
    """Keep a copy of this file's stalls so a later visit can restore them."""

    if not input_path or not isinstance(input_path, str):
        return None
    if not os.path.isfile(input_path):
        return None

    payload = {
        "input_path": os.path.abspath(input_path),
        "reference_width": int(document["reference_width"]),
        "reference_height": int(document["reference_height"]),
        "default_threshold": float(document["default_threshold"]),
        "spaces": document["spaces"],
    }
    save_json_safely(payload, stall_memory_path(input_path))
    return payload


def load_remembered_document(input_path):
    if not input_path or not isinstance(input_path, str):
        return None
    return load_space_document(stall_memory_path(input_path))


def remembered_spaces_for_frame(input_path, frame_width, frame_height):
    document = load_remembered_document(input_path)
    if document is None:
        return None

    spaces = scale_spaces(
        document["spaces"],
        document.get("reference_width"),
        document.get("reference_height"),
        frame_width,
        frame_height,
    )
    if not spaces_fit(spaces, frame_width, frame_height):
        return None
    return spaces
