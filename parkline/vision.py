import base64
import json
import math
import os
import urllib.error
import urllib.request

import cv2
import numpy as np

from parkline import config
from parkline.spaces import quad_area, space_from_raw, split_rows_into_spaces

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_MODEL = "qwen/qwen3.8-27b"
USER_AGENT = "Parkline/1.0"
MAX_IMAGE_SIDE = 1280
MAX_ROW_STALLS = 40

MISSING_KEY_MESSAGE = (
    "Add a Groq API key in Detection settings, or set GROQ_API_KEY."
)
NO_STALLS_MESSAGE = (
    "AI detect did not find painted stalls. Draw the rows instead."
)
EXAMPLE_COUNT_MESSAGE = (
    "Mark two neighboring stalls before AI detect on an angled lot."
)
EXAMPLE_SHAPE_MESSAGE = "Each example stall needs four corners on the photo."
EXAMPLE_MISS_MESSAGE = (
    "AI detect did not find more stalls from those two examples. Draw the rows instead."
)

STRAIGHT_USER_HINT = (
    "Each row is one car tall and rectangular. Cover every painted parking row."
)
ANGLED_USER_HINT = (
    "Each row follows the painted parallelograms. Corners may be diagonal. "
    "Do not return axis-aligned rectangles."
)


def resolve_api_key(explicit=None):
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    env_key = os.environ.get("GROQ_API_KEY", "").strip()
    if env_key:
        return env_key
    stored = config.load_settings().get("groq_api_key") or ""
    return stored.strip() if isinstance(stored, str) else ""


def has_api_key(explicit=None):
    return bool(resolve_api_key(explicit))


def detect_spaces_with_ai(
    frame, api_key=None, requester=None, layout="straight", examples=None
):
    key = resolve_api_key(api_key)
    if not key:
        raise ValueError(MISSING_KEY_MESSAGE)
    if frame is None or getattr(frame, "size", 0) == 0:
        raise ValueError("Choose an image or video before detecting stalls.")

    layout = config.normalize_lot_layout(layout)
    orig_height, orig_width = frame.shape[:2]
    example_quads = (
        _parse_example_quads(examples, orig_width, orig_height)
        if layout == "angled" and examples
        else []
    )
    system_prompt, user_hint = _prompt_for_layout(layout, seeded=bool(example_quads))
    resized, scale = _resize_frame(frame)
    send_height, send_width = resized.shape[:2]
    if example_quads:
        send_quads = [_scale_quad_to_send(quad, scale) for quad in example_quads]
        resized = _draw_example_stalls(resized, send_quads)
        user_text = _example_user_text(send_width, send_height, send_quads)
    else:
        user_text = (
            f"This parking-lot photo is {send_width}x{send_height} pixels. "
            "Return a JSON object of the form "
            '{"rows":[{"quad":[[x,y],[x,y],[x,y],[x,y]],"count":3}]}. '
            + user_hint
        )
    jpeg = _jpeg_bytes(resized)
    body = {
        "model": os.environ.get("GROQ_MODEL", DEFAULT_MODEL),
        "temperature": 0,
        "max_completion_tokens": 8192,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/jpeg;base64,"
                            + base64.b64encode(jpeg).decode("ascii")
                        },
                    },
                ],
            },
        ],
    }
    if requester is None:
        requester = _post_groq
    raw = requester(key, body)
    payload = _scale_payload(_parse_model_payload(raw), scale, orig_width, orig_height)
    return spaces_from_model_payload(
        payload,
        orig_width,
        orig_height,
        frame=frame,
        layout=layout,
        examples=example_quads or None,
    )


def _prompt_for_layout(layout, seeded=False):
    if layout == "angled":
        from parkline.vision_angled import SEEDED_SYSTEM_PROMPT, SYSTEM_PROMPT

        prompt = SEEDED_SYSTEM_PROMPT if seeded else SYSTEM_PROMPT
        return prompt, ANGLED_USER_HINT
    from parkline.vision_straight import SYSTEM_PROMPT

    return SYSTEM_PROMPT, STRAIGHT_USER_HINT


def _parse_example_quads(examples, width, height):
    if not isinstance(examples, list) or len(examples) != 2:
        raise ValueError(EXAMPLE_COUNT_MESSAGE)
    quads = []
    for item in examples:
        raw = item.get("quad") if isinstance(item, dict) else item
        quad = _usable_quad(raw, width, height)
        if quad is None:
            raise ValueError(EXAMPLE_SHAPE_MESSAGE)
        quads.append(quad)
    return quads


def _example_user_text(width, height, quads):
    lines = [
        f"This parking-lot photo is {width}x{height} pixels.",
        "Return a JSON object of the form "
        '{"stalls":[{"quad":[[x,y],[x,y],[x,y],[x,y]]}]}.',
        "Two neighboring stalls are outlined on the photo and listed below. "
        "Copy that parallelogram across every painted stall, including empty ones. "
        "Match their slant, size, and spacing. "
        "Return each stall as its own quad. Include the two examples.",
    ]
    for index, quad in enumerate(quads, start=1):
        lines.append("Stall %s corners: %s." % (index, json.dumps(quad)))
    return " ".join(lines)


def _scale_quad_to_send(quad, scale):
    if scale == 1.0:
        return [[int(point[0]), int(point[1])] for point in quad]
    return [
        [int(round(point[0] * scale)), int(round(point[1] * scale))] for point in quad
    ]


def _draw_example_stalls(frame, quads):
    annotated = frame.copy()
    height, width = annotated.shape[:2]
    thickness = max(2, int(round(max(width, height) / 180.0)))
    overlay = annotated.copy()
    for quad in quads:
        contour = np.array(quad, dtype=np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(overlay, [contour], (40, 150, 255))
    cv2.addWeighted(overlay, 0.35, annotated, 0.65, 0, annotated)
    for index, quad in enumerate(quads, start=1):
        contour = np.array(quad, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(
            annotated, [contour], True, (20, 110, 255), thickness, cv2.LINE_AA
        )
        origin = (
            int(min(max(quad[0][0] + 4, 0), max(0, width - 12))),
            int(min(max(quad[0][1] + 16, 16), max(16, height - 4))),
        )
        cv2.putText(
            annotated,
            str(index),
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.5, thickness / 3.0),
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )
    return annotated


def spaces_from_model_payload(
    payload, width, height, frame=None, layout="straight", examples=None
):
    layout = config.normalize_lot_layout(layout)
    if layout == "angled":
        from parkline.vision_angled import spaces_from_angled_payload

        return spaces_from_angled_payload(
            payload, width, height, frame=frame, examples=examples
        )
    from parkline.vision_straight import spaces_from_straight_payload

    return spaces_from_straight_payload(payload, width, height, frame=frame)


def _corrected_count(quad, count, typical=70.0):
    p0, p1, p2, p3 = quad
    along_row = (
        math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        + math.hypot(p2[0] - p3[0], p2[1] - p3[1])
    ) / 2.0
    along_depth = (
        math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        + math.hypot(p3[0] - p0[0], p3[1] - p0[1])
    ) / 2.0
    along = along_row if along_row >= along_depth else along_depth
    if along <= 0 or count < 1:
        return count
    stall_width = along / float(count)
    if stall_width <= typical * 1.45:
        return count
    estimated = max(count, int(round(along / typical)))
    while estimated > 1 and along / estimated < 45:
        estimated -= 1
    if estimated > count:
        return min(estimated, MAX_ROW_STALLS)
    return count


def _resize_frame(frame):
    height, width = frame.shape[:2]
    scale = min(1.0, MAX_IMAGE_SIDE / float(max(width, height)))
    if scale < 1.0:
        resized = cv2.resize(
            frame,
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        resized = frame
        scale = 1.0
    return resized, scale


def _jpeg_bytes(frame):
    ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise ValueError("Could not encode the lot photo for AI detect.")
    return buffer.tobytes()


def _encode_frame(frame):
    resized, scale = _resize_frame(frame)
    send_height, send_width = resized.shape[:2]
    return _jpeg_bytes(resized), send_width, send_height, scale


def _post_groq(api_key, body):
    request = urllib.request.Request(
        GROQ_URL,
        data=json.dumps(body).encode("utf-8"),
        method="POST",
        headers={
            "Authorization": "Bearer " + api_key,
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        raise ValueError(_http_error_message(error)) from error
    except urllib.error.URLError as error:
        raise ValueError("Could not reach Groq. Check the internet connection.") from error
    except (TimeoutError, json.JSONDecodeError) as error:
        raise ValueError("AI detect did not finish. Try again.") from error


def _http_error_message(error):
    detail = ""
    try:
        raw = error.read().decode("utf-8", errors="replace")
    except OSError:
        raw = ""
    try:
        payload = json.loads(raw) if raw else {}
        detail = str((payload.get("error") or {}).get("message") or payload.get("error") or "")
    except (json.JSONDecodeError, AttributeError, TypeError, ValueError):
        detail = raw.strip()
    lowered = (detail or raw or "").lower()
    if "1010" in (detail or raw):
        return "Groq blocked this app's request. Restart python app.py after updating Parkline."
    if error.code == 401 or "invalid api key" in lowered or "incorrect api key" in lowered:
        return "Groq rejected the API key. Check Detection settings or .env."
    if error.code == 403 and ("access denied" in lowered or "network" in lowered):
        return (
            "Groq blocked this network. The API key is fine. "
            "Turn off a VPN, try a phone hotspot, or another Wi-Fi."
        )
    if error.code == 429:
        return "Groq is rate-limited. Wait a moment and try again."
    if detail:
        return "AI detect failed: " + detail[:240]
    if error.code in (401, 403):
        return "Groq rejected the API key. Check Detection settings or .env."
    return "AI detect failed (HTTP %s)." % error.code


def _parse_model_payload(raw):
    if isinstance(raw, dict) and "choices" not in raw:
        if raw.get("rows") or raw.get("stalls") or raw.get("spaces"):
            return raw
    try:
        content = raw["choices"][0]["message"]["content"]
    except (TypeError, KeyError, IndexError) as error:
        raise ValueError("AI detect returned an unreadable stall list. Try again.") from error
    if not isinstance(content, str) or not content.strip():
        raise ValueError(NO_STALLS_MESSAGE)
    text = content.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        payload = _extract_json(text)
        if payload is None:
            raise ValueError("AI detect returned an unreadable stall list. Try again.")
    return _coerce_payload(payload)


def _extract_json(text):
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        end = text.rfind(closer)
        if start < 0 or end <= start:
            continue
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            continue
    return None


def _looks_like_row(item):
    return isinstance(item, dict) and (
        item.get("quad") is not None or item.get("count") is not None
    )


def _looks_like_stall(item):
    if not isinstance(item, dict):
        return False
    if item.get("quad") is not None and item.get("count") is None:
        return True
    return any(key in item for key in ("x", "w", "width", "box"))


def _coerce_payload(payload):
    if isinstance(payload, list):
        if payload and _looks_like_row(payload[0]) and not (
            _looks_like_stall(payload[0]) and payload[0].get("count") is None
        ):
            return {"rows": payload}
        return {"stalls": payload}
    if not isinstance(payload, dict):
        raise ValueError(NO_STALLS_MESSAGE)
    if payload.get("rows") or payload.get("stalls") or payload.get("spaces"):
        return payload
    for key in ("result", "data", "parking", "lot", "parking_rows"):
        inner = payload.get(key)
        if isinstance(inner, (dict, list)):
            return _coerce_payload(inner)
    return payload


def _scale_payload(payload, scale, width, height):
    if scale == 1.0:
        return payload

    def scale_quad(quad):
        return [_scale_point(point, scale, width, height) for point in quad]

    rows = []
    for item in payload.get("rows") or []:
        if not isinstance(item, dict) or not item.get("quad"):
            rows.append(item)
            continue
        copied = dict(item)
        copied["quad"] = scale_quad(item["quad"])
        rows.append(copied)

    stalls = []
    for item in payload.get("stalls") or payload.get("spaces") or []:
        if not isinstance(item, dict):
            stalls.append(item)
            continue
        copied = dict(item)
        if copied.get("quad"):
            copied["quad"] = scale_quad(copied["quad"])
        stalls.append(copied)

    scaled = dict(payload)
    if rows:
        scaled["rows"] = rows
    if stalls:
        if payload.get("stalls") is not None:
            scaled["stalls"] = stalls
        else:
            scaled["spaces"] = stalls
    return scaled


def _scale_point(point, scale, width, height):
    if not isinstance(point, (list, tuple)) or len(point) < 2:
        raise ValueError("Each corner needs x and y.")
    x = float(point[0]) / scale
    y = float(point[1]) / scale
    return [
        int(round(min(max(x, 0), width))),
        int(round(min(max(y, 0), height))),
    ]


def _usable_quad(value, width, height, min_area=64):
    try:
        fitted = _fit_quad(value, width, height)
    except (TypeError, ValueError):
        return None
    if _unique_point_count(fitted) < 3:
        return None
    if quad_area(fitted) >= min_area:
        return fitted
    ordered = _order_quad_corners(fitted)
    if _unique_point_count(ordered) < 3 or quad_area(ordered) < min_area:
        return None
    return ordered


def _unique_point_count(quad):
    return len({(point[0], point[1]) for point in quad})


def _order_quad_corners(quad):
    cx = sum(point[0] for point in quad) / 4.0
    cy = sum(point[1] for point in quad) / 4.0
    ordered = sorted(
        quad,
        key=lambda point: math.atan2(point[1] - cy, point[0] - cx),
    )
    start = min(
        range(4),
        key=lambda index: (ordered[index][1], ordered[index][0]),
    )
    rotated = ordered[start:] + ordered[:start]
    return [[int(point[0]), int(point[1])] for point in rotated]


def _split_model_row(quad, count, width, height):
    count = min(max(int(count), 1), MAX_ROW_STALLS)
    try:
        return split_rows_into_spaces([{"quad": quad}], [count], width, height)
    except ValueError:
        return []


def _renumber_spaces(spaces):
    cleaned = []
    for index, space in enumerate(spaces, start=1):
        raw = dict(space)
        raw["id"] = index
        try:
            cleaned.append(space_from_raw(raw, index))
        except ValueError:
            continue
    return cleaned


def _fit_quad(value, width, height):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError("Each parallelogram needs four corners.")
    return [_clip_point(point, width, height) for point in value]


def _clip_point(point, width, height):
    if isinstance(point, dict):
        x, y = point.get("x"), point.get("y")
    elif isinstance(point, (list, tuple)) and len(point) >= 2:
        x, y = point[0], point[1]
    else:
        raise ValueError("Each corner needs x and y.")
    x = int(round(float(x)))
    y = int(round(float(y)))
    return [max(0, min(x, width)), max(0, min(y, height))]


def _fit_box(item, width, height):
    if isinstance(item, dict):
        x = int(round(float(item.get("x"))))
        y = int(round(float(item.get("y"))))
        box_width = int(round(float(item.get("w", item.get("width")))))
        box_height = int(round(float(item.get("h", item.get("height")))))
    elif isinstance(item, (list, tuple)) and len(item) == 4:
        x, y, box_width, box_height = [int(round(float(value))) for value in item]
    else:
        raise ValueError("Each region needs x, y, width, and height.")
    x = max(0, min(x, width - 1))
    y = max(0, min(y, height - 1))
    box_width = max(1, min(box_width, width - x))
    box_height = max(1, min(box_height, height - y))
    return {"x": x, "y": y, "w": box_width, "h": box_height}
