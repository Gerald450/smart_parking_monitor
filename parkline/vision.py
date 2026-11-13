import base64
import json
import os
import urllib.error
import urllib.request

import cv2

from parkline import config
from parkline.spaces import space_from_raw, split_rows_into_spaces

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

_SYSTEM_PROMPT = (
    "You map painted parking stalls in lot photos. "
    "Return JSON only. Coordinates are integer pixels. "
    "The origin is the top-left of the image; x increases right and y increases down. "
    "A row is one strip of adjacent stalls that share the same painted lines. "
    "quad is four corners of that whole row, clockwise from the most top-left stall corner. "
    "count is how many individual parking spaces are in the row. "
    "Follow painted stall edges, including parallelograms from an angled camera. "
    "Skip driving aisles, sidewalks, grass, curb islands, roads, and cars that are not in a stall. "
    "Include empty painted stalls."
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


def detect_spaces_with_ai(frame, api_key=None, requester=None):
    key = resolve_api_key(api_key)
    if not key:
        raise ValueError(MISSING_KEY_MESSAGE)
    if frame is None or getattr(frame, "size", 0) == 0:
        raise ValueError("Choose an image or video before detecting stalls.")

    jpeg, send_width, send_height, scale = _encode_frame(frame)
    orig_height, orig_width = frame.shape[:2]
    body = {
        "model": os.environ.get("GROQ_MODEL", DEFAULT_MODEL),
        "temperature": 0,
        "max_completion_tokens": 8192,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            f"This parking-lot photo is {send_width}x{send_height} pixels. "
                            "Return JSON of the form "
                            '{"rows":[{"quad":[[x,y],[x,y],[x,y],[x,y]],"count":4}]}. '
                            "Cover every painted parking row."
                        ),
                    },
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
    return spaces_from_model_payload(payload, orig_width, orig_height)


def spaces_from_model_payload(payload, width, height):
    if not isinstance(payload, dict):
        raise ValueError(NO_STALLS_MESSAGE)

    rows = []
    counts = []
    for item in payload.get("rows") or []:
        if not isinstance(item, dict):
            continue
        try:
            count = int(item.get("count", 0))
        except (TypeError, ValueError):
            continue
        if count < 1:
            continue
        try:
            quad = _fit_quad(item.get("quad"), width, height)
        except ValueError:
            continue
        rows.append({"quad": quad})
        counts.append(min(count, MAX_ROW_STALLS))

    if rows:
        return split_rows_into_spaces(rows, counts, width, height)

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


def _encode_frame(frame):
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
    ok, buffer = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise ValueError("Could not encode the lot photo for AI detect.")
    send_height, send_width = resized.shape[:2]
    return buffer.tobytes(), send_width, send_height, scale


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
    if "1010" in (detail or raw):
        return "Groq blocked this app's request. Restart python app.py after updating Parkline."
    if error.code in (401, 403):
        return "Groq rejected the API key. Check Detection settings or .env."
    if error.code == 429:
        return "Groq is rate-limited. Wait a moment and try again."
    if detail:
        return "AI detect failed: " + detail[:240]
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
    except json.JSONDecodeError as error:
        raise ValueError("AI detect returned an unreadable stall list. Try again.") from error
    if not isinstance(payload, dict):
        raise ValueError(NO_STALLS_MESSAGE)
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
