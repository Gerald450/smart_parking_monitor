import json
import os

from parkline.files import save_json_safely

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(PACKAGE_DIR)

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RUNTIME_DIR = os.path.join(PROJECT_ROOT, "runtime")
WEB_DIR = os.path.join(PROJECT_ROOT, "web")

VIDEO_PATH = os.path.join(DATA_DIR, "parking_video.mp4")
SPACES_PATH = os.path.join(RUNTIME_DIR, "video_spaces.json")
STATUS_PATH = os.path.join(RUNTIME_DIR, "status.json")
SETTINGS_PATH = os.path.join(RUNTIME_DIR, "settings.json")
LIVE_PATH = os.path.join(RUNTIME_DIR, "lot_live.jpg")
FRAME_PATH = os.path.join(RUNTIME_DIR, "lot_frame.jpg")

DEFAULT_EDGE_THRESHOLD = 0.08
DEFAULT_STABLE_FRAMES = 5
LOT_LAYOUTS = ("straight", "angled")
DEFAULT_LOT_LAYOUT = "straight"


def normalize_lot_layout(value, default=DEFAULT_LOT_LAYOUT):
    if isinstance(value, str) and value.strip().lower() in LOT_LAYOUTS:
        return value.strip().lower()
    return default

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def ensure_runtime_dir():
    os.makedirs(RUNTIME_DIR, exist_ok=True)


def load_dotenv(path=None):
    env_path = path or os.path.join(PROJECT_ROOT, ".env")
    if not os.path.isfile(env_path):
        return False

    loaded = False
    with open(env_path, "r", encoding="utf-8") as file:
        for raw_line in file:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, value = line.split("=", 1)
            name = name.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
                value = value[1:-1]
            if name and name not in os.environ:
                os.environ[name] = value
                loaded = True
    return loaded


def default_settings():
    settings = {
        "input_path": None,
        "replay": False,
        "edge_threshold": DEFAULT_EDGE_THRESHOLD,
        "stable_frames": DEFAULT_STABLE_FRAMES,
        "groq_api_key": "",
        "lot_layout": DEFAULT_LOT_LAYOUT,
    }
    if os.path.isfile(VIDEO_PATH):
        settings["input_path"] = VIDEO_PATH
    return settings


def load_settings():
    settings = default_settings()
    if not os.path.exists(SETTINGS_PATH):
        return settings

    try:
        with open(SETTINGS_PATH, "r", encoding="utf-8") as file:
            raw = json.load(file)
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return settings

    if not isinstance(raw, dict):
        return settings

    if "input_path" in raw:
        path = raw.get("input_path")
        settings["input_path"] = path if path else None

    settings["replay"] = bool(raw.get("replay", False))

    try:
        threshold = float(raw.get("edge_threshold", settings["edge_threshold"]))
        if 0 <= threshold <= 1:
            settings["edge_threshold"] = threshold
    except (TypeError, ValueError):
        pass

    try:
        stable_frames = int(raw.get("stable_frames", settings["stable_frames"]))
        if stable_frames >= 1:
            settings["stable_frames"] = stable_frames
    except (TypeError, ValueError):
        pass

    key = raw.get("groq_api_key")
    if isinstance(key, str) and key.strip():
        settings["groq_api_key"] = key.strip()

    settings["lot_layout"] = normalize_lot_layout(raw.get("lot_layout"))
    return settings


def save_settings(settings):
    stored_key = ""
    stored_layout = DEFAULT_LOT_LAYOUT
    if os.path.isfile(SETTINGS_PATH):
        try:
            with open(SETTINGS_PATH, "r", encoding="utf-8") as file:
                previous = json.load(file)
            if isinstance(previous, dict):
                if isinstance(previous.get("groq_api_key"), str):
                    stored_key = previous.get("groq_api_key") or ""
                stored_layout = normalize_lot_layout(previous.get("lot_layout"), stored_layout)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            stored_key = ""
            stored_layout = DEFAULT_LOT_LAYOUT

    if "groq_api_key" in settings:
        key = settings.get("groq_api_key") or ""
        stored_key = key.strip() if isinstance(key, str) else ""
    if "lot_layout" in settings:
        stored_layout = normalize_lot_layout(settings.get("lot_layout"), stored_layout)

    payload = {
        "input_path": settings.get("input_path"),
        "replay": bool(settings.get("replay", False)),
        "edge_threshold": float(settings.get("edge_threshold", DEFAULT_EDGE_THRESHOLD)),
        "stable_frames": int(settings.get("stable_frames", DEFAULT_STABLE_FRAMES)),
        "groq_api_key": stored_key,
        "lot_layout": stored_layout,
    }
    save_json_safely(payload, SETTINGS_PATH)
    return payload
