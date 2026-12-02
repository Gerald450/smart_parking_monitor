import argparse
import json
import os
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2

from parkline import config
from parkline.detector import (
    analyze_still,
    auto_detect_spaces,
    cache_reference_frame,
    close_opencv_windows,
    copy_latest_frame,
    infer_reference_document,
    run_detector,
    score_saved_document,
    set_live_stable_frames,
)
from parkline.files import save_image_safely
from parkline.inputs import (
    CAMERA_MESSAGE,
    CameraUnavailable,
    is_camera_request,
    list_media,
    resolve_input_path,
    source_type_for_path,
    validate_input,
)
from parkline.publish import LatestPublisher
from parkline.spaces import (
    document_from_request,
    load_remembered_document,
    load_space_document,
    remember_stalls,
    remembered_spaces_for_frame,
    save_space_document,
    space_from_raw,
    split_rows_into_spaces,
)
from parkline.vision import detect_spaces_with_ai, has_api_key

HOST = "127.0.0.1"
PORT = 8765
MAX_BODY_BYTES = 1_000_000

MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".svg": "image/svg+xml",
}

LOCAL_CLIENTS = {"127.0.0.1", "::1", "localhost"}


def is_local_client(host):
    return host in LOCAL_CLIENTS


def listed_inputs():
    found = list_media(config.DATA_DIR)
    sample = os.path.join(
        config.PROJECT_ROOT,
        "samples",
        "parking-space-counter",
        "example_image.png",
    )
    known = {item["path"] for item in found}
    if os.path.isfile(sample) and sample not in known:
        found.append(
            {
                "name": "example_image.png",
                "path": sample,
                "source_type": "image",
            }
        )
    return found


def frame_preview_jpeg(path):
    """JPEG of an image, or the first video frame, without changing the lot."""
    if path is None or str(path).strip() == "":
        raise ValueError("Choose an image or video file.")
    if is_camera_request(path):
        raise CameraUnavailable(CAMERA_MESSAGE)

    resolved = resolve_input_path(path, config.PROJECT_ROOT)
    _kind, frame = validate_input(resolved)
    ok, buffer = cv2.imencode(
        ".jpg",
        frame,
        [int(cv2.IMWRITE_JPEG_QUALITY), 82],
    )
    if not ok:
        raise ValueError("Could not encode a preview of that file.")
    return buffer.tobytes()


class Session:
    def __init__(self):
        self.lock = threading.Lock()
        self.input_path = None
        self.source_type = None
        self.replay = False
        self.processing_state = "idle"
        self.error = None
        self.edge_threshold = config.DEFAULT_EDGE_THRESHOLD
        self.stable_frames = config.DEFAULT_STABLE_FRAMES
        self.frame_width = None
        self.frame_height = None
        self.loaded_input_path = None

    def update(self, **kwargs):
        with self.lock:
            for key, value in kwargs.items():
                setattr(self, key, value)

    def snapshot(self):
        with self.lock:
            return {
                "input_path": self.input_path,
                "source_type": self.source_type,
                "replay": bool(self.replay) and self.source_type == "video",
                "replay_enabled": bool(self.replay),
                "processing_state": self.processing_state,
                "error": self.error,
                "camera_available": False,
                "edge_threshold": self.edge_threshold,
                "stable_frames": self.stable_frames,
                "frame_width": self.frame_width,
                "frame_height": self.frame_height,
            }


session = Session()
detector_lock = threading.Lock()
stop_event = threading.Event()
detector_thread = None
publisher = LatestPublisher(config.STATUS_PATH)


def detector_is_running():
    thread = detector_thread
    return thread is not None and thread.is_alive()


def _remember_state(state):
    with session.lock:
        session.processing_state = state
        if state != "error":
            session.error = None


def _detector_worker():
    try:
        run_detector(
            show_window=False,
            stop_event=stop_event,
            input_path=session.input_path,
            replay=session.replay,
            publisher=publisher,
            stable_frames=session.stable_frames,
            default_threshold=session.edge_threshold,
            on_state=_remember_state,
        )
    except Exception as error:
        print(f"Detector stopped: {error}")
        with session.lock:
            session.processing_state = "error"
            session.error = str(error)


def start_detector():
    global detector_thread

    if session.source_type != "video" or not session.input_path:
        return False

    with detector_lock:
        if detector_thread is not None and detector_thread.is_alive():
            return False
        if load_space_document(config.SPACES_PATH) is None:
            return False

        stop_event.clear()
        detector_thread = threading.Thread(
            target=_detector_worker,
            daemon=True,
            name="parkline-detector",
        )
        detector_thread.start()
        return True


def stop_detector():
    global detector_thread

    with detector_lock:
        stop_event.set()
        thread = detector_thread

    if thread is not None and thread is not threading.current_thread() and thread.is_alive():
        thread.join(timeout=5)

    with detector_lock:
        if detector_thread is thread and (thread is None or not thread.is_alive()):
            detector_thread = None


def current_state():
    data = session.snapshot()
    document = load_space_document(config.SPACES_PATH)
    data.update(
        {
            "has_spaces": document is not None,
            "space_count": 0 if document is None else len(document["spaces"]),
            "detector_running": detector_is_running(),
            "has_live_image": os.path.exists(config.LIVE_PATH),
            "has_status": os.path.exists(config.STATUS_PATH),
            "has_frame": os.path.exists(config.FRAME_PATH),
            "has_ai_key": has_api_key(),
            "has_remembered_stalls": load_remembered_document(session.input_path) is not None,
            "lot_layout": config.load_settings().get("lot_layout")
            or config.DEFAULT_LOT_LAYOUT,
        }
    )
    return data


def persist_lot_layout(value):
    layout = config.normalize_lot_layout(value)
    settings = config.load_settings()
    settings["lot_layout"] = layout
    config.save_settings(settings)
    return layout


def _publish_input_error(message, source_type):
    publisher.publish(
        {
            "available": None,
            "occupied": None,
            "unknown": None,
            "total": 0,
            "spaces": [],
            "source_type": source_type,
            "processing_state": "error",
            "replay": False,
            "observed_at": None,
            "error": message,
        }
    )
    publisher.wait_until_idle(2)


def _check_numbers(edge_threshold, stable_frames):
    try:
        threshold = float(edge_threshold)
        frames = int(stable_frames)
    except (TypeError, ValueError) as error:
        raise ValueError("Threshold and stable frames must be numbers.") from error
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")
    if frames < 1:
        raise ValueError("Stable frames must be at least 1.")
    return threshold, frames


def _remember_input_failure(path, message, source_type):
    session.update(
        input_path=path,
        source_type=source_type,
        processing_state="error",
        error=message,
    )
    _publish_input_error(message, source_type)


def _same_path(left, right):
    if not left or not right:
        return False
    try:
        return os.path.normcase(os.path.abspath(left)) == os.path.normcase(
            os.path.abspath(right)
        )
    except OSError:
        return False


def _discard_saved_stalls():
    for path in (config.SPACES_PATH, config.STATUS_PATH, config.LIVE_PATH):
        if os.path.exists(path):
            os.remove(path)


def apply_input(
    path,
    replay=False,
    edge_threshold=None,
    stable_frames=None,
    start_processing=True,
    layout=None,
):
    settings = config.load_settings()
    if edge_threshold is None:
        edge_threshold = settings["edge_threshold"]
    if stable_frames is None:
        stable_frames = settings["stable_frames"]
    if layout is not None:
        persist_lot_layout(layout)

    threshold, frames = _check_numbers(edge_threshold, stable_frames)
    replay = bool(replay)
    previous_input = session.loaded_input_path
    stop_detector()

    if is_camera_request(path):
        config.save_settings(
            {
                "input_path": "camera",
                "replay": False,
                "edge_threshold": threshold,
                "stable_frames": frames,
            }
        )
        session.update(
            input_path="camera",
            source_type="camera",
            replay=False,
            processing_state="error",
            error=CAMERA_MESSAGE,
            edge_threshold=threshold,
            stable_frames=frames,
        )
        _publish_input_error(CAMERA_MESSAGE, "camera")
        return current_state()

    resolved = None
    if path:
        resolved = resolve_input_path(path, config.PROJECT_ROOT)

    config.save_settings(
        {
            "input_path": resolved,
            "replay": replay,
            "edge_threshold": threshold,
            "stable_frames": frames,
        }
    )
    session.update(
        input_path=resolved,
        replay=replay,
        edge_threshold=threshold,
        stable_frames=frames,
        error=None,
    )

    if not resolved:
        session.update(source_type=None, processing_state="idle", error=None)
        return current_state()

    try:
        kind, frame = validate_input(resolved)
    except CameraUnavailable as error:
        _remember_input_failure(resolved, str(error), "camera")
        return current_state()
    except FileNotFoundError as error:
        _remember_input_failure(resolved, str(error), source_type_for_path(resolved))
        return current_state()
    except ValueError as error:
        _remember_input_failure(resolved, str(error), source_type_for_path(resolved))
        return current_state()

    replay = replay if kind == "video" else False
    config.save_settings(
        {
            "input_path": resolved,
            "replay": replay,
            "edge_threshold": threshold,
            "stable_frames": frames,
        }
    )
    input_changed = bool(previous_input) and not _same_path(previous_input, resolved)
    if input_changed:
        _discard_saved_stalls()
        document = None
    else:
        document = load_space_document(config.SPACES_PATH)
        if document is not None:
            document = infer_reference_document(
                document,
                frame,
                config.FRAME_PATH,
                config.SPACES_PATH,
                threshold,
            )
    cache_reference_frame(frame)
    session.update(
        source_type=kind,
        frame_width=int(frame.shape[1]),
        frame_height=int(frame.shape[0]),
        error=None,
        replay=replay,
        loaded_input_path=resolved,
    )
    if not start_processing or document is None:
        session.update(processing_state="idle")
        return current_state()

    if kind == "image":
        try:
            analyze_still(
                frame,
                publisher=publisher,
                default_threshold=threshold,
                document=document,
            )
            publisher.wait_until_idle(2)
        except (RuntimeError, OSError, ValueError) as error:
            session.update(processing_state="error", error=str(error))
            return current_state()

        if publisher.last_error:
            session.update(processing_state="error", error=publisher.last_error)
        else:
            session.update(processing_state="snapshot", error=None, replay=False)
        return current_state()

    session.update(processing_state="running", error=None)
    if not start_detector():
        session.update(
            processing_state="error",
            error="Could not start video processing.",
        )
    return current_state()


def _same_threshold(left, right):
    if left is None or left == "":
        return right is None or right == ""
    if right is None or right == "":
        return False
    return round(float(left), 4) == round(float(right), 4)


def _thresholds_changed(document, spaces, default_threshold):
    if not _same_threshold(document.get("default_threshold"), default_threshold):
        return True
    previous = {
        int(space["id"]): space.get("threshold") for space in document.get("spaces") or []
    }
    if len(previous) != len(spaces):
        return True
    for space in spaces:
        if not _same_threshold(previous.get(int(space["id"])), space.get("threshold")):
            return True
    return False


def _apply_space_threshold(spaces, space_id, space_threshold):
    try:
        target = int(space_id)
    except (TypeError, ValueError) as error:
        raise ValueError("Choose a stall before setting its threshold.") from error

    found = False
    updated = []
    for space in spaces:
        copy = dict(space)
        if int(copy["id"]) == target:
            found = True
            if space_threshold is None or space_threshold == "":
                copy.pop("threshold", None)
            else:
                try:
                    value = float(space_threshold)
                except (TypeError, ValueError) as error:
                    raise ValueError("Threshold must be between 0 and 1.") from error
                if not 0 <= value <= 1:
                    raise ValueError("Threshold must be between 0 and 1.")
                copy["threshold"] = value
        updated.append(copy)
    if not found:
        raise ValueError("That stall is not in the saved map.")
    return updated


def _load_current_frame():
    if session.source_type == "image" and session.input_path:
        try:
            _kind, frame = validate_input(session.input_path)
        except (CameraUnavailable, FileNotFoundError, ValueError):
            frame = None
        else:
            if frame is not None and getattr(frame, "size", 0):
                return frame

    for path in (config.LIVE_PATH, config.FRAME_PATH):
        if not os.path.exists(path):
            continue
        frame = cv2.imread(path)
        if frame is not None and getattr(frame, "size", 0):
            return frame
    return None


def _rescore_current(document):
    frame = copy_latest_frame()
    if frame is None:
        frame = _load_current_frame()
    if frame is None:
        return None

    kind = session.source_type or "image"
    processing = session.processing_state or "snapshot"
    if processing == "idle":
        processing = "snapshot" if kind == "image" else "running"
    _display, status_data = score_saved_document(
        frame,
        document,
        kind,
        processing,
        bool(session.replay) and kind == "video",
    )
    if kind != "video":
        save_image_safely(frame, config.LIVE_PATH)
    publisher.publish(status_data)
    publisher.wait_until_idle(2)
    if publisher.last_error:
        raise ValueError(publisher.last_error)
    return status_data


def apply_tune(
    edge_threshold=None,
    stable_frames=None,
    space_id=None,
    space_threshold=None,
    update_space=False,
):
    """Update thresholds while the current monitor keeps running."""

    document = load_space_document(config.SPACES_PATH)
    if document is None or not document.get("spaces"):
        raise ValueError("No saved stalls to tune yet.")

    threshold, frames = _check_numbers(
        session.edge_threshold if edge_threshold is None else edge_threshold,
        session.stable_frames if stable_frames is None else stable_frames,
    )
    spaces = [dict(space) for space in document["spaces"]]
    if update_space:
        spaces = _apply_space_threshold(spaces, space_id, space_threshold)

    reference_width = document.get("reference_width") or session.frame_width
    reference_height = document.get("reference_height") or session.frame_height
    if not reference_width or not reference_height:
        raise ValueError("Save the stall map again before tuning the threshold.")

    changed = _thresholds_changed(document, spaces, threshold)
    saved = document
    status = None
    if changed:
        saved = document_from_request(spaces, reference_width, reference_height, threshold)
        save_space_document(saved, config.SPACES_PATH)
        remember_stalls(session.input_path, saved)
        status = _rescore_current(saved)

    numbers_changed = not _same_threshold(session.edge_threshold, threshold) or int(
        session.stable_frames
    ) != int(frames)
    if numbers_changed or changed:
        settings = config.load_settings()
        settings["edge_threshold"] = threshold
        settings["stable_frames"] = frames
        config.save_settings(settings)
        session.update(edge_threshold=threshold, stable_frames=frames)
        set_live_stable_frames(frames)

    payload = current_state()
    payload["spaces"] = saved["spaces"]
    payload["default_threshold"] = saved.get("default_threshold")
    if status is not None:
        payload["status"] = status
    return payload


def restart_processing():
    kind = session.source_type
    path = session.input_path

    # A running video reloads the saved file itself and clears its smoothing.
    if kind == "video" and path and detector_is_running():
        return

    stop_detector()
    kind = session.source_type
    path = session.input_path

    if kind == "image" and path:
        try:
            checked, frame = validate_input(path)
        except (FileNotFoundError, ValueError, CameraUnavailable) as error:
            session.update(processing_state="error", error=str(error))
            return
        if checked != "image":
            return
        try:
            analyze_still(
                frame,
                publisher=publisher,
                default_threshold=session.edge_threshold,
            )
            publisher.wait_until_idle(2)
        except (RuntimeError, OSError, ValueError) as error:
            session.update(processing_state="error", error=str(error))
            return
        if publisher.last_error:
            session.update(processing_state="error", error=publisher.last_error)
        else:
            session.update(processing_state="snapshot", error=None)
        return

    if kind == "video" and path:
        session.update(processing_state="running", error=None)
        if not start_detector():
            session.update(
                processing_state="error",
                error="Could not restart video processing.",
            )


def request_stop():
    if not detector_is_running():
        return current_state()
    stop_detector()
    if session.processing_state == "running":
        session.update(processing_state="stopped")
    return current_state()


def reset_spaces():
    stop_detector()
    _discard_saved_stalls()
    session.update(processing_state="idle", error=None)
    return {"reset": True}


def prepare_from_settings(cli_input=None, cli_replay=False, cli_input_given=False):
    settings = config.load_settings()
    path = settings.get("input_path")
    replay = bool(settings.get("replay", False))

    if cli_input_given:
        path = cli_input
        replay = bool(cli_replay)
    elif cli_replay:
        replay = True

    try:
        apply_input(
            path,
            replay=replay,
            edge_threshold=settings["edge_threshold"],
            stable_frames=settings["stable_frames"],
        )
    except ValueError as error:
        session.update(processing_state="error", error=str(error))
        print(error)


def read_json_body(handler):
    length = int(handler.headers.get("Content-Length", "0") or 0)
    if length > MAX_BODY_BYTES:
        raise ValueError("Request is too large.")
    raw = handler.rfile.read(length) if length else b"{}"
    if not raw:
        return {}
    data = json.loads(raw.decode("utf-8"))
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object.")
    return data


def _fit_rect(rect, width, height):
    x, y, rect_width, rect_height = [int(value) for value in rect]
    x = max(0, min(x, width - 1))
    y = max(0, min(y, height - 1))
    rect_width = max(1, min(rect_width, width - x))
    rect_height = max(1, min(rect_height, height - y))
    return [x, y, rect_width, rect_height]


class ParklineHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        print("[parkline]", self.address_string(), "-", format % args)

    def _send(self, status, body, content_type, cache=False):
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header(
            "Cache-Control",
            "public, max-age=3600" if cache else "no-store, max-age=0",
        )
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, payload, status=200):
        self._send(status, json.dumps(payload), "application/json; charset=utf-8")

    def _send_file(self, path, cache=False):
        if not os.path.isfile(path):
            self.send_error(404, "Not found")
            return

        extension = os.path.splitext(path)[1].lower()
        content_type = MIME_TYPES.get(extension, "application/octet-stream")
        with open(path, "rb") as file:
            body = file.read()
        self._send(200, body, content_type, cache=cache)

    def _local_client(self):
        return is_local_client(self.client_address[0])

    def do_GET(self):
        try:
            self._get()
        except Exception:
            traceback.print_exc()
            self._send_safe_error("The server could not complete that request.", 500)

    def do_POST(self):
        if not self._local_client():
            self._send_json(
                {"error": "Configuration is only available from this computer."},
                status=403,
            )
            return

        try:
            self._post()
        except Exception:
            traceback.print_exc()
            self._send_safe_error("The server could not complete that request.", 500)

    def _send_safe_error(self, message, status):
        try:
            self._send_json({"error": message}, status=status)
        except Exception:
            pass

    def _get(self):
        path = urlparse(self.path).path

        if path in {"/", "/index.html"}:
            self._send_file(os.path.join(config.WEB_DIR, "index.html"))
            return

        if path in {"/styles.css", "/app.js"}:
            self._send_file(os.path.join(config.WEB_DIR, path.lstrip("/")))
            return

        if path == "/api/state":
            self._send_json(current_state())
            return

        if path == "/api/inputs":
            self._send_json({"inputs": listed_inputs()})
            return

        if path == "/api/frame-preview":
            if not self._local_client():
                self._send_json(
                    {"error": "Configuration is only available from this computer."},
                    status=403,
                )
                return
            selected = (parse_qs(urlparse(self.path).query).get("path") or [""])[0]
            try:
                jpeg = frame_preview_jpeg(selected)
            except CameraUnavailable as error:
                self._send_json({"error": str(error)}, status=400)
                return
            except FileNotFoundError as error:
                self._send_json({"error": str(error)}, status=404)
                return
            except ValueError as error:
                self._send_json({"error": str(error)}, status=400)
                return
            self._send(200, jpeg, "image/jpeg")
            return

        if path == "/api/spaces":
            document = load_space_document(config.SPACES_PATH)
            if document is None:
                self._send_json(
                    {
                        "spaces": [],
                        "count": 0,
                        "reference_width": None,
                        "reference_height": None,
                        "default_threshold": session.edge_threshold,
                    }
                )
                return
            self._send_json(
                {
                    "spaces": document["spaces"],
                    "count": len(document["spaces"]),
                    "reference_width": document["reference_width"],
                    "reference_height": document["reference_height"],
                    "default_threshold": document["default_threshold"],
                }
            )
            return

        if path == "/status.json":
            self._send_file(config.STATUS_PATH)
            return

        if path == "/lot_frame.jpg":
            self._send_file(config.FRAME_PATH)
            return

        if path == "/lot_live.jpg":
            self._send_file(config.LIVE_PATH)
            return

        self.send_error(404, "Not found")

    def _post(self):
        path = urlparse(self.path).path

        try:
            body = read_json_body(self)
        except json.JSONDecodeError:
            self._send_json({"error": "Invalid JSON"}, status=400)
            return
        except ValueError as error:
            self._send_json({"error": str(error)}, status=400)
            return

        try:
            if path == "/api/input":
                selected = body.get("path") or ""
                if body.get("source_type") == "camera":
                    selected = "camera"
                state = apply_input(
                    selected,
                    replay=bool(body.get("replay", False)),
                    edge_threshold=body.get("edge_threshold", session.edge_threshold),
                    stable_frames=body.get("stable_frames", session.stable_frames),
                    layout=body.get("layout"),
                )
                self._send_json(state)
                return

            if path == "/api/stop":
                self._send_json(request_stop())
                return

            if path == "/api/autodetect":
                frame = cv2.imread(config.FRAME_PATH)
                if frame is None or frame.size == 0:
                    raise ValueError("Choose an image or video before detecting stalls.")
                layout = persist_lot_layout(body.get("layout"))
                height, width = frame.shape[:2]
                remembered = remembered_spaces_for_frame(session.input_path, width, height)
                if remembered:
                    self._send_json(
                        {
                            "spaces": remembered,
                            "count": len(remembered),
                            "reference_width": width,
                            "reference_height": height,
                            "lot_layout": layout,
                            "remembered": True,
                        }
                    )
                    return
                spaces = []
                for index, rect in enumerate(auto_detect_spaces(frame, layout=layout), start=1):
                    spaces.append(space_from_raw(_fit_rect(rect, width, height), index))
                self._send_json(
                    {
                        "spaces": spaces,
                        "count": len(spaces),
                        "reference_width": width,
                        "reference_height": height,
                        "lot_layout": layout,
                        "remembered": False,
                    }
                )
                return

            if path == "/api/ai-detect":
                frame = cv2.imread(config.FRAME_PATH)
                if frame is None or frame.size == 0:
                    raise ValueError("Choose an image or video before detecting stalls.")
                explicit_key = body.get("api_key")
                if isinstance(explicit_key, str) and explicit_key.strip():
                    settings = config.load_settings()
                    settings["groq_api_key"] = explicit_key.strip()
                    config.save_settings(settings)
                layout = persist_lot_layout(body.get("layout"))
                height, width = frame.shape[:2]
                examples = body.get("examples") if layout == "angled" else None
                spaces = detect_spaces_with_ai(
                    frame,
                    api_key=explicit_key,
                    layout=layout,
                    examples=examples,
                )
                self._send_json(
                    {
                        "spaces": spaces,
                        "count": len(spaces),
                        "reference_width": width,
                        "reference_height": height,
                        "has_ai_key": has_api_key(),
                        "lot_layout": layout,
                    }
                )
                return

            if path == "/api/preview":
                image_width = body.get("image_width")
                image_height = body.get("image_height")
                spaces = split_rows_into_spaces(
                    body.get("rows") or [],
                    body.get("counts") or [],
                    image_width,
                    image_height,
                )
                remember_stalls(
                    session.input_path,
                    document_from_request(
                        spaces,
                        image_width,
                        image_height,
                        session.edge_threshold,
                    ),
                )
                self._send_json({"spaces": spaces, "count": len(spaces)})
                return

            if path == "/api/tune":
                state = apply_tune(
                    edge_threshold=body.get("edge_threshold", session.edge_threshold),
                    stable_frames=body.get("stable_frames", session.stable_frames),
                    space_id=body.get("space_id"),
                    space_threshold=body.get("space_threshold"),
                    update_space="space_id" in body,
                )
                self._send_json(state)
                return

            if path == "/api/spaces":
                reference_width = body.get("reference_width", session.frame_width)
                reference_height = body.get("reference_height", session.frame_height)
                threshold = body.get("default_threshold", session.edge_threshold)
                spaces = body.get("spaces")
                if not spaces:
                    spaces = split_rows_into_spaces(
                        body.get("rows") or [],
                        body.get("counts") or [],
                        reference_width,
                        reference_height,
                    )
                document = document_from_request(
                    spaces,
                    reference_width,
                    reference_height,
                    threshold,
                )
                save_space_document(document, config.SPACES_PATH)
                remember_stalls(session.input_path, document)
                settings = config.load_settings()
                settings["edge_threshold"] = document["default_threshold"]
                config.save_settings(settings)
                session.update(edge_threshold=document["default_threshold"])
                restart_processing()
                payload = current_state()
                payload.update({"saved": True, "count": len(document["spaces"])})
                self._send_json(payload)
                return

            if path == "/api/reset":
                self._send_json(reset_spaces())
                return
        except (ValueError, TypeError, KeyError) as error:
            self._send_json({"error": str(error)}, status=400)
            return

        self.send_error(404, "Not found")


def create_server(host=HOST, port=PORT):
    ThreadingHTTPServer.allow_reuse_address = True
    return ThreadingHTTPServer((host, port), ParklineHandler)


def shutdown(server=None):
    stop_detector()
    publisher.close()
    close_opencv_windows()
    if server is not None:
        server.server_close()


def main(argv=None):
    config.load_dotenv()
    parser = argparse.ArgumentParser(description="Parkline smart parking monitor")
    parser.add_argument("--input", help="Local image or video path")
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Replay a video and label that run as replay",
    )
    parser.add_argument("--host", default=HOST)
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args(argv)

    prepare_from_settings(
        cli_input=args.input,
        cli_replay=args.replay,
        cli_input_given=args.input is not None,
    )

    server = create_server(args.host, args.port)
    print()
    print("Parkline is ready.", flush=True)
    print(f"Open http://{args.host}:{args.port}", flush=True)
    if session.error:
        print(f"Input: {session.error}", flush=True)
    elif session.input_path:
        print(f"Input: {session.source_type or 'file'} {session.input_path}", flush=True)
    else:
        print("Input: none selected. Choose an image or video in the dashboard.", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    print()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Parkline...")
    finally:
        server.shutdown()
        shutdown(server)


if __name__ == "__main__":
    main()
