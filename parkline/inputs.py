import os

import cv2

from parkline.config import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS


class CameraUnavailable(ValueError):
    """Raised when a camera is requested but none is connected."""


CAMERA_MESSAGE = (
    "No camera is connected. Choose a local image or video. "
    "The app can start without a camera."
)


def is_camera_request(path):
    text = str(path or "").strip().lower()
    return text in {"camera", "live"} or text.startswith("camera:")


def source_type_for_path(path):
    extension = os.path.splitext(str(path))[1].lower()
    if extension in IMAGE_EXTENSIONS:
        return "image"
    if extension in VIDEO_EXTENSIONS:
        return "video"
    return None


def resolve_input_path(path, project_root):
    expanded = os.path.expanduser(str(path).strip())
    if not os.path.isabs(expanded):
        expanded = os.path.join(project_root, expanded)
    return os.path.abspath(expanded)


def list_media(data_dir):
    found = []
    if not os.path.isdir(data_dir):
        return found

    for name in sorted(os.listdir(data_dir)):
        path = os.path.join(data_dir, name)
        if not os.path.isfile(path):
            continue
        kind = source_type_for_path(path)
        if kind is None:
            continue
        found.append({"name": name, "path": path, "source_type": kind})

    return found


def validate_input(path):
    if path is None or str(path).strip() == "":
        raise ValueError("Choose an image or video file.")

    if is_camera_request(path):
        raise CameraUnavailable(CAMERA_MESSAGE)

    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    if not os.path.isfile(path):
        raise ValueError(f"Not a file: {path}")

    kind = source_type_for_path(path)
    if kind is None:
        raise ValueError(
            f"Unsupported file type: {os.path.basename(path)}. Use an image or a video."
        )

    if kind == "image":
        frame = cv2.imread(path)
        if frame is None or getattr(frame, "size", 0) == 0:
            raise ValueError(f"Could not decode image: {path}")
        return kind, frame

    capture = cv2.VideoCapture(path)
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video: {path}")
        success, frame = capture.read()
        if not success or frame is None or frame.size == 0:
            raise ValueError(f"Could not decode video: {path}")
        return kind, frame
    finally:
        capture.release()
