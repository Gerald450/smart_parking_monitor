import json
import os

import cv2


def save_json_safely(data, path):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    temporary_path = path + ".tmp"
    try:
        with open(temporary_path, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=2)
            file.write("\n")
        os.replace(temporary_path, path)
    except Exception:
        if os.path.exists(temporary_path):
            try:
                os.remove(temporary_path)
            except OSError:
                pass
        raise


def save_image_safely(image, path):
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    root, extension = os.path.splitext(path)
    temporary_path = root + ".tmp" + extension
    try:
        if extension.lower() in {".jpg", ".jpeg"}:
            wrote = cv2.imwrite(
                temporary_path,
                image,
                [int(cv2.IMWRITE_JPEG_QUALITY), 82],
            )
        else:
            wrote = cv2.imwrite(temporary_path, image)

        if not wrote:
            raise OSError(f"Could not write image: {path}")

        os.replace(temporary_path, path)
    except Exception:
        if os.path.exists(temporary_path):
            try:
                os.remove(temporary_path)
            except OSError:
                pass
        raise

    return True
