import base64
import json
import os
import tempfile
import threading
import time
import unittest
import unittest.mock
import urllib.error
import urllib.request

import cv2
import numpy as np

from parkline import config, server
from parkline.detector import (
    AVAILABLE,
    OCCUPIED,
    UNKNOWN,
    StatusSmoother,
    _keep_typical_stalls,
    _looks_like_non_stall,
    _nms_boxes,
    _stall_row_pairs,
    analyze_frame,
    analyze_still,
    auto_detect_spaces,
    classify_space,
    clear_latest_frame,
    clear_live_stable_frames,
    infer_reference_document,
    run_detector,
)
from parkline.inputs import CameraUnavailable, validate_input
from parkline.publish import LatestPublisher
from parkline.spaces import (
    ensure_reference_dimensions,
    load_space_document,
    normalize_quad,
    quad_crosses,
    save_space_document,
    scale_spaces,
    split_rows_into_spaces,
    validate_spaces,
)
from parkline.vision import (
    MISSING_KEY_MESSAGE,
    _http_error_message,
    detect_spaces_with_ai,
    spaces_from_model_payload,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class RuntimePatch:
    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory()

    def __enter__(self):
        root = self.tmp.name
        runtime = os.path.join(root, "runtime")
        data = os.path.join(root, "data")
        os.makedirs(runtime)
        os.makedirs(data)
        mapping = {
            "PROJECT_ROOT": root,
            "RUNTIME_DIR": runtime,
            "DATA_DIR": data,
            "VIDEO_PATH": os.path.join(data, "parking_video.mp4"),
            "SPACES_PATH": os.path.join(runtime, "video_spaces.json"),
            "STATUS_PATH": os.path.join(runtime, "status.json"),
            "SETTINGS_PATH": os.path.join(runtime, "settings.json"),
            "LIVE_PATH": os.path.join(runtime, "lot_live.jpg"),
            "FRAME_PATH": os.path.join(runtime, "lot_frame.jpg"),
        }
        self._saved = {key: getattr(config, key) for key in mapping}
        for key, value in mapping.items():
            setattr(config, key, value)

        self._publisher = server.publisher
        self._session = {
            "input_path": server.session.input_path,
            "source_type": server.session.source_type,
            "replay": server.session.replay,
            "processing_state": server.session.processing_state,
            "error": server.session.error,
            "edge_threshold": server.session.edge_threshold,
            "stable_frames": server.session.stable_frames,
            "frame_width": server.session.frame_width,
            "frame_height": server.session.frame_height,
            "loaded_input_path": server.session.loaded_input_path,
        }
        server.publisher = LatestPublisher(config.STATUS_PATH, retry_seconds=0.01)
        clear_latest_frame()
        clear_live_stable_frames()
        server.session.update(
            input_path=None,
            source_type=None,
            replay=False,
            processing_state="idle",
            error=None,
            frame_width=None,
            frame_height=None,
            loaded_input_path=None,
        )
        server.stop_event.clear()
        return self

    def __exit__(self, exc_type, exc, tb):
        server.stop_detector()
        clear_latest_frame()
        clear_live_stable_frames()
        server.publisher.close()
        server.publisher = self._publisher
        server.session.update(**self._session)
        for key, value in self._saved.items():
            setattr(config, key, value)
        self.tmp.cleanup()
        return False


def flat_frame(size=80):
    return np.zeros((size, size, 3), dtype=np.uint8)


def checker_frame(size=80):
    frame = flat_frame(size)
    cv2.rectangle(frame, (25, 25), (55, 55), (255, 255, 255), 2)
    return frame


def painted_stall_crop(width=80, height=40, fill=(50, 50, 50)):
    crop = np.full((height, width, 3), fill, dtype=np.uint8)
    crop[:4, :] = 255
    crop[-3:, :] = 255
    return crop


def synthetic_lot_with_grass():
    frame = np.full((360, 640, 3), 45, dtype=np.uint8)
    frame[:, 480:] = (45, 170, 45)
    for y in (50, 100, 150, 250, 300):
        frame[max(y - 1, 0) : y + 2, 40:470] = 255
    for x in (80, 160, 240, 320, 400):
        frame[50:151, max(x - 1, 0) : x + 2] = 255
        frame[250:301, max(x - 1, 0) : x + 2] = 255
    return frame


def write_video(path, frames):
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        path,
        cv2.VideoWriter_fourcc(*"MJPG"),
        10,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError("Could not create a test video.")
    for frame in frames:
        writer.write(frame)
    writer.release()
    return path


def save_test_spaces(spaces, width, height, threshold=0.08):
    save_space_document(
        {
            "reference_width": width,
            "reference_height": height,
            "default_threshold": threshold,
            "spaces": spaces,
        },
        config.SPACES_PATH,
    )


class SpaceTests(unittest.TestCase):
    def test_rows_can_have_different_counts(self):
        spaces = split_rows_into_spaces(
            [[0, 0, 100, 20], [0, 40, 20, 90]],
            [4, 3],
            120,
            140,
        )

        self.assertEqual(len(spaces), 7)
        self.assertEqual(len({space["id"] for space in spaces}), 7)
        self.assertEqual([space["w"] for space in spaces[:4]], [25, 25, 25, 25])
        self.assertEqual([space["h"] for space in spaces[4:]], [30, 30, 30])
        self.assertEqual(spaces[4]["y"], 40)
        self.assertEqual(spaces[5]["y"], 70)
        self.assertEqual(len(spaces[0]["quad"]), 4)

    def test_parallelogram_rows_split_along_the_long_edges(self):
        spaces = split_rows_into_spaces(
            [{"quad": [[10, 10], [100, 20], [90, 50], [0, 40]]}],
            [3],
            120,
            80,
        )
        self.assertEqual(len(spaces), 3)
        self.assertTrue(all(len(space["quad"]) == 4 for space in spaces))
        self.assertLess(spaces[0]["x"], spaces[2]["x"])
        self.assertEqual(spaces[0]["quad"][0], [10, 10])
        self.assertEqual(spaces[2]["quad"][1], [100, 20])

    def test_crossed_corners_become_a_normal_stall(self):
        straight = [[10, 10], [100, 20], [90, 50], [0, 40]]
        crossed = [[547, 489], [700, 367], [615, 370], [623, 491]]
        self.assertFalse(quad_crosses(straight))
        self.assertEqual(normalize_quad(straight), straight)
        self.assertTrue(quad_crosses(crossed))
        fixed = normalize_quad(crossed)
        self.assertFalse(quad_crosses(fixed))
        self.assertEqual(
            sorted(tuple(point) for point in fixed),
            sorted(tuple(point) for point in crossed),
        )
        spaces = split_rows_into_spaces([{"quad": crossed}], [1], 800, 600)
        self.assertEqual(len(spaces), 1)
        self.assertFalse(quad_crosses(spaces[0]["quad"]))

    def test_scale_scales_quad_points(self):
        space = {
            "id": 1,
            "x": 8,
            "y": 10,
            "w": 22,
            "h": 30,
            "quad": [[10, 10], [30, 12], [28, 40], [8, 38]],
        }
        scaled = scale_spaces([space], 100, 100, 200, 200)
        self.assertEqual(scaled[0]["quad"][0], [20, 20])
        self.assertEqual(scaled[0]["quad"][2], [56, 80])

    def test_counts_must_be_positive(self):
        with self.assertRaises(ValueError):
            split_rows_into_spaces([[0, 0, 40, 20]], [0], 80, 80)
        with self.assertRaises(ValueError):
            split_rows_into_spaces([[0, 0, 40, 20]], [-2], 80, 80)

    def test_ids_must_be_unique_and_inside_the_image(self):
        with self.assertRaises(ValueError):
            validate_spaces(
                [
                    {"id": 2, "x": 0, "y": 0, "w": 10, "h": 10},
                    {"id": 2, "x": 20, "y": 0, "w": 10, "h": 10},
                ],
                80,
                80,
            )
        with self.assertRaises(ValueError):
            validate_spaces([{"id": 1, "x": 70, "y": 0, "w": 20, "h": 10}], 80, 80)

    def test_reused_rectangle_can_move_to_another_row(self):
        original = {"id": 1, "x": 0, "y": 0, "w": 30, "h": 12}
        moved = {"id": 2, "x": 0, "y": 40, "w": original["w"], "h": original["h"]}
        spaces = validate_spaces([original, moved], 100, 80)
        self.assertEqual(spaces[1]["w"], original["w"])
        self.assertEqual(spaces[1]["h"], original["h"])
        self.assertNotEqual(spaces[1]["y"], spaces[0]["y"])

    def test_scale_uses_reference_dimensions(self):
        spaces = [{"id": 1, "x": 10, "y": 20, "w": 30, "h": 40}]
        scaled = scale_spaces(spaces, 100, 200, 200, 400)
        self.assertEqual((scaled[0]["x"], scaled[0]["y"], scaled[0]["w"], scaled[0]["h"]), (20, 40, 60, 80))

    def test_legacy_spaces_load_without_scaling(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "video_spaces.json")
            with open(path, "w", encoding="utf-8") as file:
                json.dump([[10, 20, 30, 40]], file)

            document = load_space_document(path)
            scaled = scale_spaces(
                document["spaces"],
                document["reference_width"],
                document["reference_height"],
                200,
                200,
            )

        self.assertIsNone(document["reference_width"])
        self.assertEqual(document["spaces"][0]["id"], 1)
        self.assertEqual(scaled[0]["x"], 10)
        self.assertEqual(scaled[0]["w"], 30)

    def test_legacy_layout_keeps_the_setup_frame_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "video_spaces.json")
            frame_path = os.path.join(tmp, "lot_frame.jpg")
            self.assertTrue(cv2.imwrite(frame_path, flat_frame(40)))
            with open(path, "w", encoding="utf-8") as file:
                json.dump([[2, 2, 10, 10]], file)

            document = load_space_document(path)
            updated = infer_reference_document(
                document,
                flat_frame(80),
                frame_path,
                path,
                0.08,
            )
            reloaded = load_space_document(path)

        self.assertEqual((updated["reference_width"], updated["reference_height"]), (40, 40))
        self.assertEqual((reloaded["reference_width"], reloaded["reference_height"]), (40, 40))
        scaled = scale_spaces(reloaded["spaces"], 40, 40, 80, 80)
        self.assertEqual((scaled[0]["x"], scaled[0]["w"]), (4, 20))

    def test_reference_is_not_taken_from_a_frame_the_spaces_miss(self):
        document = {
            "reference_width": None,
            "reference_height": None,
            "default_threshold": None,
            "spaces": [{"id": 1, "x": 0, "y": 0, "w": 50, "h": 50}],
            "legacy": True,
        }
        updated = ensure_reference_dimensions(document, 40, 40)
        self.assertIsNone(updated["reference_width"])
        self.assertTrue(updated["legacy"])


class DetectionTests(unittest.TestCase):
    def test_aisle_gaps_are_not_treated_as_stall_rows(self):
        pairs = _stall_row_pairs([50, 100, 150, 250, 300])
        self.assertEqual(pairs, [(50, 100), (100, 150), (250, 300)])

    def test_outlier_boxes_are_dropped(self):
        kept = _keep_typical_stalls(
            [
                [10, 10, 80, 50],
                [100, 10, 82, 48],
                [190, 10, 78, 52],
                [280, 10, 160, 50],
                [10, 80, 80, 90],
            ]
        )
        self.assertEqual(len(kept), 3)
        self.assertTrue(all(box[2] < 100 and box[3] < 60 for box in kept))

    def test_non_stall_surfaces_are_rejected(self):
        self.assertFalse(_looks_like_non_stall(painted_stall_crop()))

        grass = painted_stall_crop(fill=(40, 180, 40))
        self.assertTrue(_looks_like_non_stall(grass))

        bare_asphalt = np.full((40, 80, 3), 50, dtype=np.uint8)
        self.assertTrue(_looks_like_non_stall(bare_asphalt))

        curb = np.full((40, 80, 3), 200, dtype=np.uint8)
        self.assertTrue(_looks_like_non_stall(curb))

        white_car = np.full((40, 80, 3), 220, dtype=np.uint8)
        self.assertTrue(_looks_like_non_stall(white_car))

        yellow_stall = painted_stall_crop(fill=(50, 50, 50))
        yellow_stall[:4, :] = (0, 200, 220)
        yellow_stall[-3:, :] = (0, 200, 220)
        self.assertFalse(_looks_like_non_stall(yellow_stall))

    def test_overlapping_car_boxes_are_suppressed(self):
        kept = _nms_boxes(
            [
                [10, 10, 80, 40],
                [18, 12, 80, 40],
                [120, 10, 80, 40],
            ]
        )
        self.assertEqual(len(kept), 2)

    def test_auto_detect_skips_grass_beside_the_lot(self):
        spaces = auto_detect_spaces(synthetic_lot_with_grass())
        self.assertGreaterEqual(len(spaces), 6)
        for _x, _y, width, height in spaces:
            self.assertLess(_x + width, 480)
            self.assertLess(height, 90)

    def test_auto_detect_ignores_cars_without_stall_lines(self):
        frame = np.full((360, 640, 3), 45, dtype=np.uint8)
        cv2.rectangle(frame, (70, 70), (150, 130), (230, 230, 230), -1)
        cv2.rectangle(frame, (180, 90), (260, 150), (20, 20, 20), -1)
        cv2.rectangle(frame, (300, 80), (390, 145), (40, 90, 180), -1)
        with self.assertRaises(ValueError) as error:
            auto_detect_spaces(frame)
        message = str(error.exception).lower()
        self.assertTrue(
            any(word in message for word in ("draw", "manually", "angled", "could not find"))
        )

    def test_auto_detect_handles_a_mildly_rotated_lot(self):
        lot = synthetic_lot_with_grass()
        matrix = cv2.getRotationMatrix2D((320, 180), 16, 1.0)
        rotated = cv2.warpAffine(lot, matrix, (640, 360), borderValue=(45, 45, 45))
        spaces = auto_detect_spaces(rotated, layout="angled")
        self.assertGreaterEqual(len(spaces), 6)
        for x, _y, width, _height in spaces:
            self.assertLess(x + width, 560)

    def test_auto_detect_finds_a_dense_grid_on_the_sample_lot(self):
        video_path = os.path.join(ROOT, "data", "parking_video.mp4")
        if not os.path.isfile(video_path):
            self.skipTest("sample parking video is not in the project")
        capture = cv2.VideoCapture(video_path)
        ok, frame = capture.read()
        capture.release()
        self.assertTrue(ok)
        spaces = auto_detect_spaces(frame)
        self.assertGreaterEqual(len(spaces), 70)
        widths = [box[2] for box in spaces]
        self.assertLess(max(widths) / min(widths), 2.2)
        xs = [box[0] for box in spaces]
        self.assertGreater(max(xs), frame.shape[1] * 0.6)

    def test_image_classification_does_not_wait_for_smoothing(self):
        frame = checker_frame()
        space = {"id": 1, "x": 20, "y": 20, "w": 40, "h": 40}
        result = classify_space(frame, space, 0.08)
        self.assertIn(result["status"], {AVAILABLE, OCCUPIED})
        self.assertIsNotNone(result["edge_ratio"])

        smoother = StatusSmoother(5)
        self.assertEqual(smoother.update(result["id"], result["status"]), UNKNOWN)

        with RuntimePatch():
            save_test_spaces([space], frame.shape[1], frame.shape[0])
            _display, status = analyze_still(frame, publisher=None, document=load_space_document(config.SPACES_PATH))

        self.assertEqual(status["processing_state"], "snapshot")
        self.assertEqual(status["source_type"], "image")
        self.assertEqual(status["spaces"][0]["status"], result["status"])
        self.assertEqual(status["unknown"], 0)

    def test_analysis_uses_scaled_coordinates(self):
        frame = flat_frame(80)
        _display, status = analyze_frame(
            frame,
            [{"id": 1, "x": 10, "y": 10, "w": 20, "h": 20}],
            0.08,
            "image",
            "snapshot",
            False,
            40,
            40,
            smoother=None,
        )
        space = status["spaces"][0]
        self.assertEqual((space["x"], space["y"], space["w"], space["h"]), (20, 20, 40, 40))
        self.assertEqual(space["status"], AVAILABLE)
        self.assertEqual(status["available"], 1)
        self.assertEqual(status["unknown"], 0)

    def test_unusable_observation_is_unknown(self):
        frame = np.zeros((20, 20, 2), dtype=np.uint8)
        result = classify_space(frame, {"id": 1, "x": 0, "y": 0, "w": 10, "h": 10}, 0.08)
        self.assertEqual(result["status"], UNKNOWN)
        self.assertIsNone(result["edge_ratio"])

    def test_invalid_region_is_unknown_and_not_available(self):
        frame = flat_frame()
        spaces = [
            {"id": 1, "x": 5, "y": 5, "w": 20, "h": 20},
            {"id": 2, "x": 70, "y": 70, "w": 20, "h": 20},
            {"id": 3, "x": 0, "y": 0, "w": 0, "h": 10},
        ]
        results = [classify_space(frame, space, 0.08) for space in spaces]
        self.assertEqual(results[0]["status"], AVAILABLE)
        self.assertEqual(results[1]["status"], UNKNOWN)
        self.assertEqual(results[2]["status"], UNKNOWN)
        self.assertEqual(sum(item["status"] == AVAILABLE for item in results), 1)

    def test_warped_parallelogram_ignores_noise_outside_the_stall(self):
        frame = np.random.default_rng(0).integers(0, 255, (80, 80, 3), dtype=np.uint8)
        quad = [[30, 10], [70, 18], [62, 70], [22, 58]]
        cv2.fillConvexPoly(frame, np.array(quad, dtype=np.int32), (55, 55, 55))
        tilted = {"id": 1, "quad": quad, "x": 22, "y": 10, "w": 48, "h": 60}
        box = {"id": 1, "x": 22, "y": 10, "w": 48, "h": 60}
        tilted_ratio = classify_space(frame, tilted, 0.08)["edge_ratio"]
        box_ratio = classify_space(frame, box, 0.08)["edge_ratio"]
        self.assertIsNotNone(tilted_ratio)
        self.assertIsNotNone(box_ratio)
        self.assertLess(tilted_ratio, box_ratio)

    def test_per_space_threshold_overrides_the_default(self):
        frame = checker_frame()
        space = {"id": 1, "x": 20, "y": 20, "w": 40, "h": 40}
        ratio = classify_space(frame, space, 0.5)["edge_ratio"]
        self.assertGreater(ratio, 0)
        occupied = classify_space(frame, {**space, "threshold": max(0, ratio - 0.001)}, 0.99)
        available = classify_space(frame, {**space, "threshold": min(1, ratio)}, 0.0)
        self.assertEqual(occupied["status"], OCCUPIED)
        self.assertEqual(available["status"], AVAILABLE)

    def test_video_smoothing_resets_when_processing_restarts(self):
        frame = flat_frame(48)
        frames = [frame, frame.copy()]
        with RuntimePatch():
            video_path = write_video(os.path.join(config.DATA_DIR, "lot.avi"), frames)
            save_test_spaces([{"id": 1, "x": 4, "y": 4, "w": 20, "h": 20}], 48, 48)
            first = run_detector(
                input_path=video_path,
                replay=False,
                stable_frames=2,
                default_threshold=0.08,
                update_every=1,
                delay_ms=0,
                publisher=server.publisher,
            )
            server.publisher.wait_until_idle(2)
            with open(config.STATUS_PATH, "r", encoding="utf-8") as file:
                first_status = json.load(file)

            stop = threading.Event()

            def stop_after_one(count):
                if count >= 1:
                    stop.set()

            second = run_detector(
                input_path=video_path,
                replay=False,
                stop_event=stop,
                stable_frames=2,
                default_threshold=0.08,
                update_every=1,
                delay_ms=0,
                publisher=server.publisher,
                on_frame=stop_after_one,
            )
            server.publisher.wait_until_idle(2)
            with open(config.STATUS_PATH, "r", encoding="utf-8") as file:
                second_status = json.load(file)

        self.assertEqual(first["state"], "completed")
        self.assertEqual(first["frames"], 2)
        self.assertEqual(first_status["spaces"][0]["status"], AVAILABLE)
        self.assertEqual(first_status["processing_state"], "completed")
        self.assertEqual(second["frames"], 1)
        self.assertEqual(second["state"], "stopped")
        self.assertEqual(second_status["spaces"][0]["status"], UNKNOWN)
        self.assertEqual(second_status["processing_state"], "stopped")
        self.assertIn("observed_at", second_status)
        self.assertIn("published_at", second_status)
        self.assertEqual(second_status["available"], 0)

    def test_replay_loops_and_plain_video_stops_at_the_end(self):
        frame = flat_frame(32)
        with RuntimePatch():
            video_path = write_video(os.path.join(config.DATA_DIR, "lot.avi"), [frame, frame.copy()])
            save_test_spaces([{"id": 1, "x": 2, "y": 2, "w": 16, "h": 16}], 32, 32)
            seen = []
            stop = threading.Event()

            def watch(count):
                seen.append(count)
                if count > 4:
                    stop.set()

            replay = run_detector(
                input_path=video_path,
                replay=True,
                stop_event=stop,
                stable_frames=1,
                update_every=1,
                delay_ms=0,
                on_frame=watch,
            )
            once = run_detector(
                input_path=video_path,
                replay=False,
                stable_frames=1,
                update_every=1,
                delay_ms=0,
            )

        self.assertEqual(replay["state"], "stopped")
        self.assertGreater(replay["frames"], 2)
        self.assertEqual(once["state"], "completed")
        self.assertEqual(once["frames"], 2)

    def test_config_reload_resets_smoothing_without_rewinding(self):
        frame = flat_frame(48)
        with RuntimePatch():
            video_path = write_video(
                os.path.join(config.DATA_DIR, "lot.avi"),
                [frame.copy() for _ in range(6)],
            )
            save_test_spaces([{"id": 1, "x": 4, "y": 4, "w": 20, "h": 20}], 48, 48)
            seen = []
            stop = threading.Event()

            def watch(count):
                seen.append(count)
                if count == 4:
                    save_test_spaces([{"id": 9, "x": 4, "y": 4, "w": 12, "h": 12}], 48, 48)
                if count >= 5:
                    stop.set()

            result = run_detector(
                input_path=video_path,
                replay=False,
                stop_event=stop,
                stable_frames=3,
                default_threshold=0.08,
                update_every=1,
                delay_ms=0,
                publisher=server.publisher,
                on_frame=watch,
            )
            server.publisher.wait_until_idle(2)
            with open(config.STATUS_PATH, "r", encoding="utf-8") as file:
                status = json.load(file)

        self.assertEqual(result["frames"], 5)
        self.assertEqual(result["state"], "stopped")
        self.assertEqual(seen, [1, 2, 3, 4, 5])
        self.assertEqual(status["spaces"][0]["id"], 9)
        self.assertEqual(status["spaces"][0]["status"], UNKNOWN)
        self.assertEqual(status["available"], 0)
        self.assertEqual(status["unknown"], 1)
        self.assertEqual(status["processing_state"], "stopped")

    def test_threshold_change_shows_immediately_without_resetting_geometry(self):
        frame = checker_frame()
        space = {"id": 1, "x": 20, "y": 20, "w": 40, "h": 40}
        ratio = classify_space(frame, space, 0.5)["edge_ratio"]
        self.assertGreater(ratio, 0)
        self.assertLess(ratio, 1)
        with RuntimePatch():
            video_path = write_video(
                os.path.join(config.DATA_DIR, "lot.avi"),
                [frame.copy() for _ in range(6)],
            )
            save_test_spaces([space], 80, 80, threshold=1.0)
            stop = threading.Event()

            def watch(count):
                if count == 3:
                    save_test_spaces([space], 80, 80, threshold=0.0)
                if count >= 4:
                    stop.set()

            result = run_detector(
                input_path=video_path,
                replay=False,
                stop_event=stop,
                stable_frames=3,
                default_threshold=1.0,
                update_every=1,
                delay_ms=0,
                publisher=server.publisher,
                on_frame=watch,
            )
            server.publisher.wait_until_idle(2)
            with open(config.STATUS_PATH, "r", encoding="utf-8") as file:
                status = json.load(file)

        self.assertEqual(result["frames"], 4)
        self.assertEqual(result["state"], "stopped")
        self.assertEqual(status["spaces"][0]["id"], 1)
        self.assertEqual(status["spaces"][0]["status"], OCCUPIED)
        self.assertEqual(status["occupied"], 1)
        self.assertEqual(status["unknown"], 0)

    def test_failed_video_does_not_publish_available_spaces(self):
        with RuntimePatch():
            bad_path = os.path.join(config.DATA_DIR, "bad.mp4")
            with open(bad_path, "wb") as file:
                file.write(b"this is not a video")
            with self.assertRaises(ValueError):
                run_detector(
                    input_path=bad_path,
                    publisher=server.publisher,
                    delay_ms=0,
                )
            server.publisher.wait_until_idle(2)
            with open(config.STATUS_PATH, "r", encoding="utf-8") as file:
                status = json.load(file)

        self.assertEqual(status["processing_state"], "error")
        self.assertIsNone(status["available"])
        self.assertEqual(status["spaces"], [])
        self.assertTrue(status["error"])


class InputTests(unittest.TestCase):
    def test_missing_camera_and_bad_files_do_not_stop_startup(self):
        with RuntimePatch():
            server.prepare_from_settings()
            self.assertEqual(server.current_state()["processing_state"], "idle")

            camera = server.apply_input("camera")
            self.assertEqual(camera["source_type"], "camera")
            self.assertEqual(camera["processing_state"], "error")
            self.assertFalse(camera["camera_available"])
            self.assertIn("camera", camera["error"].lower())

            missing = server.apply_input(os.path.join(config.DATA_DIR, "missing.jpg"))
            self.assertEqual(missing["processing_state"], "error")
            self.assertIn("File not found", missing["error"])

            bad_path = os.path.join(config.DATA_DIR, "notes.txt")
            with open(bad_path, "w", encoding="utf-8") as file:
                file.write("hello")
            unsupported = server.apply_input(bad_path)
            self.assertIn("Unsupported", unsupported["error"])

            corrupt = os.path.join(config.DATA_DIR, "bad.jpg")
            with open(corrupt, "wb") as file:
                file.write(b"this is not a jpeg")
            undecodable = server.apply_input(corrupt)
            self.assertIn("decode", undecodable["error"].lower())
            self.assertFalse(server.detector_is_running())

    def test_validate_input_rejects_a_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            validate_input(os.path.join(tempfile.gettempdir(), "parkline-missing.jpg"))
        with self.assertRaises(CameraUnavailable):
            validate_input("camera")

    def test_sample_media_decodes_without_scoring_accuracy(self):
        video = os.path.join(ROOT, "data", "parking_video.mp4")
        image = os.path.join(ROOT, "samples", "parking-space-counter", "example_image.png")
        if not os.path.exists(video) or not os.path.exists(image):
            self.skipTest("Sample image or video is not in this checkout.")

        video_kind, video_frame = validate_input(video)
        image_kind, image_frame = validate_input(image)
        self.assertEqual(video_kind, "video")
        self.assertEqual(image_kind, "image")
        self.assertGreater(video_frame.size, 0)
        self.assertGreater(image_frame.size, 0)

    def test_real_video_stays_unknown_until_stable_without_scoring_accuracy(self):
        video = os.path.join(ROOT, "data", "parking_video.mp4")
        spaces_path = os.path.join(ROOT, "runtime", "video_spaces.json")
        if not os.path.exists(video) or not os.path.exists(spaces_path):
            self.skipTest("Sample video or saved spaces are not in this checkout.")

        with RuntimePatch():
            with open(spaces_path, "r", encoding="utf-8") as source:
                saved = source.read()
            with open(config.SPACES_PATH, "w", encoding="utf-8") as dest:
                dest.write(saved)
            stop = threading.Event()

            def stop_after_one(count):
                if count >= 1:
                    stop.set()

            result = run_detector(
                input_path=video,
                replay=False,
                stop_event=stop,
                stable_frames=3,
                update_every=1,
                delay_ms=0,
                publisher=server.publisher,
                on_frame=stop_after_one,
            )
            server.publisher.wait_until_idle(2)
            with open(config.STATUS_PATH, "r", encoding="utf-8") as file:
                status = json.load(file)
            stored = load_space_document(config.SPACES_PATH)

        self.assertEqual(result["state"], "stopped")
        self.assertEqual(result["frames"], 1)
        self.assertEqual(status["source_type"], "video")
        self.assertEqual(status["processing_state"], "stopped")
        self.assertGreater(len(status["spaces"]), 0)
        self.assertTrue(all(item["status"] == UNKNOWN for item in status["spaces"]))
        self.assertEqual(status["available"], 0)
        self.assertEqual(status["unknown"], len(status["spaces"]))
        self.assertEqual(stored["reference_width"], 1100)
        self.assertEqual(stored["reference_height"], 720)


class PublisherTests(unittest.TestCase):
    def test_retries_file_errors_but_not_malformed_documents(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "status.json")
            calls = []

            def reject(document, output):
                calls.append(("bad", document["n"]))
                raise ValueError("malformed")

            publisher = LatestPublisher(path, max_attempts=3, retry_seconds=0.01, write=reject)
            publisher.publish({"n": 1, "observed_at": "2020-01-01T00:00:00"})
            self.assertTrue(publisher.wait_until_idle(2))
            self.assertEqual(calls, [("bad", 1)])
            publisher.close()

            os_calls = []

            def fail_disk(document, output):
                os_calls.append(document["n"])
                raise OSError("busy")

            publisher = LatestPublisher(path, max_attempts=3, retry_seconds=0.01, write=fail_disk)
            publisher.publish({"n": 1})
            self.assertTrue(publisher.wait_until_idle(2))
            self.assertEqual(os_calls, [1, 1, 1])
            publisher.close()

    def test_keeps_only_the_newest_pending_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "status.json")
            calls = []

            def write(document, output):
                calls.append(document["n"])
                if document["n"] == 1:
                    raise OSError("busy")
                with open(output, "w", encoding="utf-8") as file:
                    json.dump(document, file)

            publisher = LatestPublisher(path, max_attempts=4, retry_seconds=0.05, write=write)
            publisher.publish({"n": 1, "observed_at": "one"})
            time.sleep(0.02)
            publisher.publish({"n": 2, "observed_at": "two"})
            self.assertTrue(publisher.wait_until_idle(2))
            publisher.close()

            self.assertEqual(calls[-1], 2)
            self.assertLessEqual(calls.count(1), 1)
            with open(path, "r", encoding="utf-8") as file:
                saved = json.load(file)
            self.assertEqual(saved["n"], 2)
            self.assertEqual(saved["observed_at"], "two")

    def test_close_cancels_retry_wait(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "status.json")

            def fail_disk(document, output):
                raise OSError("busy")

            publisher = LatestPublisher(path, max_attempts=3, retry_seconds=5, write=fail_disk)
            publisher.publish({"n": 1})
            time.sleep(0.05)
            started = time.time()
            publisher.close()
            self.assertLess(time.time() - started, 1.5)

    def test_published_time_is_separate_from_observed_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "status.json")
            publisher = LatestPublisher(path, retry_seconds=0.01)
            publisher.publish({"observed_at": "2020-01-01T00:00:00", "available": 1})
            self.assertTrue(publisher.wait_until_idle(2))
            publisher.close()
            with open(path, "r", encoding="utf-8") as file:
                saved = json.load(file)
            self.assertEqual(saved["observed_at"], "2020-01-01T00:00:00")
            self.assertIn("published_at", saved)
            self.assertNotEqual(saved["published_at"], saved["observed_at"])


class VisionTests(unittest.TestCase):
    def test_network_blocks_are_not_reported_as_bad_keys(self):
        class FakeError:
            def __init__(self, code, body):
                self.code = code
                self._body = body.encode("utf-8")

            def read(self):
                return self._body

        message = _http_error_message(
            FakeError(403, '{"error":{"message":"Access denied. Please check your network settings."}}')
        )
        self.assertIn("network", message.lower())
        self.assertNotIn("rejected", message.lower())

    def test_dotenv_exports_missing_variables(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, ".env")
            with open(path, "w", encoding="utf-8") as file:
                file.write("PARKLINE_DOTENV_TEST=from-file\n")
            os.environ.pop("PARKLINE_DOTENV_TEST", None)
            self.assertTrue(config.load_dotenv(path))
            self.assertEqual(os.environ.get("PARKLINE_DOTENV_TEST"), "from-file")
            os.environ["PARKLINE_DOTENV_TEST"] = "already-set"
            with open(path, "w", encoding="utf-8") as file:
                file.write("PARKLINE_DOTENV_TEST=from-file-again\n")
            config.load_dotenv(path)
            self.assertEqual(os.environ.get("PARKLINE_DOTENV_TEST"), "already-set")
            os.environ.pop("PARKLINE_DOTENV_TEST", None)

    def test_angled_ai_rows_keep_parallelograms(self):
        spaces = spaces_from_model_payload(
            {
                "rows": [
                    {
                        "quad": [[10, 10], [100, 20], [90, 50], [0, 40]],
                        "count": 3,
                    }
                ]
            },
            120,
            80,
            layout="angled",
        )
        self.assertEqual(len(spaces), 3)
        self.assertEqual(spaces[0]["quad"][0], [10, 10])
        self.assertEqual(spaces[2]["quad"][1], [100, 20])
        self.assertTrue(spaces[0]["quad"][0][1] < spaces[0]["quad"][1][1])

    def test_collapsed_ai_rows_are_skipped(self):
        spaces = spaces_from_model_payload(
            {
                "rows": [
                    {
                        "quad": [[10, 10], [100, 20], [90, 50], [0, 40]],
                        "count": 3,
                    },
                    {
                        "quad": [[40, 40], [40, 40], [40, 40], [40, 40]],
                        "count": 4,
                    },
                    {
                        "quad": [[10, 10], [100, 10], [10, 10], [100, 10]],
                        "count": 2,
                    },
                ]
            },
            120,
            80,
            layout="angled",
        )
        self.assertEqual(len(spaces), 3)
        self.assertEqual(spaces[0]["quad"][0], [10, 10])

    def test_unknown_layout_uses_straight_boxes(self):
        spaces = spaces_from_model_payload(
            {
                "rows": [
                    {
                        "quad": [[10, 10], [100, 20], [90, 50], [0, 40]],
                        "count": 3,
                    }
                ]
            },
            120,
            80,
            layout="diagonal",
        )
        self.assertEqual(len(spaces), 3)
        xs = {point[0] for point in spaces[0]["quad"]}
        ys = {point[1] for point in spaces[0]["quad"]}
        self.assertEqual(len(xs), 2)
        self.assertEqual(len(ys), 2)

    def test_straight_layout_flattens_parallelograms(self):
        spaces = spaces_from_model_payload(
            {
                "rows": [
                    {
                        "quad": [[10, 10], [100, 20], [90, 50], [0, 40]],
                        "count": 3,
                    }
                ]
            },
            120,
            80,
            layout="straight",
        )
        self.assertEqual(len(spaces), 3)
        for space in spaces:
            xs = {point[0] for point in space["quad"]}
            ys = {point[1] for point in space["quad"]}
            self.assertEqual(len(xs), 2)
            self.assertEqual(len(ys), 2)

    def test_wide_ai_rows_are_split_to_typical_stall_width(self):
        spaces = spaces_from_model_payload(
            {
                "rows": [
                    {
                        "quad": [[0, 0], [230, 0], [230, 50], [0, 50]],
                        "count": 2,
                    }
                ]
            },
            400,
            200,
        )
        self.assertEqual(len(spaces), 3)
        self.assertTrue(all(70 <= space["w"] <= 90 for space in spaces))

    def test_bare_row_array_is_accepted(self):
        spaces = spaces_from_model_payload(
            [
                {
                    "quad": [[0, 0], [90, 0], [90, 20], [0, 20]],
                    "count": 3,
                }
            ],
            120,
            80,
        )
        self.assertEqual(len(spaces), 3)

    def test_row_payload_is_split_into_stalls(self):
        spaces = spaces_from_model_payload(
            {
                "rows": [
                    {
                        "quad": [[0, 0], [90, 0], [90, 20], [0, 20]],
                        "count": 3,
                    }
                ]
            },
            120,
            80,
        )
        self.assertEqual(len(spaces), 3)
        self.assertEqual([space["w"] for space in spaces], [30, 30, 30])

    def test_corners_outside_the_frame_are_clipped(self):
        spaces = spaces_from_model_payload(
            {
                "rows": [
                    {
                        "quad": [[-4, -2], [84, -2], [84, 22], [-4, 22]],
                        "count": 2,
                    }
                ]
            },
            80,
            40,
        )
        self.assertEqual(len(spaces), 2)
        for space in spaces:
            for x, y in space["quad"]:
                self.assertGreaterEqual(x, 0)
                self.assertGreaterEqual(y, 0)
                self.assertLessEqual(x, 80)
                self.assertLessEqual(y, 40)

    def test_ai_detect_requires_an_api_key(self):
        with RuntimePatch():
            with unittest.mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("GROQ_API_KEY", None)
                with self.assertRaises(ValueError) as error:
                    detect_spaces_with_ai(flat_frame(), api_key="")
        self.assertEqual(str(error.exception), MISSING_KEY_MESSAGE)

    def test_ai_detect_uses_the_model_row_list(self):
        captured = {}

        def fake_groq(_key, body):
            captured["body"] = body
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "rows": [
                                        {
                                            "quad": [[10, 10], [70, 10], [70, 30], [10, 30]],
                                            "count": 2,
                                        }
                                    ]
                                }
                            )
                        }
                    }
                ]
            }

        spaces = detect_spaces_with_ai(flat_frame(80), api_key="gsk_test", requester=fake_groq)
        self.assertEqual(len(spaces), 2)
        self.assertEqual(captured["body"]["response_format"], {"type": "json_object"})
        self.assertTrue(captured["body"]["model"])
        self.assertIn("rectangle", captured["body"]["messages"][0]["content"].lower())

    def test_ai_detect_uses_the_angled_prompt(self):
        captured = {}

        def fake_groq(_key, body):
            captured["body"] = body
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "rows": [
                                        {
                                            "quad": [[10, 10], [70, 18], [66, 36], [6, 28]],
                                            "count": 2,
                                        }
                                    ]
                                }
                            )
                        }
                    }
                ]
            }

        spaces = detect_spaces_with_ai(
            flat_frame(80),
            api_key="gsk_test",
            requester=fake_groq,
            layout="angled",
        )
        self.assertEqual(len(spaces), 2)
        prompt = captured["body"]["messages"][0]["content"].lower()
        self.assertIn("parallelogram", prompt)
        self.assertNotIn("axis-aligned rectangles, not parallelograms", prompt)
        self.assertEqual(spaces[0]["quad"][0], [10, 10])
        self.assertEqual(spaces[-1]["quad"][1], [70, 18])

    def test_angled_examples_are_sent_as_stall_outlines(self):
        captured = {}
        examples = [
            [[8, 8], [28, 10], [26, 30], [6, 28]],
            [[28, 10], [48, 12], [46, 32], [26, 30]],
        ]
        shifted = [[9, 9], [29, 11], [27, 31], [7, 29]]
        extra = [[70, 40], [96, 44], [92, 70], [66, 66]]

        def fake_groq(_key, body):
            captured["body"] = body
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {"stalls": [{"quad": shifted}, {"quad": extra}]}
                            )
                        }
                    }
                ]
            }

        spaces = detect_spaces_with_ai(
            flat_frame(160),
            api_key="gsk_test",
            requester=fake_groq,
            layout="angled",
            examples=examples,
        )
        user = captured["body"]["messages"][1]["content"][0]["text"]
        self.assertIn("Stall 1 corners: %s" % json.dumps(examples[0]), user)
        self.assertIn('"stalls"', user)
        self.assertIn("parallelogram", captured["body"]["messages"][0]["content"].lower())
        image_url = captured["body"]["messages"][1]["content"][1]["image_url"]["url"]
        encoded = base64.b64decode(image_url.split(",", 1)[1])
        drawn = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR)
        self.assertGreater(int(drawn[:, :, 2].max()), 200)
        self.assertEqual(len(spaces), 3)
        self.assertEqual(spaces[0]["quad"], examples[0])
        self.assertEqual(spaces[1]["quad"], examples[1])
        self.assertEqual(spaces[2]["quad"][0], [70, 40])

    def test_angled_examples_require_two_stalls_and_more_results(self):
        def fake_groq(_key, body):
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "stalls": [
                                        {"quad": [[8, 8], [28, 10], [26, 30], [6, 28]]},
                                        {"quad": [[28, 10], [48, 12], [46, 32], [26, 30]]},
                                    ]
                                }
                            )
                        }
                    }
                ]
            }

        examples = [
            [[8, 8], [28, 10], [26, 30], [6, 28]],
            [[28, 10], [48, 12], [46, 32], [26, 30]],
        ]
        with self.assertRaises(ValueError) as missing:
            detect_spaces_with_ai(
                flat_frame(160),
                api_key="gsk_test",
                requester=fake_groq,
                layout="angled",
                examples=[examples[0]],
            )
        self.assertIn("two neighboring", str(missing.exception))
        with self.assertRaises(ValueError) as only_examples:
            detect_spaces_with_ai(
                flat_frame(160),
                api_key="gsk_test",
                requester=fake_groq,
                layout="angled",
                examples=examples,
            )
        self.assertIn("more stalls", str(only_examples.exception))


class ServerTests(unittest.TestCase):
    def test_image_snapshot_and_preview_api(self):
        with RuntimePatch():
            image = flat_frame()
            image_path = os.path.join(config.DATA_DIR, "lot.png")
            self.assertTrue(cv2.imwrite(image_path, image))
            save_test_spaces([{"id": 1, "x": 8, "y": 8, "w": 24, "h": 24}], 80, 80)

            state = server.apply_input(image_path, replay=True)
            self.assertEqual(state["processing_state"], "snapshot")
            self.assertEqual(state["source_type"], "image")
            self.assertFalse(state["replay"])
            self.assertFalse(state["detector_running"])

            with open(config.STATUS_PATH, "r", encoding="utf-8") as file:
                status = json.load(file)
            self.assertEqual(status["processing_state"], "snapshot")
            self.assertEqual(status["spaces"][0]["status"], AVAILABLE)
            self.assertEqual(status["available"], 1)
            self.assertEqual(status["unknown"], 0)
            self.assertTrue(os.path.exists(config.SPACES_PATH))

            httpd = server.create_server("127.0.0.1", 0)
            port = httpd.server_address[1]
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            try:
                preview_status, preview = request(
                    port,
                    "POST",
                    "/api/preview",
                    {
                        "rows": [[0, 0, 60, 20], [0, 30, 20, 40]],
                        "counts": [3, 2],
                        "image_width": 80,
                        "image_height": 80,
                    },
                )
                bad_status, bad = request(
                    port,
                    "POST",
                    "/api/preview",
                    {"rows": [[0, 0, 20, 20]], "counts": [0], "image_width": 80, "image_height": 80},
                )
                broken_status, broken = request_raw(port, "POST", "/api/spaces", b"{")
                duplicate_status, duplicate = request(
                    port,
                    "POST",
                    "/api/spaces",
                    {
                        "spaces": [
                            {"id": 1, "x": 0, "y": 0, "w": 10, "h": 10},
                            {"id": 1, "x": 12, "y": 0, "w": 10, "h": 10},
                        ],
                        "reference_width": 80,
                        "reference_height": 80,
                        "default_threshold": 0.08,
                    },
                )
                outside_status, outside = request(
                    port,
                    "POST",
                    "/api/spaces",
                    {
                        "spaces": [{"id": 1, "x": 70, "y": 0, "w": 20, "h": 10}],
                        "reference_width": 80,
                        "reference_height": 80,
                        "default_threshold": 0.08,
                    },
                )
            finally:
                httpd.shutdown()
                httpd.server_close()

            self.assertEqual(preview_status, 200)
            self.assertEqual(preview["count"], 5)
            self.assertEqual(bad_status, 400)
            self.assertIn("positive", bad["error"])
            self.assertEqual(broken_status, 400)
            self.assertEqual(duplicate_status, 400)
            self.assertIn("Duplicate", duplicate["error"])
            self.assertEqual(outside_status, 400)
            self.assertIn("outside", outside["error"])
            self.assertTrue(os.path.exists(config.SPACES_PATH))

            server.shutdown(None)
            self.assertTrue(os.path.exists(config.SPACES_PATH))

    def test_ai_detect_api_returns_model_spaces(self):
        with RuntimePatch():
            image_path = os.path.join(config.DATA_DIR, "lot.png")
            self.assertTrue(cv2.imwrite(image_path, flat_frame(80)))
            server.apply_input(image_path, replay=False, start_processing=False)

            httpd = server.create_server("127.0.0.1", 0)
            port = httpd.server_address[1]
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            try:
                missing_status, missing = request(port, "POST", "/api/ai-detect", {})
                captured = {"calls": []}

                def fake_ai(frame, api_key=None, layout="straight", examples=None):
                    captured["layout"] = layout
                    captured["api_key"] = api_key
                    captured["calls"].append(examples)
                    return [
                        {
                            "id": 1,
                            "x": 8,
                            "y": 8,
                            "w": 20,
                            "h": 16,
                            "quad": [[8, 8], [28, 8], [28, 24], [8, 24]],
                        }
                    ]

                with unittest.mock.patch(
                    "parkline.server.detect_spaces_with_ai",
                    side_effect=fake_ai,
                ):
                    ok_status, payload = request(
                        port,
                        "POST",
                        "/api/ai-detect",
                        {"api_key": "gsk_test", "layout": "angled"},
                    )
                    examples = [
                        [[8, 8], [28, 8], [28, 24], [8, 24]],
                        [[28, 8], [48, 8], [48, 24], [28, 24]],
                    ]
                    seed_status, _seed_payload = request(
                        port,
                        "POST",
                        "/api/ai-detect",
                        {
                            "api_key": "gsk_test",
                            "layout": "angled",
                            "examples": examples,
                        },
                    )
            finally:
                httpd.shutdown()
                httpd.server_close()

            self.assertEqual(missing_status, 400)
            self.assertIn("Groq", missing["error"])
            self.assertEqual(ok_status, 200)
            self.assertEqual(payload["count"], 1)
            self.assertTrue(payload["has_ai_key"])
            self.assertEqual(payload["lot_layout"], "angled")
            self.assertEqual(captured["layout"], "angled")
            self.assertIsNone(captured["calls"][0])
            self.assertEqual(seed_status, 200)
            self.assertEqual(captured["calls"][1], examples)
            self.assertEqual(config.load_settings()["groq_api_key"], "gsk_test")
            self.assertEqual(config.load_settings()["lot_layout"], "angled")
            server.shutdown(None)

    def test_settings_survive_a_reload(self):
        with RuntimePatch():
            image = flat_frame()
            image_path = os.path.join(config.DATA_DIR, "lot.png")
            cv2.imwrite(image_path, image)
            server.apply_input(image_path, replay=False, edge_threshold=0.2, stable_frames=4)
            loaded = config.load_settings()
            self.assertEqual(loaded["input_path"], os.path.abspath(image_path))
            self.assertEqual(loaded["edge_threshold"], 0.2)
            self.assertEqual(loaded["stable_frames"], 4)
            self.assertFalse(loaded["replay"])

    def test_a_new_input_clears_the_previous_stalls(self):
        with RuntimePatch():
            first = os.path.join(config.DATA_DIR, "first.png")
            second = os.path.join(config.DATA_DIR, "second.png")
            self.assertTrue(cv2.imwrite(first, flat_frame()))
            self.assertTrue(cv2.imwrite(second, flat_frame()))
            save_test_spaces([{"id": 1, "x": 8, "y": 8, "w": 24, "h": 24}], 80, 80)

            first_state = server.apply_input(first)
            self.assertEqual(first_state["processing_state"], "snapshot")
            self.assertTrue(first_state["has_spaces"])

            missing = server.apply_input(os.path.join(config.DATA_DIR, "missing.jpg"))
            self.assertEqual(missing["processing_state"], "error")
            self.assertTrue(os.path.exists(config.SPACES_PATH))

            restored = server.apply_input(first)
            self.assertTrue(restored["has_spaces"])
            self.assertEqual(restored["processing_state"], "snapshot")

            second_state = server.apply_input(second)
            self.assertEqual(second_state["input_path"], os.path.abspath(second))
            self.assertFalse(second_state["has_spaces"])
            self.assertEqual(second_state["space_count"], 0)
            self.assertEqual(second_state["processing_state"], "idle")
            self.assertTrue(second_state["has_frame"])
            self.assertFalse(os.path.exists(config.SPACES_PATH))
            self.assertFalse(os.path.exists(config.STATUS_PATH))
            self.assertFalse(os.path.exists(config.LIVE_PATH))

    def test_auto_detect_reloads_stalls_saved_for_that_file(self):
        with RuntimePatch():
            first = os.path.join(config.DATA_DIR, "first.png")
            second = os.path.join(config.DATA_DIR, "second.png")
            self.assertTrue(cv2.imwrite(first, flat_frame()))
            self.assertTrue(cv2.imwrite(second, flat_frame()))
            server.apply_input(first, start_processing=False)

            httpd = server.create_server("127.0.0.1", 0)
            port = httpd.server_address[1]
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            try:
                drawn_status, drawn = request(
                    port,
                    "POST",
                    "/api/preview",
                    {
                        "rows": [[0, 0, 40, 20]],
                        "counts": [2],
                        "image_width": 80,
                        "image_height": 80,
                    },
                )
                final_status, final = request(
                    port,
                    "POST",
                    "/api/spaces",
                    {
                        "spaces": [
                            {"id": 1, "x": 4, "y": 4, "w": 20, "h": 16},
                            {"id": 2, "x": 28, "y": 4, "w": 20, "h": 16},
                        ],
                        "reference_width": 80,
                        "reference_height": 80,
                        "default_threshold": 0.08,
                    },
                )
                server.apply_input(second, start_processing=False)
                away = server.current_state()

                def scan_second(frame, layout="straight"):
                    return [(2, 2, 12, 12)]

                with unittest.mock.patch(
                    "parkline.server.auto_detect_spaces",
                    side_effect=scan_second,
                ):
                    other_status, other = request(port, "POST", "/api/autodetect", {})

                server.apply_input(first, start_processing=False)
                back = server.current_state()

                def fail_detect(frame, layout="straight"):
                    raise AssertionError("saved stalls should reload without scanning")

                with unittest.mock.patch(
                    "parkline.server.auto_detect_spaces",
                    side_effect=fail_detect,
                ):
                    status, payload = request(
                        port,
                        "POST",
                        "/api/autodetect",
                        {"layout": "straight"},
                    )

                server.reset_spaces()

                def fail_again(frame, layout="straight"):
                    raise AssertionError("reset must keep the saved stall file")

                with unittest.mock.patch(
                    "parkline.server.auto_detect_spaces",
                    side_effect=fail_again,
                ):
                    fresh_status, fresh = request(port, "POST", "/api/autodetect", {})
            finally:
                httpd.shutdown()
                httpd.server_close()

            self.assertEqual(drawn_status, 200)
            self.assertEqual(drawn["count"], 2)
            self.assertEqual(final_status, 200)
            self.assertTrue(final["saved"])
            self.assertFalse(away["has_spaces"])
            self.assertFalse(away["has_remembered_stalls"])
            self.assertEqual(other_status, 200)
            self.assertFalse(other["remembered"])
            self.assertEqual(other["spaces"][0]["x"], 2)
            self.assertFalse(back["has_spaces"])
            self.assertTrue(back["has_remembered_stalls"])
            self.assertEqual(status, 200)
            self.assertTrue(payload["remembered"])
            self.assertEqual([space["id"] for space in payload["spaces"]], [1, 2])
            self.assertEqual(payload["spaces"][0]["x"], 4)
            self.assertEqual(fresh_status, 200)
            self.assertTrue(fresh["remembered"])
            self.assertEqual([space["id"] for space in fresh["spaces"]], [1, 2])
            self.assertEqual(fresh["spaces"][0]["x"], 4)
            self.assertTrue(server.current_state()["has_remembered_stalls"])

    def test_image_replay_is_not_stored_as_replay(self):
        with RuntimePatch():
            image_path = os.path.join(config.DATA_DIR, "lot.png")
            self.assertTrue(cv2.imwrite(image_path, flat_frame()))
            state = server.apply_input(image_path, replay=True)
            self.assertEqual(state["source_type"], "image")
            self.assertEqual(state["processing_state"], "idle")
            self.assertFalse(config.load_settings()["replay"])

    def test_configuration_writes_require_this_computer(self):
        self.assertTrue(server.is_local_client("127.0.0.1"))
        self.assertTrue(server.is_local_client("::1"))
        self.assertFalse(server.is_local_client("8.8.8.8"))
        self.assertFalse(server.is_local_client("192.168.1.20"))

    def test_frame_preview_does_not_change_the_selected_input(self):
        with RuntimePatch():
            image_path = os.path.join(config.DATA_DIR, "preview.png")
            self.assertTrue(cv2.imwrite(image_path, checker_frame()))
            before = server.session.input_path
            httpd = server.create_server("127.0.0.1", 0)
            port = httpd.server_address[1]
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            try:
                from urllib.parse import quote

                status, body, content_type = request_bytes(
                    port,
                    "GET",
                    "/api/frame-preview?path=" + quote(image_path),
                )
                missing_status, missing_body, _missing_type = request_bytes(
                    port,
                    "GET",
                    "/api/frame-preview?path=" + quote(image_path + ".missing"),
                )
            finally:
                httpd.shutdown()
                httpd.server_close()

            self.assertEqual(status, 200)
            self.assertIn("image/jpeg", content_type)
            self.assertEqual(body[:2], b"\xff\xd8")
            decoded = cv2.imdecode(np.frombuffer(body, dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertIsNotNone(decoded)
            self.assertEqual(tuple(decoded.shape[:2]), (80, 80))
            self.assertEqual(server.session.input_path, before)
            self.assertFalse(os.path.exists(config.FRAME_PATH))
            self.assertEqual(missing_status, 404)
            missing = json.loads(missing_body.decode("utf-8"))
            self.assertIn("not found", missing["error"].lower())

    def test_tune_updates_occupancy_while_monitoring_stays_up(self):
        with RuntimePatch():
            image = checker_frame()
            image_path = os.path.join(config.DATA_DIR, "lot.png")
            self.assertTrue(cv2.imwrite(image_path, image))
            space = {"id": 1, "x": 20, "y": 20, "w": 40, "h": 40}
            save_test_spaces([space], 80, 80, threshold=1.0)
            state = server.apply_input(image_path, edge_threshold=1.0, stable_frames=4)
            self.assertEqual(state["processing_state"], "snapshot")

            httpd = server.create_server("127.0.0.1", 0)
            port = httpd.server_address[1]
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            try:
                tuned_status, tuned = request(
                    port,
                    "POST",
                    "/api/tune",
                    {"edge_threshold": 0.0, "stable_frames": 2},
                )
                override_status, override = request(
                    port,
                    "POST",
                    "/api/tune",
                    {
                        "edge_threshold": 0.0,
                        "stable_frames": 2,
                        "space_id": 1,
                        "space_threshold": 1,
                    },
                )
                cleared_status, cleared = request(
                    port,
                    "POST",
                    "/api/tune",
                    {
                        "edge_threshold": 0.0,
                        "stable_frames": 2,
                        "space_id": 1,
                        "space_threshold": None,
                    },
                )
            finally:
                httpd.shutdown()
                httpd.server_close()

            self.assertEqual(tuned_status, 200)
            self.assertEqual(tuned["processing_state"], "snapshot")
            self.assertFalse(tuned["detector_running"])
            self.assertEqual(tuned["edge_threshold"], 0.0)
            self.assertEqual(tuned["stable_frames"], 2)
            self.assertEqual(tuned["status"]["spaces"][0]["status"], OCCUPIED)
            self.assertEqual(override_status, 200)
            self.assertEqual(override["status"]["spaces"][0]["status"], AVAILABLE)
            self.assertEqual(cleared_status, 200)
            self.assertEqual(cleared["status"]["spaces"][0]["status"], OCCUPIED)
            self.assertEqual(cleared["processing_state"], "snapshot")
            stored = load_space_document(config.SPACES_PATH)
            self.assertNotIn("threshold", stored["spaces"][0])
            self.assertEqual(stored["default_threshold"], 0.0)

            video_path = write_video(
                os.path.join(config.DATA_DIR, "lot.avi"),
                [image.copy() for _ in range(40)],
            )
            server.apply_input(video_path, replay=True, edge_threshold=0.0, stable_frames=2)
            save_test_spaces([space], 80, 80, threshold=0.0)
            server.restart_processing()
            self.assertTrue(server.detector_is_running())
            held = server.apply_tune(edge_threshold=1.0, stable_frames=2)
            self.assertTrue(server.detector_is_running())
            self.assertEqual(held["processing_state"], "running")
            self.assertEqual(held["status"]["spaces"][0]["status"], AVAILABLE)
            server.stop_detector()


def request(port, method, path, body):
    return request_raw(port, method, path, json.dumps(body).encode("utf-8"))


def request_bytes(port, method, path):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as response:
            return response.status, response.read(), response.headers.get("Content-Type", "")
    except urllib.error.HTTPError as error:
        return error.code, error.read(), error.headers.get("Content-Type", "")


def request_raw(port, method, path, raw):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=raw,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        payload = error.read().decode("utf-8")
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            parsed = {"error": payload}
        return error.code, parsed


if __name__ == "__main__":
    unittest.main()
