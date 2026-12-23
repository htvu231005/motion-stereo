"""Test image identity and coordinate contracts across Python AI and native geometry."""

import json
import subprocess

import cv2
import numpy as np
import pytest

from motion_stereo.tools.run_motion_stereo import (
    PROJECT,
    image_fingerprint,
    load_capture,
    load_config,
    save_ai_outputs,
)


@pytest.fixture
def capture(tmp_path):
    camera = {
        "image_width": 640,
        "image_height": 480,
        "camera_matrix": {
            "type_id": "opencv-matrix",
            "rows": 3,
            "cols": 3,
            "dt": "d",
            "data": [604.0, 0.0, 311.0, 0.0, 560.0, 210.0, 0.0, 0.0, 1.0],
        },
        "distortion_coefficients": {
            "type_id": "opencv-matrix",
            "rows": 1,
            "cols": 5,
            "dt": "d",
            "data": [0.0] * 5,
        },
        "already_undistorted": 1,
        "status": "test_fixture",
    }
    (tmp_path / "undistorted_camera.json").write_text(json.dumps(camera))
    for index, color in ((1, (10, 20, 30)), (2, (30, 20, 10))):
        assert cv2.imwrite(
            str(tmp_path / f"undistorted_{index:04d}.png"),
            np.full((480, 640, 3), color, dtype=np.uint8),
        )
    return tmp_path


def test_capture_preserves_effective_camera_and_clean_pixels(capture):
    pair = load_capture(capture, (1, 2))
    np.testing.assert_array_equal(pair.reference[0, 0], [10, 20, 30])
    np.testing.assert_array_equal(pair.current[0, 0], [30, 20, 10])
    assert pair.camera_matrix[0, 0] == 604
    assert pair.calibration_status == "test_fixture"


@pytest.mark.parametrize("indices", [(1, 1), (0, 1), (-1, 2)])
def test_capture_rejects_invalid_pair_indices(capture, indices):
    with pytest.raises(ValueError, match="different positive"):
        load_capture(capture, indices)


def test_capture_accepts_explicit_filenames(capture):
    for name, color in (("stereo1.png", (15, 25, 35)), ("stereo2.png", (45, 55, 65))):
        assert cv2.imwrite(
            str(capture / name), np.full((480, 640, 3), color, dtype=np.uint8)
        )
    pair = load_capture(capture, (1, 2), ("stereo1.png", "stereo2.png"))
    np.testing.assert_array_equal(pair.reference[0, 0], [15, 25, 35])
    np.testing.assert_array_equal(pair.current[0, 0], [45, 55, 65])


@pytest.mark.parametrize(
    "names",
    [
        ("stereo1.png", "stereo1.png"),
        ("../stereo1.png", "stereo2.png"),
        ("", "stereo2.png"),
    ],
)
def test_capture_rejects_invalid_explicit_filenames(capture, names):
    with pytest.raises(ValueError):
        load_capture(capture, (1, 2), names)


@pytest.mark.parametrize(
    "field,value", [("already_undistorted", 0), ("image_width", 1280)]
)
def test_capture_rejects_wrong_coordinate_metadata(capture, field, value):
    path = capture / "undistorted_camera.json"
    metadata = json.loads(path.read_text())
    metadata[field] = value
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError):
        load_capture(capture, (1, 2))


def test_capture_rejects_nonzero_corrected_distortion(capture):
    path = capture / "undistorted_camera.json"
    metadata = json.loads(path.read_text())
    metadata["distortion_coefficients"]["data"][0] = 0.1
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="zero distortion"):
        load_capture(capture, (1, 2))


def test_fingerprint_changes_with_one_pixel_and_image_order():
    original = np.zeros((2, 3, 3), np.uint8)
    changed = original.copy()
    changed[1, 2, 0] = 1
    assert image_fingerprint(original) != image_fingerprint(changed)
    assert image_fingerprint(original) != image_fingerprint(original.reshape(3, 2, 3))
    assert image_fingerprint(original).startswith("3x2:bgr8:fnv1a64:")


@pytest.mark.parametrize("value", [0, 5000])
def test_config_rejects_invalid_feature_count(tmp_path, value):
    config = json.loads(
        (PROJECT / "motion_stereo/configs/motion_stereo.json").read_text()
    )
    config["max_keypoints"] = value
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="max_keypoints"):
        load_config(path)


def test_ai_serialization_keeps_subpixel_coordinates_and_original_images(
    capture, tmp_path
):
    pair = load_capture(capture, (1, 2))
    original = pair.current.copy()
    result = {
        "features": [{"keypoints": np.array([[20.25, 30.75]])}] * 2,
        "matches": [
            {"reference_uv": [20.25, 30.75], "current_uv": [17.5, 31.125], "score": 0.8}
        ],
    }
    output = tmp_path / "ai"
    output.mkdir()
    path = save_ai_outputs(pair, result, output)
    stored = json.loads(path.read_text())
    assert stored["matches"][0]["current_uv"] == [17.5, 31.125]
    assert stored["current_fingerprint"] == image_fingerprint(original)
    np.testing.assert_array_equal(pair.current, original)
    preview = cv2.imread(str(output / "matches.png"))
    assert preview.shape == (524, 1280, 3)


@pytest.mark.parametrize(
    "fault", ["none", "swapped_images", "wrong_origin", "outside_pixel"]
)
def test_native_match_contract(capture, tmp_path, fault):
    pair = load_capture(capture, (1, 2))
    correspondences = {
        "schema_version": 1,
        "matcher": "superpoint_lightglue",
        "keypoint_origin": "opencv_pixel_center",
        "reference_fingerprint": image_fingerprint(pair.reference),
        "current_fingerprint": image_fingerprint(pair.current),
        "matches": [],
    }
    if fault == "swapped_images":
        correspondences["reference_fingerprint"] = image_fingerprint(pair.current)
    elif fault == "wrong_origin":
        correspondences["keypoint_origin"] = "corner"
    elif fault == "outside_pixel":
        correspondences["matches"] = [
            {"reference_uv": [800, 30], "current_uv": [20, 30], "score": 0.8}
        ]
    matches_path = tmp_path / "matches.json"
    matches_path.write_text(json.dumps(correspondences))
    executable = PROJECT / "build/step2_motion/Release/step2_motion_stereo.exe"
    assert executable.is_file(), (
        "Build the prepared native executable before testing its interface."
    )
    output = tmp_path / "native"
    run = subprocess.run(
        [
            str(executable),
            "--reference",
            str(pair.reference_path),
            "--current",
            str(pair.current_path),
            "--calibration",
            str(pair.calibration_path),
            "--matches",
            str(matches_path),
            "--baseline-m",
            "0.1",
            "--output",
            str(output),
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    if fault == "none":
        assert run.returncode == 2, run.stderr
        report = json.loads((output / "motion_stereo.json").read_text())
        assert report["matcher"] == "superpoint_lightglue"
        assert report["status"] == "insufficient_matches"
    else:
        assert run.returncode == 1
        assert not output.exists()
