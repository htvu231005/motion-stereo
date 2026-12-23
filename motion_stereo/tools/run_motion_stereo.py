"""Run local SuperPoint/LightGlue, then native geometry and depth correction.

Use two clean undistorted Pcam snapshots and a ruler-measured camera baseline.
The AI runs in PyTorch; the existing C++ executable owns all metric geometry.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class CapturePair:
    reference_path: Path
    current_path: Path
    calibration_path: Path
    reference: np.ndarray
    current: np.ndarray
    camera_matrix: np.ndarray
    calibration_status: str


def project_path(value: str) -> Path:
    """Resolve config and CLI paths relative to this project, independent of cwd."""
    path = Path(value)
    return (path if path.is_absolute() else PROJECT / path).resolve()


def sha256(path: Path) -> str:
    """Record exact source files/checkpoints in the experiment provenance."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def is_under(path: Path, folder: Path) -> bool:
    return folder.resolve() in (path.resolve(), *path.resolve().parents)


def zip_equal(*sequences):
    if any(len(sequence) != len(sequences[0]) for sequence in sequences):
        raise ValueError("Expected equal-length sequences.")
    return zip(*sequences)


def checkpoint_cache(folder: Path, filename: str, alias: str, expected: str) -> Path:
    source = folder / filename
    if sha256(source) != expected:
        raise RuntimeError(f"Checkpoint checksum mismatch: {source}")
    cached = folder / "torch_hub/checkpoints" / alias
    cached.parent.mkdir(parents=True, exist_ok=True)
    if not cached.exists():
        shutil.copy2(source, cached)
    if sha256(cached) != expected:
        raise RuntimeError(f"Hub cache checksum mismatch: {cached}")
    return cached


def installed_version(package: str):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def image_fingerprint(image: np.ndarray) -> str:
    """Match C++ FNV-1a over decoded BGR bytes; this is not a security signature."""
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a uint8 BGR image for the fingerprint.")
    value = 14695981039346656037
    for byte in image.tobytes():
        value = ((value ^ byte) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    height, width = image.shape[:2]
    return f"{width}x{height}:bgr8:fnv1a64:{value:016x}"


def load_config(path: Path) -> dict:
    """Validate the small set of runtime settings used by this photo experiment."""
    config = json.loads(path.read_text(encoding="utf-8"))
    for name in (
        "weights_directory",
        "native_binary",
        "depth_model",
        "output_directory",
    ):
        config[name] = project_path(config[name])
    if not 16 <= config["max_keypoints"] <= 4096:
        raise ValueError("max_keypoints must be between 16 and 4096.")
    if (
        not math.isfinite(config["match_threshold"])
        or not 0 < config["match_threshold"] < 1
    ):
        raise ValueError("match_threshold must be finite and between 0 and 1.")
    if config["torch_threads"] < 1 or config["device"] not in ("cpu", "cuda"):
        raise ValueError("Use positive torch_threads and device cpu/cuda.")
    return config


def read_corrected_calibration(calibration_path: Path) -> tuple[dict, np.ndarray]:
    """Check the effective K saved with the undistorted 640x480 image."""
    metadata = json.loads(calibration_path.read_text(encoding="utf-8"))
    if metadata.get("already_undistorted") != 1:
        raise ValueError("Capture metadata must identify already-undistorted images.")
    camera = np.asarray(metadata["camera_matrix"]["data"], dtype=np.float64).reshape(
        3, 3
    )
    distortion = np.asarray(metadata["distortion_coefficients"]["data"])
    if not np.isfinite(camera).all() or camera[0, 0] <= 0 or camera[1, 1] <= 0:
        raise ValueError("Invalid camera intrinsics.")
    if (
        not np.array_equal(camera[2], [0, 0, 1])
        or camera[0, 1] != 0
        or camera[1, 0] != 0
    ):
        raise ValueError("Expected a pinhole camera matrix.")
    if not np.isfinite(distortion).all() or np.any(distortion != 0):
        raise ValueError("Corrected-image metadata must have zero distortion.")
    if (metadata["image_width"], metadata["image_height"]) != (640, 480):
        raise ValueError("The existing Depth Anything export requires 640x480 images.")
    return metadata, camera


def read_corrected_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.shape != (480, 640, 3):
        raise ValueError(f"Missing or incompatible clean snapshot: {path}")
    return image


def load_capture(
    directory: Path,
    indices: tuple[int, int],
    names: tuple[str | None, str | None] = (None, None),
) -> CapturePair:
    """Accept only the corrected coordinate system saved by the capture viewer."""
    if names == (None, None) and (indices[0] == indices[1] or min(indices) < 1):
        raise ValueError("Select two different positive snapshot indices.")
    filenames: list[str] = []
    for index, name in zip_equal(indices, names):
        if name is None:
            if index < 1:
                raise ValueError("Select two different positive snapshot indices.")
            filenames.append(f"undistorted_{index:04d}.png")
        else:
            if not name or Path(name).name != name or name in (".", ".."):
                raise ValueError(
                    "Snapshot filename must stay inside the capture directory."
                )
            filenames.append(name)
    if filenames[0] == filenames[1]:
        raise ValueError("Select two different snapshot images.")
    calibration_path = directory / "undistorted_camera.json"
    metadata, camera = read_corrected_calibration(calibration_path)
    paths = [directory / filename for filename in filenames]
    images = [read_corrected_image(path) for path in paths]
    return CapturePair(
        *paths, calibration_path, *images, camera, metadata.get("status", "unspecified")
    )


def prepare_models(config: dict) -> tuple:
    """Load official model code with verified local weights and a workspace-only hub cache."""
    import lightglue
    import torch
    from lightglue import LightGlue, SuperPoint

    vendor = PROJECT / "motion_stereo/third_party/LightGlue"
    if not is_under(Path(lightglue.__file__), vendor):
        raise RuntimeError(
            "Install the pinned LightGlue source from motion_stereo/third_party/LightGlue in .venv."
        )
    folder = config["weights_directory"]
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    aliases = {
        "superpoint_v1.pth": "superpoint_v1.pth",
        "superpoint_lightglue.pth": "superpoint_lightglue_v0-1_arxiv.pth",
    }
    records = {record["file"]: record for record in manifest["files"]}
    for filename, alias in aliases.items():
        checkpoint_cache(folder, filename, alias, records[filename]["sha256"])
    torch.hub.set_dir(str(folder / "torch_hub"))
    torch.set_num_threads(config["torch_threads"])
    if config["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this environment.")
    extractor = SuperPoint(
        max_num_keypoints=config["max_keypoints"], origin="center"
    ).eval()
    matcher = LightGlue(
        features="superpoint", flash=False, filter_threshold=config["match_threshold"]
    ).eval()
    extractor, matcher = extractor.to(config["device"]), matcher.to(config["device"])
    provenance = {
        "source": json.loads((folder / "source.json").read_text(encoding="utf-8")),
        "weights": {name: records[name]["sha256"] for name in aliases},
        "versions": {
            name: installed_version(name)
            for name in ("torch", "torchvision", "lightglue", "kornia", "kornia-rs")
        },
        "device": config["device"],
        "max_keypoints": config["max_keypoints"],
        "match_threshold": config["match_threshold"],
        "resize": "none; original corrected pixel coordinates",
    }
    return extractor, matcher, provenance


def verify_native(config: dict) -> None:
    """Check the actual binary supports the correspondence interface before inference."""
    if not config["depth_model"].is_file():
        raise FileNotFoundError(config["depth_model"])
    check = subprocess.run(
        [str(config["native_binary"]), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    if check.returncode != 0 or "--matches" not in check.stdout:
        raise RuntimeError(
            "Native binary is missing/incompatible. Rebuild build/step2_motion first."
        )


def infer_correspondences(pair: CapturePair, models: tuple, config: dict) -> dict:
    """Return AI outputs on original corrected pixels; no depth prediction is used here."""
    import torch

    extractor, matcher, _ = models
    tensors = []
    for image in (pair.reference, pair.current):
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        tensor = (
            torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float()
            / 255.0
        )
        tensors.append(tensor.to(config["device"]))
    started = time.perf_counter()
    with torch.inference_mode():
        first = extractor.extract(tensors[0], resize=None)
        second = extractor.extract(tensors[1], resize=None)
        prediction = matcher({"image0": first, "image1": second})
    if config["device"] == "cuda":
        torch.cuda.synchronize()
    indices = prediction["matches"][0].detach().cpu().numpy()
    scores = prediction["scores"][0].detach().cpu().numpy()
    features = []
    for feature in (first, second):
        features.append(
            {
                name: feature[name][0].detach().cpu().numpy()
                for name in ("keypoints", "keypoint_scores", "descriptors")
            }
        )
    matches = []
    for (a, b), score in zip_equal(indices, scores):
        matches.append(
            {
                "reference_uv": features[0]["keypoints"][a].astype(float).tolist(),
                "current_uv": features[1]["keypoints"][b].astype(float).tolist(),
                "score": float(score),
            }
        )
    return {
        "features": features,
        "matches": matches,
        "inference_seconds": time.perf_counter() - started,
    }


def write_json(path: Path, value: dict) -> None:
    """Refuse accidental overwrites and non-finite JSON numbers."""
    with path.open("x", encoding="utf-8") as output:
        json.dump(value, output, indent=2, allow_nan=False)


def write_match_report(pair: CapturePair, matches: list, output: Path,
                       matcher: str = "superpoint_lightglue") -> Path:
    """Save candidate correspondences for native geometry without writing previews."""
    matches_path = output / "matches.json"
    write_json(
        matches_path,
        {
            "schema_version": 1,
            "matcher": matcher,
            "keypoint_origin": "opencv_pixel_center",
            "reference_image": str(pair.reference_path),
            "current_image": str(pair.current_path),
            "calibration_sha256": sha256(pair.calibration_path),
            "reference_sha256": sha256(pair.reference_path),
            "current_sha256": sha256(pair.current_path),
            "reference_fingerprint": image_fingerprint(pair.reference),
            "current_fingerprint": image_fingerprint(pair.current),
            "matches": matches,
        },
    )
    return matches_path


def save_ai_outputs(pair: CapturePair, inference: dict, output: Path) -> Path:
    """Persist model outputs and image identity before handing correspondences to C++."""
    for name, features in zip_equal(
        ("reference", "current"), inference["features"]
    ):
        np.savez_compressed(output / f"superpoint_{name}.npz", **features)
    matches_path = write_match_report(pair, inference["matches"], output)
    preview = cv2.hconcat((pair.reference, pair.current))
    preview = cv2.copyMakeBorder(
        preview, 44, 0, 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20)
    )
    matches = inference["matches"]
    stride = max(1, math.ceil(len(matches) / 60))
    for match in matches[::stride]:
        a = tuple(np.rint(match["reference_uv"]).astype(int) + [0, 44])
        b = tuple(np.rint(match["current_uv"]).astype(int) + [640, 44])
        cv2.line(preview, a, b, (0, 180, 0), 1, cv2.LINE_AA)
        cv2.circle(preview, a, 3, (0, 255, 255), -1)
        cv2.circle(preview, b, 3, (0, 255, 255), -1)
    title = f"SuperPoint + LightGlue | {len(matches)} candidate matches | geometry not checked here"
    cv2.putText(
        preview,
        title,
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.57,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    if not cv2.imwrite(str(output / "matches.png"), preview):
        raise OSError("Could not save AI match preview.")
    return matches_path


def run_native(pair: CapturePair, paths: dict, baseline_m: float) -> tuple:
    """Let the native engine own metric geometry, anchor validation and depth scaling."""
    config = paths["config"]
    command = [
        str(config["native_binary"]),
        "--reference",
        str(pair.reference_path),
        "--current",
        str(pair.current_path),
        "--calibration",
        str(pair.calibration_path),
        "--baseline-m",
        str(baseline_m),
        "--matches",
        str(paths["matches"]),
        "--depth-model",
        str(config["depth_model"]),
        "--output",
        str(paths["output"] / "native"),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    (paths["output"] / "native_stdout.txt").write_text(
        completed.stdout, encoding="utf-8"
    )
    (paths["output"] / "native_stderr.txt").write_text(
        completed.stderr, encoding="utf-8"
    )
    if completed.returncode not in (0, 2):
        raise RuntimeError(f"Native processing failed: {completed.stderr.strip()}")
    report = json.loads(
        (paths["output"] / "native/motion_stereo.json").read_text(encoding="utf-8")
    )
    for kind in ("raw", "corrected"):
        source = paths["output"] / f"native/depth_{kind}_m.yml.gz"
        if source.exists():
            storage = cv2.FileStorage(str(source), cv2.FILE_STORAGE_READ)
            depth = storage.getNode("depth_m").mat()
            storage.release()
            if depth is None or depth.dtype != np.float32 or depth.shape != (480, 640):
                raise ValueError("Native depth output has an incompatible format.")
            np.save(paths["output"] / f"depth_{kind}_m.npy", depth, allow_pickle=False)
    return completed.returncode, report


def main(argv: list[str] | None = None) -> int:
    """Preflight or execute one measured-baseline photo experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="motion_stereo/configs/motion_stereo.json")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check local assets and load both AI models; no Pi needed.",
    )
    parser.add_argument(
        "--capture",
        help="Capture folder containing clean PNGs and undistorted_camera.json.",
    )
    parser.add_argument(
        "--baseline-m",
        type=float,
        help="Measured distance between the two camera centers, meters.",
    )
    parser.add_argument("--reference-index", type=int, default=1)
    parser.add_argument("--current-index", type=int, default=2)
    parser.add_argument(
        "--reference-name",
        help="Optional clean PNG filename inside --capture instead of undistorted_NNNN.png.",
    )
    parser.add_argument(
        "--current-name",
        help="Optional clean PNG filename inside --capture instead of undistorted_NNNN.png.",
    )
    args = parser.parse_args(argv)
    try:
        if Path(sys.prefix).resolve() != PROJECT / ".venv":
            raise RuntimeError("Run with the project .venv interpreter.")
        config = load_config(project_path(args.config))
        verify_native(config)
        pair = None
        if not args.check:
            if (
                not args.capture
                or args.baseline_m is None
                or not math.isfinite(args.baseline_m)
                or args.baseline_m <= 0
            ):
                raise ValueError(
                    "Provide --capture and a measured positive --baseline-m."
                )
            pair = load_capture(
                project_path(args.capture),
                (args.reference_index, args.current_index),
                (args.reference_name, args.current_name),
            )
        models = prepare_models(config)
        if args.check:
            print(
                "READY | local SuperPoint + LightGlue | native geometry + depth | device="
                + config["device"]
            )
            print("Source commit:", models[2]["source"]["commit"])
            return 0
        output = (
            config["output_directory"]
            / f"{pair.reference_path.parent.name}_{time.time_ns()}"
        )
        output.mkdir(parents=True, exist_ok=False)
        inference = infer_correspondences(pair, models, config)
        matches = save_ai_outputs(pair, inference, output)
        exit_code, native = run_native(
            pair,
            {"config": config, "matches": matches, "output": output},
            args.baseline_m,
        )
        summary = {
            "status": native["status"],
            "depth_scale": native["depth_scale"],
            "exit_code": exit_code,
            "reference_image": str(pair.reference_path),
            "current_image": str(pair.current_path),
            "baseline_m": args.baseline_m,
            "calibration_status": pair.calibration_status,
            "ai_matches": len(inference["matches"]),
            "anchors": len(native["anchors"]),
            "ai_inference_seconds": inference["inference_seconds"],
            "ai": models[2],
            "depth_model": str(config["depth_model"]),
            "depth_model_sha256": sha256(config["depth_model"]),
            "scope": "two static snapshots; no physical accuracy claim until compared with independent measurements",
        }
        write_json(output / "run.json", summary)
        print(
            f"AI matches: {summary['ai_matches']} | metric anchor candidates: {summary['anchors']}"
        )
        print(
            f"Geometry: {summary['status']} | depth scale: {summary['depth_scale']['status']}"
        )
        print("Saved:", output)
        return exit_code
    except (OSError, ValueError, RuntimeError, ImportError, cv2.error) as error:
        print(f"Motion Stereo failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
