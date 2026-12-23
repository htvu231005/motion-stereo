"""Match saved SuperPoint features without rerunning extraction or 3D processing."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from run_motion_stereo import (
    PROJECT,
    checkpoint_cache,
    is_under,
    zip_equal,
    load_capture,
    load_config,
    project_path,
    save_ai_outputs,
    sha256,
    write_json,
)


def load_feature_pair(folder: Path) -> tuple:
    """Validate cached arrays against their source images and extraction report."""
    report = json.loads((folder / "superpoint_report.json").read_text(encoding="utf-8"))
    if report["stage"] != "superpoint_only" or len(report["images"]) != 2:
        raise ValueError("Expected a SuperPoint-only report for two images.")
    if report["pixel_coordinates"] != (
        "original corrected image; origin=center; resize=None"
    ):
        raise ValueError("Unsupported feature coordinate convention.")
    paths = [project_path(record["image"]) for record in report["images"]]
    if paths[0].parent != paths[1].parent:
        raise ValueError("Both images must belong to the same capture directory.")
    pair = load_capture(paths[0].parent, (1, 2), tuple(path.name for path in paths))
    calibration_hash = report.get("calibration_sha256")
    if calibration_hash and sha256(pair.calibration_path) != calibration_hash:
        raise ValueError("Calibration changed after SuperPoint extraction.")
    features = []
    for record, path in zip_equal(report["images"], paths):
        if sha256(path) != record["image_sha256"]:
            raise ValueError(f"Image changed after SuperPoint extraction: {path}")
        with np.load(
            folder / f"superpoint_{path.stem}.npz", allow_pickle=False
        ) as saved:
            arrays = {
                key: saved[key]
                for key in (
                    "keypoints",
                    "keypoint_scores",
                    "descriptors",
                    "image_size",
                )
            }
        count = record["keypoints"]
        if (
            count < 1
            or arrays["keypoints"].shape != (count, 2)
            or arrays["keypoint_scores"].shape != (count,)
            or arrays["descriptors"].shape != (count, 256)
            or not np.array_equal(arrays["image_size"], [640, 480])
            or not all(np.isfinite(value).all() for value in arrays.values())
        ):
            raise ValueError(f"Invalid saved SuperPoint features: {path.name}")
        points = arrays["keypoints"]
        if np.any(points < 0) or np.any(points >= [640, 480]):
            raise ValueError("Saved keypoints are outside their source image.")
        features.append(arrays)
    return pair, features, report


def main(argv: list[str] | None = None) -> int:
    """Load the matcher only and save candidate correspondences for the next stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True, help="SuperPoint output directory")
    parser.add_argument("--config", default="motion_stereo/configs/motion_stereo.json")
    parser.add_argument("--output", help="New output directory")
    args = parser.parse_args(argv)
    try:
        if Path(sys.prefix).resolve() != PROJECT / ".venv":
            raise RuntimeError("Run with the project .venv interpreter.")
        folder = project_path(args.features)
        pair, features, extraction = load_feature_pair(folder)
        config = load_config(project_path(args.config))
        weights = config["weights_directory"]
        manifest = json.loads((weights / "manifest.json").read_text(encoding="utf-8"))
        records = {item["file"]: item for item in manifest["files"]}
        if extraction["model_sha256"] != records["superpoint_v1.pth"]["sha256"]:
            raise ValueError(
                "Features were extracted with a different SuperPoint model."
            )
        expected = records["superpoint_lightglue.pth"]["sha256"]
        checkpoint_cache(weights, "superpoint_lightglue.pth", "superpoint_lightglue_v0-1_arxiv.pth", expected)
        import lightglue
        import torch
        from lightglue import LightGlue

        if not is_under(Path(lightglue.__file__), PROJECT / "motion_stereo/third_party/LightGlue"):
            raise RuntimeError("Use the project's pinned LightGlue installation.")
        torch.hub.set_dir(str(weights / "torch_hub"))
        torch.set_num_threads(config["torch_threads"])
        device = config["device"]
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable.")
        matcher = (
            LightGlue(
                features="superpoint",
                flash=False,
                filter_threshold=config["match_threshold"],
            )
            .eval()
            .to(device)
        )
        tensors = [
            {
                key: torch.from_numpy(np.ascontiguousarray(value))
                .unsqueeze(0)
                .to(device)
                for key, value in arrays.items()
            }
            for arrays in features
        ]
        if device == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            prediction = matcher({"image0": tensors[0], "image1": tensors[1]})
        if device == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - started
        indices = prediction["matches"][0].detach().cpu().numpy()
        scores = prediction["scores"][0].detach().cpu().numpy()
        matches = [
            {
                "reference_uv": features[0]["keypoints"][a].astype(float).tolist(),
                "current_uv": features[1]["keypoints"][b].astype(float).tolist(),
                "score": float(score),
            }
            for (a, b), score in zip_equal(indices, scores)
        ]
        output = (
            project_path(args.output)
            if args.output
            else PROJECT
            / "motion_stereo/output/lightglue_review"
            / f"{folder.name}_{time.time_ns()}"
        )
        output.mkdir(parents=True, exist_ok=False)
        save_ai_outputs(pair, {"features": features, "matches": matches}, output)
        write_json(
            output / "lightglue_report.json",
            {
                "stage": "lightglue_only",
                "superpoint_output": str(folder),
                "superpoint_report_sha256": sha256(folder / "superpoint_report.json"),
                "device": device,
                "torch_threads": config["torch_threads"],
                "match_threshold": config["match_threshold"],
                "flash": False,
                "model_sha256": expected,
                "torch_version": torch.__version__,
                "input_keypoints": [len(item["keypoints"]) for item in features],
                "candidate_matches": len(matches),
                "matching_seconds": seconds,
                "timing_scope": "One matcher forward pass, no warm-up. Loading, feature transfer, conversion, drawing and saving excluded. Not a steady-state benchmark.",
                "geometry_verified": False,
            },
        )
        print(
            f"LightGlue: {len(matches)} candidate matches | matching: {seconds:.3f} s"
        )
        print("Saved:", output)
        print("Saved SuperPoint features reused. No geometry or depth inference.")
        return 0
    except (
        OSError,
        ValueError,
        RuntimeError,
        ImportError,
        KeyError,
        cv2.error,
    ) as error:
        print(f"LightGlue failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
