"""Extract SuperPoint features from two corrected photos, without matching or 3D."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from run_motion_stereo import (
    PROJECT, checkpoint_cache, is_under, load_capture, load_config, project_path, sha256,
)


def main(argv: list[str] | None = None) -> int:
    """Save independent keypoints/descriptors and previews for a selected pair."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True)
    parser.add_argument("--reference-name", default="stereo1.png")
    parser.add_argument("--current-name", default="stereo2.png")
    parser.add_argument("--config", default="motion_stereo/configs/motion_stereo.json")
    parser.add_argument("--output", help="New output directory")
    args = parser.parse_args(argv)
    try:
        if Path(sys.prefix).resolve() != PROJECT / ".venv":
            raise RuntimeError("Run with the project .venv interpreter.")
        import lightglue
        import torch
        from lightglue import SuperPoint

        if not is_under(Path(lightglue.__file__), PROJECT / "motion_stereo/third_party/LightGlue"):
            raise RuntimeError("Use the project's pinned LightGlue installation.")
        config = load_config(project_path(args.config))
        pair = load_capture(
            project_path(args.capture),
            (1, 2),
            (args.reference_name, args.current_name),
        )
        weights = config["weights_directory"]
        manifest = json.loads((weights / "manifest.json").read_text(encoding="utf-8"))
        record = next(
            item for item in manifest["files"] if item["file"] == "superpoint_v1.pth"
        )
        checkpoint_cache(weights, "superpoint_v1.pth", "superpoint_v1.pth", record["sha256"])
        torch.hub.set_dir(str(weights / "torch_hub"))
        torch.set_num_threads(config["torch_threads"])
        device = config["device"]
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable.")
        extractor = (
            SuperPoint(max_num_keypoints=config["max_keypoints"], origin="center")
            .eval()
            .to(device)
        )
        output = (
            project_path(args.output)
            if args.output
            else PROJECT
            / "motion_stereo/output/superpoint_review"
            / f"{pair.reference_path.parent.name}_{time.time_ns()}"
        )
        output.mkdir(parents=True, exist_ok=False)
        records = []
        for image_path, image in (
            (pair.reference_path, pair.reference),
            (pair.current_path, pair.current),
        ):
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))
            tensor = (tensor.float() / 255.0).to(device)
            if device == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            with torch.inference_mode():
                prediction = extractor.extract(tensor, resize=None)
            if device == "cuda":
                torch.cuda.synchronize()
            seconds = time.perf_counter() - started
            features = {
                key: prediction[key][0].detach().cpu().numpy()
                for key in (
                    "keypoints",
                    "keypoint_scores",
                    "descriptors",
                    "image_size",
                )
            }
            count = len(features["keypoints"])
            if not all(np.isfinite(value).all() for value in features.values()):
                raise ValueError("Non-finite SuperPoint output.")
            if features["descriptors"].shape != (count, 256):
                raise ValueError("Unexpected SuperPoint descriptor shape.")
            np.savez_compressed(
                output / f"superpoint_{image_path.stem}.npz", **features
            )
            preview = image.copy()
            for point in features["keypoints"]:
                pixel = tuple(np.rint(point).astype(int))
                cv2.circle(preview, pixel, 2, (0, 255, 255), 1, cv2.LINE_AA)
            if not cv2.imwrite(
                str(output / f"{image_path.stem}_keypoints.png"), preview
            ):
                raise OSError("Could not save keypoint preview.")
            records.append(
                {
                    "image": str(image_path),
                    "image_sha256": sha256(image_path),
                    "keypoints": count,
                    "descriptor_shape": list(features["descriptors"].shape),
                    "extraction_seconds": seconds,
                }
            )
            print(f"{image_path.name}: {count} keypoints | SuperPoint: {seconds:.3f} s")
        report = {
            "stage": "superpoint_only",
            "device": device,
            "torch_threads": config["torch_threads"],
            "max_keypoints": config["max_keypoints"],
            "model_sha256": record["sha256"],
            "torch_version": torch.__version__,
            "calibration": str(pair.calibration_path),
            "calibration_sha256": sha256(pair.calibration_path),
            "calibration_status": pair.calibration_status,
            "pixel_coordinates": "original corrected image; origin=center; resize=None",
            "timing_scope": "One extraction per image; no warm-up. Model loading, tensor preparation, saving and drawing excluded. Not a steady-state benchmark.",
            "images": records,
        }
        (output / "superpoint_report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
        )
        print("Saved:", output)
        print("SuperPoint only. No LightGlue matching, geometry or depth inference.")
        return 0
    except (
        OSError,
        ValueError,
        RuntimeError,
        ImportError,
        KeyError,
        StopIteration,
        cv2.error,
    ) as error:
        print(f"SuperPoint failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
