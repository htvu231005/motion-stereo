from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import run_lightglue
import run_superpoint
from project_motion_depth import export_point_cloud
from refine_motion import correct_regionally, refine_pose
from run_motion_stereo import (
    PROJECT,
    load_capture,
    load_config,
    project_path,
    read_corrected_calibration,
    read_corrected_image,
    sha256,
    write_json,
)

STAGES = (
    "superpoint",
    "lightglue",
    "geometry",
    "depth-raw",
    "depth-corrected",
    "map-3d",
)
ACCEPTED_SCALE = "scale_candidate_passed_internal_check"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_hash(path: Path, expected: str) -> None:
    if sha256(path) != expected:
        raise ValueError(f"File changed since its stage was run: {path}")


def replace_report(path: Path, report: dict) -> None:
    temporary = path.with_suffix(".tmp")
    write_json(temporary, report)
    temporary.replace(path)


def run_native(binary: Path, *arguments: str | Path) -> int:
    result = subprocess.run(
        [str(binary), *(str(arg) for arg in arguments)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.stdout:
        print(result.stdout, end="", flush=True)
    if result.returncode not in (0, 2):
        raise RuntimeError(
            result.stderr.strip() or f"Native exit code {result.returncode}."
        )
    return result.returncode


def save_depth_npy(folder: Path, kind: str) -> Path:
    stem = f"depth_{kind}_m"
    storage = cv2.FileStorage(str(folder / f"{stem}.yml.gz"), cv2.FILE_STORAGE_READ)
    try:
        depth = storage.getNode("depth_m").mat() if storage.isOpened() else None
    finally:
        storage.release()
    if depth is None or depth.dtype != np.float32 or depth.shape != (480, 640):
        raise ValueError(f"Invalid native depth map: {stem}")
    path = folder / f"{stem}.npy"
    np.save(path, depth, allow_pickle=False)
    return path


def run_geometry(
    binary: Path, matches_path: Path, baseline: float, output: Path, mode: str = "legacy"
) -> int:
    matches = read_json(matches_path)
    first, second = (
        project_path(matches[f"{side}_image"]) for side in ("reference", "current")
    )
    if first.parent != second.parent:
        raise ValueError("Matched images must use the same capture directory and K.")
    pair = load_capture(first.parent, (1, 2), (first.name, second.name))
    for side, path in (("reference", first), ("current", second)):
        verify_hash(path, matches[f"{side}_sha256"])
    if "calibration_sha256" in matches:
        verify_hash(pair.calibration_path, matches["calibration_sha256"])
    code = run_native(
        binary,
        "--reference",
        first,
        "--current",
        second,
        "--calibration",
        pair.calibration_path,
        "--matches",
        matches_path,
        "--baseline-m",
        str(baseline),
        "--output",
        output,
    )
    if code == 0 and mode == "refined":
        report_path = output / "motion_stereo.json"
        initial = read_json(report_path)
        report = refine_pose(initial, matches["matches"])
        if report["pose_refinement"]["used"]:
            report_path.replace(output / "motion_stereo_initial.json")
            (output / "anchors.png").replace(output / "anchors_initial.png")
            preview = cv2.copyMakeBorder(
                np.hstack((pair.reference, pair.current)), 26, 0, 0, 0,
                cv2.BORDER_CONSTANT, value=(20, 20, 20),
            )
            stride = max(1, len(report["anchors"]) // 24)
            for index, anchor in enumerate(report["anchors"]):
                a = tuple(round(v) + offset for v, offset in zip(anchor["reference_uv"], (0, 26)))
                b = tuple(round(v) + offset for v, offset in zip(anchor["current_uv"], (pair.reference.shape[1], 26)))
                if index % stride == 0:
                    cv2.line(preview, a, b, (0, 140, 0), 1, cv2.LINE_AA)
                cv2.circle(preview, a, 2, (0, 255, 255), -1)
                cv2.circle(preview, b, 2, (0, 255, 255), -1)
            cv2.putText(preview, "REFERENCE | CURRENT: refined anchors", (8, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1, cv2.LINE_AA)
            if not cv2.imwrite(str(output / "anchors.png"), preview):
                raise OSError("Could not save the refined anchors preview.")
        replace_report(report_path, report)
        refinement = report["pose_refinement"]
        result = "accepted" if refinement["used"] else refinement["reason"]
        print(f"Pose refinement: {result} | anchors={len(report['anchors'])}", flush=True)
    return code


def run_raw_depth(
    binary: Path, model: Path, image: Path, calibration: Path, output: Path
) -> int:
    read_corrected_calibration(calibration)
    read_corrected_image(image)
    provenance = {
        "current_image": str(image),
        "current_sha256": sha256(image),
        "calibration_file": str(calibration),
        "calibration_sha256": sha256(calibration),
        "depth_model": str(model),
        "depth_model_sha256": sha256(model),
    }
    code = run_native(
        binary,
        "--stage",
        "depth-raw",
        "--current",
        image,
        "--depth-model",
        model,
        "--output",
        output,
    )
    if code == 0:
        save_depth_npy(output, "raw")
        provenance["depth_yaml_sha256"] = sha256(output / "depth_raw_m.yml.gz")
        write_json(output / "depth_raw_report.json", provenance)
    return code


def validate_geometry_camera(geometry: dict, image: Path, calibration: Path) -> None:
    if project_path(geometry["current_image"]) != image:
        raise ValueError("The anchor report and depth must use the same image B.")
    _, camera = read_corrected_calibration(calibration)
    if geometry["coordinate_frame"] != "current_camera_optical" or not np.allclose(
        camera,
        np.asarray(geometry["camera_matrix"]["data"]).reshape(3, 3),
        rtol=0,
        atol=1e-9,
    ):
        raise ValueError(
            "The anchor report and depth must use the same corrected K and frame."
        )


def correct_depth(
    binary: Path, geometry_path: Path, raw_folder: Path, output: Path, mode: str = "global"
) -> int:
    geometry = read_json(geometry_path)
    raw = read_json(raw_folder / "depth_raw_report.json")
    image = project_path(raw["current_image"])
    calibration = project_path(raw["calibration_file"])
    verify_hash(image, raw["current_sha256"])
    verify_hash(calibration, raw["calibration_sha256"])
    validate_geometry_camera(geometry, image, calibration)
    raw_path = raw_folder / "depth_raw_m.yml.gz"
    verify_hash(raw_path, raw["depth_yaml_sha256"])
    code = run_native(
        binary,
        "--stage",
        "depth-corrected",
        "--anchors-report",
        geometry_path,
        "--raw-depth",
        raw_path,
        "--output",
        output,
    )
    if code == 0:
        depth = save_depth_npy(output, "corrected")
        scale_path = output / "depth_scale.json"
        scale = read_json(scale_path)
        if mode == "regional":
            storage = cv2.FileStorage(str(raw_path), cv2.FILE_STORAGE_READ)
            try:
                raw_depth = storage.getNode("depth_m").mat()
            finally:
                storage.release()
            corrected, regional = correct_regionally(raw_depth, geometry["anchors"], scale["s"])
            scale.update(regional)
            if corrected is not None:
                np.save(depth, corrected, allow_pickle=False)
                storage = cv2.FileStorage(
                    str(output / "depth_corrected_m.yml.gz"), cv2.FILE_STORAGE_WRITE
                )
                try:
                    if not storage.isOpened():
                        raise OSError("Could not write regional depth YAML.")
                    storage.write("units", "meters")
                    storage.write("coordinate_frame", "current_camera_optical")
                    storage.write("current_fingerprint", geometry["current_fingerprint"])
                    storage.write("depth_m", corrected)
                finally:
                    storage.release()
                valid = np.isfinite(corrected) & (corrected > 0) & (corrected <= 20)
                display = np.where(valid, corrected, 5)
                preview = cv2.applyColorMap(
                    np.rint(np.clip(1.0 - display / 5, 0, 1) * 255).astype(np.uint8),
                    cv2.COLORMAP_TURBO,
                )
                preview[~valid] = 0
                if not cv2.imwrite(str(output / "depth_corrected_color.png"), preview):
                    raise OSError("Could not save the regional depth preview.")
            replace_report(scale_path, scale)
            print(f"Depth correction: {scale['method']} | "
                  f"local pixels={scale['local_pixel_fraction']:.1%}", flush=True)
        write_json(
            output / "depth_corrected_report.json",
            {
                **raw,
                "geometry_report": str(geometry_path),
                "baseline_m": geometry["baseline_m"],
                "depth_scale": scale,
                "corrected_depth_sha256": sha256(depth),
            },
        )
    return code


def make_map(folder: Path, output: Path) -> int:
    depth = folder / "depth_corrected_m.npy"
    report_path = folder / "depth_corrected_report.json"
    if report_path.is_file():
        report = read_json(report_path)
        image = project_path(report["current_image"])
        calibration = project_path(report["calibration_file"])
        verify_hash(depth, report["corrected_depth_sha256"])
        verify_hash(image, report["current_sha256"])
        verify_hash(calibration, report["calibration_sha256"])
    else:
        # Reuse successful output from the original combined runner.
        report = read_json(folder / "run.json")
        geometry = read_json(folder / "native/motion_stereo.json")
        image = project_path(report["current_image"])
        calibration = project_path(geometry["calibration_file"])
        validate_geometry_camera(geometry, image, calibration)
    if report["depth_scale"]["status"] != ACCEPTED_SCALE:
        raise ValueError("A depth map that passed the scale check is required.")
    export_point_cloud(
        depth, image, calibration, output, report["baseline_m"], report["depth_scale"]
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run any contiguous range of the offline Motion Stereo stages."
    )
    parser.add_argument("--from", dest="start", choices=STAGES, default=STAGES[0])
    parser.add_argument(
        "--to", dest="stop", choices=STAGES, help="Last stage (default: map-3d)"
    )
    parser.add_argument(
        "--capture", help="Folder with corrected photos and undistorted_camera.json"
    )
    parser.add_argument("--reference-name", default="undistorted_0001.png")
    parser.add_argument("--current-name", default="undistorted_0002.png")
    parser.add_argument(
        "--baseline-m", type=float, help="Measured camera-center displacement"
    )
    parser.add_argument("--features", help="SuperPoint output folder")
    parser.add_argument("--matches", help="LightGlue matches.json")
    parser.add_argument("--geometry", help="Geometry motion_stereo.json")
    parser.add_argument("--raw-depth", help="Raw depth output folder")
    parser.add_argument(
        "--corrected-depth",
        help="Corrected depth output folder or original successful run folder",
    )
    parser.add_argument("--config", default="motion_stereo/configs/motion_stereo.json")
    parser.add_argument("--geometry-mode", choices=("legacy", "refined"), default="legacy")
    parser.add_argument("--depth-mode", choices=("global", "regional"), default="global")
    parser.add_argument("--output", help="New output folder")
    args = parser.parse_args(argv)
    start, stop = STAGES.index(args.start), STAGES.index(args.stop or STAGES[-1])
    stages = STAGES[start : stop + 1]
    if not stages:
        parser.error("--to must be the same as or later than --from.")
    required = {
        "superpoint": ("capture", args.capture),
        "lightglue": ("features", args.features),
        "geometry": ("matches", args.matches),
        "depth-corrected": ("raw-depth", args.raw_depth),
        "map-3d": ("corrected-depth", args.corrected_depth),
    }
    if args.start in required and not required[args.start][1]:
        parser.error(f"--from {args.start} requires --{required[args.start][0]}.")
    if "geometry" in stages and not (
        args.baseline_m is not None
        and math.isfinite(args.baseline_m)
        and args.baseline_m > 0
    ):
        parser.error("Geometry requires a positive measured --baseline-m.")
    if args.start == "depth-raw" and not (args.capture or args.geometry):
        parser.error("Raw depth requires --capture with --current-name, or --geometry.")
    if "depth-corrected" in stages and "geometry" not in stages and not args.geometry:
        parser.error("Depth correction requires the --geometry report.")
    for name in (args.reference_name, args.current_name):
        if not name or Path(name).name != name or name in (".", ".."):
            parser.error("Snapshot names must point to files inside --capture.")

    output = None
    completed = []
    stage = args.start
    try:
        if Path(sys.prefix).resolve() != PROJECT / ".venv":
            raise RuntimeError("Run with the project .venv interpreter.")
        config = load_config(project_path(args.config))
        binary = config["native_binary"]
        if (
            any(name in stages for name in ("geometry", "depth-raw", "depth-corrected"))
            and not binary.is_file()
        ):
            raise FileNotFoundError(binary)
        capture = project_path(args.capture) if args.capture else None
        candidate = (
            project_path(args.output)
            if args.output
            else config["output_directory"]
            / f"{capture.name if capture else args.start}_{time.time_ns()}"
        )
        candidate.mkdir(parents=True, exist_ok=False)
        output = candidate
        print("Output:", output, flush=True)
        features = (
            project_path(args.features) if args.features else output / "superpoint"
        )
        matches = (
            project_path(args.matches)
            if args.matches
            else output / "lightglue/matches.json"
        )
        geometry = (
            project_path(args.geometry)
            if args.geometry
            else output / "geometry/motion_stereo.json"
        )
        raw = project_path(args.raw_depth) if args.raw_depth else output / "depth-raw"
        corrected = (
            project_path(args.corrected_depth)
            if args.corrected_depth
            else output / "depth-corrected"
        )
        # When a stage is in the requested range, downstream stages use its new output.
        if "superpoint" in stages:
            features = output / "superpoint"
        if "lightglue" in stages:
            matches = output / "lightglue/matches.json"
        if "geometry" in stages:
            geometry = output / "geometry/motion_stereo.json"
        if "depth-raw" in stages:
            raw = output / "depth-raw"
        if "depth-corrected" in stages:
            corrected = output / "depth-corrected"

        code = 0
        for stage in stages:
            destination = output / stage
            print(f"Running {stage}", flush=True)
            if stage == "superpoint":
                code = run_superpoint.main(
                    [
                        "--capture",
                        str(capture),
                        "--reference-name",
                        args.reference_name,
                        "--current-name",
                        args.current_name,
                        "--config",
                        args.config,
                        "--output",
                        str(destination),
                    ]
                )
            elif stage == "lightglue":
                code = run_lightglue.main(
                    [
                        "--features",
                        str(features),
                        "--config",
                        args.config,
                        "--output",
                        str(destination),
                    ]
                )
            elif stage == "geometry":
                code = run_geometry(binary, matches, args.baseline_m, destination, args.geometry_mode)
            elif stage == "depth-raw":
                if "geometry" in stages or args.geometry:
                    report = read_json(geometry)
                    image = project_path(report["current_image"])
                    calibration = project_path(report["calibration_file"])
                    validate_geometry_camera(report, image, calibration)
                else:
                    image = capture / args.current_name
                    calibration = capture / "undistorted_camera.json"
                code = run_raw_depth(
                    binary, config["depth_model"], image, calibration, destination
                )
            elif stage == "depth-corrected":
                code = correct_depth(binary, geometry, raw, destination, args.depth_mode)
            else:
                code = make_map(corrected, destination)
            if code:
                print(f"Stopped at {stage}. See {destination}", file=sys.stderr)
                break
            completed.append(stage)
        write_json(
            output / "pipeline.json",
            {
                "requested_stages": list(stages),
                "completed_stages": completed,
                "geometry_mode": args.geometry_mode,
                "depth_mode": args.depth_mode,
                "stopped_at": stage if code else None,
                "exit_code": code,
            },
        )
        return code
    except (OSError, ValueError, RuntimeError, KeyError, cv2.error) as error:
        print(f"{stage}: {error}", file=sys.stderr)
        if output is not None:
            write_json(
                output / "pipeline.json",
                {
                    "requested_stages": list(stages),
                    "completed_stages": completed,
                    "geometry_mode": args.geometry_mode,
                    "depth_mode": args.depth_mode,
                    "stopped_at": stage,
                    "exit_code": 1,
                    "error": str(error),
                },
            )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
