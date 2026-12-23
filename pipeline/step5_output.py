"""Step 5: Persist depth maps, reports, and optional landmark evaluation."""

from __future__ import annotations

import csv
import statistics
from pathlib import Path

import numpy as np

from pipeline.common import PIPE_IMAGE_SHA256, PIPE_MEASURED_CM, pipe_distance_cm, sha256, write_json

STAGES = (
    "features_matching_ms",
    "geometry_ms",
    "depth_prepare_ms",
    "depth_inference_copy_ms",
    "correction_ms",
    "total_ms",
)
CSV_COLUMNS = (
    "phase",
    "reference",
    "baseline_cm",
    "status",
    "matches",
    "anchors",
    *STAGES,
    "pipe_oa_cm",
    "pipe_error_cm",
)


def evaluate_landmark(pair, corrected: np.ndarray | None, enabled: bool) -> dict:
    if not enabled or corrected is None:
        return {}
    if sha256(pair.current_path) != PIPE_IMAGE_SHA256:
        return {}
    oa_cm = pipe_distance_cm(corrected, pair.camera_matrix)
    return {"pipe_oa_cm": oa_cm, "pipe_error_cm": abs(oa_cm - PIPE_MEASURED_CM)}


def save_pair_output(output_dir: Path, config: dict, pair, corrected: np.ndarray | None, report: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=False)
    out_cfg = config["output"]
    if out_cfg.get("save_depth_npy", True) and corrected is not None:
        np.save(output_dir / "depth_corrected_m.npy", corrected, allow_pickle=False)
    if out_cfg.get("save_report_json", True):
        write_json(output_dir / "result.json", report)


def summarize_benchmark(rows: list[dict], config: dict) -> dict:
    measured = [r for r in rows if r["phase"] == "measured"]
    completed = [r for r in measured if r["status"] in ("global", "regional")]
    timings = {}
    if completed:
        for field in STAGES:
            vals = [r[field] for r in completed]
            timings[field] = {
                "median_ms": statistics.median(vals),
                "p90_ms": float(np.percentile(vals, 90)),
            }
    pipe_errors = [r["pipe_error_cm"] for r in completed if "pipe_error_cm" in r]
    return {
        "measured_pairs": len(measured),
        "successful_pairs": len(completed),
        "matcher": config["features"]["matcher"],
        "homography_essential_px": config["geometry"]["homography_essential_px"],
        "max_reprojection_px": config["geometry"]["max_reprojection_px"],
        "pipe_mae_cm": statistics.mean(pipe_errors) if pipe_errors else None,
        "successful_stage_timings": timings,
    }


def save_benchmark_output(output_dir: Path, rows: list[dict], summary: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=False)
    with (output_dir / "timing.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    write_json(output_dir / "summary.json", summary)
