"""Shared configuration, path resolution, capture loading, and landmark math."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = PROJECT_ROOT / "motion_stereo/tools"
LIGHTGLUE_DIR = PROJECT_ROOT / "motion_stereo/third_party/LightGlue"

for extra in (TOOLS_DIR, LIGHTGLUE_DIR):
    if extra.is_dir() and str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from run_motion_stereo import load_capture, sha256, write_json  # noqa: E402

PIPE_IMAGE_SHA256 = "b93e62d70686927b1b06e0a18097a0b8f08a273850f023cbc0a8d98dcf19646f"
PIPE_MEASURED_CM = 131.9


def resolve_path(value: str | Path) -> Path:
    """Resolve config or CLI path relative to project root."""
    path = Path(value)
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def load_pipeline_config(path: str | Path) -> dict:
    """Read and validate the pipeline JSON configuration."""
    config = json.loads(resolve_path(path).read_text(encoding="utf-8"))
    if config["features"]["matcher"] not in ("superpoint-lightglue", "xfeat-mnn"):
        raise ValueError("features.matcher must be 'superpoint-lightglue' or 'xfeat-mnn'.")
    if config["geometry"]["homography_essential_px"] <= 0 or config["geometry"]["max_reprojection_px"] <= 0:
        raise ValueError("Geometry thresholds must be positive.")
    return config


def ms_since(started: float) -> float:
    return (perf_counter() - started) * 1000.0


def pipe_distance_cm(depth: np.ndarray, camera: np.ndarray) -> float:
    """Compute floor-projected distance OA (cm) to the pipe landmark on image 0001."""
    pitch, roll = np.deg2rad([13.867217, -0.445214])
    cp, sp, cr, sr = np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    rotation = np.array([[1, 0, 0], [0, cp, sp], [0, -sp, cp]]) @ np.array(
        [[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]]
    )
    point = (rotation @ np.linalg.solve(camera, [274, 452, 1])) * np.median(depth[448:451, 273:276])
    return float(100.0 * np.hypot(point[0], point[2]))


__all__ = [
    "PIPE_IMAGE_SHA256",
    "PIPE_MEASURED_CM",
    "PROJECT_ROOT",
    "load_capture",
    "load_pipeline_config",
    "ms_since",
    "pipe_distance_cm",
    "resolve_path",
    "sha256",
    "write_json",
]
