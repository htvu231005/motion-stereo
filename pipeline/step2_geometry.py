"""Step 2: Homography check, Essential RANSAC, pose recovery, and 3D anchor triangulation."""

from __future__ import annotations

import ctypes as ct

import numpy as np

from pipeline.common import resolve_path


class GeometryEstimator:
    """Wraps libmotion_geometry_runtime.so with thresholds passed directly from config.json."""

    def __init__(self, config: dict):
        geom_cfg = config["geometry"]
        lib_path = resolve_path(geom_cfg["runtime_library"])
        if not lib_path.is_file():
            raise FileNotFoundError(
                f"Missing native runtime library: {lib_path}. Build motion_stereo/native/runtime_benchmark first."
            )
        self.library = ct.CDLL(str(lib_path))
        f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS",))
        self._estimate = self.library.motion_geometry_in_memory_configured
        self._estimate.argtypes = [
            f64, ct.c_int, f64, ct.c_int, ct.c_int,
            ct.c_double, ct.c_double, ct.c_double, ct.c_double, ct.c_int,
            f64, ct.POINTER(ct.c_int), ct.POINTER(ct.c_char), ct.c_int,
        ]
        self._estimate.restype = ct.c_int

        self.homography_essential_px = float(geom_cfg["homography_essential_px"])
        self.max_reprojection_px = float(geom_cfg["max_reprojection_px"])
        self.min_parallax_deg = float(geom_cfg["min_parallax_deg"])
        self.min_anchors = int(geom_cfg["min_anchors"])

    def run(self, pair, matches: list[dict], baseline_m: float) -> tuple[str, list[dict]]:
        """Run C++ multi-view geometry in RAM and return (status, anchors)."""
        coordinates = np.asarray(
            [m["reference_uv"] + m["current_uv"] for m in matches], dtype=np.float64
        ).reshape(-1, 4)
        output = np.empty((max(1, len(matches)), 5), dtype=np.float64)
        count = ct.c_int()
        status = ct.create_string_buffer(256)
        camera = np.ascontiguousarray(pair.camera_matrix, dtype=np.float64)
        height, width = pair.current.shape[:2]
        code = self._estimate(
            coordinates, len(matches), camera, width, height,
            baseline_m, self.homography_essential_px, self.max_reprojection_px,
            self.min_parallax_deg, self.min_anchors,
            output, ct.byref(count), status, len(status),
        )
        message = status.value.decode("utf-8", errors="replace")
        if code not in (0, 2):
            raise RuntimeError(message or f"Geometry runtime returned {code}")
        anchors = [
            {"current_uv": [u, v], "current_xyz_m": [x, y, z], "Z_m": z}
            for u, v, x, y, z in output[: count.value].tolist()
        ]
        return message, anchors
