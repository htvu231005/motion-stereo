"""Step 4: Global and regional metric scale fitting and correction."""

from __future__ import annotations

import ctypes as ct
import math

import numpy as np


def _quantile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = fraction * (len(ordered) - 1)
    low = int(index)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (index - low) * (ordered[high] - ordered[low])


def fit_global_scale(depth: np.ndarray, anchors: list[dict]) -> dict:
    """Estimate and internally validate a global metric scale factor against 3D anchors."""
    if depth.dtype != np.float32 or depth.shape != (480, 640):
        raise ValueError("Expected a 640x480 float32 optical-Z map in meters.")
    height, width = depth.shape
    fit, check, occupied = [], [], set()
    for index, anchor in enumerate(anchors):
        x, y = anchor["current_uv"]
        stereo_z = anchor["current_xyz_m"][2]
        if not (1 <= x < width - 1 and 1 <= y < height - 1):
            continue
        if not math.isfinite(stereo_z) or stereo_z <= 0:
            continue
        u, v = int(x), int(y)
        dx, dy = x - u, y - v
        z00, z10 = float(depth[v, u]), float(depth[v, u + 1])
        z01, z11 = float(depth[v + 1, u]), float(depth[v + 1, u + 1])
        if not all(0 < z <= 20 for z in (z00, z10, z01, z11)):
            continue
        pred = (1 - dy) * ((1 - dx) * z00 + dx * z10) + dy * ((1 - dx) * z01 + dx * z11)
        (check if index % 3 == 0 else fit).append(stereo_z / pred)
        occupied.add((v * 3 // height) * 4 + u * 4 // width)

    report = {
        "status": "insufficient_depth_pairs",
        "s": 0.0,
        "fit_pairs": len(fit),
        "check_pairs": len(check),
        "occupied_cells_4x3": len(occupied),
        "check_median_relative_error": 0.0,
        "check_p90_relative_error": 0.0,
    }
    if len(fit) < 8 or len(check) < 4 or len(occupied) < 3:
        return report
    center = _quantile(fit, 0.5)
    mad = _quantile([abs(value - center) for value in fit], 0.5)
    tolerance = min(0.35, max(0.10, 3 * 1.4826 * mad / center))
    inliers = [value for value in fit if abs(value / center - 1) <= tolerance]
    if len(inliers) < 8 or len(inliers) / len(fit) < 0.6:
        report["status"] = "inconsistent_anchor_ratios"
        return report
    scale = _quantile(inliers, 0.5)
    relative_errors = [abs(scale / value - 1) for value in check]
    median_error, p90_error = (_quantile(relative_errors, q) for q in (0.5, 0.9))
    accepted = median_error <= 0.15 and p90_error <= 0.35
    report.update(
        status="scale_candidate_passed_internal_check" if accepted else "scale_failed_internal_check",
        s=scale,
        fit_pairs=len(inliers),
        check_median_relative_error=median_error,
        check_p90_relative_error=p90_error,
    )
    return report


def _sample_anchors(depth: np.ndarray, anchors: list[dict]):
    h, w = depth.shape
    uv = np.array([a["current_uv"] for a in anchors])
    valid = (uv[:, 0] >= 1) & (uv[:, 0] < w - 1) & (uv[:, 1] >= 1) & (uv[:, 1] < h - 1)
    indices = np.flatnonzero(valid)
    u, v = uv[indices].T
    x, y = u.astype(int), v.astype(int)
    dx, dy = u - x, v - y
    block = np.stack([depth[y, x], depth[y, x + 1], depth[y + 1, x], depth[y + 1, x + 1]], axis=1)
    valid = np.all(np.isfinite(block) & (block > 0) & (block <= 20), axis=1)
    indices = indices[valid]
    net = np.sum(block[valid] * np.column_stack(((1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy))[valid], axis=1)
    ratio = np.array([anchors[i]["Z_m"] for i in indices]) / net
    return uv[indices], net, ratio, indices % 3 != 0


def _regional_scale_numpy(queries: np.ndarray, query_z: np.ndarray, uv: np.ndarray, net: np.ndarray, ratios: np.ndarray, global_scale: float) -> np.ndarray:
    radius = 110.0
    log_depth_gap = abs(np.log(query_z[:, None] / net[None, :]))
    distance_sq = (queries[:, :1] - uv[:, 0]) ** 2 + (queries[:, 1:] - uv[:, 1]) ** 2
    candidates = (distance_sq < radius**2) & (log_depth_gap < np.log(1.20))
    cost = np.where(candidates, distance_sq / radius**2 + (log_depth_gap / np.log(1.20)) ** 2, np.inf)
    n = min(15, len(ratios))
    indices = np.argpartition(cost, n - 1, axis=1)[:, :n]
    usable = np.isfinite(np.take_along_axis(cost, indices, axis=1))
    count = usable.sum(axis=1)
    ranked_ratios = np.sort(np.where(usable, ratios[indices], np.inf), axis=1)
    weight = np.clip((count - 5) / 7, 0, 1)
    enough = weight > 0
    result = np.full(len(queries), global_scale)
    if enough.any():
        ranks = count[enough] // 2
        selected = ranked_ratios[enough]
        med = (selected[np.arange(len(ranks)), ranks] + selected[np.arange(len(ranks)), (count[enough] - 1) // 2]) / 2
        result[enough] += weight[enough] * (med - global_scale)
    return result


class _NativeRegionalRunner:
    def __init__(self, library):
        f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags=("C_CONTIGUOUS",))
        f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS",))
        self.apply = library.motion_regional_scales
        self.apply.argtypes = [f32, ct.c_int, ct.c_int, f64, f64, f64, ct.c_int, ct.c_double, f32]
        self.apply.restype = ct.c_int

    def __call__(self, depth: np.ndarray, samples: tuple) -> np.ndarray:
        uv, net, ratios, global_scale = samples
        height, width = depth.shape
        values = np.ascontiguousarray(depth, dtype=np.float32)
        uv_arr, net_arr, ratios_arr = [np.ascontiguousarray(x, dtype=np.float64) for x in (uv, net, ratios)]
        scales = np.empty((height, width), dtype=np.float32)
        code = self.apply(values, width, height, uv_arr, net_arr, ratios_arr, len(ratios_arr), global_scale, scales)
        if code:
            raise RuntimeError(f"Native regional correction failed with code {code}.")
        y, x = np.nonzero(np.isnan(scales))
        for start in range(0, len(x), 4096):
            block = slice(start, start + 4096)
            u, v = x[block], y[block]
            scales[v, u] = _regional_scale_numpy(np.column_stack((u, v)), values[v, u], *samples)
        return scales


class ScaleCorrector:
    """Applies global and optional regional metric scale correction in RAM."""

    def __init__(self, config: dict, library=None):
        corr_cfg = config["correction"]
        self.use_regional = bool(corr_cfg.get("use_regional", True))
        self._native_runner = (
            _NativeRegionalRunner(library)
            if (self.use_regional and corr_cfg.get("use_native_regional", True) and library is not None)
            else None
        )

    def run(self, raw_depth: np.ndarray, anchors: list[dict]) -> tuple[np.ndarray | None, dict]:
        scale = fit_global_scale(raw_depth, anchors)
        if scale["status"] != "scale_candidate_passed_internal_check":
            return None, scale
        if not self.use_regional:
            return raw_depth * np.float32(scale["s"]), {**scale, "method": "global"}

        uv, net, ratio, fit = _sample_anchors(raw_depth, anchors)
        center = np.median(ratio[fit])
        tolerance = np.clip(3 * 1.4826 * np.median(abs(ratio[fit] - center)) / center, 0.10, 0.35)
        selected = fit & (abs(ratio / center - 1) <= tolerance)
        info = {"method": "global", "local_pixel_fraction": 0.0}
        if selected.sum() < 8 or (~fit).sum() < 4:
            return raw_depth * np.float32(scale["s"]), {**scale, **info, "reason": "insufficient_local_support"}

        samples = (uv[selected], net[selected], ratio[selected], scale["s"])
        holdout_scales = _regional_scale_numpy(uv[~fit], net[~fit], *samples)
        global_error = np.percentile(abs(scale["s"] / ratio[~fit] - 1), [50, 90])
        local_error = np.percentile(abs(holdout_scales / ratio[~fit] - 1), [50, 90])
        info.update(global_holdout_error=global_error.tolist(), regional_holdout_error=local_error.tolist())
        if (
            local_error[0] >= global_error[0]
            or local_error[1] > global_error[1] + 0.01
            or local_error[1] > 0.35
        ):
            return raw_depth * np.float32(scale["s"]), {**scale, **info, "reason": "holdout_did_not_improve"}

        if self._native_runner is not None:
            scales = self._native_runner(raw_depth, samples)
        else:
            scales = np.full(raw_depth.shape, scale["s"], dtype=np.float32)
            y, x = np.nonzero(np.isfinite(raw_depth) & (raw_depth > 0))
            for start in range(0, len(x), 4096):
                block = slice(start, start + 4096)
                u, v = x[block], y[block]
                scales[v, u] = _regional_scale_numpy(np.column_stack((u, v)), raw_depth[v, u], *samples)
        corrected = raw_depth * scales
        info.update(method="regional", local_pixel_fraction=float(np.mean(scales != np.float32(scale["s"]))))
        return corrected, {**scale, **info}
