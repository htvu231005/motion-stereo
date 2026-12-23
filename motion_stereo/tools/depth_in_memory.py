"""Metric depth correction on a NumPy array using the validated anchor rules."""

import math
import time

import numpy as np

from refine_motion import correct_regionally


def quantile(values, fraction):
    """Use the linear interpolation order of the native C++ scale fitter."""
    ordered = sorted(values)
    index = fraction * (len(ordered) - 1)
    low = int(index)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (index - low) * (ordered[high] - ordered[low])


def fit_global_scale(depth, anchors):
    """Port fit_motion_depth_scale without serializing the input cv::Mat."""
    if depth.dtype != np.float32 or depth.shape != (480, 640):
        raise ValueError("Expected a 640x480 float32 optical-Z map in meters.")
    height, width = depth.shape
    fit, check, occupied = [], [], set()
    for index, anchor in enumerate(anchors):
        x, y = anchor["current_uv"]
        # The native path reads XYZ from its JSON report.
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
        "status": "insufficient_depth_pairs", "s": 0.0,
        "fit_pairs": len(fit), "check_pairs": len(check),
        "occupied_cells_4x3": len(occupied),
        "check_median_relative_error": 0.0, "check_p90_relative_error": 0.0,
    }
    if len(fit) < 8 or len(check) < 4 or len(occupied) < 3:
        return report
    center = quantile(fit, 0.5)
    mad = quantile([abs(value - center) for value in fit], 0.5)
    tolerance = min(0.35, max(0.10, 3 * 1.4826 * mad / center))
    inliers = [value for value in fit if abs(value / center - 1) <= tolerance]
    if len(inliers) < 8 or len(inliers) / len(fit) < 0.6:
        report["status"] = "inconsistent_anchor_ratios"
        return report
    scale = quantile(inliers, 0.5)
    relative_errors = [abs(scale / value - 1) for value in check]
    median_error, p90_error = (quantile(relative_errors, q) for q in (0.5, 0.9))
    accepted = median_error <= 0.15 and p90_error <= 0.35
    report.update(
        status="scale_candidate_passed_internal_check" if accepted else "scale_failed_internal_check",
        s=scale, fit_pairs=len(inliers), check_median_relative_error=median_error,
        check_p90_relative_error=p90_error,
    )
    return report


def correct_in_memory(depth, anchors, *, image_scales=None):
    start = time.perf_counter()
    scale = fit_global_scale(depth, anchors)
    global_done = time.perf_counter()
    if scale["status"] != "scale_candidate_passed_internal_check":
        return None, scale, {"fit_ms": (global_done - start) * 1000, "regional_ms": 0.0}
    corrected, regional = correct_regionally(depth, anchors, scale["s"], image_scales=image_scales)
    if corrected is None:
        corrected = depth * np.float32(scale["s"])
    scale.update(regional)
    return corrected, scale, {
        "fit_ms": (global_done - start) * 1000,
        "regional_ms": (time.perf_counter() - global_done) * 1000,
    }


