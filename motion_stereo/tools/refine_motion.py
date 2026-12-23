"""Image-only pose refinement and spatial depth correction for Motion Stereo."""

import cv2
import numpy as np


def sampson(rotation, direction, rays_a, rays_b, inverse_k):
    normal_b = np.cross(direction, rays_a @ rotation.T)
    normal_a = np.cross(rays_b, direction) @ rotation
    gradients = (normal_b @ inverse_k)[:, :2] ** 2 + (normal_a @ inverse_k)[:, :2] ** 2
    return np.sum(normal_b * rays_b, axis=1) / np.sqrt(gradients.sum(axis=1) + 1e-15)


def retriangulate(a, b, uv_a, uv_b, k, rotation, t, report, residual):
    projection_a = np.eye(3, 4)
    projection_b = np.column_stack((rotation, t))
    point_h = cv2.triangulatePoints(projection_a, projection_b, a[:, :2].T, b[:, :2].T).T
    with np.errstate(divide="ignore", invalid="ignore"):
        xyz_a = point_h[:, :3] / point_h[:, 3:]
        xyz_b = xyz_a @ rotation.T + t

        def projection_error(xyz, observed):
            projected = xyz @ k.T
            return np.linalg.norm(projected[:, :2] / projected[:, 2:] - observed, axis=1)

        error = np.maximum(projection_error(xyz_a, uv_a), projection_error(xyz_b, uv_b))
    cosine = np.sum((a @ rotation.T) * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    parallax = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    positive = (xyz_a[:, 2] > 0) & (xyz_b[:, 2] > 0) & (abs(residual) <= report["max_reprojection_px"])
    keep = (positive & (xyz_a[:, 2] >= 0.15) & (xyz_b[:, 2] >= 0.15) & (xyz_b[:, 2] <= 20)
            & (parallax >= report["min_parallax_deg"]) & (error <= report["max_reprojection_px"]))
    anchors = [
        dict(reference_uv=uv_a[i].tolist(), current_uv=uv_b[i].tolist(),
             current_xyz_m=xyz_b[i].tolist(), Z_m=float(xyz_b[i, 2]),
             L_camera_m=float(np.linalg.norm(xyz_b[i])), parallax_deg=float(parallax[i]),
             reprojection_px=float(error[i]))
        for i in np.flatnonzero(keep)
    ]
    return anchors, int(positive.sum())


def spatial_cells(uv):
    return np.floor(np.asarray(uv) / [160, 160]).astype(int) @ [1, 4]


def refine_pose(report, matches):
    """Refine R and unit t with a robust pixel-domain error and a spatial holdout."""
    diagnostic = {"method": "robust_sampson", "used": False, "initial_anchors": len(report["anchors"])}
    if report["status"] != "anchors_candidate_measured_baseline":
        return {**report, "pose_refinement": {**diagnostic, "reason": "initial_pose_unavailable"}}

    k = np.array(report["camera_matrix"]["data"]).reshape(3, 3)
    inverse = np.linalg.inv(k)
    uv_a, uv_b = (np.array([match[key] for match in matches], dtype=float)
                  for key in ("reference_uv", "current_uv"))
    a, b = (np.column_stack((uv, np.ones(len(uv)))) @ inverse.T for uv in (uv_a, uv_b))
    rotation = np.array(report["R_reference_to_current"]["data"]).reshape(3, 3)
    direction = np.array(report["t_reference_to_current_m"]["data"])
    direction /= np.linalg.norm(direction)
    basis = np.linalg.svd(direction.reshape(1, 3), full_matrices=True)[2][1:].T

    def pose(delta):
        trial_r = cv2.Rodrigues(delta[:3])[0] @ rotation
        trial_t = direction + basis @ delta[3:]
        return trial_r, trial_t / np.linalg.norm(trial_t)

    def residual(delta):
        return sampson(*pose(delta), a, b, inverse)

    limit = report["max_reprojection_px"]
    zero = np.zeros(5)
    initial = residual(zero)
    pool = np.flatnonzero(abs(initial) <= 2 * limit)
    cells = spatial_cells(uv_b)
    held = np.concatenate([pool[cells[pool] == key][::4] for key in np.unique(cells[pool])]) if len(pool) else pool
    fit = np.setdiff1d(pool, held)
    if len(held) < 12 or len(fit) < 24 or len(np.unique(cells[fit])) < 4:
        return {**report, "pose_refinement": {**diagnostic, "reason": "insufficient_spatial_support"}}

    # Prevent features clustered in one part of the image from dominating.
    density = np.bincount(cells[fit], minlength=12)[cells[fit]]
    weights = np.minimum(1, np.sqrt(25 / density))

    def loss(errors):
        return np.log1p((errors / 0.8) ** 2)

    delta = zero.copy()
    increments = np.eye(5) * 1e-6
    for _ in range(12):
        errors = residual(delta)[fit]
        jacobian = np.column_stack([(residual(delta + step)[fit] - errors) / 1e-6 for step in increments])
        robust_weight = weights / np.sqrt(1 + (errors / 0.8) ** 2)
        update = np.linalg.lstsq(jacobian * robust_weight[:, None], -errors * robust_weight, rcond=None)[0]
        cost = np.mean(weights**2 * loss(errors))
        for step_size in (1.0, 0.5, 0.25, 0.125):
            trial = delta + step_size * update
            if np.mean(weights**2 * loss(residual(trial)[fit])) < cost:
                delta = trial
                break
        else:
            break
        if np.linalg.norm(step_size * update) < 1e-7:
            break

    final = residual(delta)
    test_before, test_after = (float(np.mean(loss(err[held]))) for err in (initial, final))
    trial_r, trial_t = pose(delta)
    diagnostic.update(held_out_matches=len(held), loss_before=test_before, loss_after=test_after,
                      rotation_change_deg=float(np.degrees(np.linalg.norm(delta[:3]))),
                      translation_change_deg=float(np.degrees(np.arccos(np.clip(trial_t @ direction, -1, 1)))))
    if (test_after >= 0.98 * test_before or diagnostic["rotation_change_deg"] > 2
            or diagnostic["translation_change_deg"] > 20):
        return {**report, "pose_refinement": {**diagnostic, "reason": "holdout_or_pose_change"}}

    t = trial_t * report["baseline_m"]
    anchors, support = retriangulate(a, b, uv_a, uv_b, k, trial_r, t, report, final)
    original_cells = np.unique(spatial_cells([x["current_uv"] for x in report["anchors"]]))
    if (support < max(12, 0.4 * len(matches)) or len(anchors) < max(12, 0.85 * len(report["anchors"]))
            or len(np.unique(spatial_cells([x["current_uv"] for x in anchors]))) < len(original_cells)):
        return {**report, "pose_refinement": {**diagnostic, "reason": "anchor_support_decreased"}}

    return {**report, "pose_refinement": {**diagnostic, "used": True}, "pose_inliers": support, "anchors": anchors,
            "R_reference_to_current": {**report["R_reference_to_current"], "data": trial_r.ravel().tolist()},
            "t_reference_to_current_m": {**report["t_reference_to_current_m"], "data": t.tolist()}}


def sample_anchors(depth, anchors):
    h, w = depth.shape
    uv = np.array([a["current_uv"] for a in anchors])
    valid = (uv[:, 0] >= 1) & (uv[:, 0] < w-1) & (uv[:, 1] >= 1) & (uv[:, 1] < h-1)
    indices = np.flatnonzero(valid)
    u, v = uv[indices].T
    x, y = u.astype(int), v.astype(int)
    dx, dy = u - x, v - y
    block = np.stack([depth[y, x], depth[y, x+1], depth[y+1, x], depth[y+1, x+1]], axis=1)
    valid = np.all(np.isfinite(block) & (block > 0) & (block <= 20), axis=1)
    indices = indices[valid]
    net = np.sum(block[valid] * np.column_stack(((1-dx)*(1-dy), dx*(1-dy), (1-dx)*dy, dx*dy))[valid], axis=1)
    ratio = np.array([anchors[i]["Z_m"] for i in indices]) / net
    return uv[indices], net, ratio, indices % 3 != 0


REGIONAL_RADIUS = 110.0
REGIONAL_LOG_GAP = np.log(1.20)
REGIONAL_MAX_ANCHORS = 15
REGIONAL_TILE_SIZE = 32


def regional_scale(queries, query_z, uv, net, ratios, global_scale, *, full_samples=None):
    # Log depth proximity avoids copying a foreground correction across an occlusion edge.
    radius_sq = REGIONAL_RADIUS**2
    log_depth_gap = abs(np.log(query_z[:, None] / net[None, :]))
    distance_sq = (queries[:, :1] - uv[:, 0]) ** 2 + (queries[:, 1:] - uv[:, 1]) ** 2
    candidates = (distance_sq < radius_sq) & (log_depth_gap < REGIONAL_LOG_GAP)
    cost = np.where(candidates, distance_sq / radius_sq + (log_depth_gap / REGIONAL_LOG_GAP)**2, np.inf)
    n = min(REGIONAL_MAX_ANCHORS, len(ratios))
    indices = np.argpartition(cost, n - 1, axis=1)[:, :n]
    selected_cost = np.take_along_axis(cost, indices, axis=1)
    usable = np.isfinite(selected_cost)
    count = usable.sum(axis=1)
    ranked_ratios = np.sort(np.where(usable, ratios[indices], np.inf), axis=1)
    weight = np.clip((count - 5) / 7, 0, 1)
    enough = weight > 0
    result = np.full(len(queries), global_scale)
    if enough.any():
        ranks = count[enough] // 2
        selected = ranked_ratios[enough]
        med = (selected[np.arange(len(ranks)), ranks] +
               selected[np.arange(len(ranks)), (count[enough] - 1) // 2]) / 2
        result[enough] += weight[enough] * (med - global_scale)
    if full_samples is not None and n < len(ratios):
        # Preserve the legacy partition's tie-breaking if an equal-cost anchor
        # was excluded at the selection boundary. Use the original full ordering.
        complete = np.flatnonzero(count == n)
        boundary = selected_cost[complete].max(axis=1, keepdims=True)
        tied = ((cost[complete] == boundary).sum(axis=1) >
                (selected_cost[complete] == boundary).sum(axis=1))
        ambiguous = complete[tied]
        if ambiguous.size:
            result[ambiguous] = regional_scale(queries[ambiguous], query_z[ambiguous], *full_samples)
    return result


def regional_scale_image(depth, samples, *, tiled=True):
    uv, net, ratio, global_scale = samples
    scales = np.full(depth.shape, global_scale, dtype=np.float32)
    if not tiled:
        y, x = np.nonzero(np.isfinite(depth) & (depth > 0))
        for start in range(0, len(x), 4096):
            block = slice(start, start + 4096)
            u, v = x[block], y[block]
            scales[v, u] = regional_scale(np.column_stack((u, v)), depth[v, u], *samples)
        return scales

    height, width = depth.shape
    net_log = np.log(net)
    # Expand the broad-phase depth interval slightly for floating-point roundoff.
    gap = REGIONAL_LOG_GAP + 1e-12
    size = REGIONAL_TILE_SIZE
    for y in range(0, height, size):
        bottom = min(y + size, height)
        dy = np.maximum(np.maximum(y - uv[:, 1], uv[:, 1] - (bottom - 1)), 0)
        for x in range(0, width, size):
            right = min(x + size, width)
            dx = np.maximum(np.maximum(x - uv[:, 0], uv[:, 0] - (right - 1)), 0)
            candidates = dx**2 + dy**2 <= REGIONAL_RADIUS**2
            # Fewer than six anchors give zero regional weight in the original rule.
            if np.count_nonzero(candidates) < 6:
                continue
            block = depth[y:bottom, x:right]
            by, bx = np.nonzero(np.isfinite(block) & (block > 0))
            if not len(by):
                continue
            values = block[by, bx]
            low, high = np.log(np.array([values.min(), values.max()], dtype=np.float64))
            candidates &= (net_log >= low - gap) & (net_log <= high + gap)
            if np.count_nonzero(candidates) < 6:
                continue
            u, v = bx + x, by + y
            scales[v, u] = regional_scale(
                np.column_stack((u, v)), values, uv[candidates], net[candidates],
                ratio[candidates], global_scale, full_samples=samples,
            )
    return scales


def correct_regionally(depth, anchors, global_scale, *, tiled=True, image_scales=None):
    """Validate local scaling against held-out anchors before applying it to pixels."""
    uv, net, ratio, fit = sample_anchors(depth, anchors)
    center = np.median(ratio[fit])
    tolerance = np.clip(3 * 1.4826 * np.median(abs(ratio[fit] - center)) / center, 0.10, 0.35)
    selected = fit & (abs(ratio / center - 1) <= tolerance)
    info = {"method": "global", "local_pixel_fraction": 0.0}
    if selected.sum() < 8 or (~fit).sum() < 4:
        return None, {**info, "reason": "insufficient_local_support"}
    samples = (uv[selected], net[selected], ratio[selected], global_scale)
    scales = regional_scale(uv[~fit], net[~fit], *samples)
    global_error = np.percentile(abs(global_scale / ratio[~fit] - 1), [50, 90])
    local_error = np.percentile(abs(scales / ratio[~fit] - 1), [50, 90])
    info.update(global_holdout_error=global_error.tolist(), regional_holdout_error=local_error.tolist())
    if (local_error[0] >= global_error[0] or local_error[1] > global_error[1] + 0.01
            or local_error[1] > 0.35):
        return None, {**info, "reason": "holdout_did_not_improve"}

    if image_scales is None:
        scales = regional_scale_image(depth, samples, tiled=tiled)
    else:
        scales = image_scales(depth, samples)
    return depth * scales, {**info, "method": "regional", "local_pixel_fraction":
                            float(np.mean(scales != np.float32(global_scale)))}
