"""Back-project a saved Motion Stereo depth map into the current camera frame."""

import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
from run_motion_stereo import read_corrected_calibration, sha256


def embedded(array):
    return base64.b64encode(array.tobytes()).decode("ascii")


def export_point_cloud(
    depth_path: Path,
    image_path: Path,
    calibration_path: Path,
    output: Path,
    baseline_m: float,
    depth_scale: dict,
) -> dict:
    """Export optical Z and RGB using the effective intrinsics of image B."""
    calibration, K = read_corrected_calibration(calibration_path)
    depth = np.load(depth_path, allow_pickle=False)
    with Image.open(image_path) as original:
        image = original.convert("RGB")
    width, height = image.size
    if depth.shape != (height, width) or image.size != (
        calibration["image_width"],
        calibration["image_height"],
    ):
        raise ValueError("Depth, RGB and calibration resolutions must match.")

    valid = np.isfinite(depth) & (depth > 0)
    v, u = np.nonzero(valid)
    if not u.size:
        raise ValueError("Depth contains no finite positive pixels.")
    pixels = np.stack((u, v, np.ones(u.size)), axis=0).astype(np.float64)
    rays = np.linalg.solve(K, pixels)
    rays /= rays[2]
    xyz = np.ascontiguousarray((rays * depth[valid]).T, dtype="<f4")
    rgb = np.ascontiguousarray(np.asarray(image)[valid], dtype=np.uint8)
    np.testing.assert_array_equal(xyz[:, 2], depth[valid])
    projected = K @ xyz.T.astype(np.float64)
    reprojection_px = np.linalg.norm(
        (projected[:2] / projected[2]) - pixels[:2], axis=0
    )
    max_reprojection = float(reprojection_px.max())
    if max_reprojection > 0.001:
        raise ValueError(f"Reprojection failed: {max_reprojection} px")

    output.mkdir(parents=True, exist_ok=False)
    ply_path = output / "point-cloud.ply"
    vertices = np.empty(len(xyz), dtype=[("xyz", "<f4", (3,)), ("rgb", "u1", (3,))])
    vertices["xyz"], vertices["rgb"] = xyz, rgb
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        "comment units meters, frame current_camera_optical\n"
        "comment X right, Y down, Z forward, origin camera B\n"
        f"comment RGB {image_path.name}, depth {depth_path.name}\n"
        f"element vertex {len(vertices)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    ).encode()
    with ply_path.open("xb") as stream:
        stream.write(header)
        vertices.tofile(stream)
    restored = np.memmap(ply_path, mode="r", offset=len(header), dtype=vertices.dtype)
    np.testing.assert_array_equal(restored["xyz"], xyz)
    np.testing.assert_array_equal(restored["rgb"], rgb)

    report = {
        "run": output.parent.name,
        "depth_file": depth_path.name,
        "depth_sha256": sha256(depth_path),
        "rgb_file": image_path.name,
        "rgb_sha256": sha256(image_path),
        "calibration_file": calibration_path.name,
        "calibration_status": calibration.get("status", "unspecified"),
        "units": "meters",
        "axes": {"X": "image right", "Y": "image down", "Z": "optical axis forward"},
        "camera_matrix": K.tolist(),
        "width": width,
        "height": height,
        "points": len(xyz),
        "min": xyz.min(axis=0).tolist(),
        "max": xyz.max(axis=0).tolist(),
        "max_reprojection_px": max_reprojection,
        "baseline_m": baseline_m,
        "existing_depth_scale": depth_scale,
    }
    (output / "projection-report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    preview = io.BytesIO()
    image.save(preview, format="JPEG", quality=90)
    pixel_ids = np.asarray(v * width + u, dtype="<u4")
    viewer = (
        Path(__file__)
        .with_name("motion_stereo_viewer.html")
        .read_text(encoding="utf-8")
    )
    replacements = {
        "__REPORT__": json.dumps(report, ensure_ascii=False),
        "__XYZ__": embedded(xyz),
        "__RGB__": embedded(rgb),
        "__PIXELS__": embedded(pixel_ids) if not valid.all() else "",
        "__PHOTO__": base64.b64encode(preview.getvalue()).decode("ascii"),
    }
    for token, value in replacements.items():
        if viewer.count(token) != 1:
            raise ValueError(f"Missing or repeated viewer token: {token}")
        viewer = viewer.replace(token, value)
    (output / "motion-stereo-3d.html").write_text(viewer, encoding="utf-8")

    print(
        f"Verified {len(xyz):,} PLY vertices | max reprojection: {max_reprojection:.7f} px"
    )
    return report
