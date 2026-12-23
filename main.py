"""Single entry point for the modular Motion Stereo + Depth Anything pipeline."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from time import perf_counter

from pipeline.common import load_capture, load_pipeline_config, ms_since, resolve_path
from pipeline.step1_features import FeatureMatcher
from pipeline.step2_geometry import GeometryEstimator
from pipeline.step3_depth_trt import DepthEstimatorTRT
from pipeline.step4_scale_refine import ScaleCorrector
from pipeline.step5_output import (
    evaluate_landmark,
    save_benchmark_output,
    save_pair_output,
    summarize_benchmark,
)


def run_one_pair(
    pair,
    baseline_m: float,
    matcher: FeatureMatcher,
    geometry: GeometryEstimator,
    depth_trt: DepthEstimatorTRT,
    corrector: ScaleCorrector,
) -> tuple[dict, object]:
    """Execute Step 1 -> Step 4 completely in RAM and return per-stage metrics + depth map."""
    total_start = perf_counter()

    stage = perf_counter()
    matches = matcher.run(pair)
    metrics = {"matches": len(matches), "features_matching_ms": ms_since(stage)}

    stage = perf_counter()
    geom_status, anchors = geometry.run(pair, matches, baseline_m)
    metrics.update(anchors=len(anchors), geometry_ms=ms_since(stage))
    if geom_status != "anchors_candidate_measured_baseline":
        return {**metrics, "status": geom_status, "total_ms": ms_since(total_start)}, None

    stage = perf_counter()
    depth_trt.prepare_image(pair.current)
    metrics["depth_prepare_ms"] = ms_since(stage)

    stage = perf_counter()
    raw_depth = depth_trt.infer_prepared()
    metrics["depth_inference_copy_ms"] = ms_since(stage)

    stage = perf_counter()
    corrected, scale = corrector.run(raw_depth, anchors)
    metrics["correction_ms"] = ms_since(stage)

    status = scale.get("method", "global") if corrected is not None else scale["status"]
    metrics.update(status=status, total_ms=ms_since(total_start), scale_report=scale)
    return metrics, corrected


def run_single_mode(args, config, matcher, geometry, depth_trt, corrector) -> int:
    capture_dir = resolve_path(config["capture_dir"])
    ref_name = args.ref or config["reference_image"]
    cur_name = args.cur or config["current_image"]
    baseline_m = float(args.baseline_m if args.baseline_m is not None else config["baseline_m"])

    pair = load_capture(capture_dir, (1, 2), (ref_name, cur_name))
    metrics, corrected = run_one_pair(pair, baseline_m, matcher, geometry, depth_trt, corrector)
    landmark = evaluate_landmark(pair, corrected, config["output"].get("evaluate_pipe_landmark", True))
    metrics.update(landmark)
    metrics.update(reference=ref_name, current=cur_name, baseline_m=baseline_m)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = resolve_path(args.output or (resolve_path(config["output"]["directory"]) / f"run_pair_{stamp}"))
    save_pair_output(out_dir, config, pair, corrected, metrics)
    print(json.dumps(metrics, indent=2), flush=True)
    print(f"Output: {out_dir}", flush=True)
    return 0 if corrected is not None else 2


def run_benchmark_mode(args, config, matcher, geometry, depth_trt, corrector) -> int:
    capture_dir = resolve_path(config["capture_dir"])
    bench_cfg = config["benchmark"]
    offsets = bench_cfg["offsets_cm"]
    all_frames = sorted(set(bench_cfg["warmup_frames"]) | set(bench_cfg["measured_frames"]))
    pairs = {frame: load_capture(capture_dir, (frame, 1)) for frame in all_frames}
    eval_landmark = config["output"].get("evaluate_pipe_landmark", True)

    rows = []
    for phase, frames in (("warmup", bench_cfg["warmup_frames"]), ("measured", bench_cfg["measured_frames"])):
        for frame in frames:
            baseline_m = math.hypot(*offsets[frame - 2]) / 100.0
            pair = pairs[frame]
            metrics, corrected = run_one_pair(pair, baseline_m, matcher, geometry, depth_trt, corrector)
            metrics.pop("scale_report", None)
            metrics.update(phase=phase, reference=f"{frame:04d}", baseline_cm=baseline_m * 100.0)
            metrics.update(evaluate_landmark(pair, corrected, eval_landmark))
            rows.append(metrics)
            print(f"{phase:8} {frame:04d} -> 0001 | {metrics['status']} | {metrics['total_ms']:.1f} ms", flush=True)

    summary = summarize_benchmark(rows, config)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = resolve_path(
        args.output or (resolve_path(config["output"]["directory"]) / f"benchmark_{config['features']['matcher']}_{stamp}")
    )
    save_benchmark_output(out_dir, rows, summary)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Output: {out_dir}", flush=True)
    return 0 if summary["successful_pairs"] else 2


def main() -> int:
    parser = argparse.ArgumentParser(description="Modular Motion Stereo + Depth Anything pipeline")
    parser.add_argument("--config", default="config.json", help="Path to JSON config file")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pair", action="store_true", help="Run a single pair from config or CLI")
    mode.add_argument("--benchmark", action="store_true", help="Run the 16-pair benchmark suite")
    parser.add_argument("--ref", help="Override reference image filename")
    parser.add_argument("--cur", help="Override current image filename")
    parser.add_argument("--baseline-m", type=float, help="Override baseline in meters")
    parser.add_argument("--matcher", choices=("superpoint-lightglue", "xfeat-mnn"), help="Override matcher")
    parser.add_argument("--he-px", type=float, help="Override Homography/Essential threshold (px)")
    parser.add_argument("--reproj-px", type=float, help="Override 3D reprojection threshold (px)")
    parser.add_argument("--output", help="New output directory")
    args = parser.parse_args()

    config = load_pipeline_config(args.config)
    if args.matcher:
        config["features"]["matcher"] = args.matcher
    if args.he_px is not None:
        config["geometry"]["homography_essential_px"] = args.he_px
    if args.reproj_px is not None:
        config["geometry"]["max_reprojection_px"] = args.reproj_px

    matcher = FeatureMatcher(config)
    geometry = GeometryEstimator(config)
    depth_trt = DepthEstimatorTRT(config)
    corrector = ScaleCorrector(config, library=geometry.library)

    run_bench = args.benchmark or (not args.pair and config.get("mode") == "benchmark")
    if run_bench:
        return run_benchmark_mode(args, config, matcher, geometry, depth_trt, corrector)
    return run_single_mode(args, config, matcher, geometry, depth_trt, corrector)


if __name__ == "__main__":
    raise SystemExit(main())
