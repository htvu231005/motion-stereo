#include "step2/camera_calibration.hpp"
#include "step2/motion_stereo.hpp"
#ifdef STEP2_WITH_DEPTH
#include "step2/depth.hpp"
#endif
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
struct Options {
    std::filesystem::path reference;
    std::filesystem::path current;
    std::filesystem::path calibration;
    std::filesystem::path output;
    std::filesystem::path depth_model;
    std::filesystem::path matches;
    std::filesystem::path anchors_report;
    std::filesystem::path raw_depth;
    std::string stage = "geometry";
    step2::MotionStereoConfig geometry;
};

Options parse_options(int argc, char* argv[]) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string flag = argv[index];
        if (index + 1 >= argc) throw std::invalid_argument("Missing value for " + flag);
        const std::string value = argv[++index];
        if (value.empty()) throw std::invalid_argument("Empty value for " + flag);
        if (flag == "--reference")
            options.reference = value;
        else if (flag == "--current")
            options.current = value;
        else if (flag == "--calibration")
            options.calibration = value;
        else if (flag == "--output")
            options.output = value;
        else if (flag == "--depth-model")
            options.depth_model = value;
        else if (flag == "--matches")
            options.matches = value;
        else if (flag == "--stage")
            options.stage = value;
        else if (flag == "--anchors-report")
            options.anchors_report = value;
        else if (flag == "--raw-depth")
            options.raw_depth = value;
        else if (flag == "--baseline-m") {
            std::size_t consumed = 0;
            options.geometry.baseline_m = std::stod(value, &consumed);
            if (consumed != value.size()) throw std::invalid_argument("Invalid baseline in meters.");
        } else
            throw std::invalid_argument("Unknown option: " + flag);
    }
    if (options.output.empty())
        throw std::invalid_argument("Provide --output NEW_DIRECTORY.");
    if (options.stage == "geometry") {
        if (options.reference.empty() || options.current.empty() || options.calibration.empty())
            throw std::invalid_argument("Provide --reference --current --calibration --baseline-m.");
    } else if (options.stage == "depth-raw") {
        if (options.current.empty() || options.depth_model.empty())
            throw std::invalid_argument("Provide --current and --depth-model.");
    } else if (options.stage == "depth-corrected") {
        if (options.anchors_report.empty() || options.raw_depth.empty())
            throw std::invalid_argument("Provide --anchors-report and --raw-depth.");
    } else {
        throw std::invalid_argument("Unknown stage: " + options.stage);
    }
#ifndef STEP2_WITH_DEPTH
    if (!options.depth_model.empty() || options.stage != "geometry")
        throw std::invalid_argument("Rebuild with BUILD_YOLO=ON for depth processing.");
#endif
    if (std::filesystem::exists(options.output)) {
        throw std::invalid_argument(
            "Output directory already exists; choose a new --output to preserve results.");
    }
    return options;
}

void save_image(const std::filesystem::path& path, const cv::Mat& image) {
    if (!cv::imwrite(path.string(), image)) throw std::runtime_error("Cannot write " + path.string());
}

void write_scale(cv::FileStorage& file, const step2::MotionDepthScale& scale) {
    file << "status" << scale.status << "s" << scale.scale << "fit_pairs"
         << scale.fit_pairs << "check_pairs" << scale.check_pairs << "occupied_cells_4x3"
         << scale.occupied_cells << "check_median_relative_error" << scale.check_median_relative_error
         << "check_p90_relative_error" << scale.check_p90_relative_error;
}

#ifdef STEP2_WITH_DEPTH
void save_depth(const std::filesystem::path& path, const cv::Mat& depth,
                const std::string& fingerprint) {
    cv::FileStorage file(path.string(), cv::FileStorage::WRITE);
    if (!file.isOpened()) throw std::runtime_error("Cannot write " + path.string());
    file << "units" << "meters" << "coordinate_frame" << "current_camera_optical"
         << "current_fingerprint" << fingerprint << "depth_m" << depth;
    file.release();
}

int run_raw_depth(const Options& options) {
    const auto current = cv::imread(options.current.string(), cv::IMREAD_COLOR);
    if (current.empty()) throw std::invalid_argument("Could not read the current image.");
    step2::DepthEstimator estimator(options.depth_model);
    const auto depth = estimator.run(current);
    std::filesystem::create_directories(options.output);
    save_depth(options.output / "depth_raw_m.yml.gz", depth, step2::motion_image_fingerprint(current));
    save_image(options.output / "depth_raw_color.png", step2::colorize_depth(depth));
    return 0;
}


int run_depth_correction(const Options& options) {
    const cv::FileStorage geometry(options.anchors_report.string(), cv::FileStorage::READ);
    const cv::FileStorage raw(options.raw_depth.string(), cv::FileStorage::READ);
    if (!geometry.isOpened() || !raw.isOpened())
        throw std::invalid_argument("Could not read the anchor report and raw depth.");
    const auto fingerprint = static_cast<std::string>(geometry["current_fingerprint"]);
    if (static_cast<std::string>(geometry["status"]) != "anchors_candidate_measured_baseline" ||
        fingerprint.empty() || static_cast<std::string>(raw["current_fingerprint"]) != fingerprint ||
        static_cast<std::string>(raw["units"]) != "meters" ||
        static_cast<std::string>(raw["coordinate_frame"]) != "current_camera_optical") {
        throw std::invalid_argument("Expected accepted anchors and metric raw depth from the same B image.");
    }
    const auto nodes = geometry["anchors"];
    if (!nodes.isSeq()) throw std::invalid_argument("Missing anchor sequence.");
    std::vector<step2::MotionAnchor> anchors;
    for (const auto& node : nodes) {
        const auto pixel = node["current_uv"];
        const auto xyz = node["current_xyz_m"];
        if (pixel.size() != 2 || xyz.size() != 3)
            throw std::invalid_argument("Invalid anchor in geometry report.");
        step2::MotionAnchor anchor;
        anchor.pixels.current = {static_cast<double>(pixel[0]), static_cast<double>(pixel[1])};
        anchor.current_xyz_m[2] = static_cast<double>(xyz[2]);
        anchors.push_back(anchor);
    }
    cv::Mat depth;
    raw["depth_m"] >> depth;
    const auto scale = step2::fit_motion_depth_scale(anchors, depth);
    std::filesystem::create_directories(options.output);
    cv::FileStorage report((options.output / "depth_scale.json").string(), cv::FileStorage::WRITE);
    if (!report.isOpened()) throw std::runtime_error("Cannot create depth_scale.json.");
    write_scale(report, scale);
    report.release();
    std::cout << "Depth scale: " << scale.status << " | s=" << scale.scale << '\n';
    if (scale.status != "scale_candidate_passed_internal_check") return 2;
    const cv::Mat corrected = depth * scale.scale;
    save_depth(options.output / "depth_corrected_m.yml.gz", corrected, fingerprint);
    save_image(options.output / "depth_corrected_color.png", step2::colorize_depth(corrected));
    return 0;
}
#endif

void save_preview(const std::filesystem::path& path, const cv::Mat& reference, const cv::Mat& current,
                  const step2::MotionStereoResult& result) {
    cv::Mat preview;
    cv::hconcat(reference, current, preview);
    cv::copyMakeBorder(preview, preview, 32, 0, 0, 0, cv::BORDER_CONSTANT, cv::Scalar(20, 20, 20));
    const int stride = std::max(1, static_cast<int>(result.anchors.size()) / 20);
    for (std::size_t index = 0; index < result.anchors.size(); ++index) {
        const auto& anchor = result.anchors[index];
        const cv::Point first(cvRound(anchor.pixels.reference.x), cvRound(anchor.pixels.reference.y) + 32);
        const cv::Point second(cvRound(anchor.pixels.current.x) + current.cols,
                               cvRound(anchor.pixels.current.y) + 32);
        cv::circle(preview, first, 2, {0, 255, 255}, -1);
        cv::circle(preview, second, 2, {0, 255, 255}, -1);
        if (index % static_cast<std::size_t>(stride) == 0) {
            cv::line(preview, first, second, {0, 160, 0}, 1, cv::LINE_AA);
            const auto label = cv::format("Z=%.2fm", anchor.current_xyz_m[2]);
            int baseline = 0;
            const auto size = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.38, 1, &baseline);
            const cv::Point origin(std::clamp(second.x + 4, current.cols + 4, preview.cols - size.width - 4),
                                   std::clamp(second.y - 3, 34 + size.height, preview.rows - baseline - 2));
            cv::putText(preview, label, origin, cv::FONT_HERSHEY_SIMPLEX, 0.38, {0, 255, 255}, 1,
                        cv::LINE_AA);
        }
    }
    cv::putText(preview, "REFERENCE | CURRENT: optical Z anchors | " + result.status, {8, 22},
                cv::FONT_HERSHEY_SIMPLEX, 0.48, {255, 255, 255}, 1, cv::LINE_AA);
    save_image(path, preview);
}

void save_report(const Options& options, const step2::MotionStereoResult& result,
                 const step2::MotionDepthScale& scale, const step2::CameraCalibration& camera,
                 const std::string& fingerprint) {
    cv::FileStorage file((options.output / "motion_stereo.json").string(),
                         cv::FileStorage::WRITE | cv::FileStorage::FORMAT_JSON);
    if (!file.isOpened()) throw std::runtime_error("Cannot create motion_stereo.json.");
    std::string matcher = "orb";
    if (!options.matches.empty()) {
        const cv::FileStorage matches(options.matches.string(), cv::FileStorage::READ);
        matcher = static_cast<std::string>(matches["matcher"]);
    }
    file << "status" << result.status << "reference_image"
         << std::filesystem::absolute(options.reference).string() << "current_image"
         << std::filesystem::absolute(options.current).string() << "current_fingerprint" << fingerprint
         << "calibration_file"
         << std::filesystem::absolute(options.calibration).string() << "calibration_status" << camera.status
         << "camera_matrix" << camera.camera_matrix << "baseline_m" << options.geometry.baseline_m
         << "scale_source" << "user_measured_camera_center_baseline"
         << "coordinate_frame" << "current_camera_optical" << "units" << "meters"
         << "transform_convention" << "P_current = R * P_reference + t"
         << "R_reference_to_current" << result.rotation << "t_reference_to_current_m" << result.translation_m
         << "matcher" << matcher << "matches_file"
         << (options.matches.empty() ? "not_used" : std::filesystem::absolute(options.matches).string())
         << "input_matches" << result.matches << "homography_inliers" << result.homography_inliers
         << "pose_inliers" << result.pose_inliers << "min_parallax_deg" << options.geometry.min_parallax_deg
         << "max_reprojection_px" << options.geometry.max_reprojection_px << "depth_model"
         << (options.depth_model.empty() ? "not_requested"
                                         : std::filesystem::absolute(options.depth_model).string())
         << "anchors" << "[";
    for (const auto& anchor : result.anchors) {
        file << "{" << "reference_uv" << "[" << anchor.pixels.reference.x << anchor.pixels.reference.y << "]"
             << "current_uv" << "[" << anchor.pixels.current.x << anchor.pixels.current.y << "]"
             << "current_xyz_m" << "[" << anchor.current_xyz_m[0] << anchor.current_xyz_m[1]
             << anchor.current_xyz_m[2] << "]" << "Z_m" << anchor.current_xyz_m[2] << "L_camera_m"
             << cv::norm(anchor.current_xyz_m) << "parallax_deg" << anchor.parallax_deg << "reprojection_px"
             << anchor.reprojection_px << "}";
    }
    file << "]" << "depth_scale" << "{";
    write_scale(file, scale);
    file << "}"
         << "limitations"
         << "Experimental candidates; static scene and measured baseline assumed. Internal checks do not "
            "verify physical accuracy. No automatic floor contact, IPM switching or robot integration. "
            "Snapshot filenames identify the pair; hardware timestamps are not available.";
    file.release();
}
} // namespace

int main(int argc, char* argv[]) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--help") {
            std::cout
                << "step2_motion_stereo --reference first.png --current second.png\n"
                   "  --calibration undistorted_camera.json --baseline-m 0.10 --output NEW_DIRECTORY\n"
                   "  [--depth-model motion_stereo/models/depth_anything_v2_metric_hypersim_vits_640x480.onnx]\n"
                   "  [--matches matches.json]   Import SuperPoint/LightGlue pairs; otherwise use ORB.\n"
                   "  --stage depth-raw --current second.png --depth-model model.onnx --output NEW_DIRECTORY\n"
                   "  --stage depth-corrected --anchors-report motion_stereo.json --raw-depth depth_raw_m.yml.gz\n"
                   "    --output NEW_DIRECTORY\n"
                   "Use clean already-undistorted images and their matching K. No GUI or TCP listener.\n"
                   "Baseline is measured camera-center displacement, NOT guessed from constant height.\n"
                   "Exit 0: requested geometry/scale checks passed; 2: insufficient/failed evidence; 1: "
                   "input/runtime error.\n";
            return 0;
        }
        const auto options = parse_options(argc, argv);
#ifdef STEP2_WITH_DEPTH
        if (options.stage == "depth-raw") return run_raw_depth(options);
        if (options.stage == "depth-corrected") return run_depth_correction(options);
#endif
        cv::FileStorage metadata(options.calibration.string(), cv::FileStorage::READ);
        if (!metadata.isOpened() || static_cast<int>(metadata["already_undistorted"]) != 1) {
            throw std::invalid_argument("Use undistorted_camera.json from the SAME capture session.");
        }
        const auto camera = step2::parse_camera_calibration(metadata.root());
        if (cv::norm(camera.distortion) != 0)
            throw std::invalid_argument("Corrected image metadata must have zero distortion.");
        const auto reference = cv::imread(options.reference.string(), cv::IMREAD_COLOR);
        const auto current = cv::imread(options.current.string(), cv::IMREAD_COLOR);
        if (reference.empty() || current.empty() || reference.size() != camera.image_size ||
            current.size() != camera.image_size) {
            throw std::invalid_argument("Both images must exist and match calibration dimensions.");
        }
        const auto matches = options.matches.empty()
                                 ? step2::match_motion_features(reference, current)
                                 : step2::read_motion_matches(options.matches, reference, current);
        const auto result = step2::estimate_motion_anchors(matches, camera.camera_matrix, options.geometry);
        if (!std::filesystem::create_directories(options.output)) {
            throw std::runtime_error("Could not create new output directory.");
        }
        const auto fingerprint = step2::motion_image_fingerprint(current);
        step2::MotionDepthScale scale;
        scale.status = "not_requested";
        bool accepted = result.status == "anchors_candidate_measured_baseline";
#ifdef STEP2_WITH_DEPTH
        if (!options.depth_model.empty() && accepted) {
            step2::DepthEstimator estimator(options.depth_model);
            const auto raw_depth = estimator.run(current);
            save_depth(options.output / "depth_raw_m.yml.gz", raw_depth, fingerprint);
            save_image(options.output / "depth_raw_color.png", step2::colorize_depth(raw_depth));
            scale = step2::fit_motion_depth_scale(result.anchors, raw_depth);
            accepted = scale.status == "scale_candidate_passed_internal_check";
            if (accepted) {
                const cv::Mat corrected = raw_depth * scale.scale;
                save_depth(options.output / "depth_corrected_m.yml.gz", corrected, fingerprint);
                // Corrected values can exceed the raw model's 20m range; preserve them in YAML.
                save_image(options.output / "depth_corrected_color.png", step2::colorize_depth(corrected));
            }
            std::cout << "Depth scale: " << scale.status << " | s=" << scale.scale
                      << " | held-out median relative error=" << scale.check_median_relative_error
                      << " | p90=" << scale.check_p90_relative_error << '\n';
        } else if (!options.depth_model.empty())
            scale.status = "not_run_geometry_rejected";
#endif
        save_report(options, result, scale, camera, fingerprint);
        save_preview(options.output / "anchors.png", reference, current, result);
        std::cout << "Motion Stereo: " << result.status << " | matches=" << result.matches
                  << " | pose inliers=" << result.pose_inliers << " | anchors=" << result.anchors.size()
                  << "\nMeasured baseline=" << std::setprecision(6) << options.geometry.baseline_m
                  << " m | current-camera XYZ, optical Z; no floor OA computed.\n"
                  << "Saved: " << std::filesystem::absolute(options.output).string() << '\n';
        return accepted ? 0 : 2;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Motion Stereo failed: %s\n", error.what());
        return 1;
    } catch (...) {
        std::fputs("Motion Stereo failed: unknown exception.\n", stderr);
        return 1;
    }
}
