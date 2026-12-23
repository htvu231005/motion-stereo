#include "step2/motion_stereo.hpp"
#include <opencv2/calib3d.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

const cv::Mat camera(cv::Matx33d(604, 0, 311, 0, 560, 210, 0, 0, 1));

cv::Point2d pixel(const cv::Vec3d& point) {
    return {604 * point[0] / point[2] + 311, 560 * point[1] / point[2] + 210};
}

struct Scene {
    std::vector<step2::MotionMatch> matches;
    std::vector<cv::Vec3d> current_points;
};

Scene make_scene(const cv::Vec3d& translation, bool planar, const cv::Vec3d& rotation_vector) {
    cv::Matx33d rotation;
    cv::Rodrigues(rotation_vector, rotation);
    cv::RNG random(147);
    Scene scene;
    for (int index = 0; index < 240; ++index) {
        const double z = planar ? 2.0 : random.uniform(1.0, 4.0);
        const cv::Vec3d reference(random.uniform(-0.4, 0.4) * z, random.uniform(-0.25, 0.25) * z, z);
        const auto current = rotation * reference + translation;
        auto first = pixel(reference), second = pixel(current);
        first += cv::Point2d(random.gaussian(0.08), random.gaussian(0.08));
        second += cv::Point2d(random.gaussian(0.08), random.gaussian(0.08));
        scene.matches.push_back({first, second});
        scene.current_points.push_back(current);
    }
    return scene;
}

void check_reconstruction(const Scene& scene, const step2::MotionStereoResult& result,
                          const std::string& label) {
    require(result.status == "anchors_candidate_measured_baseline", "Need accepted metric anchor candidates");
    std::vector<double> errors;
    for (const auto& anchor : result.anchors) {
        const auto match = std::find_if(scene.matches.begin(), scene.matches.end(), [&](const auto& pair) {
            return pair.current == anchor.pixels.current;
        });
        require(match != scene.matches.end(), "Anchor must preserve the current-image pixel");
        const auto index = static_cast<std::size_t>(match - scene.matches.begin());
        errors.push_back(std::abs(anchor.current_xyz_m[2] / scene.current_points[index][2] - 1));
        require(anchor.reprojection_px <= 1.5 && anchor.parallax_deg >= 1,
                "All output anchors must pass reprojection and parallax");
    }
    std::sort(errors.begin(), errors.end());
    if (errors[errors.size() / 2] >= 0.05) {
        throw std::runtime_error(label +
                                 " median relative Z error=" + std::to_string(errors[errors.size() / 2]));
    }
}

void check_scale_fit() {
    cv::Mat depth(480, 640, CV_32F, cv::Scalar(4.0));
    std::vector<step2::MotionAnchor> anchors;
    for (int row = 0; row < 4; ++row) {
        for (int column = 0; column < 6; ++column) {
            step2::MotionAnchor anchor;
            anchor.pixels.current = cv::Point2d(40 + 100 * column, 40 + 100 * row);
            anchor.pixels.reference = {1, 1}; // Sampling the wrong frame/pixel must not pass silently.
            anchor.current_xyz_m = {0, 0, 2};
            anchors.push_back(anchor);
        }
    }
    // A gross training outlier must not change the median fit.
    anchors[1].current_xyz_m[2] = 19;
    const auto scale = step2::fit_motion_depth_scale(anchors, depth);
    require(scale.status == "scale_candidate_passed_internal_check" && std::abs(scale.scale - 0.5) < 1e-9,
            "Known factor0.5 and a fit outlier should produce s0.5");
    require(depth.at<float>(40, 40) == 4, "Fitting must preserve the raw map");
    for (std::size_t index = 0; index < anchors.size(); index += 3)
        anchors[index].current_xyz_m[2] = 4;
    require(step2::fit_motion_depth_scale(anchors, depth).status == "scale_failed_internal_check",
            "Held-out disagreement must reject correction");
    depth.setTo(std::numeric_limits<float>::quiet_NaN());
    require(step2::fit_motion_depth_scale(anchors, depth).status == "insufficient_depth_pairs",
            "Invalid network depth cannot form scale pairs");
}
} // namespace

int main() {
    try {
        cv::setRNGSeed(19);
        step2::MotionStereoConfig config;
        config.baseline_m = 0.12;
        const auto lateral = make_scene({-0.12, 0, 0}, false, {0.012, 0.025, -0.008});
        const auto result = step2::estimate_motion_anchors(lateral.matches, camera, config);
        check_reconstruction(lateral, result, "lateral");
        require(std::abs(cv::norm(result.translation_m) - 0.12) < 1e-10, "Baseline must come from the ruler");

        cv::setRNGSeed(19);
        config.baseline_m = 0.24;
        const auto doubled = step2::estimate_motion_anchors(lateral.matches, camera, config);
        require(doubled.anchors.size() == result.anchors.size(),
                "Scale change should preserve accepted correspondences");
        require(std::abs(doubled.anchors[0].current_xyz_m[2] / result.anchors[0].current_xyz_m[2] - 2) < 1e-8,
                "Doubling measured baseline must double reconstructed metric Z");

        config.baseline_m = 0.12;
        const auto forward = make_scene({0, 0, -0.12}, false, {0.005, -0.008, 0});
        check_reconstruction(forward, step2::estimate_motion_anchors(forward.matches, camera, config),
                             "forward");
        auto contaminated = lateral;
        for (std::size_t index = 0; index < contaminated.matches.size(); index += 10) {
            contaminated.matches[index].current = {50 + static_cast<double>(index), 400};
        }
        check_reconstruction(contaminated,
                             step2::estimate_motion_anchors(contaminated.matches, camera, config),
                             "outlier scene");
        const auto weak = make_scene({-0.001, 0, 0}, false, {0, 0, 0});
        require(step2::estimate_motion_anchors(weak.matches, camera, config).status !=
                    "anchors_candidate_measured_baseline",
                "Insufficient parallax must not generate trusted candidates");
        const auto plane = make_scene({-0.12, 0, 0}, true, {0, 0, 0});
        require(step2::estimate_motion_anchors(plane.matches, camera, config).status ==
                    "planar_scene_or_rotation_dominates",
                "Reject dominant planar scene ambiguity");
        const auto rotation = make_scene({0, 0, 0}, false, {0.02, 0.04, 0.01});
        require(step2::estimate_motion_anchors(rotation.matches, camera, config).status ==
                    "planar_scene_or_rotation_dominates",
                "Pure rotation cannot generate measured depth");
        require(step2::estimate_motion_anchors({}, camera, config).status == "insufficient_matches",
                "Empty matches must not generate anchors");
        cv::Mat blank(480, 640, CV_8UC3, cv::Scalar(0, 0, 0));
        require(step2::match_motion_features(blank, blank).empty(),
                "Blank images cannot produce feature matches");
        for (double invalid : {0.0, -0.1, std::numeric_limits<double>::quiet_NaN()}) {
            config.baseline_m = invalid;
            bool rejected = false;
            try {
                step2::estimate_motion_anchors(lateral.matches, camera, config);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            require(rejected, "Reject unknown or invalid metric baseline");
        }
        check_scale_fit();
        std::cout << "Motion geometry, scale ambiguity, degeneracies and held-out depth correction passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Motion Stereo test failed: %s\n", error.what());
        return 1;
    } catch (...) {
        std::fputs("Motion Stereo test failed: unknown exception.\n", stderr);
        return 1;
    }
}
