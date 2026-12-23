#include "step2/motion_stereo.hpp"

#include <cmath>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <vector>

#ifdef _WIN32
#define MOTION_EXPORT __declspec(dllexport)
#else
#define MOTION_EXPORT __attribute__((visibility("default")))
#endif

namespace {
int run_geometry_with_config(
    const double* pixel_pairs, int match_count, const double* camera_matrix,
    int width, int height, const step2::MotionStereoConfig& config,
    double* anchors_out, int* anchor_count, char* status, int status_capacity) noexcept {
    if (pixel_pairs == nullptr || camera_matrix == nullptr || anchors_out == nullptr ||
        anchor_count == nullptr || status == nullptr || status_capacity < 1) {
        return 1;
    }
    *anchor_count = 0;
    try {
        if (match_count < 0 || width <= 0 || height <= 0) {
            throw std::invalid_argument("Invalid image dimensions or match count.");
        }
        cv::Matx33d camera;
        for (int i = 0; i < 9; ++i) camera.val[i] = camera_matrix[i];
        std::vector<step2::MotionMatch> matches;
        matches.reserve(static_cast<std::size_t>(match_count));
        for (int i = 0; i < match_count; ++i) {
            const double* pair = pixel_pairs + 4 * i;
            for (int point = 0; point < 4; point += 2) {
                if (!std::isfinite(pair[point]) || !std::isfinite(pair[point + 1]) ||
                    pair[point] < 0 || pair[point] >= width ||
                    pair[point + 1] < 0 || pair[point + 1] >= height) {
                    throw std::invalid_argument("A correspondence is outside the image.");
                }
            }
            matches.push_back({{pair[0], pair[1]}, {pair[2], pair[3]}});
        }
        const auto result = step2::estimate_motion_anchors(matches, cv::Mat(camera), config);
        for (const auto& anchor : result.anchors) {
            *anchors_out++ = anchor.pixels.current.x;
            *anchors_out++ = anchor.pixels.current.y;
            for (int i = 0; i < 3; ++i) *anchors_out++ = anchor.current_xyz_m[i];
        }
        *anchor_count = static_cast<int>(result.anchors.size());
        std::snprintf(status, status_capacity, "%s", result.status.c_str());
        return result.status == "anchors_candidate_measured_baseline" ? 0 : 2;
    } catch (const std::exception& error) {
        std::snprintf(status, status_capacity, "%s", error.what());
        return 1;
    } catch (...) {
        std::snprintf(status, status_capacity, "%s", "Unknown geometry error.");
        return 1;
    }
}
} // namespace

// Each input match is (u_A, v_A, u_B, v_B). Each output anchor is (u_B, v_B, X, Y, Z).
extern "C" MOTION_EXPORT int motion_geometry_in_memory(
    const double* pixel_pairs, int match_count, const double* camera_matrix,
    int width, int height, double baseline_m, double* anchors_out,
    int* anchor_count, char* status, int status_capacity) noexcept {
    step2::MotionStereoConfig config;
    config.baseline_m = baseline_m;
    return run_geometry_with_config(pixel_pairs, match_count, camera_matrix, width, height, config,
                                    anchors_out, anchor_count, status, status_capacity);
}

extern "C" MOTION_EXPORT int motion_geometry_in_memory_configured(
    const double* pixel_pairs, int match_count, const double* camera_matrix,
    int width, int height, double baseline_m, double homography_essential_px,
    double max_reprojection_px, double min_parallax_deg, int min_anchors,
    double* anchors_out, int* anchor_count, char* status, int status_capacity) noexcept {
    step2::MotionStereoConfig config;
    config.baseline_m = baseline_m;
    config.homography_essential_px = homography_essential_px;
    config.max_reprojection_px = max_reprojection_px;
    config.min_parallax_deg = min_parallax_deg;
    config.min_anchors = min_anchors;
    return run_geometry_with_config(pixel_pairs, match_count, camera_matrix, width, height, config,
                                    anchors_out, anchor_count, status, status_capacity);
}
