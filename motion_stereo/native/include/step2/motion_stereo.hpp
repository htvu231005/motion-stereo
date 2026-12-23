#pragma once

#include <opencv2/core.hpp>
#include <filesystem>
#include <string>
#include <vector>

namespace step2 {
struct MotionMatch {
    cv::Point2d reference;
    cv::Point2d current;
};

struct MotionStereoConfig {
    double baseline_m = 0; // Khoang cach thang giua HAI TAM camera, do bang thuoc.
    double min_parallax_deg = 1.0;
    double homography_essential_px = 1.35;
    double max_reprojection_px = 1.5;
    int min_anchors = 12;
};

struct MotionAnchor {
    MotionMatch pixels;
    cv::Vec3d current_xyz_m;
    double parallax_deg = 0;
    double reprojection_px = 0;
};

struct MotionStereoResult {
    std::string status = "insufficient_matches";
    int matches = 0;
    int homography_inliers = 0;
    int pose_inliers = 0;
    cv::Mat rotation = cv::Mat::eye(3, 3, CV_64F);
    cv::Mat translation_m = cv::Mat::zeros(3, 1, CV_64F);
    std::vector<MotionAnchor> anchors;
};

struct MotionDepthScale {
    std::string status = "insufficient_depth_pairs";
    double scale = 0;
    int fit_pairs = 0;
    int check_pairs = 0;
    int occupied_cells = 0;
    double check_median_relative_error = 0;
    double check_p90_relative_error = 0;
};

// Hai anh cung K, da khu meo, canh tinh. ORB + ratio test + ghep hai chieu.
std::vector<MotionMatch> match_motion_features(const cv::Mat& reference, const cv::Mat& current);

// Rang buoc cap diem AI voi DUNG noi dung hai anh da khu meo.
// FNV-1a chi de phat hien ghep nham anh, khong phai chu ky bao mat.
std::string motion_image_fingerprint(const cv::Mat& image);
std::vector<MotionMatch> read_motion_matches(const std::filesystem::path& path, const cv::Mat& reference,
                                             const cv::Mat& current);

// Uoc luong R/huong t tu anh; do dai t lay TU THUOC, khong tu depth/IMU.
// P_current = R * P_reference + t. Moi neo thuoc toa do anh CURRENT.
MotionStereoResult estimate_motion_anchors(const std::vector<MotionMatch>& matches,
                                           const cv::Mat& camera_matrix, const MotionStereoConfig& config);

// Chi fit tren 2/3 neo, kiem tra tren 1/3 neo con lai; khong sua ban do dau vao.
MotionDepthScale fit_motion_depth_scale(const std::vector<MotionAnchor>& anchors,
                                        const cv::Mat& current_depth_m);
} // namespace step2
