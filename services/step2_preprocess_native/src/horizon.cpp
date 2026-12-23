#include "step2/horizon.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace step2 {
cv::Vec3d calculate_horizon_line(const cv::Mat& camera_matrix,
                                double pitch_down_deg, double roll_deg) {
    if (camera_matrix.size() != cv::Size(3, 3) || camera_matrix.type() != CV_64FC1 ||
        !cv::checkRange(camera_matrix) || !std::isfinite(pitch_down_deg) || !std::isfinite(roll_deg)) {
        throw std::invalid_argument("Horizon requires finite angles and a 3x3 float64 camera matrix.");
    }
    const cv::Matx33d intrinsics(
        camera_matrix.at<double>(0, 0), camera_matrix.at<double>(0, 1), camera_matrix.at<double>(0, 2),
        camera_matrix.at<double>(1, 0), camera_matrix.at<double>(1, 1), camera_matrix.at<double>(1, 2),
        camera_matrix.at<double>(2, 0), camera_matrix.at<double>(2, 1), camera_matrix.at<double>(2, 2));
    bool invertible = false;
    const auto inverse = intrinsics.inv(cv::DECOMP_LU, &invertible);
    if (!invertible) throw std::invalid_argument("Cannot compute horizon from singular intrinsics.");

    const double pitch = pitch_down_deg * CV_PI / 180.0;
    const double roll = roll_deg * CV_PI / 180.0;
    // Pháp tuyến hướng xuống của sàn trong hệ camera theo quy ước góc ở trên.
    const cv::Vec3d floor_normal(std::cos(pitch) * std::sin(roll),
                                 std::cos(pitch) * std::cos(roll), std::sin(pitch));
    return inverse.t() * floor_normal;
}

bool draw_horizon(cv::Mat& preview, const cv::Vec3d& line) {
    if (preview.empty()) return false;
    const double a = line[0];
    const double b = line[1];
    const double c = line[2];
    if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(c)) {
        throw std::invalid_argument("Horizon coefficients must be finite.");
    }
    std::vector<cv::Point> intersections;
    const auto add_if_inside = [&](double column, double row) {
        if (column >= 0 && column <= preview.cols - 1 && row >= 0 && row <= preview.rows - 1) {
            const cv::Point point(cvRound(column), cvRound(row));
            if (std::find(intersections.begin(), intersections.end(), point) == intersections.end()) {
                intersections.push_back(point);
            }
        }
    };
    // Tìm giao với bốn mép trước khi đổi sang số nguyên; tránh tràn số khi
    // đường gần thẳng đứng hoặc nằm rất xa ngoài khung ảnh.
    constexpr double epsilon = 1e-12;
    if (std::abs(b) > epsilon) {
        add_if_inside(0, -c / b);
        add_if_inside(preview.cols - 1, -(a * (preview.cols - 1) + c) / b);
    }
    if (std::abs(a) > epsilon) {
        add_if_inside(-c / a, 0);
        add_if_inside(-(b * (preview.rows - 1) + c) / a, preview.rows - 1);
    }
    if (intersections.size() < 2) return false;
    cv::line(preview, intersections.front(), intersections[1], cv::Scalar(255, 0, 255), 2, cv::LINE_AA);
    return true;
}
}  // namespace step2
