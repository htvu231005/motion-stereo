#pragma once

#include <opencv2/core.hpp>

namespace step2 {
// Ảnh đã khử méo: X phải, Y xuống, Z trước. Pitch dương chúc xuống;
// roll dương nghiêng cụm camera sang phải khi nhìn từ phía sau camera.
// Trả (a,b,c) của đường au + bv + c = 0, với l = K^(-T) n_camera.
cv::Vec3d calculate_horizon_line(const cv::Mat& camera_matrix,
                                double pitch_down_deg, double roll_deg);

// Vẽ phần đường nằm trong ảnh; trả false khi đường không cắt khung hình.
bool draw_horizon(cv::Mat& preview, const cv::Vec3d& line);
}  // namespace step2
