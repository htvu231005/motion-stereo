#pragma once

#include <opencv2/core.hpp>
#include <filesystem>
#include <string>

namespace step2 {
struct CameraCalibration {
    cv::Size image_size;
    cv::Mat camera_matrix;
    cv::Mat distortion;
    cv::Mat map_x;
    cv::Mat map_y;
    std::string status = "unspecified";

    // Đầu vào là BGR gốc. Đầu ra giữ kích thước và K, không crop hoặc xoay thêm.
    cv::Mat undistort(const cv::Mat& image) const;
};

// Đọc định dạng OpenCV, kiểm tra K/méo và tạo map một lần khi khởi động.
CameraCalibration parse_camera_calibration(const cv::FileNode& root);
CameraCalibration load_camera_calibration(const std::filesystem::path& path);
}  // namespace step2
