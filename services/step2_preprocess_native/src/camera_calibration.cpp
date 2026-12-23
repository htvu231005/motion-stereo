#include "step2/camera_calibration.hpp"
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace step2 {
CameraCalibration parse_camera_calibration(const cv::FileNode& root) {
    CameraCalibration calibration;
    int width = 0;
    int height = 0;
    root["camera_matrix"] >> calibration.camera_matrix;
    root["distortion_coefficients"] >> calibration.distortion;
    root["image_width"] >> width;
    root["image_height"] >> height;
    if (!root["status"].empty()) root["status"] >> calibration.status;
    const auto& camera_matrix = calibration.camera_matrix;
    const auto& distortion = calibration.distortion;
    if (width <= 0 || height <= 0 || camera_matrix.size() != cv::Size(3, 3) ||
        camera_matrix.type() != CV_64FC1 || distortion.type() != CV_64FC1 ||
        distortion.total() != 5 || (distortion.rows != 1 && distortion.cols != 1) ||
        !cv::checkRange(camera_matrix) || !cv::checkRange(distortion)) {
        throw std::invalid_argument("Expected image size, 3x3 float64 K and 5 distortion coefficients.");
    }
    if (camera_matrix.at<double>(0, 0) <= 0 || camera_matrix.at<double>(1, 1) <= 0 ||
        camera_matrix.at<double>(0, 1) != 0 || camera_matrix.at<double>(1, 0) != 0 ||
        camera_matrix.at<double>(2, 0) != 0 || camera_matrix.at<double>(2, 1) != 0 ||
        camera_matrix.at<double>(2, 2) != 1) {
        throw std::invalid_argument("Invalid pinhole camera matrix.");
    }
    calibration.image_size = cv::Size(width, height);
    // newCameraMatrix = K: mọi pixel đầu ra dùng cùng nội tại này, không crop ROI.
    cv::initUndistortRectifyMap(camera_matrix, distortion, cv::Mat(), camera_matrix,
                               calibration.image_size, CV_32FC1,
                               calibration.map_x, calibration.map_y);
    return calibration;
}

CameraCalibration load_camera_calibration(const std::filesystem::path& path) {
    cv::FileStorage file(path.string(), cv::FileStorage::READ);
    if (!file.isOpened()) throw std::runtime_error("Cannot open calibration: " + path.string());
    return parse_camera_calibration(file.root());
}

cv::Mat CameraCalibration::undistort(const cv::Mat& image) const {
    if (image.empty() || image.type() != CV_8UC3 || image.size() != image_size) {
        throw std::invalid_argument("Expected BGR image matching the calibrated camera dimensions.");
    }
    cv::Mat corrected;
    cv::remap(image, corrected, map_x, map_y, cv::INTER_LINEAR);
    return corrected;
}
}  // namespace step2
