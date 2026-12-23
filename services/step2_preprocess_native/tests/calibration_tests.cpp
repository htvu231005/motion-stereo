#include "step2/camera_calibration.hpp"
#include <opencv2/calib3d.hpp>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

step2::CameraCalibration parse(const cv::Mat& matrix, const cv::Mat& distortion,
                               cv::Size size = {64, 48}) {
    cv::FileStorage writer(".json", cv::FileStorage::WRITE | cv::FileStorage::MEMORY |
                                    cv::FileStorage::FORMAT_JSON);
    writer << "image_width" << size.width << "image_height" << size.height
           << "camera_matrix" << matrix << "distortion_coefficients" << distortion
           << "status" << "test_calibration";
    cv::FileStorage reader(writer.releaseAndGetString(),
                            cv::FileStorage::READ | cv::FileStorage::MEMORY);
    return step2::parse_camera_calibration(reader.root());
}
}  // namespace

int main() {
    try {
        const cv::Mat matrix(cv::Matx33d(60, 0, 31, 0, 55, 23, 0, 0, 1));
        const cv::Mat zeros = cv::Mat::zeros(1, 5, CV_64F);
        const auto identity = parse(matrix, zeros);
        cv::Mat image(48, 64, CV_8UC3);
        cv::randu(image, cv::Scalar::all(0), cv::Scalar::all(255));
        const auto original = image.clone();
        require(cv::norm(identity.undistort(image), image, cv::NORM_INF) == 0,
                "Zero distortion must preserve pixels and orientation");

        const cv::Mat distortion(cv::Matx<double, 1, 5>(-0.3, 0.1, 0.001, -0.001, 0));
        const auto calibration = parse(matrix, distortion);
        const auto corrected = calibration.undistort(image);
        cv::Mat reference;
        cv::undistort(image, reference, matrix, distortion, matrix);
        require(corrected.size() == image.size() && calibration.status == "test_calibration" &&
                cv::norm(calibration.camera_matrix, matrix, cv::NORM_INF) == 0,
                "Keep image size, effective K and calibration provenance");
        require(cv::norm(corrected, reference, cv::NORM_L1) / (image.total() * image.channels()) < 0.2,
                "Cached remap must agree with direct undistort");
        require(cv::norm(image, original, cv::NORM_INF) == 0, "Do not change the raw image");

        // Map dùng để lấy mẫu từ ảnh gốc: chuyển điểm đó về ảnh khử méo phải về đúng pixel.
        const int column = 8;
        const int row = 10;
        const std::vector<cv::Point2f> source_points{{calibration.map_x.at<float>(row, column),
                                                     calibration.map_y.at<float>(row, column)}};
        std::vector<cv::Point2f> corrected_points;
        cv::undistortPoints(source_points, corrected_points, matrix, distortion, cv::noArray(), matrix);
        require(cv::norm(corrected_points[0] - cv::Point2f(column, row)) < 0.02,
                "Map and effective K must describe the same pixel coordinates");

        for (const cv::Mat& invalid : {cv::Mat(), cv::Mat(24, 32, CV_8UC3), cv::Mat(48, 64, CV_8UC1)}) {
            bool rejected = false;
            try { calibration.undistort(invalid); }
            catch (const std::invalid_argument&) { rejected = true; }
            require(rejected, "Reject empty, resized or non-BGR stream frames");
        }
        cv::Mat negative_focal = matrix.clone();
        negative_focal.at<double>(0, 0) = -1;
        bool rejected = false;
        try { parse(negative_focal, zeros); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "Reject invalid focal length");
        rejected = false;
        try { parse(matrix, cv::Mat::zeros(1, 4, CV_64F)); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "Require the supported five-coefficient lens model");
        std::cout << "Calibration parsing, image geometry, remap and invalid input checks passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Test failed: " << error.what() << '\n';
        return 1;
    }
}
