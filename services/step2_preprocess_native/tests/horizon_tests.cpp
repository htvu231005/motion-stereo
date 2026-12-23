#include "step2/horizon.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
double row_at(const cv::Vec3d& line, double column) {
    return -(line[0] * column + line[2]) / line[1];
}
}  // namespace

int main() {
    try {
        const cv::Matx33d intrinsics(600, 0, 310, 0, 550, 210, 0, 0, 1);
        const cv::Mat matrix(intrinsics);
        const auto level = step2::calculate_horizon_line(matrix, 0, 0);
        require(std::abs(row_at(level, 0) - 210) < 1e-9 &&
                std::abs(row_at(level, 639) - 210) < 1e-9, "Level camera horizon passes through cy");
        const auto down = step2::calculate_horizon_line(matrix, 15, 0);
        require(std::abs(row_at(down, 310) - (210 - 550 * std::tan(CV_PI / 12))) < 1e-9,
                "Positive downward pitch raises horizon");
        const auto right_roll = step2::calculate_horizon_line(matrix, 15, 5);
        require(row_at(right_roll, 0) > row_at(right_roll, 639),
                "Positive right roll makes the horizon rise toward the image right");

        // Chiếu các hướng nằm ngang ngoài thực tế vào camera đã quay.
        // Các điểm tụ thu được phải nằm trên đường chân trời tính bằng pháp tuyến.
        const double pitch = 15 * CV_PI / 180;
        for (double roll_deg : {-8.0, 0.0, 8.0}) {
            const double roll = roll_deg * CV_PI / 180;
            const cv::Matx33d pitch_rotation(1, 0, 0, 0, std::cos(pitch), -std::sin(pitch),
                                             0, std::sin(pitch), std::cos(pitch));
            const cv::Matx33d inverse_roll(std::cos(roll), std::sin(roll), 0,
                                           -std::sin(roll), std::cos(roll), 0, 0, 0, 1);
            const auto line = step2::calculate_horizon_line(matrix, 15, roll_deg);
            for (double x : {-1.0, 0.0, 1.0}) {
                const auto pixel = intrinsics * inverse_roll * pitch_rotation * cv::Vec3d(x, 0, 2);
                require(std::abs(line.dot(pixel / pixel[2])) < 1e-9,
                        "Projected ground-parallel directions must lie on the horizon");
            }
        }

        cv::Mat preview = cv::Mat::zeros(480, 640, CV_8UC3);
        require(step2::draw_horizon(preview, level) &&
                preview.at<cv::Vec3b>(210, 320) == cv::Vec3b(255, 0, 255),
                "Draw magenta horizon at its pixel row");
        preview.setTo(0);
        const auto outside = step2::calculate_horizon_line(matrix, 60, 0);
        require(!step2::draw_horizon(preview, outside) && cv::norm(preview, cv::NORM_INF) == 0,
                "An off-screen horizon must not be clamped to an image border");
        const auto vertical = step2::calculate_horizon_line(matrix, 0, 90);
        require(step2::draw_horizon(preview, vertical), "Vertical horizons must avoid dividing by b");
        preview.setTo(0);
        require(step2::draw_horizon(preview, cv::Vec3d(-2, 1, 0)) &&
                preview.at<cv::Vec3b>(200, 100) == cv::Vec3b(255, 0, 255),
                "Corner intersection must not hide the remaining line segment");
        bool rejected = false;
        try { step2::calculate_horizon_line(matrix, 15, std::numeric_limits<double>::quiet_NaN()); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "Reject non-finite pose angles");
        std::cout << "Horizon pitch/roll geometry, sign, clipping and drawing checks passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Test failed: " << error.what() << '\n';
        return 1;
    }
}
