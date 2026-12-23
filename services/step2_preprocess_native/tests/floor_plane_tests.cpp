#include "step2/floor_plane.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}
} // namespace

int main() {
    try {
        const auto plane = step2::calculate_reference_floor_plane(0.9, 15);
        const cv::Vec3d normal(plane[0], plane[1], plane[2]);
        require(std::abs(cv::norm(normal) - 1) < 1e-12, "Floor normal must have unit length");
        require(plane[0] == 0 && plane[3] == -0.9, "Zero roll and downward normal must give a=0, d=-h");

        // Kiểm tra độc lập: quay các điểm trên sàn thật Y=0.9 vào camera chúc 15°.
        const double angle = 15 * CV_PI / 180;
        const cv::Matx33d rotation(1, 0, 0, 0, std::cos(angle), -std::sin(angle), 0, std::sin(angle),
                                   std::cos(angle));
        for (double x : {-1.0, 0.0, 1.0}) {
            for (double z : {0.5, 2.0, 5.0}) {
                const cv::Vec3d point = rotation * cv::Vec3d(x, 0.9, z);
                require(std::abs(normal.dot(point) + plane[3]) < 1e-12,
                        "True floor points must lie on the reference plane");
                const cv::Vec3d raised = rotation * cv::Vec3d(x, 0.7, z);
                require(std::abs(normal.dot(raised) + plane[3] + 0.2) < 1e-12,
                        "A parallel surface 20 cm above the floor must not be identified as that floor");
            }
        }
        const auto level = step2::calculate_reference_floor_plane(0.9, 0);
        require(cv::norm(level - cv::Vec4d(0, 1, 0, -0.9)) < 1e-12, "Level camera floor must be Y=0.9");
        const auto higher = step2::calculate_reference_floor_plane(1.2, 15);
        require(higher[1] == plane[1] && higher[2] == plane[2] && higher[3] == -1.2,
                "Changing height must change position, not normal");

        for (double invalid :
             {0.0, -0.9, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
            bool rejected = false;
            try {
                step2::calculate_reference_floor_plane(invalid, 15);
            } catch (const std::invalid_argument &) {
                rejected = true;
            }
            require(rejected, "Reject invalid camera height");
        }
        for (double invalid : {-90.0, 90.0, std::numeric_limits<double>::quiet_NaN()}) {
            bool rejected = false;
            try {
                step2::calculate_reference_floor_plane(0.9, invalid);
            } catch (const std::invalid_argument &) {
                rejected = true;
            }
            require(rejected, "Reject invalid pitch");
        }
        std::cout << "Fixed floor plane geometry, orientation, height and invalid setup checks passed.\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "Test failed: " << error.what() << '\n';
        return 1;
    }
}
