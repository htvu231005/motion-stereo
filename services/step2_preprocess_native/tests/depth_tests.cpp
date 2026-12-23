#include "step2/depth.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
}  // namespace

int main() {
    try {
        // BGR = (0, 128, 255): đầu tensor phải là R, rồi G, cuối cùng B.
        const cv::Mat image(480, 640, CV_8UC3, cv::Scalar(0, 128, 255));
        const auto original = image.clone();
        const auto tensor = step2::prepare_depth_input(image);
        constexpr int plane = step2::kDepthInputWidth * step2::kDepthInputHeight;
        require(tensor.size() == 3 * plane, "Depth tensor must be NCHW 1x3x518x686");
        const double expected[] = {(1.0 - 0.485) / 0.229,
                                    (128.0 / 255 - 0.456) / 0.224, -0.406 / 0.225};
        for (int channel = 0; channel < 3; ++channel) {
            for (int index : {0, plane / 2, plane - 1}) {
                require(std::abs(tensor[channel * plane + index] - expected[channel]) < 1e-5,
                        "Normalize RGB channels with ImageNet statistics");
            }
        }
        require(cv::norm(image, original, cv::NORM_INF) == 0, "Keep undistorted input unchanged");

        cv::Mat padded(482, 642, CV_8UC3, cv::Scalar(0, 128, 255));
        require(step2::prepare_depth_input(padded(cv::Rect(1, 1, 640, 480))) == tensor,
                "Accept a valid non-contiguous image ROI");
        cv::Mat split(480, 640, CV_8UC3, cv::Scalar(255, 0, 0));
        split.colRange(320, 640).setTo(cv::Scalar(0, 0, 255));
        const auto split_tensor = step2::prepare_depth_input(split);
        require(split_tensor[0] < 0 && split_tensor[685] > 2 &&
                split_tensor[2 * plane] > 2 && split_tensor[3 * plane - 1] < 0,
                "Keep left/right orientation and separate RGB planes");

        for (const auto& invalid : {cv::Mat(), cv::Mat(240, 320, CV_8UC3),
                                    cv::Mat(480, 640, CV_32FC3), cv::Mat(480, 640, CV_8UC1)}) {
            bool rejected = false;
            try { step2::prepare_depth_input(invalid); }
            catch (const std::invalid_argument&) { rejected = true; }
            require(rejected, "Reject empty, resized and non-BGR uint8 input");
        }

        cv::Mat distances(1, 7, CV_32FC1);
        float* values = distances.ptr<float>();
        values[0] = 1;
        values[1] = 20;
        values[2] = 0;
        values[3] = -1;
        values[4] = std::numeric_limits<float>::quiet_NaN();
        values[5] = std::numeric_limits<float>::infinity();
        values[6] = 5;
        const auto preview = step2::colorize_depth(distances);
        require(preview.size() == distances.size() && preview.type() == CV_8UC3,
                "Produce a separate color preview");
        require(preview.at<cv::Vec3b>(0, 0) != preview.at<cv::Vec3b>(0, 1),
                "Near and far distances must have different colors");
        require(preview.at<cv::Vec3b>(0, 1) == preview.at<cv::Vec3b>(0, 6),
                "Distances beyond the display range saturate without changing metric depth");
        for (int column = 2; column < 6; ++column) {
            require(preview.at<cv::Vec3b>(0, column) == cv::Vec3b(0, 0, 0),
                    "Invalid depth must appear black");
        }
        require(distances.at<float>(0, 0) == 1 && distances.at<float>(0, 1) == 20 &&
                std::isnan(distances.at<float>(0, 4)), "Coloring must not change metric values");
        bool rejected = false;
        try { step2::colorize_depth(image); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "Do not interpret a color image as metric depth");
        std::cout << "Depth RGB/NCHW normalization, image geometry and visualization checks passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Test failed: " << error.what() << '\n';
        return 1;
    }
}
