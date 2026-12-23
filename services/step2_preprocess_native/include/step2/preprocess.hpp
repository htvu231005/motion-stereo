#pragma once

#include <opencv2/core.hpp>
#include <filesystem>
#include <vector>

namespace step2 {
inline constexpr int kWidth = 640;
inline constexpr int kHeight = 480;
inline constexpr int kChannels = 3;

struct PreparedImage {
    cv::Mat letterbox;
    std::vector<float> tensor;
    cv::Size original_size;
    cv::Size resized_size;
    double scale;
    int left;
    int top;
    int right;
    int bottom;
};

PreparedImage prepare_image(const cv::Mat& image);
void save_result(const PreparedImage& result, const std::filesystem::path& output);
}  // namespace step2
