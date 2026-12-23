#include "step2/preprocess.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace step2 {

// Input: an already-undistorted CV_8UC3 BGR image, or a raw test image.
// Output: contiguous RGB float32 data in NCHW order [1, 3, 480, 640].
PreparedImage prepare_image(const cv::Mat& image) {
    if (image.empty() || image.type() != CV_8UC3) {
        throw std::invalid_argument("Expected a nonempty 8-bit BGR image.");
    }

    PreparedImage result{};
    result.original_size = image.size();
    result.scale = std::min(static_cast<double>(kWidth) / image.cols,
                            static_cast<double>(kHeight) / image.rows);
    // Default rounding mode is ties-to-even, matching Python's round().
    result.resized_size = cv::Size(
        std::max(1, static_cast<int>(std::nearbyint(image.cols * result.scale))),
        std::max(1, static_cast<int>(std::nearbyint(image.rows * result.scale))));
    result.left = (kWidth - result.resized_size.width) / 2;
    result.right = kWidth - result.resized_size.width - result.left;
    result.top = (kHeight - result.resized_size.height) / 2;
    result.bottom = kHeight - result.resized_size.height - result.top;

    cv::Mat resized;
    cv::resize(image, resized, result.resized_size, 0, 0, cv::INTER_LINEAR);
    cv::copyMakeBorder(resized, result.letterbox, result.top, result.bottom,
                       result.left, result.right, cv::BORDER_CONSTANT,
                       cv::Scalar(114, 114, 114));

    cv::Mat rgb;
    cv::cvtColor(result.letterbox, rgb, cv::COLOR_BGR2RGB);
    const std::size_t plane_size = static_cast<std::size_t>(kWidth) * kHeight;
    result.tensor.resize(kChannels * plane_size);
    for (int y = 0; y < kHeight; ++y) {
        const auto* row = rgb.ptr<cv::Vec3b>(y);
        for (int x = 0; x < kWidth; ++x) {
            const auto pixel_index = static_cast<std::size_t>(y) * kWidth + x;
            for (int channel = 0; channel < kChannels; ++channel) {
                result.tensor[channel * plane_size + pixel_index] =
                    static_cast<float>(row[x][channel]) / 255.0F;
            }
        }
    }
    return result;
}

void save_result(const PreparedImage& result, const std::filesystem::path& output) {
    std::filesystem::create_directories(output);
    // PNG avoids compression artifacts when checking the actual model input.
    if (!cv::imwrite((output / "letterbox.png").string(), result.letterbox)) {
        throw std::runtime_error("Cannot save the letterbox preview.");
    }

    // Raw native-endian float32; shape and layout are recorded in the JSON.
    static_assert(sizeof(float) == 4, "This model requires 32-bit floats.");
    std::ofstream tensor_file;
    tensor_file.exceptions(std::ios::failbit | std::ios::badbit);
    tensor_file.open(output / "input_tensor.bin", std::ios::binary);
    tensor_file.write(reinterpret_cast<const char*>(result.tensor.data()),
                      static_cast<std::streamsize>(result.tensor.size() * sizeof(float)));
    tensor_file.close();

    cv::FileStorage metadata((output / "preprocess_info.json").string(),
                             cv::FileStorage::WRITE | cv::FileStorage::FORMAT_JSON);
    if (!metadata.isOpened()) {
        throw std::runtime_error("Cannot save preprocessing metadata.");
    }
    metadata << "original_size_wh" << "[" << result.original_size.width
             << result.original_size.height << "]";
    metadata << "resized_size_wh" << "[" << result.resized_size.width
             << result.resized_size.height << "]";
    metadata << "target_size_wh" << "[" << kWidth << kHeight << "]";
    metadata << "scale" << result.scale;
    metadata << "padding_ltrb" << "[" << result.left << result.top
             << result.right << result.bottom << "]";
    metadata << "tensor_shape" << "[" << 1 << kChannels << kHeight << kWidth << "]";
    metadata << "tensor_dtype" << "float32" << "tensor_layout" << "NCHW"
             << "tensor_color" << "RGB" << "tensor_byte_order" << "native";
    metadata.release();
}
}  // namespace step2
