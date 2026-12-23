#pragma once

#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>
#include <filesystem>
#include <string>
#include <vector>

namespace step2 {
inline constexpr int kDepthInputWidth = 686;
inline constexpr int kDepthInputHeight = 518;
inline constexpr int kDepthImageWidth = 640;
inline constexpr int kDepthImageHeight = 480;
inline constexpr float kDepthMaxMeters = 20.0F;
inline constexpr float kDepthDisplayMaxMeters = 5.0F;

// Nhận ảnh BGR uint8 đã khử méo 640×480; trả tensor RGB float32 NCHW.
std::vector<float> prepare_depth_input(const cv::Mat& undistorted_image);

// Chỉ dùng để xem: thang 0–5 m, xa hơn 5 m cùng màu xanh; không đổi số mét gốc.
cv::Mat colorize_depth(const cv::Mat& depth_m);

// Dùng đúng bản ONNX Metric Hypersim Small xuất từ notebook của dự án.
// Tạo một lần; run() trả Mat CV_32FC1 sở hữu dữ liệu, theo mét và cùng pixel ảnh vào.
class DepthEstimator {
public:
    explicit DepthEstimator(const std::filesystem::path& model);
    cv::Mat run(const cv::Mat& undistorted_image);
    double preprocess_ms() const { return preprocess_ms_; }
    double inference_ms() const { return inference_ms_; }

private:
    Ort::Env environment_{ORT_LOGGING_LEVEL_WARNING, "depth"};
    Ort::Session session_{nullptr};
    std::string input_name_;
    std::string output_name_;
    double preprocess_ms_ = 0;
    double inference_ms_ = 0;
};
}  // namespace step2
