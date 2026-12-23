#include "step2/depth.hpp"
#include <opencv2/imgproc.hpp>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace step2 {
std::vector<float> prepare_depth_input(const cv::Mat& undistorted_image) {
    if (undistorted_image.empty() || undistorted_image.dims != 2 ||
        undistorted_image.type() != CV_8UC3 ||
        undistorted_image.size() != cv::Size(kDepthImageWidth, kDepthImageHeight)) {
        throw std::invalid_argument("Depth requires an undistorted 640x480 uint8 BGR image.");
    }

    // BƯỚC 1: Chia 255 trước khi resize, giống tiền xử lý Python của model.
    cv::Mat unit_image;
    undistorted_image.convertTo(unit_image, CV_64FC3, 1.0 / 255.0);
    cv::Mat resized;
    cv::resize(unit_image, resized, {kDepthInputWidth, kDepthInputHeight},
               0, 0, cv::INTER_CUBIC);

    // BƯỚC 2: Đổi thứ tự BGR → RGB, chuẩn hóa ImageNet và lưu từng mặt phẳng R/G/B.
    // Không dùng lại tensor YOLO vì kích thước và cách chuẩn hóa khác nhau.
    constexpr std::array<double, 3> mean{0.485, 0.456, 0.406};
    constexpr std::array<double, 3> deviation{0.229, 0.224, 0.225};
    constexpr int plane_size = kDepthInputWidth * kDepthInputHeight;
    std::vector<float> tensor(3 * plane_size);
    for (int row = 0; row < resized.rows; ++row) {
        const auto* pixels = resized.ptr<cv::Vec3d>(row);
        for (int column = 0; column < resized.cols; ++column) {
            const int pixel_index = row * resized.cols + column;
            for (int channel = 0; channel < 3; ++channel) {
                const double rgb_value = pixels[column][2 - channel];
                tensor[channel * plane_size + pixel_index] =
                    static_cast<float>((rgb_value - mean[channel]) / deviation[channel]);
            }
        }
    }
    return tensor;
}

cv::Mat colorize_depth(const cv::Mat& depth_m) {
    if (depth_m.empty() || depth_m.dims != 2 || depth_m.type() != CV_32FC1) {
        throw std::invalid_argument("Depth visualization requires a float32 single-channel map.");
    }
    cv::Mat color_index(depth_m.size(), CV_8UC1, cv::Scalar(0));
    cv::Mat invalid(depth_m.size(), CV_8UC1, cv::Scalar(0));
    for (int row = 0; row < depth_m.rows; ++row) {
        const auto* distances = depth_m.ptr<float>(row);
        auto* indices = color_index.ptr<unsigned char>(row);
        auto* rejected = invalid.ptr<unsigned char>(row);
        for (int column = 0; column < depth_m.cols; ++column) {
            const float distance = distances[column];
            if (!std::isfinite(distance) || distance <= 0 || distance > kDepthMaxMeters) {
                rejected[column] = 255;
                continue;
            }
            indices[column] = cv::saturate_cast<unsigned char>(
                255.0F * (1.0F - distance / kDepthDisplayMaxMeters));
        }
    }
    cv::Mat preview;
    cv::applyColorMap(color_index, preview, cv::COLORMAP_TURBO);
    preview.setTo(cv::Scalar::all(0), invalid);
    return preview;
}

DepthEstimator::DepthEstimator(const std::filesystem::path& model) {
    Ort::SessionOptions options;
    // Đặt số luồng rõ ràng để ORT không tự ghim luồng vào lõi CPU bị tắt trên Jetson.
    options.SetIntraOpNumThreads(2);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    session_ = Ort::Session(environment_, model.c_str(), options);
    if (session_.GetInputCount() != 1 || session_.GetOutputCount() != 1) {
        throw std::runtime_error("Expected one input and one output for metric depth.");
    }
    const std::array<std::vector<int64_t>, 2> expected{
        std::vector<int64_t>{1, 3, kDepthInputHeight, kDepthInputWidth},
        std::vector<int64_t>{1, 1, kDepthImageHeight, kDepthImageWidth}};
    for (int index = 0; index < 2; ++index) {
        const auto type = index == 0 ? session_.GetInputTypeInfo(0) : session_.GetOutputTypeInfo(0);
        const auto tensor = type.GetTensorTypeAndShapeInfo();
        if (tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            tensor.GetShape() != expected[index]) {
            throw std::runtime_error("Use the fixed 640x480 Metric Hypersim Small ONNX export.");
        }
    }
    Ort::AllocatorWithDefaultOptions allocator;
    const auto metadata = session_.GetModelMetadata();
    const auto units = metadata.LookupCustomMetadataMapAllocated("depth_units", allocator);
    const auto variant = metadata.LookupCustomMetadataMapAllocated("model_variant", allocator);
    if (!units || std::string(units.get()) != "meters" || !variant ||
        std::string(variant.get()) != "Depth Anything V2 Metric Hypersim Small") {
        throw std::runtime_error("Depth model metadata must identify the metric indoor export.");
    }
    input_name_ = session_.GetInputNameAllocated(0, allocator).get();
    output_name_ = session_.GetOutputNameAllocated(0, allocator).get();
}

cv::Mat DepthEstimator::run(const cv::Mat& undistorted_image) {
    const auto start = std::chrono::steady_clock::now();
    auto tensor = prepare_depth_input(undistorted_image);
    const std::array<int64_t, 4> shape{1, 3, kDepthInputHeight, kDepthInputWidth};
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto input = Ort::Value::CreateTensor<float>(memory, tensor.data(), tensor.size(),
                                                shape.data(), shape.size());
    const char* input_names[] = {input_name_.c_str()};
    const char* output_names[] = {output_name_.c_str()};
    const auto prepared = std::chrono::steady_clock::now();

    // BƯỚC 3: Chạy model. Đồ thị đã đưa depth về 640×480, không resize lần nữa.
    auto outputs = session_.Run(Ort::RunOptions{nullptr}, input_names, &input, 1, output_names, 1);
    const auto inferred = std::chrono::steady_clock::now();

    // Sao chép để Mat vẫn còn dữ liệu sau khi bộ đệm outputs của ONNX bị giải phóng.
    cv::Mat depth_m = cv::Mat(kDepthImageHeight, kDepthImageWidth, CV_32FC1,
                              outputs[0].GetTensorMutableData<float>()).clone();
    if (!cv::checkRange(depth_m, true, nullptr, 0, kDepthMaxMeters + 0.001)) {
        throw std::runtime_error("Depth model returned non-finite, negative or out-of-range values.");
    }
    preprocess_ms_ = std::chrono::duration<double, std::milli>(prepared - start).count();
    inference_ms_ = std::chrono::duration<double, std::milli>(inferred - prepared).count();
    return depth_m;
}
}  // namespace step2
