#include "step2/yolo.hpp"
#include <chrono>
#include <cstdint>
#include <stdexcept>

namespace step2 {
YoloSegmenter::YoloSegmenter(const std::filesystem::path& model) {
    Ort::SessionOptions options;
    // Đặt số luồng rõ ràng để ORT không tự ghim luồng vào lõi CPU bị tắt trên Jetson.
    options.SetIntraOpNumThreads(2);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    session_ = Ort::Session(environment_, model.c_str(), options);
    if (session_.GetInputCount() != 1 || session_.GetOutputCount() != 2) {
        throw std::runtime_error("Expected one input and two outputs for YOLO26 segmentation.");
    }
    const std::array<std::vector<int64_t>, 3> expected = {
        std::vector<int64_t>{1, 3, 480, 640}, {1, 300, 38}, {1, 32, 120, 160}};
    for (int index = 0; index < 3; ++index) {
        const auto type = index == 0 ? session_.GetInputTypeInfo(0)
                                    : session_.GetOutputTypeInfo(index - 1);
        const auto tensor = type.GetTensorTypeAndShapeInfo();
        if (tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            tensor.GetShape() != expected[index]) {
            throw std::runtime_error("Unsupported model layout; use the fixed YOLO26s-seg export.");
        }
    }
    Ort::AllocatorWithDefaultOptions allocator;
    input_name_ = session_.GetInputNameAllocated(0, allocator).get();
    for (int index = 0; index < 2; ++index) {
        output_names_[index] = session_.GetOutputNameAllocated(index, allocator).get();
    }
}

std::vector<Detection> YoloSegmenter::run(
    PreparedImage& prepared, const std::vector<std::string>& labels, float threshold) {
    const std::array<int64_t, 4> shape{1, 3, 480, 640};
    if (prepared.tensor.size() != 3 * 480 * 640) {
        throw std::invalid_argument("Unexpected input tensor size.");
    }
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto input = Ort::Value::CreateTensor<float>(memory, prepared.tensor.data(),
        prepared.tensor.size(), shape.data(), shape.size());
    const char* input_names[] = {input_name_.c_str()};
    const char* output_names[] = {output_names_[0].c_str(), output_names_[1].c_str()};
    const auto start = std::chrono::steady_clock::now();
    auto outputs = session_.Run(Ort::RunOptions{nullptr}, input_names, &input, 1, output_names, 2);
    const auto inferred = std::chrono::steady_clock::now();
    auto detections = decode_detections(outputs[0].GetTensorData<float>(),
        outputs[1].GetTensorData<float>(), prepared, labels, threshold);
    const auto decoded = std::chrono::steady_clock::now();
    inference_ms_ = std::chrono::duration<double, std::milli>(inferred - start).count();
    postprocess_ms_ = std::chrono::duration<double, std::milli>(decoded - inferred).count();
    return detections;
}
}  // namespace step2
