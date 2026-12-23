#pragma once

#include "step2/postprocess.hpp"
#include <onnxruntime_cxx_api.h>

namespace step2 {
// Construct once, then call run() for each image. CPU Execution Provider only.
class YoloSegmenter {
public:
    explicit YoloSegmenter(const std::filesystem::path& model);
    std::vector<Detection> run(PreparedImage& prepared,
                              const std::vector<std::string>& labels, float threshold);
    double inference_ms() const { return inference_ms_; }
    double postprocess_ms() const { return postprocess_ms_; }

private:
    // Destruction order keeps the environment alive until the session is gone.
    Ort::Env environment_{ORT_LOGGING_LEVEL_WARNING, "step2"};
    Ort::Session session_{nullptr};
    std::string input_name_;
    std::array<std::string, 2> output_names_;
    double inference_ms_ = 0;
    double postprocess_ms_ = 0;
};
}  // namespace step2
