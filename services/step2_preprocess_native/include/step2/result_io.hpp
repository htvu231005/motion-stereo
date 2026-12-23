#pragma once
#include "step2/postprocess.hpp"

namespace step2 {
std::vector<std::string> load_labels(const std::filesystem::path& path);
void save_detections(const std::vector<Detection>& detections, const std::filesystem::path& output);
// Writes a "detections" array; mask paths are relative to the result directory.
void write_detections(cv::FileStorage& manifest, const std::vector<Detection>& detections);
}  // namespace step2
