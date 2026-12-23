#pragma once

#include "step2/preprocess.hpp"
#include "step2/floor_contact.hpp"
#include <array>
#include <string>

namespace step2 {
struct Detection {
    int row_index;
    int class_id;
    std::string class_name;
    float confidence;
    std::array<double, 4> bbox;  // xyxy in original image coordinates
    cv::Mat mask;              // original resolution, CV_8UC1, values 0/255
    FloorContactCandidates floor_contact{};
};

// Fixed NMS-free export: predictions [1,300,38], prototypes [1,32,120,160].
std::vector<Detection> decode_detections(
    const float* predictions, const float* prototypes, const PreparedImage& prep,
    const std::vector<std::string>& labels, float confidence_threshold);
cv::Mat draw_detections(const cv::Mat& image, const std::vector<Detection>& detections);
// Vẽ lên ảnh preview: biên đáy màu xanh dương; ứng viên màu cyan hoặc đỏ nếu bị loại.
// Màu cyan vẫn chỉ là ứng viên, chưa xác nhận tiếp xúc sàn.
void draw_floor_contact_candidates(cv::Mat& preview, const FloorContactCandidates& contact);
}  // namespace step2
