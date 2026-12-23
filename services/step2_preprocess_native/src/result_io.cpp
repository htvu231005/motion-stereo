#include "step2/result_io.hpp"
#include <opencv2/imgcodecs.hpp>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace {
std::string mask_filename(int index) {
    std::ostringstream name;
    name << "masks/mask_" << std::setfill('0') << std::setw(3) << index << ".png";
    return name.str();
}

void write_floor_contact(cv::FileStorage& manifest, const step2::FloorContactCandidates& contact) {
    // Các tọa độ dùng chung hệ pixel với mask và bbox của Detection hiện tại.
    // Giữ cả điểm bị loại để kiểm tra, nhưng luôn xuất trạng thái đi kèm.
    manifest << "floor_contact" << "{"
             << "status" << step2::floor_contact_status_name(contact.status)
             << "contact_state" << "unverified"
             << "representative_row" << contact.representative_row
             << "bottom_boundary_uv" << "[";
    for (const cv::Point& point : contact.bottom_boundary) {
        manifest << "[" << point.x << point.y << "]";
    }
    manifest << "]" << "candidate_points_uv" << "[";
    for (const cv::Point& point : contact.points) {
        manifest << "[" << point.x << point.y << "]";
    }
    manifest << "]" << "}";
}
}  // namespace

namespace step2 {
std::vector<std::string> load_labels(const std::filesystem::path& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Cannot open labels: " + path.string());
    std::vector<std::string> labels;
    std::string line;
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) throw std::runtime_error("Empty class name in labels file.");
        labels.push_back(line);
    }
    if (file.bad() || labels.size() != 80) {
        throw std::runtime_error("Expected exactly 80 COCO labels in model order.");
    }
    return labels;
}

void save_detections(const std::vector<Detection>& detections, const std::filesystem::path& output) {
    std::filesystem::create_directories(output / "masks");
    for (const auto& detection : detections) {
        if (!cv::imwrite((output / mask_filename(detection.row_index)).string(), detection.mask)) {
            throw std::runtime_error("Cannot save instance mask.");
        }
    }
}

void write_detections(cv::FileStorage& manifest, const std::vector<Detection>& detections) {
    manifest << "detections" << "[";
    for (const auto& detection : detections) {
        const int pixels = cv::countNonZero(detection.mask);
        manifest << "{" << "row_index" << detection.row_index << "class_id" << detection.class_id
                 << "class_name" << detection.class_name << "confidence" << detection.confidence
                 << "bbox_xyxy_original" << "[";
        for (const auto coordinate : detection.bbox) manifest << coordinate;
        manifest << "]" << "mask_file" << mask_filename(detection.row_index) << "mask_pixels" << pixels
                 << "mask_status" << (pixels ? "nonempty" : "empty");
        write_floor_contact(manifest, detection.floor_contact);
        manifest << "}";
    }
    manifest << "]";
}
}  // namespace step2
