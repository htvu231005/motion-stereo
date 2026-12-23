#include "step2/postprocess.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace step2 {
std::vector<Detection> decode_detections(
    const float* predictions, const float* prototypes, const PreparedImage& prep,
    const std::vector<std::string>& labels, float confidence_threshold) {
    if (!std::isfinite(confidence_threshold) || confidence_threshold < 0 ||
        confidence_threshold > 1 || labels.size() != 80) {
        throw std::invalid_argument("Expected confidence in [0,1] and 80 COCO labels.");
    }
    // Reject corrupt outputs rather than turning NaN into coordinates or IDs.
    for (std::size_t i = 0; i < 300 * 38; ++i) {
        if (!std::isfinite(predictions[i])) {
            throw std::runtime_error("Non-finite detection output.");
        }
    }
    for (std::size_t i = 0; i < 32 * 120 * 160; ++i) {
        if (!std::isfinite(prototypes[i])) {
            throw std::runtime_error("Non-finite prototype output.");
        }
    }
    const double scale_x = static_cast<double>(prep.resized_size.width) / prep.original_size.width;
    const double scale_y = static_cast<double>(prep.resized_size.height) / prep.original_size.height;
    // GEMM accepts const input through a Mat view; neither view is modified.
    const cv::Mat prototype_matrix(32, 120 * 160, CV_32F, const_cast<float*>(prototypes));
    std::vector<Detection> detections;
    for (int index = 0; index < 300; ++index) {
        const float* row = predictions + index * 38;
        if (row[4] < confidence_threshold) {
            continue;
        }
        if (row[4] < 0 || row[4] > 1 || row[5] < 0 || row[5] >= 80 ||
            std::floor(row[5]) != row[5]) {
            throw std::runtime_error("Invalid score or class ID in detection output.");
        }
        const std::array<double, 4> raw_bbox = {
            (row[0] - prep.left) / scale_x, (row[1] - prep.top) / scale_y,
            (row[2] - prep.left) / scale_x, (row[3] - prep.top) / scale_y};
        std::array<double, 4> bbox = raw_bbox;
        for (int coordinate = 0; coordinate < 4; ++coordinate) {
            const double limit = coordinate % 2 == 0 ? prep.original_size.width - 1
                                                    : prep.original_size.height - 1;
            bbox[coordinate] = std::clamp(bbox[coordinate], 0.0, limit);
        }
        if (bbox[2] <= bbox[0] || bbox[3] <= bbox[1]) {
            continue;
        }

        const cv::Mat coefficients(1, 32, CV_32F, const_cast<float*>(row + 6));
        cv::Mat logits = coefficients * prototype_matrix;
        logits = logits.reshape(1, 120);
        cv::Mat model_logits;
        cv::resize(logits, model_logits, cv::Size(kWidth, kHeight), 0, 0, cv::INTER_LINEAR);
        const cv::Rect content(prep.left, prep.top, prep.resized_size.width, prep.resized_size.height);
        cv::Mat original_logits;
        cv::resize(model_logits(content), original_logits, prep.original_size, 0, 0, cv::INTER_LINEAR);
        cv::Mat mask = cv::Mat::zeros(prep.original_size, CV_8UC1);
        for (int y = 0; y < mask.rows; ++y) {
            auto* pixels = mask.ptr<unsigned char>(y);
            const auto* values = original_logits.ptr<float>(y);
            for (int x = 0; x < mask.cols; ++x) {
                // Logits > 0 is equivalent to sigmoid probability > 0.5.
                if (values[x] > 0 && x >= raw_bbox[0] && x < raw_bbox[2] &&
                    y >= raw_bbox[1] && y < raw_bbox[3]) {
                    pixels[x] = 255;
                }
            }
        }
        const int class_id = static_cast<int>(row[5]);
        auto floor_contact = find_floor_contact_candidates(mask, prep.original_size);
        detections.push_back({index, class_id, labels.at(class_id), row[4], bbox, mask,
                              std::move(floor_contact)});
    }
    return detections;  // No extra NMS: this specific export is end-to-end.
}

void draw_floor_contact_candidates(cv::Mat& preview, const FloorContactCandidates& contact) {
    const cv::Scalar boundary_color(255, 0, 0);
    const cv::Scalar candidate_color(255, 255, 0);
    const cv::Scalar rejected_color(0, 0, 255);
    const bool passed_mask_checks = contact.status == FloorContactStatus::CandidatesOnly;

    // Vẽ từng điểm thật, không nối đường qua khoảng trống giữa hai chân.
    for (const cv::Point& point : contact.bottom_boundary) {
        cv::circle(preview, point, 1, boundary_color, cv::FILLED);
    }
    for (const cv::Point& point : contact.points) {
        cv::circle(preview, point, 3,
                   passed_mask_checks ? candidate_color : rejected_color, cv::FILLED);
    }
}

cv::Mat draw_detections(const cv::Mat& image, const std::vector<Detection>& detections) {
    cv::Mat preview = image.clone();
    const int thickness = std::max(1, cvRound(image.cols / 640.0));
    const double font_scale = std::max(0.5, image.cols / 1600.0);
    for (const auto& detection : detections) {
        cv::Mat tint(image.size(), image.type(), cv::Scalar(60, 210, 70));
        cv::Mat blended;
        cv::addWeighted(preview, 0.55, tint, 0.45, 0, blended);
        blended.copyTo(preview, detection.mask);
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(detection.mask.clone(), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        cv::drawContours(preview, contours, -1, cv::Scalar(0, 220, 0), thickness);
        const auto& box = detection.bbox;
        const cv::Point first(cvRound(box[0]), cvRound(box[1]));
        cv::rectangle(preview, first, cv::Point(cvRound(box[2]), cvRound(box[3])),
                      cv::Scalar(0, 200, 255), thickness);
        std::ostringstream label;
        label << detection.class_name << ' ' << std::fixed << std::setprecision(2)
              << detection.confidence << " | floor: "
              << floor_contact_status_name(detection.floor_contact.status);
        int baseline = 0;
        const auto size = cv::getTextSize(label.str(), cv::FONT_HERSHEY_SIMPLEX,
                                          font_scale, thickness, &baseline);
        const cv::Point origin(std::max(0, std::min(first.x, image.cols - size.width - 1)),
                               std::max(size.height + 5, first.y - 12));
        cv::putText(preview, label.str(), origin, cv::FONT_HERSHEY_SIMPLEX,
                    font_scale, cv::Scalar(0, 200, 255), thickness, cv::LINE_AA);
    }
    // Vẽ sau toàn bộ mask để điểm chân không bị lớp phủ của vật khác che mất.
    for (const auto& detection : detections) {
        draw_floor_contact_candidates(preview, detection.floor_contact);
    }
    return preview;
}
}  // namespace step2
