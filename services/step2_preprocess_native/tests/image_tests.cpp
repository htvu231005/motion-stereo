#include "step2/postprocess.hpp"
#include "step2/result_io.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void test_floor_contact_preview_and_json() {
    cv::Mat mask = cv::Mat::zeros(30, 50, CV_8UC1);
    mask(cv::Rect(5, 5, 5, 12)).setTo(255);
    mask(cv::Rect(30, 5, 5, 12)).setTo(255);
    step2::Detection detection{7, 0, "test", 0.9F, {5, 5, 35, 17}, mask,
                              step2::find_floor_contact_candidates(mask, mask.size())};
    const cv::Mat source = cv::Mat::zeros(mask.size(), CV_8UC3);
    const cv::Mat preview = step2::draw_detections(source, {detection});
    require(preview.at<cv::Vec3b>(16, 7) == cv::Vec3b(255, 255, 0),
            "Draw actual candidate in cyan");
    require(preview.at<cv::Vec3b>(16, 20) != cv::Vec3b(255, 255, 0),
            "Do not connect candidates across the gap between feet");
    require(cv::norm(source, cv::NORM_INF) == 0, "Preview must not change source image");

    // Cùng hình học nhưng bị loại phải có màu và trạng thái khác.
    auto rejected = detection;
    rejected.row_index = 8;
    rejected.floor_contact.status = step2::FloorContactStatus::TouchesImageBottom;
    cv::Mat rejected_preview = source.clone();
    step2::draw_floor_contact_candidates(rejected_preview, rejected.floor_contact);
    require(rejected_preview.at<cv::Vec3b>(16, 7) == cv::Vec3b(0, 0, 255),
            "Rejected candidates must be red");

    // Kiểm tra dữ liệu bàn giao bằng JSON trong bộ nhớ, không tạo file tạm.
    cv::FileStorage writer(".json", cv::FileStorage::WRITE | cv::FileStorage::MEMORY |
                                    cv::FileStorage::FORMAT_JSON);
    step2::write_detections(writer, {detection, rejected});
    const std::string json = writer.releaseAndGetString();
    cv::FileStorage reader(json, cv::FileStorage::READ | cv::FileStorage::MEMORY);
    const auto detections = reader["detections"];
    const auto contact = detections[0]["floor_contact"];
    require(detections.size() == 2 && static_cast<int>(detections[0]["row_index"]) == 7,
            "Keep floor points associated with their detection");
    require(static_cast<std::string>(contact["status"]) == "candidates_only" &&
            static_cast<std::string>(contact["contact_state"]) == "unverified",
            "JSON must not claim confirmed floor contact");
    require(static_cast<int>(contact["representative_row"]) == 16 &&
            contact["bottom_boundary_uv"].size() == 10 &&
            contact["candidate_points_uv"].size() == 10,
            "Export representative row, boundary and candidate points");
    const auto point = contact["candidate_points_uv"][0];
    require(static_cast<int>(point[0]) == 5 && static_cast<int>(point[1]) == 16,
            "JSON points must preserve u/v order in source image coordinates");
    require(static_cast<std::string>(detections[1]["floor_contact"]["status"]) ==
                "touches_image_bottom" &&
            detections[1]["floor_contact"]["candidate_points_uv"].size() == 10,
            "Rejected geometry must retain its rejection status in JSON");

    cv::FileStorage empty_writer(".json", cv::FileStorage::WRITE | cv::FileStorage::MEMORY |
                                          cv::FileStorage::FORMAT_JSON);
    step2::write_detections(empty_writer, {});
    cv::FileStorage empty_reader(empty_writer.releaseAndGetString(),
                                 cv::FileStorage::READ | cv::FileStorage::MEMORY);
    require(empty_reader["detections"].isSeq() && empty_reader["detections"].size() == 0,
            "No detections must still serialize as an empty array");
}
}  // namespace

int main() {
    try {
        test_floor_contact_preview_and_json();
        const auto prep = step2::prepare_image(cv::Mat(720, 1280, CV_8UC3, cv::Scalar(10, 20, 30)));
        require(prep.top == 60 && prep.bottom == 60 && prep.left == 0, "Landscape letterbox");
        require(prep.tensor.size() == 3 * 480 * 640, "Tensor size");
        const std::size_t pixel = 60 * 640;
        require(std::abs(prep.tensor[pixel] - 30.0F / 255) < 1e-6F, "RGB red plane");
        require(std::abs(prep.tensor[480 * 640 + pixel] - 20.0F / 255) < 1e-6F, "RGB green plane");
        require(std::abs(prep.tensor[2 * 480 * 640 + pixel] - 10.0F / 255) < 1e-6F, "RGB blue plane");
        require(std::abs(prep.tensor[0] - 114.0F / 255) < 1e-6F, "Padding value");
        const auto portrait = step2::prepare_image(cv::Mat(1280, 720, CV_8UC3, cv::Scalar()));
        require(portrait.left == 185 && portrait.right == 185 && portrait.top == 0, "Portrait letterbox");

        std::vector<float> predictions(300 * 38, 0);
        std::vector<float> prototypes(32 * 120 * 160, 1);
        std::vector<std::string> labels(80, "test");
        require(step2::decode_detections(predictions.data(), prototypes.data(), prep, labels, 0.25F).empty(),
                "No detections must be a valid result");
        predictions[0] = 10; predictions[1] = 70;
        predictions[2] = 20; predictions[3] = 80;
        predictions[4] = 0.9F; predictions[6] = 1;
        auto detections = step2::decode_detections(predictions.data(), prototypes.data(), prep, labels, 0.25F);
        require(detections.size() == 1 && detections[0].bbox[0] == 20 && detections[0].bbox[1] == 20,
                "Undo letterbox coordinates");
        require(detections[0].mask.size() == prep.original_size &&
                cv::countNonZero(detections[0].mask) == 400, "Positive logits and exact box crop");
        require(detections[0].floor_contact.status == step2::FloorContactStatus::CandidatesOnly &&
                detections[0].floor_contact.representative_row == 39,
                "YOLO postprocessing populates floor candidates in original-image coordinates");
        predictions[6] = -1;
        detections = step2::decode_detections(predictions.data(), prototypes.data(), prep, labels, 0.25F);
        require(cv::countNonZero(detections[0].mask) == 0, "Negative logits");
        require(detections[0].floor_contact.status == step2::FloorContactStatus::EmptyMask,
                "Empty predicted mask cannot provide candidates");
        predictions[6] = 1;
        // Signal only in the top padding; it must not appear in the restored mask.
        std::fill(prototypes.begin(), prototypes.end(), -1.0F);
        std::fill(prototypes.begin(), prototypes.begin() + 14 * 160, 1.0F);
        detections = step2::decode_detections(predictions.data(), prototypes.data(), prep, labels, 0.25F);
        require(cv::countNonZero(detections[0].mask) == 0, "Remove padded mask signal");
        predictions[0] = std::numeric_limits<float>::quiet_NaN();
        bool rejected = false;
        try {
            step2::decode_detections(predictions.data(), prototypes.data(), prep, labels, 0.25F);
        } catch (const std::runtime_error&) { rejected = true; }
        require(rejected, "Reject non-finite outputs");
        std::cout << "Geometry, RGB/NCHW, empty results, mask signs, padding and NaN checks passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Test failed: " << error.what() << '\n';
        return 1;
    }
}
