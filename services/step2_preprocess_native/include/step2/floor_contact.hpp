#pragma once

#include <opencv2/core.hpp>
#include <cstddef>
#include <vector>

namespace step2 {

// These defaults are starting values for experiments, not validated thresholds.
struct FloorContactConfig {
    double bottom_quantile = 0.95;
    int row_tolerance_px = 2;
    std::size_t min_boundary_columns = 3;
    std::size_t min_candidate_points = 3;
};

enum class FloorContactStatus {
    EmptyMask,
    InvalidMaskType,
    ImageSizeMismatch,
    NonBinaryMask,
    TouchesImageBottom,
    InsufficientSupport,
    CandidatesOnly
};

// Tên trạng thái dùng chung khi hiển thị và xuất JSON.
const char* floor_contact_status_name(FloorContactStatus status);

struct FloorContactCandidates {
    std::vector<cv::Point> bottom_boundary;
    std::vector<cv::Point> points;
    int representative_row = -1;
    FloorContactStatus status = FloorContactStatus::EmptyMask;
};

// Input: original-image CV_8UC1 mask containing only 0 and 255.
// Output pixels remain in that image's coordinates. CandidatesOnly means that
// basic mask checks passed; it does not confirm floor contact or authorize IPM.
// Invalid configuration throws std::invalid_argument; mask issues return a status.
FloorContactCandidates find_floor_contact_candidates(
    const cv::Mat& mask, cv::Size image_size, const FloorContactConfig& config = {});

}  // namespace step2
