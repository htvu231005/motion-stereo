#include "step2/floor_contact.hpp"
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void test_quantile_rejects_two_deep_outliers() {
    cv::Mat mask = cv::Mat::zeros(60, 110, CV_8UC1);
    mask(cv::Rect(5, 10, 100, 31)).setTo(255); // 100 columns bottom at row 40.
    mask(cv::Rect(103, 41, 2, 10)).setTo(255); // Two bottoms at row 50.
    step2::FloorContactConfig config;
    config.row_tolerance_px = 0;
    const auto original = mask.clone();
    const auto result = step2::find_floor_contact_candidates(mask, mask.size(), config);
    require(result.status == step2::FloorContactStatus::CandidatesOnly, "Expected candidates");
    require(result.representative_row == 40 && result.points.size() == 98, "95th percentile");
    require(result.bottom_boundary.front() == cv::Point(5, 40) &&
            result.bottom_boundary.back() == cv::Point(104, 50), "Preserve column/row pairs");
    for (const auto& point : result.points) {
        require(point.y == 40 && point.x >= 5 && point.x <= 102, "Keep actual boundary pixels");
    }
    require(cv::countNonZero(mask != original) == 0, "Do not modify the input mask");
}

void test_two_feet_and_non_contiguous_mask() {
    cv::Mat storage = cv::Mat::zeros(30, 40, CV_8UC1);
    cv::Mat mask = storage(cv::Rect(2, 2, 30, 24));
    mask(cv::Rect(3, 5, 4, 12)).setTo(255);
    mask(cv::Rect(20, 5, 4, 12)).setTo(255);
    require(!mask.isContinuous(), "Test fixture must have row stride");
    const auto result = step2::find_floor_contact_candidates(mask, mask.size());
    require(result.points.size() == 8 && result.representative_row == 16, "Two feet");
    for (const auto& point : result.points) {
        require(mask.at<unsigned char>(point) == 255, "No invented point in the gap");
    }
}

void test_quality_checks() {
    using Status = step2::FloorContactStatus;
    require(step2::find_floor_contact_candidates({}, {20, 20}).status == Status::EmptyMask, "Empty Mat");
    cv::Mat mask = cv::Mat::zeros(20, 20, CV_8UC1);
    require(step2::find_floor_contact_candidates(mask, mask.size()).status == Status::EmptyMask, "All-zero mask");
    cv::Mat rgb(20, 20, CV_8UC3, cv::Scalar());
    require(step2::find_floor_contact_candidates(rgb, rgb.size()).status == Status::InvalidMaskType, "Reject RGB");
    require(step2::find_floor_contact_candidates(mask, {10, 10}).status == Status::ImageSizeMismatch, "Image mismatch");
    mask.at<unsigned char>(1, 1) = 1;
    require(step2::find_floor_contact_candidates(mask, mask.size()).status == Status::NonBinaryMask, "Require 0/255");
    mask.setTo(0);
    mask.at<unsigned char>(10, 4) = 255;
    require(step2::find_floor_contact_candidates(mask, mask.size()).status == Status::InsufficientSupport, "Single pixel");
    mask(cv::Rect(4, 10, 5, 10)).setTo(255);
    require(step2::find_floor_contact_candidates(mask, mask.size()).status == Status::TouchesImageBottom, "Cropped bottom");

    mask.setTo(0);
    for (int u = 2; u < 12; ++u) mask.at<unsigned char>(u, u) = 255;
    step2::FloorContactConfig config;
    config.row_tolerance_px = 0;
    const auto sparse = step2::find_floor_contact_candidates(mask, mask.size(), config);
    require(sparse.bottom_boundary.size() == 10 && sparse.points.size() == 1 &&
            sparse.status == Status::InsufficientSupport, "Candidate support independent of boundary count");
    config.row_tolerance_px = 2;
    require(step2::find_floor_contact_candidates(mask, mask.size(), config).points.size() == 3,
            "Include real points within row tolerance");
}

void test_invalid_config_and_quantile_boundaries() {
    cv::Mat mask = cv::Mat::zeros(20, 20, CV_8UC1);
    for (int u = 2; u < 12; ++u) mask.at<unsigned char>(u, u) = 255;
    step2::FloorContactConfig config;
    config.bottom_quantile = 1;
    require(step2::find_floor_contact_candidates(mask, mask.size(), config).representative_row == 11,
            "100th percentile chooses the maximum");
    config.bottom_quantile = 0.01;
    require(step2::find_floor_contact_candidates(mask, mask.size(), config).representative_row == 2,
            "Small quantile chooses the first rank");
    for (const double quantile : {0.0, -0.1, 1.1, std::numeric_limits<double>::quiet_NaN()}) {
        config.bottom_quantile = quantile;
        bool rejected = false;
        try { step2::find_floor_contact_candidates(mask, mask.size(), config); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "Reject invalid quantile");
    }
    const step2::FloorContactConfig invalid_configs[] = {
        {0.95, -1, 3, 3}, {0.95, 2, 0, 3}, {0.95, 2, 3, 0}};
    for (const auto& invalid : invalid_configs) {
        bool rejected = false;
        try { step2::find_floor_contact_candidates(mask, mask.size(), invalid); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "Reject invalid tolerance or support threshold");
    }
}
}  // namespace

int main() {
    try {
        test_quantile_rejects_two_deep_outliers();
        test_two_feet_and_non_contiguous_mask();
        test_quality_checks();
        test_invalid_config_and_quantile_boundaries();
        std::cout << "Floor-contact candidate and mask quality checks passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Test failed: " << error.what() << '\n';
        return 1;
    }
}
