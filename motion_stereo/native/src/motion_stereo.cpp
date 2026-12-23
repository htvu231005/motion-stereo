#include "step2/motion_stereo.hpp"
#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <set>
#include <sstream>
#include <stdexcept>

namespace {
double quantile(std::vector<double> values, double fraction) {
    std::sort(values.begin(), values.end());
    const double index = fraction * static_cast<double>(values.size() - 1);
    const auto lower = static_cast<std::size_t>(index);
    const auto upper = std::min(lower + 1, values.size() - 1);
    return values[lower] + (index - static_cast<double>(lower)) * (values[upper] - values[lower]);
}

cv::Vec3d ray(const cv::Point2d& pixel, const cv::Mat& camera) {
    return {(pixel.x - camera.at<double>(0, 2)) / camera.at<double>(0, 0),
            (pixel.y - camera.at<double>(1, 2)) / camera.at<double>(1, 1), 1};
}

cv::Point2d project(const cv::Vec3d& point, const cv::Mat& camera) {
    return {camera.at<double>(0, 0) * point[0] / point[2] + camera.at<double>(0, 2),
            camera.at<double>(1, 1) * point[1] / point[2] + camera.at<double>(1, 2)};
}

void validate_geometry(const cv::Mat& camera, const step2::MotionStereoConfig& config) {
    if (camera.type() != CV_64FC1 || camera.size() != cv::Size(3, 3) || !cv::checkRange(camera) ||
        camera.at<double>(0, 0) <= 0 || camera.at<double>(1, 1) <= 0 || camera.at<double>(0, 1) != 0 ||
        camera.at<double>(1, 0) != 0 || camera.at<double>(2, 0) != 0 || camera.at<double>(2, 1) != 0 ||
        camera.at<double>(2, 2) != 1) {
        throw std::invalid_argument("Expected a finite float64 pinhole K.");
    }
    if (!std::isfinite(config.baseline_m) || config.baseline_m <= 0 ||
        !std::isfinite(config.min_parallax_deg) || config.min_parallax_deg <= 0 ||
        config.min_parallax_deg >= 90 || !std::isfinite(config.homography_essential_px) ||
        config.homography_essential_px <= 0 || !std::isfinite(config.max_reprojection_px) ||
        config.max_reprojection_px <= 0 || config.min_anchors < 12) {
        throw std::invalid_argument("Need a measured positive baseline and valid geometry thresholds.");
    }
}
} // namespace

namespace step2 {
std::string motion_image_fingerprint(const cv::Mat& image) {
    if (image.empty() || image.type() != CV_8UC3) {
        throw std::invalid_argument("Image fingerprint requires a nonempty uint8 BGR image.");
    }
    uint64_t hash = 14695981039346656037ULL;
    for (int row = 0; row < image.rows; ++row) {
        const auto* pixels = image.ptr<unsigned char>(row);
        for (int byte = 0; byte < image.cols * 3; ++byte) {
            hash ^= pixels[byte];
            hash *= 1099511628211ULL;
        }
    }
    std::ostringstream result;
    result << image.cols << 'x' << image.rows << ":bgr8:fnv1a64:" << std::hex << std::setfill('0')
           << std::setw(16) << hash;
    return result.str();
}

std::vector<MotionMatch> read_motion_matches(const std::filesystem::path& path, const cv::Mat& reference,
                                             const cv::Mat& current) {
    cv::FileStorage file(path.string(), cv::FileStorage::READ);
    if (!file.isOpened()) throw std::runtime_error("Cannot read AI matches: " + path.string());
    if (static_cast<int>(file["schema_version"]) != 1 ||
        static_cast<std::string>(file["matcher"]) != "superpoint_lightglue" ||
        static_cast<std::string>(file["keypoint_origin"]) != "opencv_pixel_center") {
        throw std::invalid_argument("Unsupported AI match schema or coordinate convention.");
    }
    if (static_cast<std::string>(file["reference_fingerprint"]) != motion_image_fingerprint(reference) ||
        static_cast<std::string>(file["current_fingerprint"]) != motion_image_fingerprint(current)) {
        throw std::invalid_argument("AI matches do not belong to these exact reference/current images.");
    }
    const auto nodes = file["matches"];
    if (!nodes.isSeq()) throw std::invalid_argument("AI matches must be a JSON array.");
    std::vector<MotionMatch> matches;
    for (const auto& node : nodes) {
        const auto first = node["reference_uv"], second = node["current_uv"];
        if (!first.isSeq() || first.size() != 2 || !second.isSeq() || second.size() != 2 ||
            node["score"].empty())
            throw std::invalid_argument("Malformed AI correspondence.");
        const cv::Point2d a(static_cast<double>(first[0]), static_cast<double>(first[1]));
        const cv::Point2d b(static_cast<double>(second[0]), static_cast<double>(second[1]));
        const double score = static_cast<double>(node["score"]);
        if (!std::isfinite(a.x) || !std::isfinite(a.y) || !std::isfinite(b.x) || !std::isfinite(b.y) ||
            a.x < 0 || a.y < 0 || a.x >= reference.cols || a.y >= reference.rows || b.x < 0 || b.y < 0 ||
            b.x >= current.cols || b.y >= current.rows || !std::isfinite(score) || score < 0 || score > 1) {
            throw std::invalid_argument("AI match coordinates/score are outside the valid range.");
        }
        matches.push_back({a, b});
    }
    return matches;
}

std::vector<MotionMatch> match_motion_features(const cv::Mat& reference, const cv::Mat& current) {
    if (reference.empty() || reference.type() != CV_8UC3 || current.type() != CV_8UC3 ||
        reference.size() != current.size()) {
        throw std::invalid_argument("Need two nonempty BGR images with matching dimensions.");
    }
    cv::Mat gray_reference, gray_current, descriptors_reference, descriptors_current;
    cv::cvtColor(reference, gray_reference, cv::COLOR_BGR2GRAY);
    cv::cvtColor(current, gray_current, cv::COLOR_BGR2GRAY);
    std::vector<cv::KeyPoint> keys_reference, keys_current;
    auto orb = cv::ORB::create(2500);
    orb->detectAndCompute(gray_reference, cv::noArray(), keys_reference, descriptors_reference);
    orb->detectAndCompute(gray_current, cv::noArray(), keys_current, descriptors_current);
    if (descriptors_reference.rows < 2 || descriptors_current.rows < 2) return {};

    cv::BFMatcher matcher(cv::NORM_HAMMING);
    std::vector<std::vector<cv::DMatch>> forward, backward;
    matcher.knnMatch(descriptors_reference, descriptors_current, forward, 2);
    matcher.knnMatch(descriptors_current, descriptors_reference, backward, 2);
    std::vector<MotionMatch> matches;
    for (const auto& candidates : forward) {
        if (candidates.size() < 2 || candidates[0].distance >= 0.75F * candidates[1].distance) continue;
        const auto& match = candidates[0];
        const auto& reverse = backward[static_cast<std::size_t>(match.trainIdx)];
        if (reverse.size() < 2 || reverse[0].distance >= 0.75F * reverse[1].distance ||
            reverse[0].trainIdx != match.queryIdx)
            continue;
        matches.push_back({keys_reference[static_cast<std::size_t>(match.queryIdx)].pt,
                           keys_current[static_cast<std::size_t>(match.trainIdx)].pt});
    }
    return matches;
}

MotionStereoResult estimate_motion_anchors(const std::vector<MotionMatch>& matches, const cv::Mat& camera,
                                           const MotionStereoConfig& config) {
    validate_geometry(camera, config);
    MotionStereoResult result;
    result.matches = static_cast<int>(matches.size());
    std::vector<cv::Point2d> first, second, normalized_first, normalized_second;
    for (const auto& match : matches) {
        if (!std::isfinite(match.reference.x) || !std::isfinite(match.reference.y) ||
            !std::isfinite(match.current.x) || !std::isfinite(match.current.y)) {
            throw std::invalid_argument("Correspondences must be finite.");
        }
        first.push_back(match.reference);
        second.push_back(match.current);
        const auto a = ray(match.reference, camera), b = ray(match.current, camera);
        normalized_first.emplace_back(a[0], a[1]);
        normalized_second.emplace_back(b[0], b[1]);
    }
    if (result.matches < config.min_anchors) return result;

    // Canh gan nhu chi mot mat phang / quay tai cho de cho nghiem E mo ho.
    cv::Mat homography_mask;
    cv::findHomography(first, second, cv::RANSAC, config.homography_essential_px, homography_mask);
    result.homography_inliers = homography_mask.empty() ? 0 : cv::countNonZero(homography_mask);
    if (result.homography_inliers >= 0.9 * result.matches) {
        result.status = "planar_scene_or_rotation_dominates";
        return result;
    }

    cv::Mat pose_mask;
    const double focal = 0.5 * (camera.at<double>(0, 0) + camera.at<double>(1, 1));
    auto essential = cv::findEssentialMat(normalized_first, normalized_second, 1.0, cv::Point2d(0, 0),
                                          cv::RANSAC, 0.999, config.homography_essential_px / focal,
                                          pose_mask);
    if (essential.size() != cv::Size(3, 3)) {
        result.status = "essential_matrix_failed";
        return result;
    }
    // RANSAC dung tap toi thieu de tim inlier. Fit lai tren toan bo inlier
    // de giam sai so pose, dac biet khi baseline ngan so voi khoang cach vat.
    std::vector<cv::Point2d> inlier_first, inlier_second;
    for (int index = 0; index < result.matches; ++index) {
        if (pose_mask.at<unsigned char>(index) != 0) {
            inlier_first.push_back(normalized_first[static_cast<std::size_t>(index)]);
            inlier_second.push_back(normalized_second[static_cast<std::size_t>(index)]);
        }
    }
    if (inlier_first.size() < static_cast<std::size_t>(config.min_anchors)) {
        result.status = "insufficient_pose_support";
        return result;
    }
    const auto fitted = cv::findFundamentalMat(inlier_first, inlier_second, cv::FM_8POINT);
    if (fitted.size() != cv::Size(3, 3)) {
        result.status = "essential_refinement_failed";
        return result;
    }
    const cv::SVD decomposition(fitted);
    const double singular = 0.5 * (decomposition.w.at<double>(0) + decomposition.w.at<double>(1));
    const cv::Mat diagonal = cv::Mat::diag(cv::Mat(cv::Vec3d(singular, singular, 0)));
    essential = decomposition.u * diagonal * decomposition.vt;
    cv::Mat translation_direction;
    const cv::Mat identity = cv::Mat::eye(3, 3, CV_64F);
    result.pose_inliers = cv::recoverPose(essential, normalized_first, normalized_second, identity,
                                          result.rotation, translation_direction, 10000.0, pose_mask);
    if (result.pose_inliers < config.min_anchors || result.pose_inliers < 0.4 * result.matches) {
        result.status = "insufficient_pose_support";
        return result;
    }
    translation_direction /= cv::norm(translation_direction);
    result.translation_m = translation_direction * config.baseline_m;
    cv::Mat projection_first = cv::Mat::zeros(3, 4, CV_64F);
    identity.copyTo(projection_first(cv::Rect(0, 0, 3, 3)));
    cv::Mat projection_second;
    // Tam giac hoa voi baseline don vi truoc, roi doi XYZ sang met.
    // Cach nay giu nghiem hinh hoc khong doi khi doi don vi baseline.
    cv::hconcat(result.rotation, translation_direction, projection_second);
    cv::Mat homogeneous;
    cv::triangulatePoints(projection_first, projection_second, normalized_first, normalized_second,
                          homogeneous);
    homogeneous.convertTo(homogeneous, CV_64F);
    const cv::Matx33d rotation(result.rotation);
    const cv::Vec3d translation(result.translation_m);
    for (int index = 0; index < result.matches; ++index) {
        if (pose_mask.at<unsigned char>(index) == 0) continue;
        const double w = homogeneous.at<double>(3, index);
        if (!std::isfinite(w) || std::abs(w) < 1e-12) continue;
        const cv::Vec3d first_point = config.baseline_m * cv::Vec3d(homogeneous.at<double>(0, index) / w,
                                                                    homogeneous.at<double>(1, index) / w,
                                                                    homogeneous.at<double>(2, index) / w);
        const cv::Vec3d current_point = rotation * first_point + translation;
        if (!cv::checkRange(cv::Mat(first_point)) || !cv::checkRange(cv::Mat(current_point)) ||
            first_point[2] < 0.15 || current_point[2] < 0.15 || current_point[2] > 20)
            continue;
        const auto& pair = matches[static_cast<std::size_t>(index)];
        const auto a = rotation * ray(pair.reference, camera), b = ray(pair.current, camera);
        const double cosine = std::clamp(a.dot(b) / (cv::norm(a) * cv::norm(b)), -1.0, 1.0);
        const double parallax = std::acos(cosine) * 180 / CV_PI;
        const double error = std::max(cv::norm(project(first_point, camera) - pair.reference),
                                      cv::norm(project(current_point, camera) - pair.current));
        if (parallax < config.min_parallax_deg || error > config.max_reprojection_px) continue;
        result.anchors.push_back({pair, current_point, parallax, error});
    }
    result.status = static_cast<int>(result.anchors.size()) >= config.min_anchors
                        ? "anchors_candidate_measured_baseline"
                        : "insufficient_triangulated_anchors";
    return result;
}

MotionDepthScale fit_motion_depth_scale(const std::vector<MotionAnchor>& anchors, const cv::Mat& depth) {
    if (depth.empty() || depth.type() != CV_32FC1) {
        throw std::invalid_argument("Depth must be a nonempty float32 optical-Z map in meters.");
    }
    MotionDepthScale result;
    std::vector<double> fit_ratios, check_ratios;
    std::set<int> occupied;
    for (std::size_t index = 0; index < anchors.size(); ++index) {
        const auto& anchor = anchors[index];
        const auto& pixel = anchor.pixels.current;
        if (!std::isfinite(pixel.x) || !std::isfinite(pixel.y) || pixel.x < 1 || pixel.y < 1 ||
            pixel.x >= depth.cols - 1 || pixel.y >= depth.rows - 1)
            continue;
        // Noi suy tai pixel float cua CURRENT, khong dung pixel anh reference.
        const int u = static_cast<int>(pixel.x), v = static_cast<int>(pixel.y);
        const double dx = pixel.x - u, dy = pixel.y - v;
        const float z00 = depth.at<float>(v, u), z10 = depth.at<float>(v, u + 1);
        const float z01 = depth.at<float>(v + 1, u), z11 = depth.at<float>(v + 1, u + 1);
        const double geometry_z = anchor.current_xyz_m[2];
        if (!std::isfinite(geometry_z) || geometry_z <= 0) continue;
        if (!std::isfinite(z00) || !std::isfinite(z10) || !std::isfinite(z01) || !std::isfinite(z11) ||
            std::min({z00, z10, z01, z11}) <= 0 || std::max({z00, z10, z01, z11}) > 20)
            continue;
        const double network_z = (1 - dy) * ((1 - dx) * z00 + dx * z10) + dy * ((1 - dx) * z01 + dx * z11);
        auto& ratios = index % 3 == 0 ? check_ratios : fit_ratios;
        ratios.push_back(geometry_z / network_z);
        occupied.insert((v * 3 / depth.rows) * 4 + (u * 4 / depth.cols));
    }
    result.fit_pairs = static_cast<int>(fit_ratios.size());
    result.check_pairs = static_cast<int>(check_ratios.size());
    result.occupied_cells = static_cast<int>(occupied.size());
    if (fit_ratios.size() < 8 || check_ratios.size() < 4 || occupied.size() < 3) return result;
    const double center = quantile(fit_ratios, 0.5);
    std::vector<double> deviations;
    for (const double ratio : fit_ratios)
        deviations.push_back(std::abs(ratio - center));
    const double tolerance = std::min(0.35, std::max(0.10, 3 * 1.4826 * quantile(deviations, 0.5) / center));
    std::vector<double> inliers;
    for (const double ratio : fit_ratios) {
        if (std::abs(ratio / center - 1) <= tolerance) inliers.push_back(ratio);
    }
    if (inliers.size() < 8 ||
        static_cast<double>(inliers.size()) / static_cast<double>(fit_ratios.size()) < 0.6) {
        result.status = "inconsistent_anchor_ratios";
        return result;
    }
    result.scale = quantile(inliers, 0.5);
    result.fit_pairs = static_cast<int>(inliers.size());
    std::vector<double> residuals;
    for (const double ratio : check_ratios)
        residuals.push_back(std::abs(result.scale / ratio - 1));
    result.check_median_relative_error = quantile(residuals, 0.5);
    result.check_p90_relative_error = quantile(residuals, 0.9);
    result.status = result.check_median_relative_error <= 0.15 && result.check_p90_relative_error <= 0.35
                        ? "scale_candidate_passed_internal_check"
                        : "scale_failed_internal_check";
    return result;
}
} // namespace step2
