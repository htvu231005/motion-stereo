#include <opencv2/core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

#ifdef _WIN32
#define MOTION_EXPORT __declspec(dllexport)
#else
#define MOTION_EXPORT __attribute__((visibility("default")))
#endif

namespace {
constexpr int tile_size = 24;
constexpr std::size_t max_anchors = 15;
constexpr double radius_squared = 110.0 * 110.0;
constexpr double tolerance = 1e-12;
constexpr double depth_ratio_limit = 1.20;
const double log_gap = std::log(depth_ratio_limit);

struct Anchor {
    double u;
    double v;
    double depth;
    double ratio;
};

struct Candidate {
    double cost;
    double ratio;
};

double square(double value) { return value * value; }

bool by_cost(const Candidate& a, const Candidate& b) { return a.cost < b.cost; }

float pixel_scale(int x, int y, float depth, const std::vector<Anchor>& nearby,
                  double global_scale, std::vector<Candidate>& candidates) {
    candidates.clear();
    for (const auto& a : nearby) {
        const double distance_squared = square(x - a.u) + square(y - a.v);
        if (distance_squared >= radius_squared) continue;
        const double depth_ratio = depth / a.depth;
        if (depth_ratio > depth_ratio_limit + tolerance ||
            depth_ratio < 1.0 / depth_ratio_limit - tolerance) continue;
        const double gap = std::abs(std::log(depth_ratio));
        // Defer numerically ambiguous thresholds to the established NumPy rule.
        if (std::abs(gap - log_gap) <= tolerance) return std::numeric_limits<float>::quiet_NaN();
        if (gap >= log_gap) continue;
        candidates.push_back({distance_squared / radius_squared + square(gap / log_gap), a.ratio});
    }

    const auto count = std::min(candidates.size(), max_anchors);
    if (count < 6) return static_cast<float>(global_scale);
    const auto selected_end = candidates.begin() + count;
    if (count < candidates.size()) {
        std::nth_element(candidates.begin(), selected_end, candidates.end(), by_cost);
        const double last_selected = std::max_element(candidates.begin(), selected_end, by_cost)->cost;
        if (selected_end->cost - last_selected <= tolerance) {
            return std::numeric_limits<float>::quiet_NaN();
        }
    }
    std::array<double, max_anchors> ratios{};
    std::transform(candidates.begin(), selected_end, ratios.begin(),
                   [](const Candidate& candidate) { return candidate.ratio; });
    std::sort(ratios.begin(), ratios.begin() + count);
    const double median = (ratios[count / 2] + ratios[(count - 1) / 2]) / 2;
    const double weight = std::min((count - 5) / 7.0, 1.0);
    return static_cast<float>(global_scale + weight * (median - global_scale));
}
} // namespace

extern "C" MOTION_EXPORT int motion_regional_scales(
    const float* depth, int width, int height, const double* uv, const double* depths,
    const double* ratios, int anchor_count, double global_scale, float* out) noexcept {
    if (!depth || !uv || !depths || !ratios || !out || width <= 0 || height <= 0 || anchor_count < 0) {
        return 1;
    }
    try {
        const int columns = (width + tile_size - 1) / tile_size;
        const int rows = (height + tile_size - 1) / tile_size;
        const float common = static_cast<float>(global_scale);
        cv::parallel_for_(cv::Range(0, columns * rows), [&](const cv::Range& tiles) {
            std::vector<Anchor> nearby;
            std::vector<Candidate> candidates;
            nearby.reserve(anchor_count);
            candidates.reserve(anchor_count);
            for (int tile = tiles.start; tile < tiles.end; ++tile) {
                const int left = (tile % columns) * tile_size;
                const int top = (tile / columns) * tile_size;
                const int right = std::min(left + tile_size, width);
                const int bottom = std::min(top + tile_size, height);
                nearby.clear();
                for (int i = 0; i < anchor_count; ++i) {
                    const double u = uv[2 * i], v = uv[2 * i + 1];
                    const double dx = std::max({left - u, u - (right - 1), 0.0});
                    const double dy = std::max({top - v, v - (bottom - 1), 0.0});
                    if (square(dx) + square(dy) <= radius_squared) {
                        nearby.push_back({u, v, depths[i], ratios[i]});
                    }
                }
                for (int y = top; y < bottom; ++y) {
                    for (int x = left; x < right; ++x) {
                        const int at = y * width + x;
                        const float z = depth[at];
                        out[at] = nearby.size() >= 6 && std::isfinite(z) && z > 0
                            ? pixel_scale(x, y, z, nearby, global_scale, candidates) : common;
                    }
                }
            }
        });
        return 0;
    } catch (...) {
        return 1;
    }
}
