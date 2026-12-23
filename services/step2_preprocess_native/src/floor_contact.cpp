#include "step2/floor_contact.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace step2 {

const char* floor_contact_status_name(FloorContactStatus status) {
    switch (status) {
        case FloorContactStatus::EmptyMask: return "empty_mask";
        case FloorContactStatus::InvalidMaskType: return "invalid_mask_type";
        case FloorContactStatus::ImageSizeMismatch: return "image_size_mismatch";
        case FloorContactStatus::NonBinaryMask: return "non_binary_mask";
        case FloorContactStatus::TouchesImageBottom: return "touches_image_bottom";
        case FloorContactStatus::InsufficientSupport: return "insufficient_support";
        case FloorContactStatus::CandidatesOnly: return "candidates_only";
    }
    throw std::invalid_argument("Unknown floor-contact status.");
}

FloorContactCandidates find_floor_contact_candidates(
    const cv::Mat& mask, cv::Size image_size, const FloorContactConfig& config) {
    // Phân vị phải nằm trong (0, 1]; dung sai không âm; số điểm tối thiểu phải dương.
    const bool invalid_quantile = !std::isfinite(config.bottom_quantile) ||
                                 config.bottom_quantile <= 0 || config.bottom_quantile > 1;
    const bool invalid_thresholds = config.row_tolerance_px < 0 ||
                                    config.min_boundary_columns == 0 ||
                                    config.min_candidate_points == 0;
    if (invalid_quantile || invalid_thresholds) {
        throw std::invalid_argument("Invalid floor-contact configuration.");
    }

    // BƯỚC 1: Kiểm tra mask đầu vào.
    // Mask phải là ảnh một kênh 8-bit, cùng kích thước với ảnh tham chiếu.
    // Giá trị pixel: 0 = nền, 255 = thuộc vật. Giá trị này được kiểm tra ở bước 2.
    FloorContactCandidates result;
    if (mask.empty()) {
        return result;  // Trạng thái mặc định là EmptyMask.
    }
    if (mask.dims != 2 || mask.type() != CV_8UC1) {
        result.status = FloorContactStatus::InvalidMaskType;
        return result;
    }
    if (image_size.width <= 0 || image_size.height <= 0 || mask.size() != image_size) {
        result.status = FloorContactStatus::ImageSizeMismatch;
        return result;
    }

    // BƯỚC 2: Tìm pixel thấp nhất của vật trong từng cột và lưu cặp (u, v).
    // column là u, row là v; row càng lớn thì pixel càng nằm thấp trên ảnh.
    // -1 đánh dấu cột chưa tìm thấy pixel thuộc vật.
    std::vector<int> lowest_row_by_column(mask.cols, -1);
    for (int row = 0; row < mask.rows; ++row) {
        // Lấy hàng hiện tại; row_pixels[column] là giá trị pixel tại (column, row).
        const unsigned char* row_pixels = mask.ptr<unsigned char>(row);
        for (int column = 0; column < mask.cols; ++column) {
            const unsigned char pixel = row_pixels[column];
            if (pixel != 0 && pixel != 255) {
                result.status = FloorContactStatus::NonBinaryMask;
                return result;
            }
            // Quét từ trên xuống: mỗi lần gặp pixel thuộc vật, cập nhật hàng đáy.
            // Sau khi quét hết ảnh, mỗi cột giữ lại hàng thấp nhất của vật.
            if (pixel == 255) {
                lowest_row_by_column[column] = row;
            }
        }
    }
    std::vector<int> sorted_bottom_rows;
    for (int column = 0; column < mask.cols; ++column) {
        const int bottom_row = lowest_row_by_column[column];
        if (bottom_row >= 0) {
            // Giữ nguyên cặp (u, v) để bước 3 chọn lại đúng pixel trên biên vật.
            result.bottom_boundary.push_back(cv::Point(column, bottom_row));
            sorted_bottom_rows.push_back(bottom_row);
        }
    }
    if (sorted_bottom_rows.empty()) {
        return result;  // Mask có kích thước nhưng toàn pixel nền.
    }

    // BƯỚC 3: Tính hàng đáy đại diện rồi chọn các điểm thật gần hàng đó.
    // Chỉ sắp xếp bản sao các hàng v, không thay đổi các cặp (u, v) đã lưu.
    std::sort(sorted_bottom_rows.begin(), sorted_bottom_rows.end());

    // Phân vị nearest-rank: vị trí = ceil(q * N), đếm vị trí từ 1.
    // Ví dụ: N = 100, q = 0.95 -> vị trí 95 -> chỉ số mảng 94.
    const double boundary_count = static_cast<double>(sorted_bottom_rows.size());
    const std::size_t quantile_rank = static_cast<std::size_t>(
        std::ceil(config.bottom_quantile * boundary_count));
    result.representative_row = sorted_bottom_rows.at(quantile_rank - 1);

    // Ví dụ: hàng đại diện 420, dung sai 2 -> giữ các điểm có v từ 418 đến 422.
    // Mỗi điểm giữ nguyên cột u của nó; không tự tạo điểm ở tâm hộp 2D.
    for (const cv::Point& boundary_point : result.bottom_boundary) {
        const int row_distance = std::abs(boundary_point.y - result.representative_row);
        if (row_distance <= config.row_tolerance_px) {
            result.points.push_back(boundary_point);
        }
    }

    // BƯỚC 4: Gán trạng thái chất lượng ban đầu.
    // Kiểm tra toàn bộ biên đáy: dù Q95 bỏ qua một điểm chạm mép dưới,
    // điểm đó vẫn có thể báo rằng chân vật đã bị cắt khỏi ảnh.
    const int lowest_mask_row = sorted_bottom_rows.back();
    const bool touches_image_bottom = lowest_mask_row == image_size.height - 1;
    const bool too_few_boundary_columns =
        result.bottom_boundary.size() < config.min_boundary_columns;
    const bool too_few_candidate_points = result.points.size() < config.min_candidate_points;

    if (touches_image_bottom) {
        result.status = FloorContactStatus::TouchesImageBottom;
    } else if (too_few_boundary_columns || too_few_candidate_points) {
        result.status = FloorContactStatus::InsufficientSupport;
    } else {
        result.status = FloorContactStatus::CandidatesOnly;
    }
    // Kết quả gồm biên đáy, hàng đại diện, các ứng viên và trạng thái.
    // Kể cả khi bị loại ở bước 4, các tọa độ vẫn được giữ để kiểm tra lại.
    // CandidatesOnly chỉ có nghĩa là qua kiểm tra mask cơ bản, chưa xác nhận
    // vật chạm sàn. Khối sau phải kiểm tra status và tiếp xúc thật trước khi dùng IPM.
    return result;
}

}  // namespace step2
