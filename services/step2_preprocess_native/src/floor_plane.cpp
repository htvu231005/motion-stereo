#include "step2/floor_plane.hpp"
#include <cmath>
#include <stdexcept>

namespace step2 {
cv::Vec4d calculate_reference_floor_plane(double camera_height_m, double pitch_down_deg) {
    if (!std::isfinite(camera_height_m) || camera_height_m <= 0) {
        throw std::invalid_argument("Camera height must be finite and positive, in meters.");
    }
    if (!std::isfinite(pitch_down_deg) || pitch_down_deg <= -90 || pitch_down_deg >= 90) {
        throw std::invalid_argument("Camera pitch must be finite and between -90 and 90 degrees.");
    }

    // BƯỚC 1: Đổi độ sang radian để dùng sin/cos.
    const double pitch_rad = pitch_down_deg * CV_PI / 180.0;

    // BƯỚC 2: Roll thật bằng 0° theo giả thiết, nên n = (0, cos(pitch), sin(pitch)).
    // Dao động IMU là nhiễu: không đưa số đo đó vào mặt phẳng tham chiếu này.
    const double normal_x = 0.0;
    const double normal_y = std::cos(pitch_rad);
    const double normal_z = std::sin(pitch_rad);

    // BƯỚC 3: n hướng xuống, mặt sàn cách tâm camera h theo phương vuông góc.
    // Phương trình: n·P - h = 0. K và depth chỉ cần khi đối chiếu pixel ở bước sau.
    return {normal_x, normal_y, normal_z, -camera_height_m};
}
} // namespace step2
