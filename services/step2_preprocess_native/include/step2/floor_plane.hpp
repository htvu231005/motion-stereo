#pragma once

#include <opencv2/core.hpp>

namespace step2 {
// Mặt sàn tham chiếu lý tưởng: h và pitch cố định, roll thực = 0°.
// Hệ camera quang học: X phải, Y xuống, Z trước; tọa độ 3D theo mét.
// Trả (a,b,c,d) của aX + bY + cZ + d = 0, với (a,b,c) là pháp tuyến đơn vị.
// Không đọc IMU, không dùng depth AI và không tự xác định pixel thuộc sàn.
cv::Vec4d calculate_reference_floor_plane(double camera_height_m, double pitch_down_deg);
} // namespace step2
