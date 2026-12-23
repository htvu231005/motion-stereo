# Tìm ứng viên tiếp xúc sàn từ mask

Phần này thực hiện trích ứng viên, hiển thị và xuất kết quả sau YOLO bằng C++17/OpenCV. Đầu vào là
mask của từng vật trong tọa độ ảnh đầu vào. **Stream chính nay khử méo trước YOLO**;
ứng viên thuộc ảnh `undistorted.png` và K tương ứng. Ứng dụng ảnh tĩnh vẫn phụ thuộc
ảnh người dùng cung cấp, không tự mặc định đã khử méo.
Không cần mô hình AI bổ sung cho thuật toán trích biên và tính phân vị.

## Các file cần đọc

- `include/step2/floor_contact.hpp`: cấu hình, kiểu kết quả và trạng thái.
- `src/floor_contact.cpp`: bốn bước xử lý theo thứ tự, không phụ thuộc YOLO/TCP.
- `src/postprocess.cpp`: gọi thuật toán ngay sau khi tái tạo mask YOLO.
- `draw_floor_contact_candidates()` trong `src/postprocess.cpp`: vẽ biên đáy và ứng viên.
- `src/result_io.cpp`: xuất các tọa độ và trạng thái vào JSON của từng vật.
- `tests/floor_contact_tests.cpp`: tình huống có đáp án biết trước để kiểm tra thuật toán.

## Bốn bước

1. Kiểm tra mask không rỗng, có kiểu `CV_8UC1`, cùng kích thước ảnh và chỉ chứa
   giá trị 0/255. Mask bị sai trả về trạng thái cụ thể, không chuyển sang đáy hộp 2D.
2. Quét các hàng từ trên xuống. Mỗi khi gặp pixel 255, cập nhật hàng cuối của
   cột đó. Kết thúc quét, lưu cặp `(u, v_bot)` cho mỗi cột có pixel thuộc vật.
3. Sắp xếp bản sao các hàng, lấy phân vị 95% theo **nearest rank**: vị trí
   `ceil(0.95 * N)` tính từ 1. Giữ các điểm biên thật có hàng nằm trong
   `representative_row ± row_tolerance_px`. Không lấy trung bình tọa độ cột.
4. Đánh dấu chất lượng thấp nếu mask chạm hàng cuối ảnh hoặc không đủ điểm
   hỗ trợ. Một pixel chạm mép dưới cũng được đánh dấu dù phân vị đã bỏ qua nó.
   Đây là kiểm tra bảo thủ vì chưa biết phần chân có nằm ngoài ảnh hay không.

## Cách đọc kết quả

Mỗi `Detection` trả về từ `model.run(...)` có thêm `floor_contact`:

```cpp
for (const auto& detection : detections) {
    const auto& contact = detection.floor_contact;
    if (contact.status != step2::FloorContactStatus::CandidatesOnly) {
        continue;  // Mask không vượt qua kiểm tra chất lượng ban đầu.
    }
    for (const auto& pixel : contact.points) {
        // pixel.x là u; pixel.y là v, cùng tọa độ với detection.mask.
        // Các điểm vẫn cần bằng chứng tiếp xúc sàn trước khi dùng cho IPM.
    }
}
```

`bottom_boundary` lưu toàn bộ biên đáy; `points` lưu các ứng viên gần hàng
đại diện; `representative_row` bằng -1 nếu không có biên hợp lệ để tính phân vị.
Các trạng thái `TouchesImageBottom` và `InsufficientSupport` vẫn giữ các điểm
đã tính để phục vụ kiểm tra. Phải đọc **status**, không chỉ kiểm tra points có rỗng.
Trạng thái không thay thế điểm tin cậy nhận diện YOLO.

Các mặc định khởi đầu nằm trong `FloorContactConfig`: phân vị 0.95, dung sai
2 pixel, tối thiểu 3 cột biên và 3 ứng viên. Muốn thử tham số khác, truyền cấu hình
vào `find_floor_contact_candidates(mask, image_size, config)`; các ứng dụng YOLO
hiện tại dùng cấu hình mặc định. Ngưỡng cần được đánh giá theo độ phân giải và dữ
liệu thực, đặc biệt với chân mảnh. Không lọc hình thái học vì có thể xóa mất chân.

## Giới hạn

`CandidatesOnly` chỉ có nghĩa là **đủ chất lượng để tiếp tục kiểm tra**, không
phải đã xác nhận chạm sàn. Bước này chưa tự phân biệt vật treo, chân bị che,
bóng hoặc phản chiếu hợp lệ trong mask. Một vật treo có mask tốt vẫn có thể
trả về `CandidatesOnly`. Chưa tạo neo IPM, tọa độ 3D hoặc chiều sâu.

Ứng viên gắn với Detection của frame đang xử lý. Luồng stream tiếp tục giữ frame ID
và timestamp trong packet hiện tại; không dùng `row_index` để tracking qua frame.
Thời gian trích ứng viên được tính trong `postprocess_ms` hiện có; vẽ và lưu kết quả
thực hiện sau suy luận, không nằm trong thời gian này.

## Hiển thị và xuất kết quả

Cả `step2_yolo` và `step2_stream` tự động hiển thị ứng viên trên ảnh preview:

- Biên đáy màu xanh dương; vẽ từng điểm, không nối qua khoảng trống giữa hai chân.
- Các ứng viên màu cyan khi trạng thái là `CandidatesOnly`.
- Các ứng viên màu đỏ nếu mask không vượt qua kiểm tra chất lượng ban đầu.
- Nhãn có thêm `floor: <status>`. Màu cyan không có nghĩa đã xác nhận chạm sàn.

Trong `segmentation.json`, mỗi phần tử của `detections` có thêm `floor_contact`:

```json
{
  "status": "candidates_only",
  "contact_state": "unverified",
  "representative_row": 420,
  "bottom_boundary_uv": [[250, 420], [251, 421], [252, 420]],
  "candidate_points_uv": [[250, 420], [251, 421], [252, 420]]
}
```

Ví dụ trên chỉ minh họa dữ liệu. Mỗi điểm là `[u, v]` trên ảnh tham chiếu; mask
rỗng không có điểm và `representative_row` bằng -1. Tọa độ của mask bị loại vẫn
có thể được lưu, vì vậy luôn đọc `status` trước khi dùng. `contact_state` hiện luôn
là `unverified`: chương trình chưa kiểm tra tiếp xúc sàn thật và chưa cấp neo IPM.

Kết quả stream dùng chung `frame.frame_id`, `timestamp_ns` và `sequence` của JSON
chứa detection, không lấy điểm từ JSON của frame khác. Chạy stream như lệnh trong
`STREAM.md`; muốn lưu JSON thì thêm `--output output/step2_stream_cpp`.

## Build và kiểm thử

Từ thư mục gốc dự án, dùng bộ công cụ local đã cài:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File tools/build_step2_native.ps1
```

Chương trình `step2_yolo` và `step2_stream` đều được nối qua cùng một hàm hậu
xử lý. CTest có thêm `step2_floor_contact_candidates`; các kiểm thử chỉ xác nhận
thuật toán và tích hợp, chưa đánh giá độ chính xác tiếp điểm trên cảnh thực tế.

## Mặt sàn tham chiếu trong điều kiện lý tưởng

`include/step2/floor_plane.hpp` và `src/floor_plane.cpp` tính mặt phẳng từ chiều
cao và pitch cố định. Roll thực được quy ước bằng 0°; không đọc các dao động IMU.
Thông số trong `configs/floor_reference.json`: cao 0,9 m, pitch chúc xuống 15°.

Với hệ quang học X phải, Y xuống, Z trước, pháp tuyến hướng xuống là
`n = (0, cos(pitch), sin(pitch))`. Mặt phẳng có phương trình `n·P - h = 0`,
tức `(a,b,c,d) = (0, cos(pitch), sin(pitch), -h)`. Với thông số hiện tại:

```text
0*X + 0.965925826289*Y + 0.258819045103*Z - 0.9 = 0
```

Chạy từ gốc dự án để tính và lưu hệ số:

```powershell
.\build\step2_floor_plane\Release\step2_floor_plane.exe
```

`src/floor_plane_main.cpp` đọc file thông số và xuất `output/floor_reference.json`
gồm pháp tuyến đơn vị, hệ số `[a,b,c,d]`, hệ camera, đơn vị và giả thiết tư thế cố định.
Có thể truyền hai đường dẫn thay thế theo thứ tự: file thông số, file kết quả.
Target `step2_floor_plane` không cần YOLO, depth hoặc ONNX Runtime; CMake có thể
build với `BUILD_YOLO=OFF` và `BUILD_STREAM=OFF`.

Đây là mặt phẳng xác định theo giả thiết lắp đặt, không cần RANSAC hoặc depth AI
để tạo ra. Nó chưa nói pixel nào trong ảnh thuộc sàn. Bước A/B về sau phải đối
chiếu các điểm 3D lấy từ depth quan sát/dự đoán với mặt phẳng này, không dùng IPM
ép điểm xuống sàn rồi coi đó là bằng chứng tiếp xúc. Module chưa nối vào quyết
định tiếp xúc hoặc thay đổi đường chân trời trong stream đang có.
