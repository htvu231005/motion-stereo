# Nhận stream Raspberry Pi và chạy bước 2 bằng C++

Đã cài môi trường và build Windows x64 ngày 04/11/2026. CTest và phép thử
TCP loopback → JPEG → YOLO → output đã vượt qua, gồm packet chia nhỏ và Pi
frame ID reset khi kết nối lại. Chưa chạy trực tiếp với Pi thật.
Xem [WINDOWS_SETUP.md](WINDOWS_SETUP.md) để build lại bằng công cụ đã cài.

## Luồng xử lý

Pi thu ảnh và gửi JPEG + header → luồng C++ nhận TCP → một ô giữ packet mới nhất
→ giải mã JPEG → khử méo → YOLO26/mask/điểm đáy và Depth Anything V2 Metric Small
→ lưu và hiển thị kết quả cùng frame. Hai model dùng tiền xử lý riêng, bản CPU chạy tuần tự.

Hai model chỉ nạp một lần. Nếu nhận ảnh nhanh hơn xử lý, packet chưa xử lý cũ bị thay
thế bằng packet mới; frame đang chạy YOLO/depth được xử lý xong. Bộ nhận vẫn phải đọc đủ
mọi packet trong TCP để giữ đúng ranh giới header/payload. Đây là cơ chế giảm tích
tụ ở ứng dụng, không bảo đảm không có trễ trong mạng hoặc bộ đệm socket.

Không xoay ảnh thêm trên laptop vì lệnh Pi của bạn đã có `--rotate-180`.
Stream chính khử méo trước YOLO, mặc định đọc `configs/calib_pcam5c_640x480.json`.
Đây là thông số sơ bộ từ bộ 16 ảnh mới, giữ nguyên K, không crop và không xoay thêm.
Ảnh, hộp, mask và điểm đáy đều thuộc `undistorted_image_pixels`. Kết quả JSON ghi
`undistorted: 1`, kèm K và hệ số méo nguồn/đầu ra. Phải giữ cùng focus, chế độ
cảm biến/crop/xoay với lúc hiệu chuẩn. Sai kích thước hoặc thiếu cấu hình thì báo lỗi,
không tự chuyển về ảnh gốc. Đổi cấu hình bằng `--calibration <opencv.json>`.

Bản tích hợp depth đã build riêng tại `build/step2_depth/Release` để tránh thay
exe/DLL của phiên cũ đang mở. Dừng bộ nhận cũ trước khi chạy bản mới:

```powershell
.\build\step2_depth\Release\step2_stream.exe --port 9876 --model yolo26s-seg.onnx --conf 0.25
```

Lệnh Pi giữ nguyên. HUD có `UD:on`. Thêm `--output output/step2_stream_undistorted`
nếu muốn lưu ảnh và JSON. Chưa xác nhận tiếp xúc sàn thật hoặc tạo neo IPM.

Cửa sổ gồm YOLO ở trái và depth ở phải, mỗi ảnh 640×480, tổng 1280×480. Khi kéo
giãn hoặc phóng to, chương trình giữ tỷ lệ cả cặp ảnh và đặt giữa nền đen.
Cửa sổ cũng vẽ lại theo kích thước mới khi tạm chưa có frame tiếp theo.
Đây chỉ là thay đổi hiển thị; ảnh lưu, mask, điểm đáy và K vẫn dùng 640×480.

Depth mặc định đọc model trong `weights/`, trả ma trận float32 theo mét cùng
pixel với mask, chưa neo hình học. Chi tiết file C++, output và phép thử:
[DEPTH.md](DEPTH.md).

### Đường chân trời trên kết quả stream

Đường màu **tím (magenta)** được vẽ trên ảnh đã khử méo, cùng hệ tọa độ với mask
và điểm đáy. Code trong `src/horizon.cpp` dùng `l = K^(-T) n_camera`, tương đương
công thức pitch/roll đã thống nhất. Pitch chúc xuống cố định 15°; roll lấy từ
`packet.header.roll_deg` của chính frame đang xử lý. Không cộng pitch MPU vào 15°.
Quy ước: roll dương là camera nghiêng sang phải khi nhìn từ phía sau; X MPU cùng
Z camera, Y MPU ngược X camera, Z MPU ngược Y camera. Chưa tự bù lệch zero của IMU.

Dòng `Horizon est.` hiện các góc đang dùng. Roll bằng 0 cho hàng khoảng 59.66
với cấu hình hiện tại; roll khác 0 tạo đường nghiêng. Khi đường không cắt ảnh,
hiện `outside image`, không ép đường vào mép khung hình. Việc resize cửa sổ
co giãn cả ảnh và đường cùng nhau, không đổi tọa độ dữ liệu.

Khi bật `--output`, `segmentation.jpg` có đường chân trời; `source.jpg` và
`undistorted.png` không có nét vẽ. JSON thêm `horizon.line_abc` cho phương trình
`a*u+b*v+c=0`, các góc/nguồn góc, trạng thái `estimated` và cờ `visible`.
Giao thức hiện chưa truyền cờ IMU hợp lệ/thiếu nên ghi `pose_validity: not_transmitted`;
roll bằng 0 cũng có thể là giá trị mặc định khi đọc IMU lỗi. Đường chỉ là ước lượng
theo giả thiết tư thế, chưa dùng để loại ứng viên hoặc xác nhận neo IPM.

### Đường chân trời trên kết quả stream

Đường màu **tím (magenta)** được vẽ trên ảnh đã khử méo, cùng hệ tọa độ với mask
và điểm đáy. Code trong `src/horizon.cpp` dùng `l = K^(-T) n_camera`, tương đương
công thức pitch/roll đã thống nhất. Pitch chúc xuống cố định 15°; roll lấy từ
`packet.header.roll_deg` của chính frame đang xử lý. Không cộng pitch MPU vào 15°.
Quy ước: roll dương là camera nghiêng sang phải khi nhìn từ phía sau; X MPU cùng
Z camera, Y MPU ngược X camera, Z MPU ngược Y camera. Chưa tự bù lệch zero của IMU.

Dòng `Horizon est.` hiện các góc đang dùng. Roll bằng 0 cho hàng khoảng 59.66
với cấu hình hiện tại; roll khác 0 tạo đường nghiêng. Khi đường không cắt ảnh,
hiện `outside image`, không ép đường vào mép khung hình. Việc resize cửa sổ
co giãn cả ảnh và đường cùng nhau, không đổi tọa độ dữ liệu.

Khi bật `--output`, `segmentation.jpg` có đường chân trời; `source.jpg` và
`undistorted.png` không có nét vẽ. JSON thêm `horizon.line_abc` cho phương trình
`a*u+b*v+c=0`, các góc/nguồn góc, trạng thái `estimated` và cờ `visible`.
Giao thức hiện chưa truyền cờ IMU hợp lệ/thiếu nên ghi `pose_validity: not_transmitted`;
roll bằng 0 cũng có thể là giá trị mặc định khi đọc IMU lỗi. Đường chỉ là ước lượng
theo giả thiết tư thế, chưa dùng để loại ứng viên hoặc xác nhận neo IPM.

Cửa sổ khởi tạo theo kích thước ảnh 640×480. Khi kéo giãn hoặc phóng to, chương
trình giữ tỷ lệ 4:3 và đặt ảnh giữa nền đen, không cắt hay kéo méo nội dung.
Cửa sổ cũng vẽ lại theo kích thước mới khi tạm chưa có frame tiếp theo.
Đây chỉ là thay đổi hiển thị; ảnh lưu, mask, điểm đáy và K vẫn dùng 640×480.

## Sau khi chuẩn bị môi trường

Chạy từ thư mục gốc dự án trên laptop. Các đường dẫn SDK chỉ là ví dụ, thay theo
vị trí thực tế. Không cần đổi mã hoặc lệnh hiện tại trên Raspberry Pi.

```powershell
cmake -S services/step2_preprocess_native -B build/step2_preprocess -A x64 -DOpenCV_DIR="$PWD/third_party/opencv/build" -DONNXRUNTIME_ROOT="$PWD/third_party/onnxruntime" -DBUILD_YOLO=ON -DBUILD_STREAM=ON
cmake --build build/step2_preprocess --config Release
ctest --test-dir build/step2_preprocess -C Release --output-on-failure
```

Đặt các DLL OpenCV cần thiết cạnh exe như hướng dẫn README. CMake sao chép
DLL ONNX Runtime từ SDK và file nhãn cho cả hai chương trình YOLO.

1. Chạy bộ nhận C++ trên laptop (mặc định chỉ stream và xem kết quả trực tiếp, không ghi file vào đĩa):

```powershell
.\build\step2_preprocess\Release\step2_stream.exe --port 9876 --model yolo26s-seg.onnx --conf 0.25
```

(Nếu muốn vừa stream vừa ghi lại ảnh/JSON vào đĩa để phân tích, thêm cờ `--output output/step2_stream_cpp`).

3. Chạy lệnh đang dùng trên Raspberry Pi:

```bash
./pi_capture_native --mode stream --host 192.168.0.103 --port 9876 --width 640 --height 480 --rotate-180
```

Laptop và Pi cần kết nối được qua mạng; địa chỉ host phải là IP hiện tại của
laptop. Nếu Windows Firewall chặn exe mới, cho phép kết nối vào trong mạng đang
dùng. Mã không tự đổi cấu hình firewall hay hệ thống.

Nhấn `q`/ESC trong cửa sổ hoặc Ctrl+C trong terminal để dừng. Đóng cửa sổ cũng
dừng vòng xử lý. Dùng `--no-display` nếu không muốn mở cửa sổ; dừng bằng Ctrl+C.
Nếu Pi ngắt kết nối hoặc gửi packet sai, bộ nhận ghi thông báo, đóng kết nối đó
và chờ Pi kết nối lại. Nếu không thể mở cổng, chương trình báo lỗi và kết thúc.

## Xem ảnh và bấm phím chụp hiệu chuẩn

Dừng `step2_stream.exe` trước vì hai chương trình không dùng đồng thời cổng 9876.
Từ thư mục gốc dự án trên laptop, chạy:

```powershell
.\build\step2_preprocess\Release\step2_calib_capture.exe --port 9876 --output data/calib_images
```

Trên Pi, dùng lệnh stream như trước, giữ đúng độ phân giải, crop và hướng xoay:

```bash
./pi_capture_native --mode stream --host 192.168.4.170 --port 9876 --width 640 --height 480 --rotate-180 --quality 90
```

Thay IP host nếu IP Ethernet của laptop thay đổi. Bấm vào cửa sổ preview trên laptop
để nhận bàn phím. Chỉnh góc bàn cờ, giữ yên rồi bấm **S hoặc Space** để lưu;
**Q/ESC** hoặc Ctrl+C để thoát. Chương trình bỏ qua YOLO, lưu nguyên JPEG của frame
đang hiển thị, không có chữ HUD, không khử méo và không xoay thêm. Chưa tự đánh giá
góc bàn cờ hoặc độ nhòe; người dùng cần kiểm tra chất lượng ảnh.

Mỗi lần chạy tạo thư mục mới `data/calib_images/capture_<id>/`, đường dẫn đầy đủ
được in trên terminal. Ảnh lần lượt là `calib_0001.jpg`, `calib_0002.jpg`, ...;
terminal ghi frame ID và sequence của từng ảnh. Không lưu lặp cùng một frame và
không chụp frame đã nhận hơn 2 giây trước. Thời gian này dùng đồng hồ laptop,
không phải phép đo độ trễ từ lúc phơi sáng. Nếu kích thước ảnh đổi giữa phiên,
chương trình dừng để tránh trộn cấu hình hiệu chuẩn.

Khi chạy `tools/laptop/camera_calibration.py`, truyền `--images` trỏ đúng vào
thư mục `capture_<id>` chứa ảnh; script hiện không tìm ảnh trong thư mục con.

## Kiểm tra khử méo trực tiếp

File `calibration_opencv.json` tại
`output/calibration_review_1794992545616593000/` chứa K và méo sơ bộ của bộ 16 ảnh
mới, chuyển từ YAML sang định dạng OpenCV để chương trình C++ đọc trực tiếp.
Ảnh nguồn phải cùng chế độ cảm biến/crop/xoay và focus với lúc hiệu chuẩn.

Dừng chương trình đang giữ cổng 9876 rồi chạy từ thư mục gốc dự án:

```powershell
.\build\step2_undistort\Release\step2_calib_capture.exe --port 9876 --calibration output/calibration_review_1794992545616593000/calibration_opencv.json
```

Bản thử được build riêng trong `build/step2_undistort` để tránh thay file/DLL của
chương trình cũ đang mở. Luồng Pi không đổi, vẫn dùng 640×480 và `--rotate-180`.
Preview trái là ảnh gốc, phải là ảnh khử méo sơ bộ. So sánh cạnh cửa, cạnh màn hình,
đường gạch ở nhiều vị trí, đặc biệt gần mép ảnh; không dùng toàn cảnh chỉ có vật cong.
Phối cảnh nghiêng vẫn còn sau khử méo. Không suy ra độ chính xác metric từ việc
ảnh nhìn thẳng hơn. Chưa ghép hai bộ ảnh; luồng YOLO chính nay dùng cùng module
khử méo với cấu hình riêng `configs/calib_pcam5c_640x480.json`.

Chương trình tính map một lần, dùng `remap` từng frame với newCameraMatrix=K,
giữ nguyên kích thước, không crop. Nếu stream khác kích thước đã hiệu chuẩn thì
báo lỗi. Bản cập nhật `step2_calib_capture` khi có `--calibration` lưu cả JPEG gốc
`calib_0001.jpg` và PNG đã khử méo `undistorted_0001.png` của cùng frame. PNG không
có HUD hoặc ảnh ghép; dùng PNG cho thử nghiệm model và không khử méo lần nữa.
`undistorted_camera.json` ghi K giữ nguyên, méo đầu ra bằng 0 và trạng thái hiệu chuẩn
nguồn, chỉ áp dụng cho các PNG này. Không có `--calibration` thì vẫn chỉ lưu JPEG gốc
để thu ảnh bàn cờ hiệu chuẩn. Cần build lại chương trình để có hành vi lưu PNG mới;
binary cũ trong các thư mục thử nghiệm trước đây vẫn có thể chỉ lưu JPEG gốc.
Q/ESC để thoát. Nếu muốn dùng tham số mới sau khi hiệu chuẩn lại, xuất lại file
OpenCV tương ứng; YAML PyYAML thông thường không được đọc trực tiếp bởi tùy chọn này.

## Output bước 2

Ví dụ cấu trúc sau một phiên:

```text
output/step2_stream_cpp/run_<thoi_gian_laptop>/
  frame_00000001/
    source.jpg
    undistorted.png
    segmentation.jpg
    segmentation.json
    masks/mask_000.png
  frame_00000007/
    ...
```

Chỉ lưu frame thực sự được xử lý; số thứ tự có thể nhảy vì đã bỏ packet chờ cũ.
Mỗi lần chạy có thư mục riêng. Lưu mỗi frame được xử lý sẽ tốn dung lượng và có
thể làm giảm FPS; chương trình không tự xóa kết quả.

- `source.jpg`: đúng JPEG nhận từ Pi.
- `undistorted.png`: ảnh sạch sau khử méo, là ảnh tham chiếu của bbox/mask/điểm đáy.
- `segmentation.jpg`: ảnh có hộp, nhãn, confidence, lớp phủ mask và ứng viên chân vật.
- `masks/*.png`: mask riêng từng vật, 0/255, cùng tọa độ với `undistorted.png`.
- `depth_m.yml.gz`: bản đồ float32 theo mét, cùng frame ID/timestamp; khóa `depth_m`.
- `depth_preview.png`: ảnh màu minh họa depth, không dùng để đọc số mét.
- `segmentation.json`: kết quả bàn giao theo frame, gồm các trường bên dưới.

JSON có `frame.frame_id`, `frame.timestamp_ns`, `frame.pitch_deg`,
`frame.roll_deg`, `frame.sequence`, `image_size_wh`, `coordinate_frame`,
`confidence_threshold` và `detections`. `image` trỏ đến `undistorted.png`,
`raw_image` trỏ đến `source.jpg`; `calibration` chứa K, trạng thái sơ bộ và hệ số
méo nguồn/đầu ra (đầu ra bằng 0). Đường dẫn file cấu hình trong `calibration.file`
là đường dẫn dùng lúc chạy từ gốc dự án; K/méo cũng được nhúng trực tiếp trong JSON.
Mỗi detection gồm nhãn, class ID,
confidence, hộp xyxy, đường dẫn mask, số pixel mask, trạng thái mask và `floor_contact`.
Trường `floor_contact` lưu hàng đáy đại diện, biên đáy, ứng viên `[u,v]`, trạng thái
kiểm tra và `contact_state: "unverified"`; xem [FLOOR_CONTACT.md](FLOOR_CONTACT.md).
Đường dẫn ảnh/mask tính từ thư mục chứa JSON. ID và timestamp ghi dạng chuỗi
thập phân để giữ nguyên số nguyên 64 bit. `sequence` tăng tại laptop, không
reset khi Pi kết nối lại; `frame_id` của Pi có thể reset. `row_index` trong
detection không phải tracking ID và không được dùng nối vật giữa các frame.

Danh sách detections rỗng vẫn là kết quả hợp lệ. Mặt nạ chưa phải tiếp điểm sàn,
không tự sinh Z. IMU được chuyển nguyên từ Pi, chưa hiệu chỉnh hệ trục camera/IMU.
Đối với tích hợp trực tiếp, dùng `FramePacket.header` và vector `Detection` trong
vòng lặp, không cần đọc lại JSON/PNG.

Manifest được ghi vào `segmentation.pending.json` trước, rồi đổi tên thành
`segmentation.json` sau khi ghi xong. Bộ đọc downstream chỉ nhận file tên cuối;
thư mục dang dở khi ghi lỗi không được coi là kết quả hoàn chỉnh.

## Số liệu tốc độ

Terminal báo FPS nhận packet hoàn chỉnh, FPS xử lý (bao gồm lưu và vòng hiển thị)
và tổng packet chờ bị thay thế. Đây là các số đo khác nhau. JSON tách thời gian
decode, khử méo (`undistort`), tiền xử lý/suy luận/hậu xử lý YOLO,
`depth_preprocess`, `depth_inference`, `depth_total` và `receive_to_result`
trên clock laptop.

`receive_to_result` tính từ lúc đã nhận đủ JPEG đến khi YOLO và depth xong,
chưa gồm truyền mạng, vẽ và ghi file. Không lấy timestamp Pi trừ timestamp
laptop để công bố độ trễ toàn trình khi hai đồng hồ chưa đồng bộ. Những frame
đầu có thể chậm do warm-up. Chưa có benchmark hiệu năng thực tế hoặc bảo đảm FPS.

## Kiểm thử trước khi nối Pi

CTest có fixture header byte-for-byte theo bộ gửi Pi và kiểm tra bộ đệm không
trả lại cùng packet hai lần. Để thử nhận packet bị chia nhỏ, mở bộ nhận C++ rồi
mở terminal thứ hai và chạy bằng môi trường Python của dự án:

```powershell
.\.venv\Scripts\python.exe scripts/send_step2_test_stream.py --host 127.0.0.1 --port 9876 --image test.jpg --frames 60 --fps 10 --fragment-size 37
```

Script này chỉ giả lập bộ gửi để kiểm thử, phần nhận và YOLO vẫn chạy bằng C++.
Chạy lại script để kiểm tra frame ID reset/kết nối lại; quan sát cửa sổ và JSON.
Các lần `send` có thể bị TCP gộp/tách khác nhau; bộ nhận dùng vòng đọc đủ byte,
không giả định mỗi `recv` trả về một packet.

## Giao thức tương thích

Header đúng 40 byte, big-endian, tương đương Python `>HHIQffIIII`:
magic `0x5043`, version 1, frame ID uint32, timestamp uint64, pitch float32,
roll float32, độ dài JPEG uint32, width uint32, height uint32, reserved uint32;
ngay sau đó là JPEG. Timestamp của bộ gửi native hiện tại dùng Pi CLOCK_REALTIME.
Không dùng `VideoCapture("tcp://...")` cho giao thức tự đóng gói này.

## Vị trí mã nguồn luồng chính (C++17)

Trên Pi, các file ở `services/pi_capture_native/src/`: `main.cpp` điều phối thu ảnh,
IMU, nén và gửi; `v4l2_camera.cpp` thu/crop/xoay; `imu_reader.cpp` đọc MPU;
`jpeg_encoder.cpp`, `frame_packer.cpp`, `socket_streamer.cpp` nén/đóng gói/gửi TCP.

Trên laptop, các file ở `services/step2_preprocess_native/src/`:

- `stream_main.cpp`: điều phối luồng chính, khử méo trước YOLO, hiển thị/lưu theo frame.
- `tcp_stream.cpp`, `frame_protocol.cpp`: nhận TCP, đọc header và giữ packet mới nhất.
- `camera_calibration.cpp`: đọc K/méo, tạo map và khử méo; dùng chung với preview.
- `horizon.cpp`: tính đường chân trời với pitch 15°/roll của frame và vẽ trên preview.
- `horizon.cpp`: tính đường chân trời với pitch 15°/roll của frame và vẽ trên preview.
- `prepare_image.cpp`: letterbox, RGB và tensor đầu vào.
- `yolo.cpp`: chạy model bằng ONNX Runtime.
- `depth.cpp`: tiền xử lý riêng, chạy model depth và trả bản đồ mét/ảnh minh họa.
- `postprocess.cpp`: khôi phục hộp/mask, gọi tìm điểm đáy và vẽ kết quả.
- `floor_contact.cpp`: trích biên đáy, Q95, điểm ứng viên và trạng thái mask.
- `result_io.cpp`: xuất mask và thông tin detection/điểm đáy vào JSON.

Khai báo tương ứng nằm trong `include/step2/`. `calib_capture_main.cpp` là công cụ
chụp/xem so sánh; `main.cpp` là ứng dụng ảnh tĩnh, không phải entrypoint TCP.

Bộ nhận đã build và thử loopback trên Windows bằng Winsock. Nhánh socket POSIX
trên Linux và stream end-to-end với Pi chưa kiểm chứng. Bản này dùng CPU
Execution Provider, chưa cấu hình GPU/TensorRT cho Jetson.
