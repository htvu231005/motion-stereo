# Bản đồ chiều sâu trong stream C++

Hai file chính là `include/step2/depth.hpp` và `src/depth.cpp`. Khối này sử dụng
`weights/depth_anything_v2_metric_hypersim_vits_640x480.onnx` đã xuất trên Colab.
Model được nạp một lần bằng ONNX Runtime CPU. Chưa dùng TensorRT hoặc GPU.

## Cách hoạt động

1. `prepare_depth_input(image)` nhận ảnh BGR `CV_8UC3` đã khử méo 640×480.
   Chia 255, resize bicubic thành 686×518, đổi thứ tự BGR→RGB và chuẩn hóa
   `(pixel - mean) / std` với mean `[0.485,0.456,0.406]`, std `[0.229,0.224,0.225]`.
   Tensor là float32 `[1,3,518,686]`; không dùng lại tensor của YOLO.
2. `DepthEstimator::run(image)` chạy model và trả `cv::Mat` kiểu `CV_32FC1`,
   kích thước 640×480. Đồ thị ONNX đã đưa kết quả về kích thước ảnh tham chiếu,
   nên C++ không resize đầu ra thêm lần nữa. Mat sở hữu dữ liệu của nó.
3. Giá trị `depth_m.at<float>(v,u)` là chiều sâu dự đoán theo mét tại pixel `(u,v)`.
   Không dùng ảnh màu để đọc số mét và không chuẩn hóa bản đồ này về 0–1.
4. `colorize_depth(depth_m)` tạo ảnh minh họa riêng: thang màu cố định 0–5 m,
   gần đỏ, xa xanh. Xa hơn 5 m cùng màu xanh để dễ quan sát cảnh gần trong nhà;
   bản đồ float32 vẫn giữ nguyên dự đoán đến 20 m. Giá trị không hợp lệ được vẽ đen.

```cpp
step2::DepthEstimator depth_model("weights/depth_anything_v2_metric_hypersim_vits_640x480.onnx");
// image là ảnh đã khử méo; nạp model ở ngoài vòng lặp video.
cv::Mat depth_m = depth_model.run(image);
float predicted_z_m = depth_m.at<float>(v, u);
```

Ảnh khác 640×480 hoặc khác kiểu uint8 BGR bị từ chối. Constructor kiểm tra shape,
dtype và metadata của bản xuất metric indoor để tránh nạp nhầm mô hình.

## Ghép vào luồng hiện tại

Trong `stream_main.cpp`, sau khử méo, YOLO và depth nhận cùng biến `image` của
cùng một `FramePacket`. Bản CPU hiện chạy tuần tự. Đang xử lý frame nào thì
mask, điểm đáy, depth, góc và frame ID đều thuộc frame đó; không lấy depth cũ
ghép mask mới. Luồng nhận mạng vẫn giữ packet mới nhất trong bộ đệm có giới hạn.

Màn hình ghép hai ảnh: trái là YOLO/mask/điểm đáy/horizon, phải là ảnh màu depth.
Mỗi ảnh 640×480; cả cửa sổ 1280×480 và giữ tỷ lệ khi kéo giãn. Lệnh Pi giữ nguyên.

Chạy từ gốc dự án, sau khi dừng bộ nhận cũ trên cổng 9876:

```powershell
cd D:\ASICLAB\monocular-spatial-vision
.\build\step2_depth\Release\step2_stream.exe --port 9876 --model yolo26s-seg.onnx --conf 0.25
```

Đường dẫn depth mặc định như trên; `--depth-model <file.onnx>` chỉ dùng khi cần
đổi vị trí file đúng bản xuất này. Binary cũ trong `step2_main_undistort` chưa có
khối depth mới. SDK và mã nguồn dùng chung; có thể build lại bằng hướng dẫn CMake
trong `WINDOWS_SETUP.md` hoặc helper `tools/build_step2_native.ps1` (helper xuất
binary vào `build/step2_preprocess/Release`).

## Lưu dữ liệu

Thêm `--output output/step2_stream_depth` để lưu từng frame đã xử lý:

- `depth_m.yml.gz`: ma trận float32 dưới khóa `depth_m`, đơn vị `meters`,
  frame ID và timestamp; đọc bằng OpenCV `FileStorage`.
- `depth_preview.png`: ảnh màu minh họa có nhãn frame; không chứa số mét để tính toán.
- `segmentation.json`: thêm khối `depth` trỏ đến hai file, model, shape và trạng thái;
  `timing_ms` thêm `depth_preprocess`, `depth_inference`, `depth_total`.
- JPEG gốc, ảnh khử méo, segmentation và mask tiếp tục được lưu riêng như trước.

`receive_to_result` nay tính đến khi cả YOLO và depth hoàn tất; vẫn chưa gồm truyền
mạng, vẽ hoặc lưu file, không phải độ trễ từ lúc camera chụp. FPS nhận mạng khác
FPS xử lý. Ba frame loopback thử trên CPU cho thời gian riêng depth khoảng
1,34–2,43 giây/frame; đây là phép thử ngắn, chưa phải benchmark tải dài hoặc FPS Pi.

Đầu ra mang trạng thái `network_prediction_unanchored`. Chưa hiệu chỉnh bằng
IPM/Motion Stereo, chưa tạo điểm 3D và chưa xác nhận điểm đáy chạm sàn. Điểm đáy
vẫn giữ `contact_state: unverified`; độ chính xác metric trên Pcam 5C cần đo riêng.

## Kiểm tra

`step2_depth_tests` kiểm tra RGB/NCHW, chuẩn hóa, hướng ảnh, ảnh ROI không liên tục,
đầu vào sai và ảnh minh họa không làm đổi số mét. CTest chạy chung với các test cũ.
Phép thử TCP hai frame với model thật đối chiếu toàn bộ depth với ONNX Runtime
Python trên ảnh khử méo đã lưu; frame ID/timestamp/JPEG cũng được kiểm tra.
Kết quả tại `output/depth_stream_smoke/test_1795074393446098200/verification.json`.
Phép thử bản build cuối với thang màu 0–5 m và kiểm tra từ chối cấu hình sai
kích thước nằm tại `output/depth_stream_smoke/final_1795074639726701600/verification.json`.
Chưa kiểm tra GUI trực tiếp hoặc độ chính xác khoảng cách ngoài thực tế.
