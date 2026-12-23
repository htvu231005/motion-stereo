# Bước 2: YOLO26 phát hiện và phân đoạn thực thể bằng C++

Môi trường Windows đã cài và kiểm chứng ngày 04/11/2026. Cách build bằng công
cụ trong workspace: [WINDOWS_SETUP.md](WINDOWS_SETUP.md).

Ba chương trình dùng chung phần tiền xử lý và giải mã kết quả:

- `step2_preprocess`: bài thực hành chỉ tạo tensor như trước.
- `step2_yolo`: chạy toàn bộ bước 2 trên một ảnh bằng OpenCV và ONNX Runtime CPU.
- `step2_stream`: nhận TCP từ Raspberry Pi, chạy YOLO26 và xuất kết quả mỗi frame được xử lý.

Stream chính đọc `configs/calib_pcam5c_640x480.json` và khử méo trước YOLO/depth;
bbox, mask, điểm đáy và depth dùng tọa độ ảnh đã khử méo. Hướng dẫn chạy bản build mới,
định dạng output và danh sách file C++ nằm trong [STREAM.md](STREAM.md).

Luồng đầy đủ: ảnh → letterbox → RGB/float32/NCHW → YOLO26 ONNX → lọc confidence
→ khôi phục hộp và mặt nạ về ảnh gốc → lưu ảnh, PNG mask riêng từng vật và JSON.
Ứng dụng ảnh tĩnh `step2_yolo` chỉ nhận diện/phân đoạn. Stream `step2_stream`
đã thêm Depth Anything V2 Metric Small; xem [DEPTH.md](DEPTH.md).

Sau khi tái tạo mask, hậu xử lý còn tạo `Detection.floor_contact` chứa biên đáy,
các ứng viên theo phân vị 95% và trạng thái kiểm tra chất lượng ban đầu.
Xem [FLOOR_CONTACT.md](FLOOR_CONTACT.md) để đọc thuật toán bước 1–4 và cách dùng.

Để xem ảnh TCP và bấm **S/Space** lưu ảnh gốc phục vụ hiệu chuẩn, dùng
`step2_calib_capture.exe`; xem mục chụp hiệu chuẩn trong [STREAM.md](STREAM.md).

Để xem ảnh TCP và bấm **S/Space** lưu ảnh gốc phục vụ hiệu chuẩn, dùng
`step2_calib_capture.exe`; xem mục chụp hiệu chuẩn trong [STREAM.md](STREAM.md).

## Các file chính

Thử Motion Stereo bằng hai ảnh đã khử méo và baseline đo bằng thước, tạo neo Z
và tùy chọn hiệu chỉnh Depth Anything: [Motion Stereo](../../motion_stereo/README.md).
Chương trình C++ `step2_motion_stereo` chạy ảnh tĩnh, không thay luồng stream.
Luồng AI laptop đã nối SuperPoint + LightGlue (PyTorch) vào C++ bằng
`motion_stereo/tools/run_motion_stereo.py`; cấu hình tại `motion_stereo/configs/motion_stereo.json`.
Dùng `--check` để xác nhận môi trường sẵn sàng trước khi chụp Pcam.

- `include/step2/preprocess.hpp`, `src/prepare_image.cpp`: ảnh thành tensor và hình học letterbox.
- `include/step2/yolo.hpp`, `src/yolo.cpp`: nạp và kiểm tra mô hình, chạy ONNX Runtime.
- `include/step2/depth.hpp`, `src/depth.cpp`: chuẩn bị ảnh cho depth, chạy ONNX và trả bản đồ mét cùng ảnh màu minh họa.
- `include/step2/floor_plane.hpp`, `src/floor_plane.cpp`, `src/floor_plane_main.cpp`: tính và xuất mặt sàn tham chiếu cố định; xem mục cuối [FLOOR_CONTACT.md](FLOOR_CONTACT.md).
- `include/step2/postprocess.hpp`, `src/postprocess.cpp`: giải mã hộp, tạo mask, vẽ kết quả.
- `src/main.cpp`: nối các phần thành chương trình chạy một ảnh và xuất kết quả.
- `src/preprocess_main.cpp`: giữ bài thực hành tiền xử lý độc lập.
- `include/step2/tcp_stream.hpp`, `src/frame_protocol.cpp`, `src/tcp_stream.cpp`: nhận TCP, đọc header và giữ packet mới nhất.
- `src/stream_main.cpp`: ghép nhận TCP, khử méo, YOLO, depth, hiển thị và lưu kết quả cùng frame/IMU.
- `include/step2/result_io.hpp`, `src/result_io.cpp`: đọc nhãn, lưu mask và ghi detections dùng chung.
- `coco80.txt`: 80 nhãn trích trực tiếp từ metadata của file ONNX hiện tại.
- `tests/image_tests.cpp`: kiểm tra hình học, RGB/NCHW, mask và dữ liệu lỗi.
- `tests/protocol_tests.cpp`: kiểm tra header 40 byte, endian và bộ đệm mới nhất.
- `CMakeLists.txt`: cấu hình build và CTest.

Hướng dẫn nhận TCP với lệnh Raspberry Pi hiện tại, output theo frame và kiểm
thử kết nối lại: [STREAM.md](STREAM.md).

Mã này chỉ hỗ trợ export hiện tại: input float32 `[1,3,480,640]`, output0
`[1,300,38]`, output1 `[1,32,120,160]`. Một hàng output0 gồm xyxy, score,
class ID và 32 hệ số mask. Đây là đầu ra end-to-end nên không thêm NMS.
Không dùng bộ giải mã này cho YOLO11 hoặc export YOLO26 có cấu hình khác.

## Build chương trình YOLO đầy đủ trên Windows

Chuẩn bị trong workspace: CMake, compiler C++17, bộ OpenCV 4 C++ và SDK
ONNX Runtime C/C++ CPU phù hợp Windows x64. Không cài toàn cục hoặc sửa
PATH hệ thống. SDK ONNX Runtime cần có `include/onnxruntime_cxx_api.h`,
`lib/onnxruntime.lib` và `lib/onnxruntime.dll`. Dùng SDK cùng phiên bản
ONNX Runtime Python nếu muốn đối chiếu thuận tiện. Đây là các thư viện
C++ riêng; cài `opencv-python`/`onnxruntime` trong `.venv` chưa cung cấp đủ SDK.
Đối với `step2_stream`, OpenCV cần có module `highgui` để hiển thị cửa sổ.
Build mặc định có cả stream; đặt `-DBUILD_STREAM=OFF` nếu chỉ muốn chương trình ảnh tĩnh.

Bố trí thư viện đã cài trên máy hiện tại:

```text
third_party/
  opencv/build/OpenCVConfig.cmake
  onnxruntime/include/onnxruntime_cxx_api.h
  onnxruntime/lib/onnxruntime.lib
  onnxruntime/lib/onnxruntime.dll
```

Sau khi có công cụ, chạy từ thư mục gốc dự án:

```powershell
cmake -S services/step2_preprocess_native -B build/step2_preprocess -A x64 -DOpenCV_DIR="$PWD/third_party/opencv/build" -DONNXRUNTIME_ROOT="$PWD/third_party/onnxruntime" -DBUILD_YOLO=ON
cmake --build build/step2_preprocess --config Release
ctest --test-dir build/step2_preprocess -C Release --output-on-failure
```

CMake sao chép file nhãn và DLL ONNX Runtime từ thư mục SDK vào cạnh file exe.
Với OpenCV dạng DLL, đặt các DLL runtime đúng phiên bản vào cùng thư mục exe.
Nếu thiếu công cụ hoặc thư viện, cần chuẩn bị chúng trước; các lệnh trên chưa
chạy được chỉ nhờ có `.venv`.

```powershell
.\build\step2_preprocess\Release\step2_yolo.exe test.jpg yolo26s-seg.onnx output/step2_yolo_cpp 0.25
Invoke-Item .\output\step2_yolo_cpp\segmentation.jpg
.\.venv\Scripts\python.exe scripts/verify_step2_cpp.py
```

Thứ tự tham số: ảnh, model, thư mục kết quả, confidence, file nhãn (tùy chọn).
Nếu bỏ hết tham số, chương trình dùng giá trị trong ví dụ. Nên gọi exe bằng
đường dẫn như trên để tìm thấy `coco80.txt` cạnh exe.

## Kết quả bàn giao cho bước 3

Thư mục `output/step2_yolo_cpp` chứa:

- `segmentation.jpg`: hộp, nhãn, confidence, lớp phủ mặt nạ và ứng viên chân vật.
- `masks/mask_000.png`, ...: mask nhị phân 0/255, đúng độ phân giải ảnh gốc.
- `segmentation.json`: nguồn ảnh/model, hệ tọa độ, nhãn, confidence, hộp xyxy,
  đường dẫn mask (tính từ thư mục kết quả), số pixel, trạng thái mask và
  `floor_contact` chứa biên đáy, ứng viên pixel cùng trạng thái kiểm tra ban đầu.
- `letterbox.png`, `input_tensor.bin`, `preprocess_info.json`: dữ liệu đối chiếu tiền xử lý.

Trong C++, `YoloSegmenter::run()` trả về `std::vector<Detection>` có hộp và
`cv::Mat mask`, dùng trực tiếp khi tích hợp bước 3, không bắt buộc đọc lại PNG.
Hộp và mask đều thuộc hệ tọa độ ảnh đầu vào. Khi ảnh đầu vào là ảnh đã khử méo,
bước 3 cần dùng ma trận nội tại tương ứng với chính ảnh đã khử méo đó.

Không phát hiện được vật thì danh sách detections rỗng vẫn là kết quả hợp lệ.
`row_index` là chỉ số hàng của một lần suy luận, không phải tracking ID.
Nhãn/confidence/mask là dự đoán; chương trình đã trích ứng viên nhưng chưa xác nhận tiếp điểm sàn,
chưa tạo Z, chưa phát hiện tổng quát các vật ngoài 80 lớp COCO.

`timing_ms` tách tiền xử lý/suy luận/hậu xử lý của một lần chạy đầu tiên.
Số này không gồm đọc ảnh, nạp model, vẽ hoặc ghi file và chưa phải benchmark
FPS camera. Chưa thêm GPU/TensorRT hoặc xác nhận hiệu năng trên Jetson.

## Kiểm tra và giới hạn xác nhận

CTest kiểm tra trường hợp có/không đệm, RGB/NCHW, không có phát hiện,
hoàn tác tọa độ, dấu logits mask, loại đệm và từ chối NaN.
`scripts/verify_step2_cpp.py` chạy lại cùng ONNX bằng Python và đối chiếu
tensor, hàng được chọn, nhãn, confidence, hộp và IoU mask (ít nhất 0,99).
Đây là kiểm tra tính nhất quán triển khai, chưa đo độ chính xác với nhãn chuẩn.

Ngày 04/11/2026 đã build Release Windows x64 và vượt qua 2/2 kiểm thử CTest.
Chạy ảnh `test.jpg` khớp bản Python về tensor, class, confidence, hộp và mask
(IoU mask 1,0 cho phát hiện hiện tại). Thử TCP loopback với packet chia nhỏ và
kết nối lại cũng đã xuất đúng frame/IMU và mask; chưa kiểm chứng stream Pi thật.

Tài liệu SDK chính thức: [ONNX Runtime C++](https://onnxruntime.ai/docs/get-started/with-cpp.html).

## Bài thực hành tiền xử lý độc lập

Bài thực hành chuyển phần `scripts/prepare_step2_image.py` sang C++17/OpenCV.
Cấu hình cố định theo mô hình hiện tại: RGB float32, NCHW `[1, 3, 480, 640]`.
Chương trình chưa chạy YOLO và chưa khử méo thấu kính. Khi tích hợp hệ thống,
đưa ảnh đã khử méo từ bước 1 vào hàm `prepare_image`.

## Các thao tác trong mã nguồn

1. Đọc ảnh BGR bằng OpenCV.
2. Resize giữ tỷ lệ bằng nội suy tuyến tính, thêm đệm xám 114 để đủ 640 × 480.
3. Đổi BGR sang RGB.
4. Chuyển giá trị sang float32 và chia cho 255.
5. Xếp toàn bộ kênh R, rồi G, rồi B vào `std::vector<float>` liên tục.
6. Lưu ảnh xem trước, tensor và thông tin resize/đệm.

`result.tensor.data()` và `result.tensor.size()` là vùng nhớ và số phần tử
để sau này tạo tensor đầu vào bằng ONNX Runtime C++. Giữ `result` tồn tại
trong lúc runtime sử dụng vùng nhớ đó.

## Build trên Windows

Cần trình biên dịch C++17, CMake và bộ phát triển OpenCV 4 C++ tương thích
với trình biên dịch. Gói `opencv-python` trong `.venv` không thay thế bộ C++.
Giữ thư viện và thư mục build trong workspace; không cần cài ONNX Runtime
cho bài tiền xử lý này. Không sửa PATH hệ thống.

Ví dụ dưới đây giả sử đã có MSVC x64 và OpenCV ở `third_party/opencv`.
Chạy từ thư mục gốc dự án; thay `OpenCV_DIR` bằng thư mục thực tế chứa
`OpenCVConfig.cmake`. Nếu `cmake` chưa có trong PATH của phiên làm việc,
gọi bằng đường dẫn đầy đủ tới công cụ đã chuẩn bị cho dự án.

```powershell
cmake -S services/step2_preprocess_native -B build/step2_preprocess -A x64 -DOpenCV_DIR="$PWD/third_party/opencv/build" -DBUILD_YOLO=OFF
cmake --build build/step2_preprocess --config Release
```

Windows cần tìm thấy DLL OpenCV khi chạy. Với OpenCV dạng DLL, sao chép
các DLL runtime cần thiết của đúng bản build vào cạnh `step2_preprocess.exe`,
hoặc thiết lập đường dẫn chỉ trong phiên terminal hiện tại.

```powershell
.\build\step2_preprocess\Release\step2_preprocess.exe test.jpg output/step2_cpp
Invoke-Item .\output\step2_cpp\letterbox.png
```

## Đầu ra

- `letterbox.png`: ảnh BGR sau resize/đệm, trước chuyển thành tensor.
- `input_tensor.bin`: 921.600 số float32 theo NCHW, tổng 3.686.400 byte.
  File nhị phân thô theo byte order của máy, không phải `.npy` và không phải ảnh.
- `preprocess_info.json`: kích thước, tỷ lệ và đệm để hoàn tác tọa độ sau YOLO.
  Khi hoàn tác, dùng tỷ lệ thực `resized_width / original_width` và
  `resized_height / original_height` để xét sai số làm tròn.

Chạy lại sẽ ghi đè ba file đầu ra trong thư mục được chỉ định.

## Đối chiếu với Python sau khi build

Chạy bản Python và C++ trên cùng ảnh, dùng hai thư mục đầu ra riêng:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_step2_image.py --image test.jpg
.\build\step2_preprocess\Release\step2_preprocess.exe test.jpg output/step2_cpp
.\.venv\Scripts\python.exe -c "import numpy as np; a=np.load('output/step2/input_tensor.npy'); b=np.fromfile('output/step2_cpp/input_tensor.bin',dtype=np.float32).reshape(1,3,480,640); print('Max absolute difference:', np.max(np.abs(a-b))); np.testing.assert_allclose(a,b,rtol=0,atol=1e-6)"
```

Hai bản cần dùng cùng ảnh và cùng hình học letterbox. OpenCV khác phiên bản
hoặc cấu hình tối ưu có thể tạo sai khác nội suy; cần kiểm tra nếu phép đối
chiếu thất bại, không tự bỏ qua sai khác. Thử thêm ảnh ngang/dọc cần đệm.

Mã tiền xử lý đã được build và đối chiếu tensor trong phép kiểm tra chương
trình ảnh tĩnh ngày 04/11/2026. Công cụ được gọi bằng đường dẫn đầy đủ,
không cần thêm vào PATH toàn hệ thống.
