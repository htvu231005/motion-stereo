# Motion Stereo trên Jetson X221

Đây là thư mục chuyển sang Jetson để tái lập phép thử Motion Stereo với Pcam 5C. Chạy các lệnh từ thư mục có tệp README này. Hai phiên đối chiếu có ảnh đích `undistorted_0001.png`.

| Thư mục | Vai trò |
|---|---|
| `motion_stereo/data/captures/` | Ảnh gốc, ảnh đã khử méo và K theo từng phiên. Phiên 17/12 có thêm CSV góc theo ảnh. |
| `motion_stereo/native/` | Ước lượng chuyển động, dựng neo 3D và bộ kiểm thử C++. |
| `motion_stereo/tools/` | Trích đặc trưng, ghép điểm, chạy toàn luồng hoặc từng bước, hiệu chỉnh depth và xuất 3D. |
| `motion_stereo/models/` | Trọng số SuperPoint, LightGlue và Depth Anything Metric Small ONNX gốc, kèm manifest kiểm tra trọng số. |
| `motion_stereo/third_party/` | Mã LightGlue dùng cho cấu hình đối chứng và mã XFeat cùng trọng số dùng cho thử nghiệm tốc độ. |
| `motion_stereo/configs/` | Cấu hình Windows gốc và cấu hình Linux để chạy đối chứng trên Jetson. |
| `services/step2_preprocess_native/` | CMake, C++ tiền xử lý, ONNX Runtime và trình xem depth TensorRT. |
| `weights/` và `tools/` | Depth Anything ONNX đã chuẩn bị cho TensorRT 8.4 và công cụ chuyển đổi từ bản gốc. |
| `configs/` | Bộ thông số camera dùng khi làm việc với ảnh chưa khử méo. Các PNG đã khử méo dùng K đi kèm phiên chụp. |
| `benchmarks/` | Baseline từng cặp và số đo tay, kết quả laptop, bản xem 3D mẫu. |
| `docs/` | Quy trình thử và báo cáo kết quả. |

Sau khi chép sang board, có thể đối chiếu tệp bằng `sha256sum -c SHA256SUMS`.

## Cấu hình đối chứng

Luồng đối chứng dùng SuperPoint + LightGlue và Depth Anything chạy ONNX Runtime CPU. Cần OpenCV 4 và SDK ONNX Runtime C/C++ dành cho Linux ARM64. Đặt SDK tại `third_party/onnxruntime-linux-aarch64-1.16.3` hoặc sửa biến đường dẫn trong lệnh CMake. Trình chạy Python cần môi trường `.venv` ở gốc gói, Python 3.11 trở lên và các thư viện tương thích với board. Mã đọc manifest dùng `hashlib.file_digest`. Các phiên bản ghi trong `runtime_versions.json` là môi trường đối chiếu trên laptop.

```bash
cmake -S services/step2_preprocess_native -B build/jetson_motion \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_YOLO=ON -DBUILD_STREAM=OFF \
  -DONNXRUNTIME_ROOT="$PWD/third_party/onnxruntime-linux-aarch64-1.16.3"
cmake --build build/jetson_motion --target step2_motion_stereo --parallel 2
```

Sau khi cài các thư viện trong `.venv`, cài mã LightGlue đã kèm theo bằng `.venv/bin/python -m pip install --no-deps -e motion_stereo/third_party/LightGlue`. Lệnh bên dưới chạy cặp 20 cm từ phiên 17/12 và lưu depth đã hiệu chỉnh.

```bash
.venv/bin/python motion_stereo/tools/run_motion_pipeline.py \
  --config motion_stereo/configs/jetson_ort_cpu.json \
  --capture motion_stereo/data/captures/capture_1797475269020489300 \
  --reference-name undistorted_0005.png \
  --current-name undistorted_0001.png \
  --baseline-m 0.20 --depth-mode regional --to depth-corrected
```

Bỏ `--to depth-corrected` để xuất thêm PLY và HTML. Kết quả mô tả trong [báo cáo kiểm chứng](docs/KIEM_CHUNG_TINH_CHINH_MOTION_STEREO.md) và ở hai thư mục [15/12](benchmarks/2026-12-15/) và [17/12](benchmarks/2026-12-17/).

## Cấu hình để đo tốc độ

Ứng viên để đo là XFeat 512 điểm + MNN và Depth Anything Metric Small TensorRT FP16. Mã nguồn và trọng số của XFeat có sẵn trong gói. Lệnh toàn luồng phía trên hiện dùng SuperPoint + LightGlue. Phần XFeat + MNN và đầu ra TensorRT cần được nối vào lệnh chạy Motion Stereo trước khi đo tốc độ toàn luồng. Engine TensorRT được tạo trên Jetson với phiên bản runtime của board. Nếu engine cũ vẫn có trên board, kiểm tra tương thích trước khi dùng lại.
