# Môi trường C++ đã cài ngày 04/11/2026

Các thành phần hiện có:

- Visual Studio 2022 Build Tools, MSVC x64 19.44.35229.0 tại `.tools/msvc`.
- CMake 3.31.6-msvc6, đi kèm Build Tools.
- Windows SDK 10.0.26100.0, do bộ cài Microsoft quản lý tại Windows Kits.
- OpenCV 4.14.0 tại `third_party/opencv`, bản dựng x64/vc16.
- ONNX Runtime CPU 1.31.1 tại `third_party/onnxruntime`.

Việc cài bộ công cụ Windows được người dùng yêu cầu trực tiếp. Các thư viện,
vị trí cài chính của Build Tools và output build ở trong workspace; bộ cài
Microsoft vẫn tạo Installer/SDK/thành phần dùng chung ngoài workspace.
Không sửa PATH toàn hệ thống và không cài Python package toàn cục.

OpenCV lấy từ GitHub chính thức, đã đối chiếu SHA-256:
`5f266a8b73bed535962d7e861a6457e32a0dd5f463ad0a7cf8707a135469be63`.
ONNX Runtime lấy từ gói Microsoft.ML.OnnxRuntime 1.31.1 trên NuGet do lần tải
GitHub ban đầu lỗi DNS. Chỉ trích header và thư viện native Windows x64.
Bộ cài Build Tools đã kiểm tra chữ ký số hợp lệ của Microsoft trước khi chạy.

## Build lại từ PowerShell thông thường

Tại thư mục gốc dự án:

```powershell
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\tools\build_step2_native.ps1
```

`RemoteSigned` chỉ áp dụng cho tiến trình PowerShell được mở bằng lệnh này,
không đổi chính sách thực thi của máy hoặc tài khoản. Script dùng đường dẫn
đầy đủ tới CMake, build Release, sao chép DLL OpenCV và chạy CTest. DLL ONNX
Runtime và nhãn được CMake sao chép. Không cần kích hoạt `.venv` khi chạy exe.

## Chạy nhận stream

Dừng bộ nhận Python đang dùng cổng 9876, rồi chạy:

```powershell
.\build\step2_preprocess\Release\step2_stream.exe --port 9876 --model yolo26s-seg.onnx
```

Giữ lệnh Pi hiện tại, kiểm tra IP laptop vẫn đúng:

```bash
./pi_capture_native --mode stream --host 192.168.0.103 --port 9876 --width 640 --height 480 --rotate-180
```

Không tự sửa firewall. Nếu Windows hỏi cho phép kết nối mạng cho exe mới,
cho phép trên mạng riêng đang dùng. Nhấn q/ESC trong cửa sổ hoặc Ctrl+C để dừng.

## Đã kiểm chứng

- Build Release thành công, đã sửa cảnh báo chuyển kiểu trong test, lần build
  xác nhận sau đó không báo cảnh báo.
- CTest: 2/2 passed.
- YOLO C++ trên `test.jpg`: một phát hiện; kết quả khớp Python về tensor,
  nhãn, confidence, hộp và mask, IoU mask 1,0.
- TCP loopback: nhận packet chia thành các lần gửi 37 byte, giải mã JPEG,
  chạy YOLO và lưu JSON/mask; ngắt rồi kết nối lại với frame ID reset vẫn đúng
  sequence và metadata.
- Kết quả ảnh kiểm tra tại `output/step2_native_install_check`.
- Kết quả TCP kiểm tra tại `output/step2_native_loopback_check`.

Chưa xác nhận camera Pi thật, Linux/Jetson hoặc hiệu năng real-time. Phép thử
loopback dùng port tạm trên localhost và đã dừng bộ nhận thử sau khi hoàn tất;
không chiếm cổng 9876 của người dùng.
