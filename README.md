# Monocular Spatial Vision — Motion Stereo trên Jetson

Hệ thống ước lượng chiều sâu theo mét từ hai ảnh camera đơn (Pcam 5C, `640×480` đã khử méo) kết hợp **Motion Stereo** (`SuperPoint + LightGlue` / `XFeat + MNN` + hình học C++) và **Depth Anything V2 Metric Small** (TensorRT FP16).

## Cấu trúc chính

```text
motion-stereo-jetson/
├── main.py                      # Điểm chạy duy nhất (--pair hoặc --benchmark)
├── config.json                  # Toàn bộ thông số chỉnh tay (ngưỡng H/E, matcher, engine...)
├── pipeline/
│   ├── common.py                # Đọc config, load cặp ảnh, tính khoảng cách kiểm chứng
│   ├── step1_features.py        # Bước 1: Tìm & ghép điểm (SuperPoint+LightGlue / XFeat+MNN)
│   ├── step2_geometry.py        # Bước 2: Homography + Essential RANSAC + tam giác hóa (C++ .so)
│   ├── step3_depth_trt.py       # Bước 3: Suy luận Depth Anything V2 qua TensorRT FP16
│   ├── step4_scale_refine.py    # Bước 4: Kiểm tra nội bộ & hiệu chỉnh theo vùng (C++ .so)
│   └── step5_output.py          # Bước 5: Lưu depth .npy và báo cáo JSON/CSV
├── motion_stereo/               # Dữ liệu captures, models, mã nguồn C++ lõi, third_party
├── weights/                     # TensorRT engines & ONNX (tải từ GitHub Releases)
├── benchmarks/                  # Số liệu đo đạc đối chứng
└── docs/                        # Tài liệu chi tiết & báo cáo kiểm chứng
```

## 1. Tải code và gói weights

```bash
git clone <URL_REPO_CUA_BAN>
cd motion-stereo-jetson
```

Tải file `jetson_weights_bundle.tar.gz` từ mục **Releases** của repo GitHub, đặt vào thư mục repo rồi giải nén:

```bash
tar -xzf jetson_weights_bundle.tar.gz
rm -f jetson_weights_bundle.tar.gz
```

## 2. Cài môi trường Python & build thư viện C++ (chỉ làm 1 lần)

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r motion_stereo/configs/jetson_python38_requirements.txt
.venv/bin/python -m pip install --no-deps -e motion_stereo/third_party/LightGlue

cmake -S motion_stereo/native/runtime_benchmark -B build/jetson_motion_runtime -DCMAKE_BUILD_TYPE=Release
cmake --build build/jetson_motion_runtime -j2
```

*(Nếu chạy trên máy khác Jetson Xavier / khác phiên bản TensorRT, build lại engine FP16 từ file ONNX đi kèm:)*
```bash
mkdir -p weights/engines
/usr/src/tensorrt/bin/trtexec \
  --onnx=weights/depth_anything_v2_metric_hypersim_vits_trt84.onnx \
  --saveEngine=weights/engines/depth_anything_xavier_fp16.engine \
  --fp16
```

## 3. Chạy thử

- Chạy **1 cặp ảnh** theo `config.json`:
```bash
.venv/bin/python main.py
```
- Chạy **1 cặp ảnh tùy chọn**:
```bash
.venv/bin/python main.py --ref undistorted_0003.png --cur undistorted_0001.png --baseline-m 0.10
```
- Chạy **benchmark 16 cặp** (2 warmup + 16 đo):
```bash
.venv/bin/python main.py --benchmark
```

## 4. Chỉnh thông số không cần compile lại

Mọi thông số chính nằm trong `config.json`:
- `features.matcher`: `"superpoint-lightglue"` hoặc `"xfeat-mnn"`
- `geometry.homography_essential_px`: mặc định `1.35` (có thể thử nhanh bằng `--he-px 1.5`)
- `geometry.max_reprojection_px`: mặc định `1.5`
- `correction.use_regional`: `true` (hiệu chỉnh theo vùng) hoặc `false` (chỉ hệ số chung toàn ảnh)
