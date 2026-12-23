#include "step2/camera_calibration.hpp"
#include "step2/depth.hpp"
#include "step2/tcp_stream.hpp"
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_runtime_api.h>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <csignal>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
volatile std::sig_atomic_t interrupted = 0;
void interrupt_handler(int) { interrupted = 1; }

void check_cuda(cudaError_t status, const char *operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

class TrtLogger : public nvinfer1::ILogger {
  public:
    void log(Severity severity, const char *message) noexcept override {
        if (severity <= Severity::kWARNING)
            std::cerr << "[TensorRT] " << message << '\n';
    }
};

// Chỉ nạp engine depth đã tạo trên Jetson. Không tạo session ONNX Runtime hoặc chạy YOLO.
class TensorRtDepth {
  public:
    explicit TensorRtDepth(const std::filesystem::path &path) {
        check_cuda(cudaSetDevice(0), "Select GPU 0");
        if (!initLibNvInferPlugins(&logger_, ""))
            throw std::runtime_error("Cannot initialize TRT plugins.");
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file)
            throw std::runtime_error("Cannot open depth engine: " + path.string());
        const auto size = file.tellg();
        if (size <= 0 || size > 1024LL * 1024 * 1024)
            throw std::runtime_error("Invalid engine file size.");
        std::vector<char> bytes(static_cast<std::size_t>(size));
        file.seekg(0);
        if (!file.read(bytes.data(), static_cast<std::streamsize>(bytes.size()))) {
            throw std::runtime_error("Cannot read complete engine file.");
        }
        runtime_.reset(nvinfer1::createInferRuntime(logger_));
        if (!runtime_)
            throw std::runtime_error("Cannot create TensorRT runtime.");
        engine_.reset(runtime_->deserializeCudaEngine(bytes.data(), bytes.size()));
        if (!engine_ || engine_->getNbBindings() != 2 || engine_->hasImplicitBatchDimension()) {
            throw std::runtime_error("Expected a static explicit-batch depth engine with two bindings.");
        }
        input_index_ = engine_->getBindingIndex("image");
        output_index_ = engine_->getBindingIndex("depth_m");
        check_binding(input_index_, true, {1, 3, step2::kDepthInputHeight, step2::kDepthInputWidth});
        check_binding(output_index_, false, {1, 1, step2::kDepthImageHeight, step2::kDepthImageWidth});
        context_.reset(engine_->createExecutionContext());
        if (!context_)
            throw std::runtime_error("Cannot create TensorRT execution context.");
        try {
            check_cuda(cudaStreamCreate(&stream_), "Create CUDA stream");
            check_cuda(cudaMalloc(&bindings_[input_index_], input_bytes_), "Allocate input GPU memory");
            check_cuda(cudaMalloc(&bindings_[output_index_], output_bytes_), "Allocate output GPU memory");
        } catch (...) {
            release_cuda();
            throw;
        }
    }

    ~TensorRtDepth() { release_cuda(); }
    TensorRtDepth(const TensorRtDepth &) = delete;
    TensorRtDepth &operator=(const TensorRtDepth &) = delete;

    cv::Mat run(const std::vector<float> &input) {
        if (input.size() * sizeof(float) != input_bytes_)
            throw std::invalid_argument("Wrong depth tensor size.");
        cv::Mat depth(step2::kDepthImageHeight, step2::kDepthImageWidth, CV_32FC1);
        check_cuda(cudaMemcpyAsync(bindings_[input_index_], input.data(), input_bytes_,
                                   cudaMemcpyHostToDevice, stream_),
                   "Upload depth input");
        if (!context_->enqueueV2(bindings_.data(), stream_, nullptr)) {
            throw std::runtime_error("TensorRT depth inference failed.");
        }
        check_cuda(cudaMemcpyAsync(depth.data, bindings_[output_index_], output_bytes_,
                                   cudaMemcpyDeviceToHost, stream_),
                   "Download depth output");
        // Chờ xong frame này trước khi đọc Mat; không ghép depth cũ với ảnh mới.
        check_cuda(cudaStreamSynchronize(stream_), "Wait for depth GPU result");
        return depth;
    }

  private:
    void check_binding(int index, bool is_input, const std::array<int, 4> &expected) const {
        if (index < 0 || index >= 2 || engine_->bindingIsInput(index) != is_input ||
            engine_->getBindingDataType(index) != nvinfer1::DataType::kFLOAT ||
            engine_->getBindingFormat(index) != nvinfer1::TensorFormat::kLINEAR) {
            throw std::runtime_error("Depth engine requires FP32 linear image/depth_m bindings.");
        }
        const auto shape = engine_->getBindingDimensions(index);
        if (shape.nbDims != 4)
            throw std::runtime_error("Depth engine must have four-dimensional bindings.");
        for (int axis = 0; axis < 4; ++axis) {
            if (shape.d[axis] != expected[axis])
                throw std::runtime_error("Unexpected depth engine dimensions.");
        }
    }

    void release_cuda() noexcept {
        const auto report = [](cudaError_t status) {
            if (status != cudaSuccess)
                std::cerr << "CUDA cleanup: " << cudaGetErrorString(status) << '\n';
        };
        if (stream_)
            report(cudaStreamSynchronize(stream_));
        for (auto &buffer : bindings_) {
            if (buffer)
                report(cudaFree(buffer));
            buffer = nullptr;
        }
        if (stream_)
            report(cudaStreamDestroy(stream_));
        stream_ = nullptr;
    }

    static constexpr std::size_t input_bytes_ =
        3ULL * step2::kDepthInputHeight * step2::kDepthInputWidth * sizeof(float);
    static constexpr std::size_t output_bytes_ =
        1ULL * step2::kDepthImageHeight * step2::kDepthImageWidth * sizeof(float);
    TrtLogger logger_;
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;
    std::array<void *, 2> bindings_{};
    cudaStream_t stream_ = nullptr;
    int input_index_ = -1;
    int output_index_ = -1;
};

struct Options {
    uint16_t port = 9876;
    bool display = true;
    std::filesystem::path engine = "weights/engines/depth_anything_v2_small_fp16.engine";
    std::filesystem::path calibration = "configs/calib_pcam5c_640x480.json";
};

Options parse_options(int argc, char *argv[]) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string flag = argv[index];
        if (flag == "--no-display") {
            options.display = false;
            continue;
        }
        if (index + 1 >= argc)
            throw std::invalid_argument("Missing value for " + flag);
        const std::string value = argv[++index];
        if (flag == "--engine")
            options.engine = value;
        else if (flag == "--calibration")
            options.calibration = value;
        else if (flag == "--port") {
            std::size_t used = 0;
            const int port = std::stoi(value, &used);
            if (used != value.size() || port < 1 || port > 65535)
                throw std::invalid_argument("Invalid port.");
            options.port = static_cast<uint16_t>(port);
        } else
            throw std::invalid_argument("Unknown option: " + flag);
    }
    return options;
}

double milliseconds(std::chrono::steady_clock::duration elapsed) {
    return std::chrono::duration<double, std::milli>(elapsed).count();
}
} // namespace

int main(int argc, char *argv[]) {
    if (argc == 2 && std::string(argv[1]) == "--help") {
        std::cout << "step2_depth_trt_stream [--port 9876] [--engine <depth.engine>]\n"
                     "  [--calibration configs/calib_pcam5c_640x480.json] [--no-display]\n"
                     "Depth only on TensorRT GPU. Same-frame undistorted RGB/depth preview.\n"
                     "Colors: red=near, blue=far, fixed 0..5m; black=invalid. Prediction is unanchored.\n"
                     "Fixed-size preview preserves image aspect ratio. Q/ESC or Ctrl+C to stop.\n";
        return 0;
    }
    try {
        const auto options = parse_options(argc, argv);
        const auto calibration = step2::load_camera_calibration(options.calibration);
        if (calibration.image_size != cv::Size(step2::kDepthImageWidth, step2::kDepthImageHeight)) {
            throw std::runtime_error("Depth engine requires 640x480 calibration and camera frames.");
        }
        TensorRtDepth model(options.engine);
        std::cout << "Depth only | TensorRT GPU 0 | " << options.engine.string()
                  << "\nUndistortion: " << options.calibration.string() << " | status=" << calibration.status
                  << "\nDepth: predicted meters, unanchored; FP16 accuracy not yet validated.\n";
        std::signal(SIGINT, interrupt_handler);
        std::signal(SIGTERM, interrupt_handler);
        const std::string window = "Depth Anything - TensorRT GPU - Q to quit";
        if (options.display) {
            cv::namedWindow(window, cv::WINDOW_AUTOSIZE);
            cv::Mat waiting(480, 1280, CV_8UC3, cv::Scalar(20, 20, 20));
            cv::putText(waiting, "Waiting for Raspberry Pi...", {15, 40}, cv::FONT_HERSHEY_SIMPLEX, 0.7,
                        cv::Scalar(0, 255, 255), 1);
            cv::imshow(window, waiting);
        }
        step2::TcpFrameReceiver receiver(options.port);
        auto stats_at = std::chrono::steady_clock::now();
        uint64_t previous_received = 0;
        unsigned processed = 0;
        while (!interrupted) {
            if (options.display) {
                const int key = cv::waitKey(1) & 0xff;
                const double visible = cv::getWindowProperty(window, cv::WND_PROP_VISIBLE);
                // GTK OpenCV 4.2 có thể trả -1 khi không hỗ trợ kiểm tra độ hiển thị.
                if (key == 'q' || key == 'Q' || key == 27 || visible == 0.0)
                    break;
            }
            auto packet = receiver.take_latest();
            if (!packet) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                continue;
            }
            const auto start = std::chrono::steady_clock::now();
            const auto raw = cv::imdecode(packet->jpeg, cv::IMREAD_COLOR);
            if (raw.empty() || raw.size() != calibration.image_size ||
                packet->header.width != static_cast<uint32_t>(raw.cols) ||
                packet->header.height != static_cast<uint32_t>(raw.rows)) {
                std::cerr << "Skipping invalid JPEG/dimensions, frame " << packet->header.frame_id << '\n';
                continue;
            }
            const auto image = calibration.undistort(raw);
            const auto input = step2::prepare_depth_input(image);
            const auto ready = std::chrono::steady_clock::now();
            const auto depth = model.run(input);
            const auto inferred = std::chrono::steady_clock::now();
            unsigned invalid = 0;
            float minimum = step2::kDepthMaxMeters;
            float maximum = 0;
            for (int row = 0; row < depth.rows; ++row) {
                const auto *values = depth.ptr<float>(row);
                for (int col = 0; col < depth.cols; ++col) {
                    const float value = values[col];
                    if (!std::isfinite(value) || value <= 0 || value > step2::kDepthMaxMeters)
                        ++invalid;
                    else {
                        minimum = std::min(minimum, value);
                        maximum = std::max(maximum, value);
                    }
                }
            }
            if (invalid == static_cast<unsigned>(depth.total())) {
                throw std::runtime_error("GPU output has no valid depth in (0,20]m. Check FP16 accuracy; do "
                                         "not use this engine for geometry.");
            }
            auto colored = step2::colorize_depth(depth);
            if (options.display) {
                cv::Mat preview;
                cv::hconcat(image, colored, preview);
                std::ostringstream label;
                label << "Frame " << packet->header.frame_id << " | TRT+copy: " << std::fixed
                      << std::setprecision(1) << milliseconds(inferred - ready) << " ms";
                cv::putText(preview, label.str(), {10, 24}, cv::FONT_HERSHEY_SIMPLEX, 0.5,
                            cv::Scalar(0, 255, 255), 1);
                cv::putText(preview, "DEPTH: unanchored | red: near, blue: >=5m | black: invalid", {650, 24},
                            cv::FONT_HERSHEY_SIMPLEX, 0.42, cv::Scalar::all(255), 1);
                cv::imshow(window, preview);
            }
            ++processed;
            const auto now = std::chrono::steady_clock::now();
            const double elapsed = std::chrono::duration<double>(now - stats_at).count();
            if (elapsed >= 1) {
                const auto received = receiver.received();
                std::cout << std::fixed << std::setprecision(2)
                          << "Receive FPS: " << (received - previous_received) / elapsed
                          << " | depth FPS: " << processed / elapsed
                          << " | preprocess: " << milliseconds(ready - start) << " ms"
                          << " | TRT+copy: " << milliseconds(inferred - ready) << " ms"
                          << " | receive-to-result: " << milliseconds(inferred - packet->received_at) << " ms"
                          << " | depth range: " << minimum << ".." << maximum << " m"
                          << " | invalid pixels: " << invalid << " | overwritten: " << receiver.overwritten()
                          << '\n';
                previous_received = received;
                processed = 0;
                stats_at = now;
            }
        }
        if (options.display)
            cv::destroyAllWindows();
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "Depth TensorRT stream failed: " << error.what() << '\n';
        return 1;
    }
}
