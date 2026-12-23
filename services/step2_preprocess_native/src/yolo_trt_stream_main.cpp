#include "step2/camera_calibration.hpp"
#include "step2/postprocess.hpp"
#include "step2/result_io.hpp"
#include "step2/tcp_stream.hpp"
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_runtime_api.h>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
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

// Dùng đúng engine YOLO26s-seg, không nạp depth hoặc session ONNX Runtime.
class TensorRtYolo {
  public:
    explicit TensorRtYolo(const std::filesystem::path &path) {
        check_cuda(cudaSetDevice(0), "Select GPU 0");
        if (!initLibNvInferPlugins(&logger_, ""))
            throw std::runtime_error("Cannot initialize TRT plugins.");
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file)
            throw std::runtime_error("Cannot open YOLO engine: " + path.string());
        const auto size = file.tellg();
        if (size <= 0 || size > 1024LL * 1024 * 1024)
            throw std::runtime_error("Invalid engine file size.");
        std::vector<char> bytes(static_cast<std::size_t>(size));
        file.seekg(0);
        if (!file.read(bytes.data(), static_cast<std::streamsize>(bytes.size()))) {
            throw std::runtime_error("Cannot read complete YOLO engine file.");
        }
        runtime_.reset(nvinfer1::createInferRuntime(logger_));
        if (!runtime_)
            throw std::runtime_error("Cannot create TensorRT runtime.");
        engine_.reset(runtime_->deserializeCudaEngine(bytes.data(), bytes.size()));
        if (!engine_ || engine_->getNbBindings() != 3 || engine_->hasImplicitBatchDimension()) {
            throw std::runtime_error("Expected static explicit-batch YOLO engine with three bindings.");
        }
        indices_ = {engine_->getBindingIndex("images"), engine_->getBindingIndex("output0"),
                    engine_->getBindingIndex("output1")};
        check_binding(indices_[0], true, {1, 3, step2::kHeight, step2::kWidth});
        check_binding(indices_[1], false, {1, 300, 38});
        check_binding(indices_[2], false, {1, 32, 120, 160});
        context_.reset(engine_->createExecutionContext());
        if (!context_)
            throw std::runtime_error("Cannot create TensorRT execution context.");
        try {
            check_cuda(cudaStreamCreate(&stream_), "Create CUDA stream");
            for (std::size_t index = 0; index < indices_.size(); ++index) {
                check_cuda(cudaMalloc(&bindings_[indices_[index]], element_counts_[index] * sizeof(float)),
                           "Allocate YOLO GPU memory");
            }
        } catch (...) {
            release_cuda();
            throw;
        }
    }

    ~TensorRtYolo() { release_cuda(); }
    TensorRtYolo(const TensorRtYolo &) = delete;
    TensorRtYolo &operator=(const TensorRtYolo &) = delete;

    void run(const std::vector<float> &input) {
        if (input.size() != element_counts_[0])
            throw std::invalid_argument("Wrong YOLO tensor size.");
        check_cuda(cudaMemcpyAsync(bindings_[indices_[0]], input.data(), input.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, stream_),
                   "Upload YOLO input");
        if (!context_->enqueueV2(bindings_.data(), stream_, nullptr)) {
            throw std::runtime_error("TensorRT YOLO inference failed.");
        }
        check_cuda(cudaMemcpyAsync(predictions_.data(), bindings_[indices_[1]],
                                   predictions_.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_),
                   "Download YOLO predictions");
        check_cuda(cudaMemcpyAsync(prototypes_.data(), bindings_[indices_[2]],
                                   prototypes_.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_),
                   "Download YOLO prototypes");
        // Chỉ đọc hai đầu ra khi GPU xử lý xong cùng frame đang xét.
        check_cuda(cudaStreamSynchronize(stream_), "Wait for YOLO GPU result");
    }

    const float *predictions() const { return predictions_.data(); }
    const float *prototypes() const { return prototypes_.data(); }

  private:
    void check_binding(int index, bool is_input, const std::vector<int> &expected) const {
        if (index < 0 || index >= 3 || engine_->bindingIsInput(index) != is_input ||
            engine_->getBindingDataType(index) != nvinfer1::DataType::kFLOAT ||
            engine_->getBindingFormat(index) != nvinfer1::TensorFormat::kLINEAR) {
            throw std::runtime_error("YOLO engine requires FP32 linear images/output0/output1 bindings.");
        }
        const auto shape = engine_->getBindingDimensions(index);
        if (shape.nbDims != static_cast<int>(expected.size()))
            throw std::runtime_error("Wrong binding rank.");
        for (int axis = 0; axis < shape.nbDims; ++axis) {
            if (shape.d[axis] != expected[axis])
                throw std::runtime_error("Unexpected YOLO engine dimensions.");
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

    static constexpr std::array<std::size_t, 3> element_counts_{3ULL * step2::kHeight * step2::kWidth,
                                                                300 * 38, 32 * 120 * 160};
    TrtLogger logger_;
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;
    std::array<int, 3> indices_{};
    std::array<void *, 3> bindings_{};
    cudaStream_t stream_ = nullptr;
    std::vector<float> predictions_ = std::vector<float>(element_counts_[1]);
    std::vector<float> prototypes_ = std::vector<float>(element_counts_[2]);
};

struct Options {
    uint16_t port = 9876;
    float confidence = 0.25F;
    bool display = true;
    std::filesystem::path engine = "weights/engines/yolo26s_seg_fp16.engine";
    std::filesystem::path calibration = "configs/calib_pcam5c_640x480.json";
    std::filesystem::path labels;
};

Options parse_options(int argc, char *argv[]) {
    Options options;
    options.labels = std::filesystem::path(argv[0]).parent_path() / "coco80.txt";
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
        else if (flag == "--labels")
            options.labels = value;
        else if (flag == "--conf") {
            std::size_t used = 0;
            const float confidence = std::stof(value, &used);
            if (used != value.size() || !std::isfinite(confidence) || confidence < 0 || confidence > 1) {
                throw std::invalid_argument("Confidence must be in [0,1].");
            }
            options.confidence = confidence;
        } else if (flag == "--port") {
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
        std::cout
            << "step2_yolo_trt_stream [--port 9876] [--engine <yolo.engine>] [--conf 0.25]\n"
               "  [--calibration configs/calib_pcam5c_640x480.json] [--labels coco80.txt] [--no-display]\n"
               "YOLO26s-seg on TensorRT GPU, then masks and bottom candidates on CPU. No depth model.\n"
               "Blue: bottom boundary; cyan: candidates; red: rejected by mask checks.\n"
               "All contacts remain UNVERIFIED. Q/ESC or Ctrl+C to stop. No files saved.\n";
        return 0;
    }
    try {
        const auto options = parse_options(argc, argv);
        const auto calibration = step2::load_camera_calibration(options.calibration);
        if (calibration.image_size != cv::Size(step2::kWidth, step2::kHeight)) {
            throw std::runtime_error("This viewer requires 640x480 camera frames/calibration.");
        }
        const auto labels = step2::load_labels(options.labels);
        TensorRtYolo model(options.engine);
        std::cout << "YOLO only | TensorRT GPU 0 | " << options.engine.string()
                  << "\nUndistortion: " << options.calibration.string() << " | status=" << calibration.status
                  << "\nMask/bottom candidates on CPU; contact remains UNVERIFIED. No depth model.\n"
                  << "Timing: interval averages, including GUI event handling and packet waits.\n";
        std::signal(SIGINT, interrupt_handler);
        std::signal(SIGTERM, interrupt_handler);
        const std::string window = "YOLO26s-seg - TensorRT GPU - bottom candidates";
        if (options.display) {
            // Dùng cùng chế độ cửa sổ với bộ xem TCP gốc đã chạy mượt trên Jetson.
            cv::namedWindow(window, cv::WINDOW_NORMAL | cv::WINDOW_KEEPRATIO);
            cv::Mat waiting(step2::kHeight, step2::kWidth, CV_8UC3, cv::Scalar(20, 20, 20));
            cv::putText(waiting, "Waiting for Raspberry Pi...", {15, 40}, cv::FONT_HERSHEY_SIMPLEX, 0.7,
                        cv::Scalar(0, 255, 255), 1);
            cv::imshow(window, waiting);
            cv::resizeWindow(window, step2::kWidth, step2::kHeight);
        }
        step2::TcpFrameReceiver receiver(options.port);
        auto stats_at = std::chrono::steady_clock::now();
        uint64_t previous_received = 0;
        unsigned processed = 0;
        double gui_ms = 0;
        double packet_wait_ms = 0;
        double prepare_ms = 0;
        double trt_ms = 0;
        double masks_ms = 0;
        double render_ms = 0;
        double age_ms = 0;
        while (!interrupted) {
            const auto loop_start = std::chrono::steady_clock::now();
            if (options.display) {
                const int key = cv::waitKey(10) & 0xff;
                const double visible = cv::getWindowProperty(window, cv::WND_PROP_VISIBLE);
                // GTK OpenCV 4.2 trả -1 khi không hỗ trợ thuộc tính; chỉ 0 là đã đóng.
                if (key == 'q' || key == 'Q' || key == 27 || visible == 0.0)
                    break;
            }
            const auto events_done = std::chrono::steady_clock::now();
            gui_ms += milliseconds(events_done - loop_start);
            auto packet = receiver.take_latest();
            if (!packet) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                packet_wait_ms += milliseconds(std::chrono::steady_clock::now() - events_done);
                continue;
            }
            const auto start = std::chrono::steady_clock::now();
            packet_wait_ms += milliseconds(start - events_done);
            const auto raw = cv::imdecode(packet->jpeg, cv::IMREAD_COLOR);
            if (raw.empty() || raw.size() != calibration.image_size ||
                packet->header.width != static_cast<uint32_t>(raw.cols) ||
                packet->header.height != static_cast<uint32_t>(raw.rows)) {
                std::cerr << "Skipping invalid JPEG/dimensions, frame " << packet->header.frame_id << '\n';
                continue;
            }
            const auto image = calibration.undistort(raw);
            const auto prepared = step2::prepare_image(image);
            const auto ready = std::chrono::steady_clock::now();
            model.run(prepared.tensor);
            const auto inferred = std::chrono::steady_clock::now();
            // Dùng lại đúng khôi phục mask, Q0.95 và kiểm tra mask của luồng laptop.
            const auto detections = step2::decode_detections(model.predictions(), model.prototypes(),
                                                             prepared, labels, options.confidence);
            const auto decoded = std::chrono::steady_clock::now();
            if (options.display) {
                auto preview = step2::draw_detections(image, detections);
                std::ostringstream label;
                label << "GPU YOLO | Frame " << packet->header.frame_id << " | Objects: " << detections.size()
                      << " | TRT+copy: " << std::fixed << std::setprecision(1)
                      << milliseconds(inferred - ready) << " ms";
                cv::putText(preview, label.str(), {10, 20}, cv::FONT_HERSHEY_SIMPLEX, 0.43,
                            cv::Scalar(0, 255, 255), 1);
                cv::putText(preview, "Blue: boundary | Cyan: candidates | Contact UNVERIFIED", {10, 40},
                            cv::FONT_HERSHEY_SIMPLEX, 0.43, cv::Scalar::all(255), 1);
                cv::imshow(window, preview);
            }
            ++processed;
            const auto now = std::chrono::steady_clock::now();
            prepare_ms += milliseconds(ready - start);
            trt_ms += milliseconds(inferred - ready);
            masks_ms += milliseconds(decoded - inferred);
            render_ms += milliseconds(now - decoded);
            age_ms += milliseconds(decoded - packet->received_at);
            const double elapsed = std::chrono::duration<double>(now - stats_at).count();
            if (elapsed >= 1) {
                const auto received = receiver.received();
                std::cout << std::fixed << std::setprecision(2)
                          << "Receive FPS: " << (received - previous_received) / elapsed
                          << " | YOLO pipeline FPS: " << processed / elapsed
                          << " | mean cycle: " << elapsed * 1000 / processed << " ms"
                          << " | GUI events/frame: " << gui_ms / processed << " ms"
                          << " | packet wait/frame: " << packet_wait_ms / processed << " ms"
                          << " | mean prepare: " << prepare_ms / processed << " ms"
                          << " | mean TRT+copy: " << trt_ms / processed << " ms"
                          << " | mean masks+bottom: " << masks_ms / processed << " ms"
                          << " | mean render: " << render_ms / processed << " ms"
                          << " | mean receive-to-result: " << age_ms / processed << " ms"
                          << " | frame_id: " << packet->header.frame_id << " | objects: " << detections.size()
                          << " | overwritten: " << receiver.overwritten() << '\n';
                previous_received = received;
                processed = 0;
                gui_ms = packet_wait_ms = prepare_ms = trt_ms = masks_ms = render_ms = age_ms = 0;
                stats_at = now;
            }
        }
        if (options.display)
            cv::destroyAllWindows();
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "YOLO TensorRT stream failed: " << error.what() << '\n';
        return 1;
    }
}
