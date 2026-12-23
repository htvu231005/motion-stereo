#include "step2/result_io.hpp"
#include "step2/camera_calibration.hpp"
#include "step2/depth.hpp"
#include "step2/horizon.hpp"
#include "step2/tcp_stream.hpp"
#include "step2/yolo.hpp"
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <csignal>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace {
volatile std::sig_atomic_t interrupted = 0;
void interrupt_handler(int) { interrupted = 1; }
constexpr double kCameraPitchDownDeg = 15.0;
struct Options {
    uint16_t port = 9876;
    float confidence = 0.25F;
    bool display = true;
    bool save = false;
    std::filesystem::path model = "yolo26s-seg.onnx";
    std::filesystem::path depth_model = "weights/depth_anything_v2_metric_hypersim_vits_640x480.onnx";
    std::filesystem::path output;
    std::filesystem::path labels;
    std::filesystem::path calibration = "configs/calib_pcam5c_640x480.json";
};

Options parse_options(int argc, char* argv[]) {
    Options options;
    options.labels = std::filesystem::path(argv[0]).parent_path() / "coco80.txt";
    for (int index = 1; index < argc; ++index) {
        const std::string flag = argv[index];
        if (flag == "--no-display") { options.display = false; continue; }
        if (index + 1 >= argc) throw std::invalid_argument("Missing value for " + flag);
        const std::string value = argv[++index];
        if (flag == "--model") options.model = value;
        else if (flag == "--depth-model") options.depth_model = value;
        else if (flag == "--calibration") {
            if (value.empty()) throw std::invalid_argument("Calibration path cannot be empty.");
            options.calibration = value;
        }
        else if (flag == "--output" || flag == "--save") {
            options.output = value;
            options.save = true;
        }
        else if (flag == "--labels") options.labels = value;
        else if (flag == "--port") {
            std::size_t used = 0;
            const int port = std::stoi(value, &used);
            if (used != value.size() || port < 1 || port > 65535) {
                throw std::invalid_argument("Port must be an integer in [1,65535].");
            }
            options.port = static_cast<uint16_t>(port);
        } else if (flag == "--conf") {
            std::size_t used = 0;
            options.confidence = std::stof(value, &used);
            if (used != value.size() || !std::isfinite(options.confidence) ||
                options.confidence < 0 || options.confidence > 1) {
                throw std::invalid_argument("Confidence must be in [0,1].");
            }
        } else throw std::invalid_argument("Unknown option: " + flag);
    }
    return options;
}

double milliseconds(std::chrono::steady_clock::duration duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
}

// Chỉ thay đổi ảnh dùng để hiển thị. Mask, tọa độ và ảnh lưu vẫn ở kích thước gốc.
cv::Size show_preview(const std::string& window, const cv::Mat& preview) {
    const auto viewport = cv::getWindowImageRect(window).size();
    if (viewport.width <= 0 || viewport.height <= 0) return {};

    // Một hệ số chung cho cả hai chiều: ảnh không bị kéo ngang/dọc khi phóng cửa sổ.
    const double scale = std::min(static_cast<double>(viewport.width) / preview.cols,
                                  static_cast<double>(viewport.height) / preview.rows);
    const cv::Size fitted_size(std::max(1, cvRound(preview.cols * scale)),
                               std::max(1, cvRound(preview.rows * scale)));
    const cv::Rect image_area((viewport.width - fitted_size.width) / 2,
                              (viewport.height - fitted_size.height) / 2,
                              fitted_size.width, fitted_size.height);
    cv::Mat canvas(viewport, preview.type(), cv::Scalar::all(0));
    cv::Mat fitted;
    cv::resize(preview, fitted, fitted_size, 0, 0,
               scale < 1 ? cv::INTER_AREA : cv::INTER_LINEAR);
    fitted.copyTo(canvas(image_area));
    cv::imshow(window, canvas);
    return viewport;
}

struct FrameTiming {
    double decode_ms;
    double undistort_ms;
    double preprocess_ms;
    double inference_ms;
    double postprocess_ms;
    double depth_preprocess_ms;
    double depth_inference_ms;
    double depth_total_ms;
    double receive_to_result_ms;
};

void save_frame(const std::filesystem::path& directory, const step2::FramePacket& packet,
                const std::vector<step2::Detection>& detections, const cv::Mat& preview,
                const FrameTiming& timing, const Options& options,
                const cv::Mat& corrected_image, const step2::CameraCalibration& calibration,
                const cv::Vec3d& horizon, bool horizon_visible,
                const cv::Mat& depth_m, const cv::Mat& depth_preview) {
    if (!std::filesystem::create_directory(directory)) {
        throw std::runtime_error("Result frame directory already exists: " + directory.string());
    }
    // Save the exact received JPEG, without recompression or a second rotation.
    std::ofstream source;
    source.exceptions(std::ios::failbit | std::ios::badbit);
    source.open(directory / "source.jpg", std::ios::binary);
    source.write(reinterpret_cast<const char*>(packet.jpeg.data()),
                 static_cast<std::streamsize>(packet.jpeg.size()));
    source.close();
    // Đây là ảnh tham chiếu của mask, bbox và điểm đáy; giữ ảnh sạch, không HUD.
    if (!cv::imwrite((directory / "undistorted.png").string(), corrected_image)) {
        throw std::runtime_error("Cannot save undistorted reference image.");
    }
    step2::save_detections(detections, directory);
    if (!cv::imwrite((directory / "segmentation.jpg").string(), preview)) {
        throw std::runtime_error("Cannot save stream preview.");
    }
    // Lưu số mét dạng float32 riêng với ảnh màu, giữ đúng frame của YOLO/mask.
    cv::FileStorage depth_file((directory / "depth_m.yml.gz").string(), cv::FileStorage::WRITE);
    if (!depth_file.isOpened()) throw std::runtime_error("Cannot save metric depth map.");
    depth_file << "units" << "meters" << "status" << "network_prediction_unanchored"
               << "frame_id" << std::to_string(packet.header.frame_id)
               << "timestamp_ns" << std::to_string(packet.header.timestamp_ns)
               << "depth_m" << depth_m;
    depth_file.release();
    if (!cv::imwrite((directory / "depth_preview.png").string(), depth_preview)) {
        throw std::runtime_error("Cannot save depth preview.");
    }
    // Write the manifest last. Consumers should only read completed manifests.
    cv::FileStorage manifest((directory / "segmentation.pending.json").string(),
                             cv::FileStorage::WRITE | cv::FileStorage::FORMAT_JSON);
    if (!manifest.isOpened()) throw std::runtime_error("Cannot save stream manifest.");
    manifest << "image" << "undistorted.png" << "raw_image" << "source.jpg" << "model" << options.model.string()
             << "provider" << "CPUExecutionProvider" << "coordinate_frame" << "undistorted_image_pixels"
             << "undistorted" << 1 << "image_size_wh" << "["
             << static_cast<int>(packet.header.width) << static_cast<int>(packet.header.height) << "]"
             << "confidence_threshold" << options.confidence;
    manifest << "depth" << "{" << "model" << options.depth_model.string()
             << "map" << "depth_m.yml.gz" << "matrix_key" << "depth_m"
             << "preview" << "depth_preview.png" << "dtype" << "float32" << "units" << "meters"
             << "status" << "network_prediction_unanchored"
             << "coordinate_frame" << "undistorted_image_pixels"
             << "input_shape_nchw" << "[" << 1 << 3 << step2::kDepthInputHeight << step2::kDepthInputWidth << "]"
             << "output_size_wh" << "[" << depth_m.cols << depth_m.rows << "]"
             << "display_range_m" << "[" << 0 << step2::kDepthDisplayMaxMeters << "]" << "}";
    manifest << "calibration" << "{" << "file" << options.calibration.string()
             << "status" << calibration.status << "camera_matrix" << calibration.camera_matrix
             << "source_distortion_coefficients" << calibration.distortion
             << "output_distortion_coefficients" << "[" << 0.0 << 0.0 << 0.0 << 0.0 << 0.0 << "]"
             << "crop_applied" << 0 << "}";
    manifest << "horizon" << "{" << "line_abc" << "[" << horizon[0] << horizon[1] << horizon[2] << "]"
             << "visible" << static_cast<int>(horizon_visible) << "pitch_down_deg" << kCameraPitchDownDeg
             << "pitch_source" << "fixed_mount_assumption" << "roll_deg" << packet.header.roll_deg
             << "roll_source" << "same_packet_mpu_assumed_camera_axes"
             << "pose_validity" << "not_transmitted" << "status" << "estimated" << "}";
    // String form preserves all uint64 timestamp/sequence bits in JSON readers.
    manifest << "frame" << "{" << "sequence" << std::to_string(packet.sequence)
             << "frame_id" << std::to_string(packet.header.frame_id)
             << "timestamp_ns" << std::to_string(packet.header.timestamp_ns)
             << "timestamp_clock" << "pi_CLOCK_REALTIME"
             << "pitch_deg" << packet.header.pitch_deg << "roll_deg" << packet.header.roll_deg << "}";
    manifest << "timing_ms" << "{" << "decode" << timing.decode_ms
             << "undistort" << timing.undistort_ms
             << "preprocess" << timing.preprocess_ms << "inference" << timing.inference_ms
             << "postprocess" << timing.postprocess_ms
             << "depth_preprocess" << timing.depth_preprocess_ms
             << "depth_inference" << timing.depth_inference_ms
             << "depth_total" << timing.depth_total_ms
             << "receive_to_result" << timing.receive_to_result_ms << "}"
             << "timing_note" << "Local receive-to-YOLO-and-depth-completion including undistortion; excludes network transfer, render and save. Not camera end-to-end latency.";
    step2::write_detections(manifest, detections);
    manifest.release();
    std::filesystem::rename(directory / "segmentation.pending.json", directory / "segmentation.json");
}
}  // namespace

int main(int argc, char* argv[]) {
    if (argc == 2 && std::string(argv[1]) == "--help") {
        std::cout << "step2_stream [--port 9876] [--model yolo26s-seg.onnx] [--conf 0.25]\n"
                     "             [--output <dir>] [--labels coco80.txt] [--no-display]\n"
                     "             [--calibration configs/calib_pcam5c_640x480.json]\n"
                     "             [--depth-model weights/depth_anything_v2_metric_hypersim_vits_640x480.onnx]\n"
                     "YOLO and metric depth use the same undistorted 640x480 frame (CPU, sequential).\n"
                     "Preview: YOLO on the left, predicted depth on the right; depth is not geometrically anchored.\n"
                     "Magenta horizon: fixed 15 deg downward pitch + roll from the same frame packet.\n"
                     "By default, file saving is disabled (live screen display only).\n"
                     "Use --output <dir> or --save <dir> if you wish to record frames to disk.\n"
                     "Press q/ESC in the window or Ctrl+C to stop.\n";
        return 0;
    }
    try {
        const auto options = parse_options(argc, argv);
        const auto calibration = step2::load_camera_calibration(options.calibration);
        if (calibration.image_size != cv::Size(step2::kDepthImageWidth, step2::kDepthImageHeight)) {
            throw std::invalid_argument("The current depth export requires 640x480 calibration and frames.");
        }
        std::cout << "Undistortion enabled: " << options.calibration.string()
                  << " | " << calibration.image_size.width << 'x' << calibration.image_size.height
                  << " | status=" << calibration.status << " | unchanged K, no crop.\n";
        const auto labels = step2::load_labels(options.labels);
        step2::YoloSegmenter model(options.model);
        step2::DepthEstimator depth_model(options.depth_model);
        std::cout << "Metric depth enabled: " << options.depth_model.string()
                  << " | CPU | float32 meters, unanchored prediction.\n";
        std::filesystem::path run_directory;
        if (options.save) {
            std::filesystem::create_directories(options.output);
            const auto run_id = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();
            run_directory = options.output / ("run_" + std::to_string(run_id));
            if (!std::filesystem::create_directory(run_directory)) {
                throw std::runtime_error("Cannot create unique stream run directory.");
            }
            std::cout << "Saving results to: " << run_directory.string() << "\n";
        } else {
            std::cout << "Live stream mode (saving to disk disabled). Displaying results in real time.\n";
        }
        std::signal(SIGINT, interrupt_handler);
        std::signal(SIGTERM, interrupt_handler);
        const std::string window = "Step 2 - Raspberry Pi TCP + YOLO26 + metric depth";
        cv::Mat displayed_preview;
        cv::Size displayed_viewport;
        if (options.display) {
            // Canvas tự giữ tỷ lệ ảnh; không phụ thuộc hỗ trợ KEEPRATIO của backend.
            cv::namedWindow(window, cv::WINDOW_NORMAL | cv::WINDOW_FREERATIO);
            const cv::Size preview_size(calibration.image_size.width * 2, calibration.image_size.height);
            displayed_preview = cv::Mat(preview_size, CV_8UC3, cv::Scalar(20, 20, 20));
            cv::putText(displayed_preview, "Waiting for Raspberry Pi... q to quit", {15, 40},
                        cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 0), 1);
            cv::imshow(window, displayed_preview);
            cv::resizeWindow(window, preview_size.width, preview_size.height);
        }
        step2::TcpFrameReceiver receiver(options.port);
        auto stats_at = std::chrono::steady_clock::now();
        uint64_t previous_received = 0;
        uint64_t processed = 0;
        while (!interrupted) {
            if (options.display) {
                const int key = cv::waitKey(1) & 0xff;
                // OpenCV 4.2 GTK trả -1 khi không hỗ trợ thuộc tính này; không coi đó là đã đóng.
                const double window_visible = cv::getWindowProperty(window, cv::WND_PROP_VISIBLE);
                if (key == 'q' || key == 27 || window_visible == 0.0) break;
                // Vẽ lại cả khi chưa có frame mới, để kéo cửa sổ không làm méo ảnh cũ.
                if (cv::getWindowImageRect(window).size() != displayed_viewport) {
                    displayed_viewport = show_preview(window, displayed_preview);
                }
            }
            auto packet = receiver.take_latest();
            if (!packet) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                continue;
            }
            const auto start = std::chrono::steady_clock::now();
            const auto raw_image = cv::imdecode(packet->jpeg, cv::IMREAD_COLOR);
            if (raw_image.empty() || raw_image.cols != static_cast<int>(packet->header.width) ||
                raw_image.rows != static_cast<int>(packet->header.height)) {
                std::cerr << "Skipping invalid JPEG/dimension mismatch, frame " << packet->header.frame_id << '\n';
                continue;
            }
            const auto decoded = std::chrono::steady_clock::now();
            const auto image = calibration.undistort(raw_image);
            const auto corrected = std::chrono::steady_clock::now();
            auto prepared = step2::prepare_image(image);
            const auto preprocessed = std::chrono::steady_clock::now();
            const auto detections = model.run(prepared, labels, options.confidence);
            const auto inferred = std::chrono::steady_clock::now();
            // Cùng một ảnh và packet; không tái dùng depth của frame trước để ghép mask mới.
            const auto depth_m = depth_model.run(image);
            const auto depth_done = std::chrono::steady_clock::now();
            const FrameTiming timing{milliseconds(decoded - start), milliseconds(corrected - decoded),
                milliseconds(preprocessed - corrected),
                model.inference_ms(), model.postprocess_ms(), depth_model.preprocess_ms(),
                depth_model.inference_ms(), milliseconds(depth_done - inferred),
                milliseconds(depth_done - packet->received_at)};
            auto depth_preview = step2::colorize_depth(depth_m);
            std::ostringstream depth_label;
            depth_label << "Depth prediction | Frame " << packet->header.frame_id
                        << " | net: " << std::fixed << std::setprecision(1) << timing.depth_inference_ms << " ms";
            cv::putText(depth_preview, depth_label.str(), {10, 24}, cv::FONT_HERSHEY_SIMPLEX,
                        0.5, cv::Scalar::all(255), 1, cv::LINE_AA);
            cv::putText(depth_preview, "Unanchored | meters | color: 0..5 m (far clipped)", {10, 48},
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar::all(255), 1, cv::LINE_AA);
            auto preview = step2::draw_detections(image, detections);
            // Dùng K của ảnh đã khử méo và roll cùng frame; pitch MPU không được
            // cộng vào góc chúc cố định. Chưa dùng đường này để loại/chấp nhận neo.
            const auto horizon = step2::calculate_horizon_line(
                calibration.camera_matrix, kCameraPitchDownDeg, packet->header.roll_deg);
            const bool horizon_visible = step2::draw_horizon(preview, horizon);
            std::ostringstream horizon_label;
            horizon_label << "Horizon est. | pitch down: 15 | roll: " << std::fixed
                          << std::setprecision(1) << packet->header.roll_deg
                          << (horizon_visible ? " deg" : " deg | outside image");
            cv::putText(preview, horizon_label.str(), {10, 48}, cv::FONT_HERSHEY_SIMPLEX,
                        0.5, cv::Scalar(255, 0, 255), 1, cv::LINE_AA);
            if (options.save) {
                std::ostringstream name;
                name << "frame_" << std::setfill('0') << std::setw(8) << packet->sequence;
                save_frame(run_directory / name.str(), *packet, detections, preview, timing, options,
                           image, calibration, horizon, horizon_visible, depth_m, depth_preview);
            }
            if (options.display) {
                std::ostringstream hud;
                hud << "UD:on | Frame " << packet->header.frame_id << " | Objects: " << detections.size()
                    << " | Pitch: " << std::fixed << std::setprecision(1) << packet->header.pitch_deg << " deg"
                    << " | Roll: " << std::fixed << std::setprecision(1) << packet->header.roll_deg << " deg"
                    << " | YOLO: " << std::fixed << std::setprecision(1) << timing.inference_ms << " ms";
                cv::putText(preview, hud.str(), {10, 24}, cv::FONT_HERSHEY_SIMPLEX,
                            0.5, cv::Scalar(0, 255, 255), 1, cv::LINE_AA);
                cv::hconcat(preview, depth_preview, displayed_preview);
                displayed_viewport = show_preview(window, displayed_preview);
            }
            ++processed;
            const auto now = std::chrono::steady_clock::now();
            const double elapsed = std::chrono::duration<double>(now - stats_at).count();
            if (elapsed >= 1) {
                const auto received = receiver.received();
                std::cout << "Receive FPS: " << (received - previous_received) / elapsed
                          << " | processing FPS: " << processed / elapsed
                          << " | depth inference: " << timing.depth_inference_ms << " ms"
                          << " | overwritten pending frames: " << receiver.overwritten() << '\n';
                previous_received = received;
                processed = 0;
                stats_at = now;
            }
        }
        if (options.display) cv::destroyAllWindows();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Stream failed: " << error.what() << '\n';
        return 1;
    }
}
