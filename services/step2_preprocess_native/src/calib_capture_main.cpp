#include "step2/tcp_stream.hpp"
#include "step2/camera_calibration.hpp"
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace {
volatile std::sig_atomic_t interrupted = 0;
void interrupt_handler(int) { interrupted = 1; }

struct Options {
    uint16_t port = 9876;
    std::filesystem::path output = "data/calib_images";
    std::filesystem::path calibration;
};

Options parse_options(int argc, char* argv[]) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string flag = argv[index];
        if (index + 1 >= argc) throw std::invalid_argument("Missing value for " + flag);
        const std::string value = argv[++index];
        if (flag == "--output") {
            if (value.empty()) throw std::invalid_argument("Output directory cannot be empty.");
            options.output = value;
        } else if (flag == "--calibration") {
            if (value.empty()) throw std::invalid_argument("Calibration path cannot be empty.");
            options.calibration = value;
        } else if (flag == "--port") {
            std::size_t consumed = 0;
            const int port = std::stoi(value, &consumed);
            if (consumed != value.size() || port < 1 || port > 65535) {
                throw std::invalid_argument("Port must be an integer in [1,65535].");
            }
            options.port = static_cast<uint16_t>(port);
        } else {
            throw std::invalid_argument("Unknown option: " + flag);
        }
    }
    return options;
}

// Ghi nguyên JPEG của khung hình đã hiển thị, không nén lại ảnh preview có chữ.
void save_snapshot(const std::filesystem::path& path, const step2::FramePacket& packet) {
    std::ofstream file;
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.open(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(packet.jpeg.data()),
               static_cast<std::streamsize>(packet.jpeg.size()));
    file.close();
}
}  // namespace

int main(int argc, char* argv[]) {
    if (argc == 2 && std::string(argv[1]) == "--help") {
        std::cout << "step2_calib_capture [--port 9876] [--output data/calib_images]\n"
                     "                    [--calibration <opencv_calibration.json>]\n"
                     "Live TCP preview without YOLO. Press S/Space to save the displayed JPEG.\n"
                     "With --calibration: preview original/undistorted; save raw JPEG AND clean undistorted PNG.\n"
                     "Use undistorted_*.png for model tests; do not undistort those images again.\n"
                     "Press Q/ESC or Ctrl+C to stop. Each run creates a new capture_<id> folder.\n";
        return 0;
    }
    try {
        const auto options = parse_options(argc, argv);
        std::optional<step2::CameraCalibration> calibration;
        if (!options.calibration.empty()) {
            calibration = step2::load_camera_calibration(options.calibration);
            std::cout << "Undistortion preview: " << options.calibration.string()
                      << " | " << calibration->image_size.width << 'x' << calibration->image_size.height
                      << " | unchanged K; save original JPEG + undistorted PNG.\n";
        }
        std::filesystem::create_directories(options.output);
        const auto run_id = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        const auto directory = options.output / ("capture_" + std::to_string(run_id));
        if (!std::filesystem::create_directory(directory)) {
            throw std::runtime_error("Cannot create unique capture directory.");
        }
        if (calibration) {
            // Nội tại của ảnh PNG đầu ra; méo bằng 0 vì ảnh đã được remap, không crop.
            cv::FileStorage metadata((directory / "undistorted_camera.json").string(),
                                    cv::FileStorage::WRITE | cv::FileStorage::FORMAT_JSON);
            if (!metadata.isOpened()) throw std::runtime_error("Cannot save undistorted camera metadata.");
            metadata << "image_width" << calibration->image_size.width
                     << "image_height" << calibration->image_size.height
                     << "camera_matrix" << calibration->camera_matrix
                     << "distortion_coefficients" << cv::Mat::zeros(1, 5, CV_64F)
                     << "already_undistorted" << 1
                     << "source_calibration" << options.calibration.string()
                     << "status" << calibration->status
                     << "applies_to" << "undistorted_*.png only; calib_*.jpg remain raw";
            metadata.release();
        }
        std::cout << "Capture directory: " << std::filesystem::absolute(directory).string()
                  << "\nFocus the preview window. S/Space: save; Q/ESC: quit.\n";

        std::signal(SIGINT, interrupt_handler);
        std::signal(SIGTERM, interrupt_handler);
        const std::string window = "Camera calibration - S/Space: capture, Q: quit";
        cv::namedWindow(window, cv::WINDOW_NORMAL);
        cv::Mat waiting(480, 640, CV_8UC3, cv::Scalar(20, 20, 20));
        cv::putText(waiting, "Waiting for Raspberry Pi...", {15, 40},
                    cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 255, 255), 1);
        cv::imshow(window, waiting);
        if (calibration) cv::resizeWindow(window, 1280, 480);

        step2::TcpFrameReceiver receiver(options.port);
        std::optional<step2::FramePacket> displayed_packet;
        cv::Mat displayed_corrected;
        cv::Size capture_size;
        uint64_t last_saved_sequence = 0;
        int saved_count = 0;
        while (!interrupted) {
            const int key = cv::waitKey(10) & 0xff;
            // OpenCV 4.2 GTK trả -1 khi không hỗ trợ thuộc tính này; không coi đó là đã đóng.
            const double window_visible = cv::getWindowProperty(window, cv::WND_PROP_VISIBLE);
            if (key == 'q' || key == 'Q' || key == 27 ||
                window_visible == 0.0) break;

            // Xử lý phím trước khi lấy ảnh mới: lưu đúng ảnh người dùng đang xem.
            if (key == 's' || key == 'S' || key == ' ') {
                if (!displayed_packet) {
                    std::cout << "No frame available yet.\n";
                } else if (std::chrono::steady_clock::now() - displayed_packet->received_at >
                           std::chrono::seconds(2)) {
                    std::cout << "Displayed frame is stale; wait for the stream to resume.\n";
                } else if (displayed_packet->sequence == last_saved_sequence) {
                    std::cout << "This frame was already saved; wait for a new frame.\n";
                } else {
                    std::ostringstream filename;
                    filename << "calib_" << std::setfill('0') << std::setw(4) << saved_count + 1 << ".jpg";
                    const auto path = directory / filename.str();
                    save_snapshot(path, *displayed_packet);
                    if (calibration) {
                        // Lưu ảnh sạch của CÙNG frame đang xem, không lưu ảnh ghép có HUD.
                        std::ostringstream corrected_name;
                        corrected_name << "undistorted_" << std::setfill('0') << std::setw(4)
                                       << saved_count + 1 << ".png";
                        const auto corrected_path = directory / corrected_name.str();
                        if (displayed_corrected.empty() || !cv::imwrite(corrected_path.string(), displayed_corrected)) {
                            throw std::runtime_error("Cannot save clean undistorted PNG.");
                        }
                        std::cout << "Saved UNDISTORTED " << corrected_path.string()
                                  << " | frame_id=" << displayed_packet->header.frame_id << '\n';
                    }
                    last_saved_sequence = displayed_packet->sequence;
                    ++saved_count;
                    std::cout << "Saved RAW " << path.string() << " | frame_id="
                              << displayed_packet->header.frame_id << " | sequence="
                              << displayed_packet->sequence << '\n';
                }
            }

            auto packet = receiver.take_latest();
            if (!packet) continue;
            auto preview = cv::imdecode(packet->jpeg, cv::IMREAD_COLOR);
            if (preview.empty() || preview.cols != static_cast<int>(packet->header.width) ||
                preview.rows != static_cast<int>(packet->header.height)) {
                std::cerr << "Skipping invalid JPEG/dimension mismatch.\n";
                continue;
            }
            // Không trộn ảnh có kích thước khác nhau trong cùng bộ hiệu chuẩn.
            if (capture_size.empty()) capture_size = preview.size();
            if (preview.size() != capture_size) {
                throw std::runtime_error("Frame size changed. Restart capture for the new camera mode.");
            }
            if (calibration) {
                displayed_corrected = calibration->undistort(preview);
                cv::hconcat(preview, displayed_corrected, preview);
                cv::putText(preview, "ORIGINAL", {10, 48}, cv::FONT_HERSHEY_SIMPLEX,
                            0.6, cv::Scalar(0, 255, 255), 1, cv::LINE_AA);
                cv::putText(preview, "UNDISTORTED (provisional)", {calibration->image_size.width + 10, 48},
                            cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 255), 1, cv::LINE_AA);
            }
            const std::string hud = "S/Space: save | Saved: " + std::to_string(saved_count) +
                " | Frame: " + std::to_string(packet->header.frame_id);
            cv::putText(preview, hud, {10, 24}, cv::FONT_HERSHEY_SIMPLEX,
                        0.5, cv::Scalar(0, 255, 255), 1, cv::LINE_AA);
            cv::imshow(window, preview);
            displayed_packet = std::move(packet);
        }
        cv::destroyAllWindows();
        return 0;
    } catch (const std::exception& error) {
        cv::destroyAllWindows();
        std::cerr << "Calibration capture failed: " << error.what() << '\n';
        return 1;
    }
}
