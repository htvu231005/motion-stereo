#include "step2/yolo.hpp"
#include "step2/result_io.hpp"
#include <opencv2/imgcodecs.hpp>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>

int main(int argc, char* argv[]) {
    if (argc > 6) {
        std::cerr << "Usage: step2_yolo [image] [model.onnx] [output_dir] [confidence] [labels.txt]\n";
        return 1;
    }
    try {
        const std::filesystem::path image_path = argc > 1 ? argv[1] : "test.jpg";
        const std::filesystem::path model_path = argc > 2 ? argv[2] : "yolo26s-seg.onnx";
        const std::filesystem::path output = argc > 3 ? argv[3] : "output/step2_yolo_cpp";
        float threshold = 0.25F;
        if (argc > 4) {
            std::size_t consumed = 0;
            threshold = std::stof(argv[4], &consumed);
            if (consumed != std::string(argv[4]).size()) {
                throw std::invalid_argument("Confidence must be a number.");
            }
        }
        if (!std::isfinite(threshold) || threshold < 0 || threshold > 1) {
            throw std::invalid_argument("Confidence must be in [0,1].");
        }
        const auto label_path = argc > 5 ? std::filesystem::path(argv[5])
            : std::filesystem::path(argv[0]).parent_path() / "coco80.txt";
        const auto labels = step2::load_labels(label_path);
        const auto image = cv::imread(image_path.string());
        if (image.empty()) throw std::runtime_error("Cannot read image: " + image_path.string());

        // Model loading is outside the processing timer and happens only once.
        step2::YoloSegmenter model(model_path);
        const auto start = std::chrono::steady_clock::now();
        auto prepared = step2::prepare_image(image);
        const auto preprocessed = std::chrono::steady_clock::now();
        const auto detections = model.run(prepared, labels, threshold);
        const auto processed = std::chrono::steady_clock::now();
        const double preprocess_ms = std::chrono::duration<double, std::milli>(preprocessed - start).count();
        const double processing_ms = std::chrono::duration<double, std::milli>(processed - start).count();

        step2::save_result(prepared, output);
        step2::save_detections(detections, output);
        if (!cv::imwrite((output / "segmentation.jpg").string(), step2::draw_detections(image, detections))) {
            throw std::runtime_error("Cannot save segmentation preview.");
        }
        cv::FileStorage manifest((output / "segmentation.json").string(),
                                 cv::FileStorage::WRITE | cv::FileStorage::FORMAT_JSON);
        if (!manifest.isOpened()) throw std::runtime_error("Cannot save detection manifest.");
        manifest << "image" << image_path.string() << "model" << model_path.string()
                 << "provider" << "CPUExecutionProvider" << "coordinate_frame" << "source_image_pixels"
                 << "image_size_wh" << "[" << image.cols << image.rows << "]"
                 << "confidence_threshold" << threshold;
        manifest << "timing_ms" << "{" << "preprocess" << preprocess_ms
                 << "inference" << model.inference_ms() << "postprocess" << model.postprocess_ms()
                 << "processing_total" << processing_ms << "}"
                 << "timing_note" << "One cold run; excludes image I/O, model loading, drawing and saving. Not a stream FPS benchmark.";
        step2::write_detections(manifest, detections);
        manifest.release();
        std::cout << "Instances: " << detections.size() << "\nPreprocess: " << preprocess_ms
                  << " ms\nInference: " << model.inference_ms() << " ms\nPostprocess: "
                  << model.postprocess_ms() << " ms\nResults: " << output.string() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Step 2 failed: " << error.what() << '\n';
        return 1;
    }
}
