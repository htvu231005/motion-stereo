#include "step2/preprocess.hpp"
#include <opencv2/imgcodecs.hpp>
#include <algorithm>
#include <exception>
#include <iostream>

int main(int argc, char* argv[]) {
    if (argc > 3) {
        std::cerr << "Usage: step2_preprocess [image_path] [output_directory]\n";
        return 1;
    }
    try {
        const std::filesystem::path image_path = argc > 1 ? argv[1] : "test.jpg";
        const std::filesystem::path output = argc > 2 ? argv[2] : "output/step2_cpp";
        const auto result = step2::prepare_image(cv::imread(image_path.string()));
        step2::save_result(result, output);
        const auto range = std::minmax_element(result.tensor.begin(), result.tensor.end());
        std::cout << "Original (W x H): " << result.original_size.width << " x "
                  << result.original_size.height << "\nResized (W x H): "
                  << result.resized_size.width << " x " << result.resized_size.height
                  << "\nPadding L/T/R/B: " << result.left << '/' << result.top << '/'
                  << result.right << '/' << result.bottom
                  << "\nTensor: [1, 3, 480, 640], float32, RGB, NCHW"
                  << "\nTensor range: " << *range.first << " .. " << *range.second
                  << "\nSaved to: " << output.string() << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Preprocessing failed: " << error.what() << '\n';
        return 1;
    }
}
