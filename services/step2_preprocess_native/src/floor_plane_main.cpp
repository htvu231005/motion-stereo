#include "step2/floor_plane.hpp"
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char *argv[]) {
    if (argc > 3 || (argc == 2 && std::string(argv[1]) == "--help")) {
        std::cout << "step2_floor_plane [configs/floor_reference.json] [output/floor_reference.json]\n"
                     "Ideal flat floor, fixed camera height/pitch, true roll = 0; IMU noise ignored.\n"
                     "Run from the project root. No video, AI model or GPU is required.\n";
        return argc > 3 ? 1 : 0;
    }
    try {
        const std::filesystem::path config_path = argc > 1 ? argv[1] : "configs/floor_reference.json";
        const std::filesystem::path output_path = argc > 2 ? argv[2] : "output/floor_reference.json";
        cv::FileStorage config(config_path.string(), cv::FileStorage::READ);
        if (!config.isOpened())
            throw std::runtime_error("Cannot open floor setup: " + config_path.string());
        const auto height = config["camera_height_m"];
        const auto pitch = config["pitch_down_deg"];
        if ((!height.isInt() && !height.isReal()) || (!pitch.isInt() && !pitch.isReal())) {
            throw std::invalid_argument("Floor setup requires numeric camera_height_m and pitch_down_deg.");
        }
        const double camera_height_m = static_cast<double>(height);
        const double pitch_down_deg = static_cast<double>(pitch);
        const auto plane = step2::calculate_reference_floor_plane(camera_height_m, pitch_down_deg);
        config.release();

        if (!output_path.parent_path().empty()) {
            std::filesystem::create_directories(output_path.parent_path());
        }
        cv::FileStorage output(output_path.string(), cv::FileStorage::WRITE | cv::FileStorage::FORMAT_JSON);
        if (!output.isOpened())
            throw std::runtime_error("Cannot write floor plane: " + output_path.string());
        output << "coordinate_frame" << "camera_optical" << "units" << "meters"
               << "status" << "ideal_reference_plane" << "pose_source" << "fixed_setup_imu_noise_ignored"
               << "camera_height_m" << camera_height_m << "pitch_down_deg" << pitch_down_deg << "roll_deg"
               << 0.0 << "normal_direction" << "toward_floor"
               << "normal_camera" << "[" << plane[0] << plane[1] << plane[2] << "]"
               << "plane_abcd" << "[" << plane[0] << plane[1] << plane[2] << plane[3] << "]"
               << "equation" << "a*X + b*Y + c*Z + d = 0"
               << "note"
               << "Geometric reference only; does not label floor pixels or confirm object contact.";
        output.release();

        std::cout << std::setprecision(12) << "Plane [a,b,c,d]: " << plane << '\n'
                  << "Equation: " << plane[0] << "*X + " << plane[1] << "*Y + " << plane[2] << "*Z + ("
                  << plane[3] << ") = 0\n"
                  << "Saved: " << output_path.string() << '\n';
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "Floor plane failed: " << error.what() << '\n';
        return 1;
    }
}
