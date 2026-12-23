#include "step2/tcp_stream.hpp"
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace step2 {
FrameHeader parse_frame_header(const std::array<uint8_t, kFrameHeaderSize>& bytes) {
    const auto integer = [&bytes](std::size_t offset, std::size_t length) {
        uint64_t value = 0;
        for (std::size_t i = 0; i < length; ++i) value = (value << 8) | bytes[offset + i];
        return value;
    };
    const auto real = [&integer](std::size_t offset) {
        const uint32_t bits = static_cast<uint32_t>(integer(offset, 4));
        float value;
        static_assert(sizeof(value) == sizeof(bits), "Protocol requires float32.");
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    };
    if (integer(0, 2) != 0x5043 || integer(2, 2) != 1) {
        throw std::runtime_error("Unsupported TCP frame magic/version.");
    }
    FrameHeader header{static_cast<uint32_t>(integer(4, 4)), integer(8, 8), real(16), real(20),
        static_cast<uint32_t>(integer(24, 4)), static_cast<uint32_t>(integer(28, 4)),
        static_cast<uint32_t>(integer(32, 4))};
    if (header.payload_length == 0 || header.payload_length > 10 * 1024 * 1024 ||
        header.width == 0 || header.height == 0 ||
        static_cast<uint64_t>(header.width) * header.height > 16 * 1024 * 1024 ||
        !std::isfinite(header.pitch_deg) || !std::isfinite(header.roll_deg)) {
        throw std::runtime_error("Invalid frame dimensions, payload length or IMU values.");
    }
    return header;
}

void LatestFrame::publish(FramePacket packet) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (packet_) ++overwritten_;
    packet.sequence = ++received_;
    packet_ = std::move(packet);
}
std::optional<FramePacket> LatestFrame::take() {
    std::lock_guard<std::mutex> lock(mutex_);
    auto packet = std::move(packet_);
    packet_.reset();
    return packet;
}
uint64_t LatestFrame::received() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return received_;
}
uint64_t LatestFrame::overwritten() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return overwritten_;
}
}  // namespace step2
