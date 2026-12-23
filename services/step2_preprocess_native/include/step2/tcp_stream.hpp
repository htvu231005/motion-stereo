#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

namespace step2 {
inline constexpr std::size_t kFrameHeaderSize = 40;
struct FrameHeader {
    uint32_t frame_id;
    uint64_t timestamp_ns;
    float pitch_deg;
    float roll_deg;
    uint32_t payload_length;
    uint32_t width;
    uint32_t height;
};

FrameHeader parse_frame_header(const std::array<uint8_t, kFrameHeaderSize>& bytes);

struct FramePacket {
    FrameHeader header;
    std::vector<uint8_t> jpeg;
    uint64_t sequence;  // Local counter, never reset on Pi reconnect.
    std::chrono::steady_clock::time_point received_at;
};

// A single unread packet slot: publishing replaces an older pending packet.
class LatestFrame {
public:
    void publish(FramePacket packet);
    std::optional<FramePacket> take();
    uint64_t received() const;
    uint64_t overwritten() const;
private:
    mutable std::mutex mutex_;
    std::optional<FramePacket> packet_;
    uint64_t received_ = 0;
    uint64_t overwritten_ = 0;
};

class TcpFrameReceiver {
public:
    explicit TcpFrameReceiver(uint16_t port);
    ~TcpFrameReceiver();
    TcpFrameReceiver(const TcpFrameReceiver&) = delete;
    TcpFrameReceiver& operator=(const TcpFrameReceiver&) = delete;
    std::optional<FramePacket> take_latest();
    uint64_t received() const { return latest_.received(); }
    uint64_t overwritten() const { return latest_.overwritten(); }
private:
    void receive_loop(uint16_t port);
    std::atomic<bool> stop_{false};
    LatestFrame latest_;
    std::mutex error_mutex_;
    std::exception_ptr error_;
    std::thread worker_;
};
}  // namespace step2
