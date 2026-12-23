#include "step2/tcp_stream.hpp"
#include <iostream>
#include <stdexcept>

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
template <class Action>
void require_rejected(Action action) {
    bool rejected = false;
    try { action(); } catch (const std::runtime_error&) { rejected = true; }
    require(rejected, "Invalid header was accepted");
}
}  // namespace

int main() {
    try {
        // Python struct.pack('>HHIQffIIII', 0x5043,1,42,1700000000123456789,15,-2.5,4,640,480,0)
        const std::array<uint8_t, step2::kFrameHeaderSize> bytes{
            0x50,0x43,0x00,0x01,0x00,0x00,0x00,0x2a,
            0x17,0x97,0x9c,0xfe,0x3d,0x85,0xcd,0x15,
            0x41,0x70,0x00,0x00,0xc0,0x20,0x00,0x00,
            0x00,0x00,0x00,0x04,0x00,0x00,0x02,0x80,
            0x00,0x00,0x01,0xe0,0x00,0x00,0x00,0x00};
        const auto header = step2::parse_frame_header(bytes);
        require(header.frame_id == 42 && header.timestamp_ns == 1700000000123456789ULL,
                "Frame ID or uint64 timestamp decoding");
        require(header.pitch_deg == 15 && header.roll_deg == -2.5F &&
                header.width == 640 && header.height == 480 && header.payload_length == 4,
                "Float32 or dimensions decoding");
        auto broken = bytes;
        broken[0] = 0;
        require_rejected([&] { step2::parse_frame_header(broken); });
        broken = bytes; broken[3] = 2;
        require_rejected([&] { step2::parse_frame_header(broken); });
        broken = bytes; broken[27] = 0;
        require_rejected([&] { step2::parse_frame_header(broken); });
        broken = bytes; broken[16] = 0x7f; broken[17] = 0xc0;
        require_rejected([&] { step2::parse_frame_header(broken); });
        step2::LatestFrame slot;
        require(!slot.take(), "Empty slot");
        step2::FramePacket first{}; first.header = header; first.jpeg = {1,2,3,4};
        slot.publish(first);
        auto second = first; second.header.frame_id = 0; // Pi frame IDs may reset on reconnect.
        slot.publish(second);
        const auto newest = slot.take();
        require(newest && newest->header.frame_id == 0 && newest->sequence == 2 &&
                newest->jpeg.size() == 4, "Latest frame replacement or local sequence");
        require(slot.received() == 2 && slot.overwritten() == 1 && !slot.take(),
                "Receive/drop accounting or duplicate consumption");
        std::cout << "40-byte protocol, endian conversion, validation and latest-frame checks passed.\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Test failed: " << error.what() << '\n';
        return 1;
    }
}
