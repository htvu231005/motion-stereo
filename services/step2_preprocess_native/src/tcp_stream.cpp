// Include Winsock before any Windows headers brought in by other libraries.
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <cerrno>
#include <sys/select.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include "step2/tcp_stream.hpp"
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

namespace {
#ifdef _WIN32
using SocketHandle = SOCKET;
constexpr SocketHandle kInvalidSocket = INVALID_SOCKET;
int socket_error() { return WSAGetLastError(); }
void close_socket(SocketHandle handle) { closesocket(handle); }
class SocketRuntime {
public:
    SocketRuntime() {
        WSADATA data;
        const int error = WSAStartup(MAKEWORD(2, 2), &data);
        if (error != 0) throw std::runtime_error("WSAStartup failed: " + std::to_string(error));
    }
    ~SocketRuntime() { WSACleanup(); }
};
#else
using SocketHandle = int;
constexpr SocketHandle kInvalidSocket = -1;
int socket_error() { return errno; }
void close_socket(SocketHandle handle) { close(handle); }
struct SocketRuntime {};
#endif
class Socket {
public:
    explicit Socket(SocketHandle handle) : handle_(handle) {
        if (handle == kInvalidSocket) throw std::runtime_error("Socket failed: " + std::to_string(socket_error()));
    }
    ~Socket() { close_socket(handle_); }
    Socket(const Socket&) = delete;
    Socket& operator=(const Socket&) = delete;
    SocketHandle get() const { return handle_; }
private:
    SocketHandle handle_;
};

bool readable(SocketHandle socket) {
    fd_set readers;
    FD_ZERO(&readers);
    FD_SET(socket, &readers);
    timeval timeout{0, 100000};
#ifdef _WIN32
    const int ready = select(0, &readers, nullptr, nullptr, &timeout);
#else
    const int ready = select(socket + 1, &readers, nullptr, nullptr, &timeout);
#endif
    if (ready < 0) {
        const int error = socket_error();
#ifdef _WIN32
        if (error == WSAEINTR) return false;
#else
        if (error == EINTR) return false;
#endif
        throw std::runtime_error("Socket select failed: " + std::to_string(error));
    }
    return ready > 0;
}

// TCP can split a header/payload across arbitrary recv() calls.
bool receive_exact(SocketHandle socket, uint8_t* destination, std::size_t count,
                   const std::atomic<bool>& stop) {
    std::size_t offset = 0;
    auto last_progress = std::chrono::steady_clock::now();
    while (offset < count && !stop.load()) {
        if (!readable(socket)) {
            if (std::chrono::steady_clock::now() - last_progress > std::chrono::seconds(5)) {
                throw std::runtime_error("No TCP receive progress for 5 seconds.");
            }
            continue;
        }
        const int received = static_cast<int>(recv(socket,
            reinterpret_cast<char*>(destination + offset), static_cast<int>(count - offset), 0));
        if (received == 0) return false;
        if (received < 0) throw std::runtime_error("TCP recv failed: " + std::to_string(socket_error()));
        offset += static_cast<std::size_t>(received);
        last_progress = std::chrono::steady_clock::now();
    }
    return offset == count;
}
}  // namespace

namespace step2 {
TcpFrameReceiver::TcpFrameReceiver(uint16_t port)
    : worker_(&TcpFrameReceiver::receive_loop, this, port) {}

TcpFrameReceiver::~TcpFrameReceiver() {
    stop_.store(true);
    if (worker_.joinable()) worker_.join();
}

std::optional<FramePacket> TcpFrameReceiver::take_latest() {
    {
        std::lock_guard<std::mutex> lock(error_mutex_);
        if (error_) std::rethrow_exception(error_);
    }
    return latest_.take();
}

void TcpFrameReceiver::receive_loop(uint16_t port) {
    try {
        [[maybe_unused]] const SocketRuntime runtime;
        const Socket listener(socket(AF_INET, SOCK_STREAM, IPPROTO_TCP));
        int enabled = 1;
#ifdef _WIN32
        const int option = SO_EXCLUSIVEADDRUSE;
#else
        const int option = SO_REUSEADDR;
#endif
        if (setsockopt(listener.get(), SOL_SOCKET, option,
                       reinterpret_cast<const char*>(&enabled), sizeof(enabled)) != 0) {
            throw std::runtime_error("Cannot configure TCP listening socket.");
        }
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_ANY);
        address.sin_port = htons(port);
        if (bind(listener.get(), reinterpret_cast<const sockaddr*>(&address), sizeof(address)) != 0 ||
            listen(listener.get(), 1) != 0) {
            throw std::runtime_error("Cannot listen on port " + std::to_string(port) +
                "; stop the Python receiver or another listener. Socket error: " + std::to_string(socket_error()));
        }
        std::cout << "Listening on TCP port " << port << "; waiting for Raspberry Pi.\n";
        while (!stop_.load()) {
            if (!readable(listener.get())) continue;
            const Socket client(accept(listener.get(), nullptr, nullptr));
            std::cout << "Pi connected.\n";
            try {
                while (!stop_.load()) {
                    std::array<uint8_t, kFrameHeaderSize> bytes{};
                    if (!receive_exact(client.get(), bytes.data(), bytes.size(), stop_)) break;
                    FramePacket packet{};
                    packet.header = parse_frame_header(bytes);
                    packet.jpeg.resize(packet.header.payload_length);
                    if (!receive_exact(client.get(), packet.jpeg.data(), packet.jpeg.size(), stop_)) break;
                    packet.received_at = std::chrono::steady_clock::now();
                    latest_.publish(std::move(packet));
                }
            } catch (const std::exception& error) {
                std::cerr << "Closing Pi connection: " << error.what() << '\n';
            }
            std::cout << "Pi disconnected; waiting for reconnect.\n";
        }
    } catch (...) {
        std::lock_guard<std::mutex> lock(error_mutex_);
        error_ = std::current_exception();
    }
}
}  // namespace step2
