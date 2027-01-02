#pragma once
// A small WebSocket client over TLS, for one thread. The server's certificate is always checked.
// It goes through the proxy named in HTTPS_PROXY when there is one.
#include <fcntl.h>
#include <netdb.h>
#include <netinet/tcp.h>
#include <openssl/err.h>
#include <openssl/evp.h>
#include <openssl/rand.h>
#include <openssl/ssl.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace desk {

struct Url { std::string host, port = "443", path = "/"; };

inline Url parse_url(const std::string& u) {
    if (!u.starts_with("wss://")) throw std::invalid_argument("the address must start with wss://");
    Url r;
    const auto slash = u.find('/', 6);
    r.host = u.substr(6, slash == std::string::npos ? slash : slash - 6);
    if (slash != std::string::npos) r.path = u.substr(slash);
    if (const auto c = r.host.find(':'); c != std::string::npos) { r.port = r.host.substr(c + 1); r.host.resize(c); }
    return r;
}

class WebSocket {
public:
    explicit WebSocket(const std::string& url, int timeout_ms = 10'000) : deadline_(now_ms() + timeout_ms) {
        std::signal(SIGPIPE, SIG_IGN);
        const Url u = parse_url(url);
        if (const char* p = std::getenv("HTTPS_PROXY"); p && std::string_view(p).starts_with("http://")) {
            Url proxy = parse_url("wss://" + std::string(p + 7));
            dial(proxy);
            tunnel(u);
        } else {
            dial(u);
        }
        ctx_.reset(SSL_CTX_new(TLS_client_method()));
        if (!ctx_ || SSL_CTX_set_default_verify_paths(ctx_.get()) != 1) fail("no certificates to check the server with");
        SSL_CTX_set_verify(ctx_.get(), SSL_VERIFY_PEER, nullptr);
        SSL_CTX_set_min_proto_version(ctx_.get(), TLS1_2_VERSION);
        ssl_.reset(SSL_new(ctx_.get()));
        SSL_set_fd(ssl_.get(), fd_.fd);
        SSL_set_tlsext_host_name(ssl_.get(), u.host.c_str());
        SSL_set1_host(ssl_.get(), u.host.c_str());
        for (int r; (r = SSL_connect(ssl_.get())) != 1;) wait(r, "TLS");
        upgrade(u);
    }

    // Waits up to timeout_ms for data, then calls on_message(std::span<const unsigned char>) for every complete message.
    // on_ready() is called as soon as data has arrived, before it is decrypted.
    // Returns the number of bytes read. Throws when the connection is lost.
    template <class R, class F>
    std::size_t read(int timeout_ms, R&& on_ready, F&& on_message) {
        std::size_t total = 0;
        if (fresh_) {  // data may have come together with the upgrade reply
            fresh_ = false;
            parse(on_message);
        } else {
            pollfd p{fd_.fd, POLLIN, 0};
            if (::poll(&p, 1, timeout_ms) <= 0) return 0;
        }
        on_ready();
        while (true) {
            if (in_.size() - used_ < 65536) in_.resize(in_.size() * 2);
            const int n = SSL_read(ssl_.get(), in_.data() + used_, static_cast<int>(in_.size() - used_));
            if (n <= 0) {
                const int e = SSL_get_error(ssl_.get(), n);
                if (e == SSL_ERROR_WANT_READ) return total;
                fail("connection lost");
            }
            used_ += static_cast<std::size_t>(n);
            total += static_cast<std::size_t>(n);
            parse(on_message);
        }
    }

    void send(std::string_view text) { frame(1, text); }

private:
    struct Fd { int fd = -1; ~Fd() { if (fd >= 0) ::close(fd); } };
    struct Free {
        void operator()(SSL_CTX* p) const { SSL_CTX_free(p); }
        void operator()(SSL* p) const { SSL_free(p); }
    };
    static constexpr std::size_t kMaxMessage = 16 << 20;

    static std::int64_t now_ms() { return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

    [[noreturn]] static void fail(std::string what) {
        if (const auto e = ERR_get_error(); e != 0) { char b[256]; ERR_error_string_n(e, b, sizeof b); what += std::string(": ") + b; }
        ERR_clear_error();
        throw std::runtime_error(what);
    }

    void dial(const Url& u) {
        addrinfo want{}, *list = nullptr;
        want.ai_socktype = SOCK_STREAM;
        if (::getaddrinfo(u.host.c_str(), u.port.c_str(), &want, &list) != 0) throw std::runtime_error("cannot find " + u.host);
        const std::unique_ptr<addrinfo, decltype(&::freeaddrinfo)> keep(list, ::freeaddrinfo);
        for (const addrinfo* a = list; a; a = a->ai_next) {
            Fd s{::socket(a->ai_family, a->ai_socktype, a->ai_protocol)};
            if (s.fd < 0) continue;
            ::fcntl(s.fd, F_SETFL, ::fcntl(s.fd, F_GETFL) | O_NONBLOCK);
            const int one = 1;
            ::setsockopt(s.fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
            if (::connect(s.fd, a->ai_addr, a->ai_addrlen) != 0) {
                if (errno != EINPROGRESS) continue;
                pollfd p{s.fd, POLLOUT, 0};
                int bad = 1;
                socklen_t len = sizeof bad;
                if (::poll(&p, 1, left()) <= 0 || ::getsockopt(s.fd, SOL_SOCKET, SO_ERROR, &bad, &len) != 0 || bad != 0) continue;
            }
            std::swap(fd_.fd, s.fd);
            return;
        }
        throw std::runtime_error("cannot connect to " + u.host);
    }

    // Asks the proxy for a plain connection to the server. TLS then runs inside it, end to end.
    void tunnel(const Url& u) {
        const std::string to = u.host + ":" + u.port, ask = "CONNECT " + to + " HTTP/1.1\r\nHost: " + to + "\r\n\r\n";
        if (::send(fd_.fd, ask.data(), ask.size(), 0) != static_cast<ssize_t>(ask.size())) throw std::runtime_error("cannot ask the proxy");
        std::string got;
        while (!got.ends_with("\r\n\r\n")) {
            pollfd p{fd_.fd, POLLIN, 0};
            char c;  // one at a time, so as not to take bytes that belong to TLS
            if (::poll(&p, 1, left()) <= 0 || ::recv(fd_.fd, &c, 1, 0) != 1 || got.size() > 8192) throw std::runtime_error("no answer from the proxy");
            got += c;
        }
        if (got.find(" 200 ") > 12) throw std::runtime_error("the proxy refused: " + got.substr(0, got.find("\r\n")));
    }

    int left() const { return static_cast<int>(std::max<std::int64_t>(deadline_ - now_ms(), 0)); }

    void wait(int result, const char* what) {
        const int e = SSL_get_error(ssl_.get(), result);
        if (e != SSL_ERROR_WANT_READ && e != SSL_ERROR_WANT_WRITE) fail(what);
        pollfd p{fd_.fd, static_cast<short>(e == SSL_ERROR_WANT_READ ? POLLIN : POLLOUT), 0};
        if (::poll(&p, 1, left()) <= 0) throw std::runtime_error(std::string(what) + ": timed out");
    }

    void write_all(std::string_view d) {
        deadline_ = std::max(deadline_, now_ms() + 5'000);
        while (!d.empty()) {
            const int n = SSL_write(ssl_.get(), d.data(), static_cast<int>(d.size()));
            if (n <= 0) wait(n, "sending");
            else d.remove_prefix(static_cast<std::size_t>(n));
        }
    }

    static std::string base64(std::span<const unsigned char> d) {
        std::string s(4 * ((d.size() + 2) / 3) + 1, '\0');
        s.resize(static_cast<std::size_t>(EVP_EncodeBlock(reinterpret_cast<unsigned char*>(s.data()), d.data(), static_cast<int>(d.size()))));
        return s;
    }

    void upgrade(const Url& u) {
        unsigned char raw[16];
        if (RAND_bytes(raw, 16) != 1) fail("no random numbers");
        const std::string key = base64(raw);
        write_all("GET " + u.path + " HTTP/1.1\r\nHost: " + u.host + (u.port == "443" ? "" : ":" + u.port) +
                  "\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: " + key + "\r\nSec-WebSocket-Version: 13\r\n\r\n");
        std::string got;
        std::size_t end;
        while ((end = got.find("\r\n\r\n")) == std::string::npos) {
            char b[4096];
            const int n = SSL_read(ssl_.get(), b, sizeof b);
            if (n <= 0) { wait(n, "upgrade"); continue; }
            got.append(b, static_cast<std::size_t>(n));
            if (got.size() > 65536) throw std::runtime_error("upgrade reply too long");
        }
        unsigned char hash[EVP_MAX_MD_SIZE];
        unsigned len = 0;
        const std::string both = key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
        EVP_Digest(both.data(), both.size(), hash, &len, EVP_sha1(), nullptr);
        if (!got.starts_with("HTTP/1.1 101") || got.substr(0, end).find(base64({hash, len})) == std::string::npos)
            throw std::runtime_error("the server did not accept the connection: " + got.substr(0, got.find("\r\n")));
        used_ = got.size() - end - 4;
        std::memcpy(in_.data(), got.data() + end + 4, used_);
        fresh_ = true;
    }

    template <class F>
    void parse(F&& on_message) {
        std::size_t at = 0;
        while (true) {
            const unsigned char* p = in_.data() + at;
            const std::size_t have = used_ - at;
            if (have < 2) break;
            std::size_t head = 2;
            std::uint64_t n = p[1] & 0x7f;
            if (p[1] & 0x80) throw std::runtime_error("bad frame");  // a server never masks
            if (n >= 126) {
                const std::size_t more = n == 126 ? 2 : 8;
                head += more;
                if (have < head) break;
                n = 0;
                for (std::size_t i = 0; i < more; ++i) n = n << 8 | p[2 + i];
            }
            if (n > kMaxMessage) throw std::runtime_error("message too long");
            if (have < head + n) break;
            const std::span<const unsigned char> body(p + head, static_cast<std::size_t>(n));
            const bool last = p[0] & 0x80;
            switch (p[0] & 0x0f) {
                case 1: case 2:
                    if (last) on_message(body);
                    else parts_.assign(body.begin(), body.end());
                    break;
                case 0:
                    if (parts_.size() + body.size() > kMaxMessage) throw std::runtime_error("message too long");
                    parts_.insert(parts_.end(), body.begin(), body.end());
                    if (last) { on_message(std::span<const unsigned char>(parts_)); parts_.clear(); }
                    break;
                case 8: throw std::runtime_error("the server closed the connection");
                case 9: frame(10, {reinterpret_cast<const char*>(body.data()), body.size()}); break;
                case 10: break;
                default: throw std::runtime_error("bad frame");
            }
            at += head + static_cast<std::size_t>(n);
        }
        if (at > 0) { std::memmove(in_.data(), in_.data() + at, used_ - at); used_ -= at; }
    }

    void frame(int op, std::string_view data) {
        unsigned char mask[4];
        if (RAND_bytes(mask, 4) != 1) fail("no random numbers");
        std::string f{static_cast<char>(0x80 | op)};
        if (data.size() < 126) f += static_cast<char>(0x80 | data.size());
        else if (data.size() < 65536) { f += static_cast<char>(0x80 | 126); f += static_cast<char>(data.size() >> 8); f += static_cast<char>(data.size()); }
        else throw std::invalid_argument("message too long to send");
        f.append(reinterpret_cast<const char*>(mask), 4);
        for (std::size_t i = 0; i < data.size(); ++i) f += static_cast<char>(static_cast<unsigned char>(data[i]) ^ mask[i % 4]);
        write_all(f);
    }

    Fd fd_;
    std::unique_ptr<SSL_CTX, Free> ctx_;
    std::unique_ptr<SSL, Free> ssl_;
    std::vector<unsigned char> in_ = std::vector<unsigned char>(1 << 20);
    std::vector<unsigned char> parts_;
    std::size_t used_ = 0;
    bool fresh_ = false;
    std::int64_t deadline_;
};

}  // namespace desk
