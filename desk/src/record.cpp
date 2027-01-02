// Records Delta Exchange India's public prices. No account, no key, no orders.
// record <products.csv> <tape> [--url wss://...] [--seconds N]
#include <atomic>
#include <csignal>
#include <iostream>

#include "desk/histogram.hpp"
#include "desk/ring.hpp"
#include "desk/tape.hpp"
#include "desk/websocket.hpp"

namespace {

std::atomic<bool> stop{false};
constexpr std::int64_t kSecond = 1'000'000'000;

template <class C> std::int64_t now() { return std::chrono::duration_cast<std::chrono::nanoseconds>(C::now().time_since_epoch()).count(); }
std::int64_t wall() { return now<std::chrono::system_clock>(); }
std::int64_t steady() { return now<std::chrono::steady_clock>(); }

std::string subscribe(const std::vector<desk::Product>& products) {
    std::string coins, indices;
    for (const auto& p : products) {
        coins += (coins.empty() ? "\"" : ",\"") + p.symbol + "\"";
        if (!p.index.empty()) indices += (indices.empty() ? "\"" : ",\"") + p.index + "\"";
    }
    return R"({"type":"subscribe","payload":{"channels":[{"name":"ob_l1","symbols":[)" + coins + R"(]},{"name":"trades","symbols":[)" + coins +
           R"(]},{"name":"spot_price","symbols":[)" + indices + "]}]}}";
}

// Keeps a quote only when it says something new: a price, or a size that changed by a quarter.
class Filter {
public:
    explicit Filter(std::size_t n) : last_(n) {}
    bool news(const desk::Event& e) {
        if (e.kind != desk::Kind::quote) return true;
        desk::Event& o = last_[e.symbol];
        const auto far = [](double a, double b) { return a < 0.75 * b || b < 0.75 * a; };
        if (e.a == o.a && e.b == o.b && !far(e.x, o.x) && !far(e.y, o.y)) return false;
        o = e;
        return true;
    }
    void forget() { last_.assign(last_.size(), {}); }

private:
    std::vector<desk::Event> last_;
};

}  // namespace

int main(int argc, char** argv) try {
    if (argc < 3) { std::cerr << "record <products.csv> <tape> [--url wss://...] [--seconds N]\n"; return 2; }
    std::string url = "wss://public-socket.india.delta.exchange";
    std::int64_t until = INT64_MAX;
    for (int i = 3; i + 1 < argc; i += 2) {
        const std::string k = argv[i];
        if (k == "--url") url = argv[i + 1];
        else if (k == "--seconds") until = steady() + std::stoll(argv[i + 1]) * kSecond;
        else throw std::invalid_argument("unknown option " + k);
    }
    std::signal(SIGINT, [](int) { stop = true; });
    std::signal(SIGTERM, [](int) { stop = true; });
    const auto products = desk::read_products(argv[1]);
    desk::TapeWriter tape(argv[2], products);
    desk::Ring<desk::Event> ring(1 << 16);
    std::atomic<bool> done{false}, failed{false};
    std::thread writer([&] {  // a slow disk never holds up the thread that reads
        desk::Event e;
        try {
            while (true) {
                const bool last = done;
                bool any = false;
                while (ring.pop(e)) { tape.write(e); any = true; }
                if (any) tape.flush();
                if (last) return;
                if (!any) std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        } catch (const std::exception& x) {
            std::cerr << "error: " << x.what() << std::endl;
            failed = true;
            while (!done) { while (ring.pop(e)) {} std::this_thread::sleep_for(std::chrono::milliseconds(2)); }
        }
    });
    desk::Decoder decoder(products);
    Filter filter(products.size());
    desk::Histogram took, age;
    long messages = 0, kept = 0, bad = 0, gaps = 0;
    int wait = 1;
    {  // whatever the tape already holds ended before now
        desk::Event e;
        e.time = wall();
        e.kind = desk::Kind::gap;
        ring.push(e);
    }
    while (!stop && !failed && steady() < until) {
        try {
            desk::WebSocket ws(url);
            ws.send(R"({"type":"enable_heartbeat"})");
            ws.send(subscribe(products));
            std::int64_t heard = steady(), at = heard;
            while (!stop && !failed && steady() < until) {
                const auto n = ws.read(1000, [&] { at = steady(); }, [&](std::span<const unsigned char> m) {
                    ++messages;
                    const auto t = wall();
                    try {
                        decoder.read({reinterpret_cast<const char*>(m.data()), m.size()}, t, [&](const desk::Event& e) {
                            if (e.kind == desk::Kind::quote && e.exchange > 0) age.add(t - e.exchange * 1000);
                            if (filter.news(e)) { ring.push(e); ++kept; }
                        });
                    } catch (const std::exception& x) {
                        if (++bad <= 5) std::cerr << "skipped a message: " << x.what() << std::endl;
                    }
                    const auto t1 = steady();
                    took.add(t1 - at);
                    at = t1;
                });
                if (n > 0) { heard = steady(); wait = 1; }
                else if (steady() - heard > 15 * kSecond) throw std::runtime_error("silent for 15 seconds");
            }
        } catch (const std::exception& x) {
            std::cerr << x.what() << ", connecting again in " << wait << " s" << std::endl;
            desk::Event e;
            e.time = wall();
            e.kind = desk::Kind::gap;
            ring.push(e);
            filter.forget();
            ++gaps;
            for (int i = 0; i < wait * 10 && !stop; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
            wait = std::min(wait * 2, 60);
        }
    }
    done = true;
    writer.join();
    std::cout << messages << " messages, " << kept << " records kept, " << bad << " skipped, " << gaps << " gaps, " << ring.stalls() << " stalls\n"
              << "message to record: median " << took.at(0.5) / 1e3 << " us, 99% " << took.at(0.99) / 1e3 << " us\n"
              << "exchange to here: median " << age.at(0.5) / 1e6 << " ms, 99% " << age.at(0.99) / 1e6 << " ms\n";
    return failed;
} catch (const std::exception& x) {
    std::cerr << "error: " << x.what() << std::endl;
    return 1;
}
