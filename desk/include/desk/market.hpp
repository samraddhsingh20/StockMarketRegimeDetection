#pragma once
// What the exchange tells us, as fixed-size records, and the reader of its JSON messages.
#include <charconv>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace desk {

using Price = std::int64_t;  // in units of 1e-10, so that every price and tick is exact
constexpr double kUnit = 1e-10;

enum class Kind : std::uint8_t { quote, trade, index, gap };

struct Event {
    std::int64_t time = 0;      // ns, when it reached this program
    std::int64_t exchange = 0;  // us, the exchange's own time
    Price a = 0, b = 0;         // quote: bid and ask. trade: price. index: the coin's price elsewhere
    std::uint32_t x = 0, y = 0;  // quote: lots at the bid and at the ask. trade: lots
    std::uint16_t symbol = 0;
    Kind kind = Kind::quote;
    std::int8_t side = 0;  // trade: 1 when the buyer was in a hurry, -1 when the seller was
    std::uint32_t zero = 0;
};
static_assert(sizeof(Event) == 48);

// "0.0004789" becomes 4789000, and so does "4.789e-4". Digits finer than a unit are cut off.
inline Price parse_price(std::string_view s) {
    const auto bad = [&] { throw std::runtime_error("not a price: " + std::string(s)); };
    constexpr Price kMost = 900'000'000'000'000'000;
    Price v = 0;
    int shift = 10;  // powers of ten still to multiply by
    bool any = false, point = false;
    std::size_t i = 0;
    for (; i < s.size() && s[i] != 'e' && s[i] != 'E'; ++i) {
        if (s[i] == '.' && !point) { point = true; continue; }
        if (s[i] < '0' || s[i] > '9' || v > kMost / 10) bad();
        any = true;
        v = v * 10 + (s[i] - '0');
        shift -= point;
    }
    if (!any) bad();
    if (i < s.size()) {
        if (++i < s.size() && s[i] == '+') ++i;
        int power = 0;
        const auto r = std::from_chars(s.data() + i, s.data() + s.size(), power);
        if (r.ec != std::errc{} || r.ptr != s.data() + s.size() || power > 30 || power < -30) bad();
        shift += power;
    }
    for (; shift > 0; --shift) { if (v > kMost / 10) bad(); v *= 10; }
    for (; shift < 0; ++shift) v /= 10;
    return v;
}

inline std::int64_t parse_whole(std::string_view s) {  // "956", "1.0"
    std::int64_t v = 0;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), v);
    if (r.ec != std::errc{}) throw std::runtime_error("not a number: " + std::string(s));
    return v;
}

// Calls f(key, value) for each field of a JSON object. A string comes without its quotes, and an
// object or a list as its raw text.
template <class F>
void each_field(std::string_view m, F&& f) {
    std::size_t i = 0;
    const auto bad = [] { throw std::runtime_error("message is not JSON"); };
    const auto space = [&] { while (i < m.size() && (m[i] == ' ' || m[i] == '\n' || m[i] == '\t' || m[i] == '\r')) ++i; };
    const auto text = [&] {
        const std::size_t from = ++i;
        while (i < m.size() && m[i] != '"') i += m[i] == '\\' ? 2 : 1;
        if (i >= m.size()) bad();
        return m.substr(from, i++ - from);
    };
    space();
    if (i >= m.size() || m[i++] != '{') bad();
    space();
    if (i < m.size() && m[i] == '}') return;
    while (true) {
        space();
        if (i >= m.size() || m[i] != '"') bad();
        const auto key = text();
        space();
        if (i >= m.size() || m[i++] != ':') bad();
        space();
        if (i >= m.size()) bad();
        std::string_view value;
        if (m[i] == '"') {
            value = text();
        } else {
            const std::size_t from = i;
            int depth = 0;
            while (i < m.size()) {
                const char c = m[i];
                if (c == '"') { text(); continue; }
                if (c == '{' || c == '[') ++depth;
                if (c == '}' || c == ']') { if (depth == 0) break; --depth; }
                if (c == ',' && depth == 0) break;
                ++i;
            }
            value = m.substr(from, i - from);
        }
        f(key, value);
        space();
        if (i >= m.size()) bad();
        if (m[i] == '}') return;
        if (m[i++] != ',') bad();
    }
}

struct Product { std::string symbol, index; Price tick = 0; double lot = 0; };  // lot in coins

// Turns Delta's messages into events.
class Decoder {
public:
    explicit Decoder(const std::vector<Product>& products) {
        for (std::size_t i = 0; i < products.size(); ++i) {
            coins_[products[i].symbol] = static_cast<std::uint16_t>(i);
            if (!products[i].index.empty()) indices_[products[i].index].push_back(static_cast<std::uint16_t>(i));
        }
    }
    // Calls f(event) for each event in the message. Other messages are skipped.
    template <class F>
    void read(std::string_view m, std::int64_t now, F&& f) {
        std::string_view type, symbol, ts, t, p, r, s, ap, as, bp, bs;
        each_field(m, [&](std::string_view k, std::string_view v) {
            if (k == "type") type = v;
            else if (k == "sy") symbol = v;
            else if (k == "ts") ts = v;
            else if (k == "t") t = v;
            else if (k == "p") p = v;
            else if (k == "r") r = v;
            else if (k == "s") s = v;
            else if (k == "ap") ap = v;
            else if (k == "as") as = v;
            else if (k == "bp") bp = v;
            else if (k == "bs") bs = v;
        });
        Event e;
        e.time = now;
        const auto when = [](std::string_view x) { return x.empty() || x == "null" ? 0 : parse_whole(x); };
        const auto lots = [](std::string_view x) { return static_cast<std::uint32_t>(std::min<std::int64_t>(parse_whole(x), 0xffffffff)); };
        if (type == "ob_l1") {
            const auto i = coins_.find(std::string(symbol));
            if (i == coins_.end()) return;
            const auto none = [](std::string_view x) { return x.empty() || x == "null"; };
            e.symbol = i->second;
            e.exchange = when(ts);
            e.a = none(bp) ? 0 : parse_price(bp);  // an empty side is a price of zero
            e.b = none(ap) ? 0 : parse_price(ap);
            e.x = none(bs) ? 0 : lots(bs);
            e.y = none(as) ? 0 : lots(as);
            f(e);
        } else if (type == "trades") {
            const auto i = coins_.find(std::string(symbol));
            if (i == coins_.end()) return;
            e.symbol = i->second;
            e.kind = Kind::trade;
            e.exchange = when(t);
            e.a = parse_price(p);
            e.x = lots(s);
            e.side = r == "t" ? 1 : -1;  // the buyer's role: taker or maker
            f(e);
        } else if (type == "spot_price") {
            const auto i = indices_.find(std::string(symbol));
            if (i == indices_.end() || p == "null") return;
            e.kind = Kind::index;
            e.exchange = when(ts);
            e.a = parse_price(p);
            for (const auto c : i->second) { e.symbol = c; f(e); }
        }
    }

private:
    std::unordered_map<std::string, std::uint16_t> coins_;
    std::unordered_map<std::string, std::vector<std::uint16_t>> indices_;
};

}  // namespace desk
