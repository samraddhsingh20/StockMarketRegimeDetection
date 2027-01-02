#pragma once
// A day of events on disk. Header: "DESKTAP1", u32 count, then for each product 32 bytes of symbol,
// i64 tick and f64 lot. Then events as they are in memory, little endian.
#include <bit>
#include <cstring>
#include <filesystem>
#include <fstream>

#include "desk/market.hpp"

namespace desk {

static_assert(std::endian::native == std::endian::little);

inline std::string tape_header(const std::vector<Product>& products) {
    std::string h = "DESKTAP1";
    const auto n = static_cast<std::uint32_t>(products.size());
    h.append(reinterpret_cast<const char*>(&n), 4);
    for (const auto& p : products) {
        if (p.symbol.size() > 32) throw std::invalid_argument("symbol too long: " + p.symbol);
        h += p.symbol + std::string(32 - p.symbol.size(), '\0');
        h.append(reinterpret_cast<const char*>(&p.tick), 8);
        h.append(reinterpret_cast<const char*>(&p.lot), 8);
    }
    return h;
}

class Tape {
public:
    explicit Tape(const std::string& path) : in_(path, std::ios::binary) {
        char magic[8];
        std::uint32_t n = 0;
        if (!in_.read(magic, 8) || std::memcmp(magic, "DESKTAP1", 8) != 0) throw std::runtime_error("not a tape: " + path);
        if (!in_.read(reinterpret_cast<char*>(&n), 4) || n == 0 || n > 65535) throw std::runtime_error("bad product count");
        for (std::uint32_t i = 0; i < n; ++i) {
            char b[48];
            if (!in_.read(b, 48)) throw std::runtime_error("product table cut short");
            Product p;
            p.symbol.assign(b, strnlen(b, 32));
            std::memcpy(&p.tick, b + 32, 8);
            std::memcpy(&p.lot, b + 40, 8);
            products_.push_back(p);
        }
    }
    const std::vector<Product>& products() const { return products_; }
    bool next(Event& e) {
        if (at_ == got_) {
            in_.read(reinterpret_cast<char*>(block_.data()), static_cast<std::streamsize>(block_.size() * sizeof(Event)));
            got_ = static_cast<std::size_t>(in_.gcount()) / sizeof(Event);  // a record cut short at the end is left out
            at_ = 0;
            if (got_ == 0) return false;
        }
        e = block_[at_++];
        if (e.kind > Kind::gap || e.symbol >= products_.size()) throw std::runtime_error("damaged record");
        return true;
    }

private:
    std::ifstream in_;
    std::vector<Product> products_;
    std::vector<Event> block_ = std::vector<Event>(4096);
    std::size_t at_ = 0, got_ = 0;
};

// Appends. A record cut short by a crash is removed first.
class TapeWriter {
public:
    TapeWriter(const std::string& path, const std::vector<Product>& products) {
        const std::string head = tape_header(products);
        std::error_code none;
        const auto size = std::filesystem::file_size(path, none);
        const bool fresh = none || size == 0;
        if (!fresh) {
            std::string old(head.size(), '\0');
            if (!std::ifstream(path, std::ios::binary).read(old.data(), static_cast<std::streamsize>(old.size())) || old != head)
                throw std::runtime_error(path + " was recorded with other products");
            std::filesystem::resize_file(path, size - (size - head.size()) % sizeof(Event));
        }
        out_.open(path, std::ios::binary | std::ios::app);
        if (fresh) out_ << head;
        flush();
    }
    void write(const Event& e) { out_.write(reinterpret_cast<const char*>(&e), sizeof e); }
    void flush() { if (!out_.flush()) throw std::runtime_error("cannot write the tape"); }

private:
    std::ofstream out_;
};

// products.csv: symbol,index,tick,lot
inline std::vector<Product> read_products(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open " + path);
    std::vector<Product> out;
    for (std::string line; std::getline(in, line);) {
        if (line.empty() || line.starts_with("symbol,")) continue;
        std::vector<std::string> f;
        for (std::size_t i = 0;;) {
            const auto c = line.find(',', i);
            f.push_back(line.substr(i, c - i));
            if (c == std::string::npos) break;
            i = c + 1;
        }
        if (f.size() != 4) throw std::runtime_error("bad line in " + path + ": " + line);
        out.push_back({f[0], f[1], parse_price(f[2]), std::stod(f[3])});
        if (out.back().tick <= 0 || out.back().lot <= 0) throw std::runtime_error("bad tick or lot: " + line);
    }
    if (out.empty()) throw std::runtime_error("no products in " + path);
    return out;
}

}  // namespace desk
