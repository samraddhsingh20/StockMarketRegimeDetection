#pragma once
// Counts of durations in ns. Each bucket is at most 1/16 wide, so a percentile is right to about 6%.
#include <array>
#include <bit>
#include <cstdint>

namespace desk {

class Histogram {
public:
    void add(std::int64_t ns) {
        const auto v = static_cast<std::uint64_t>(ns < 0 ? 0 : ns);
        ++counts_[bucket(v)];
        ++n_;
        if (v > max_) max_ = v;
    }
    long count() const { return n_; }
    double at(double share) const {  // the upper edge of the bucket; at(1) is the largest
        long left = static_cast<long>(share * static_cast<double>(n_));
        for (std::size_t i = 0; i < counts_.size(); ++i)
            if ((left -= counts_[i]) < 0) return static_cast<double>(upper(i) < max_ ? upper(i) : max_);
        return static_cast<double>(max_);
    }

private:
    static std::size_t bucket(std::uint64_t v) {
        if (v < 16) return static_cast<std::size_t>(v);
        const int shift = std::bit_width(v) - 5;
        return static_cast<std::size_t>(shift + 1) * 16 + static_cast<std::size_t>((v >> shift) & 15);
    }
    static std::uint64_t upper(std::size_t i) {
        if (i < 16) return i;
        const auto shift = i / 16 - 1;
        return ((16 + i % 16 + 1) << shift) - 1;
    }
    std::array<long, 1024> counts_{};
    long n_ = 0;
    std::uint64_t max_ = 0;
};

}  // namespace desk
