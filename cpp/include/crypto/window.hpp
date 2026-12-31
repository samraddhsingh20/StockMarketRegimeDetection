// Fixed-memory windows over hourly data. Nothing here allocates after construction.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <vector>

namespace crypto {

inline constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// The last `length` values of one series for every coin. Each value is written twice, so the
// history of a coin is always one contiguous block that ends at the newest value.
class History {
 public:
  History(std::size_t coins, std::size_t length)
      : length_(length), data_(coins * 2 * length, kNaN) {}

  void write(std::size_t coin, std::size_t slot, double x) {
    double* base = data_.data() + coin * 2 * length_;
    base[slot] = x;
    base[slot + length_] = x;
  }

  // Points one past the newest value: end[-1] is this hour, end[-1 - k] is k hours ago.
  const double* end(std::size_t coin, std::size_t slot) const {
    return data_.data() + coin * 2 * length_ + slot + length_ + 1;
  }

 private:
  std::size_t length_;
  std::vector<double> data_;
};

struct Sum {
  double total = 0.0;
  int count = 0;

  double sum(int need) const { return count >= need ? total : kNaN; }
  double mean(int need) const { return count >= need ? total / count : kNaN; }
};

// Adds the values that are not missing. Four lanes let the compiler use vector instructions
// without giving up strict floating-point rules.
inline Sum add_valid(const double* first, const double* last) {
  std::array<double, 4> total{}, count{};
  for (; last - first >= 4; first += 4) {
    for (std::size_t k = 0; k < 4; ++k) {
      const bool ok = first[k] == first[k];
      total[k] += ok ? first[k] : 0.0;
      count[k] += ok ? 1.0 : 0.0;
    }
  }
  Sum out{(total[0] + total[1]) + (total[2] + total[3]),
          static_cast<int>(count[0] + count[1] + count[2] + count[3])};
  for (; first != last; ++first) {
    if (*first == *first) {
      out.total += *first;
      ++out.count;
    }
  }
  return out;
}

// Sums over several windows that all end now, longest last, reading each value once.
template <std::size_t N>
std::array<Sum, N> nested_sums(const double* end, const std::array<int, N>& windows) {
  std::array<Sum, N> out;
  Sum running;
  int done = 0;
  for (std::size_t i = 0; i < N; ++i) {
    const Sum part = add_valid(end - windows[i], end - done);
    running.total += part.total;
    running.count += part.count;
    out[i] = running;
    done = windows[i];
  }
  return out;
}

// The median of the last `length` values, kept sorted. Inserting moves at most a few kilobytes.
class RollingMedian {
 public:
  explicit RollingMedian(std::size_t length) : ring_(length, kNaN), sorted_(length) {}

  void push(double x) {
    retire();
    add(x);
  }
  // The two halves of `push`: forget the oldest value, and take in the newest.
  void retire() {
    const double old = ring_[next_];
    ring_[next_] = kNaN;
    if (old == old) {
      double* at = std::lower_bound(sorted_.data(), sorted_.data() + size_, old);
      std::memmove(at, at + 1,
                   sizeof(double) * static_cast<std::size_t>(sorted_.data() + size_ - at - 1));
      --size_;
    }
  }
  void add(double x) {
    ring_[next_] = x;
    next_ = next_ + 1 == ring_.size() ? 0 : next_ + 1;
    if (x == x) {
      double* at = std::upper_bound(sorted_.data(), sorted_.data() + size_, x);
      std::memmove(at + 1, at,
                   sizeof(double) * static_cast<std::size_t>(sorted_.data() + size_ - at));
      *at = x;
      ++size_;
    }
  }

  std::size_t size() const { return size_; }
  // Sorted values, with infinities beyond both ends.
  double sorted(std::ptrdiff_t i) const {
    if (i < 0) return -std::numeric_limits<double>::infinity();
    if (i >= static_cast<std::ptrdiff_t>(size_)) return std::numeric_limits<double>::infinity();
    return sorted_[static_cast<std::size_t>(i)];
  }

  double value(std::size_t need) const {
    if (size_ < need || size_ == 0) return kNaN;
    const std::size_t half = size_ / 2;
    return size_ % 2 ? sorted_[half] : 0.5 * (sorted_[half - 1] + sorted_[half]);
  }

 private:
  std::vector<double> ring_, sorted_;
  std::size_t next_ = 0, size_ = 0;
};

// Ranks from 1, ties sharing their average, missing values left missing. Returns how many ranked.
template <typename T>
std::size_t average_ranks(const T* x, std::size_t n, std::vector<std::size_t>& order, double* out,
                          bool descending = false) {
  std::size_t m = 0;
  for (std::size_t i = 0; i < n; ++i) {
    if (x[i] == x[i]) order[m++] = i;
    else out[i] = kNaN;
  }
  const auto first = order.begin(), last = first + static_cast<std::ptrdiff_t>(m);
  if (descending) std::sort(first, last, [x](auto a, auto b) { return x[a] > x[b]; });
  else std::sort(first, last, [x](auto a, auto b) { return x[a] < x[b]; });
  for (std::size_t i = 0; i < m;) {
    std::size_t j = i;
    while (j + 1 < m && x[order[j + 1]] == x[order[i]]) ++j;
    const double shared = 0.5 * static_cast<double>(i + j) + 1.0;
    for (; i <= j; ++i) out[order[i]] = shared;
  }
  return m;
}

}  // namespace crypto
