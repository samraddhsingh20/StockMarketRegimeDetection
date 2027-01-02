// Small pieces that the compiler can turn into vector instructions on any machine.
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <new>
#include <vector>

namespace crypto {

// 64-byte alignment, one cache line and one AVX-512 register.
template <typename T>
struct Aligned {
  using value_type = T;
  Aligned() = default;
  template <typename U>
  Aligned(const Aligned<U>&) {}
  T* allocate(std::size_t n) {
    return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t{64}));
  }
  void deallocate(T* p, std::size_t) { ::operator delete(p, std::align_val_t{64}); }
  bool operator==(const Aligned&) const { return true; }
};
template <typename T>
using Array = std::vector<T, Aligned<T>>;

// Placed before a loop whose arrays never overlap.
#if defined(__clang__)
#define CRYPTO_VECTOR_LOOP _Pragma("clang loop vectorize(assume_safety)")
#elif defined(__GNUC__)
#define CRYPTO_VECTOR_LOOP _Pragma("GCC ivdep")
#else
#define CRYPTO_VECTOR_LOOP
#endif

// The natural logarithm without branches or tables, after Sun's fdlibm. Within one unit in the last
// place of std::log for normal numbers. Zero gives minus infinity, less than zero not-a-number.
inline double fast_log(double x) {
  constexpr double kInf = std::numeric_limits<double>::infinity();
  constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
  // Split x into 2^k * m with m between sqrt(1/2) and sqrt(2).
  const auto bits = std::bit_cast<std::uint64_t>(x);
  const std::uint64_t shifted = bits - 0x3fe6a09e667f3bcdULL;
  const auto k = static_cast<double>(static_cast<std::int64_t>(shifted) >> 52);
  const double m = std::bit_cast<double>(bits - (shifted & 0xfff0000000000000ULL));
  const double f = m - 1.0, s = f / (2.0 + f), z = s * s, w = z * z;
  const double odd = w * (3.999999999940941908e-01 +
                          w * (2.222219843214978396e-01 + w * 1.531383769920937332e-01));
  const double even =
      z * (6.666666666666735130e-01 +
           w * (2.857142874366239149e-01 +
                w * (1.818357216161805012e-01 + w * 1.479819860511658591e-01)));
  const double half = 0.5 * f * f;
  const double out =
      k * 6.93147180369123816490e-01 -
      ((half - (s * (half + odd + even) + k * 1.90821492927058770002e-10)) - f);
  const double low = x == 0.0 ? -kInf : kNan;
  const double positive = x > 0.0 ? out : low;
  return x == kInf ? kInf : positive;
}

}  // namespace crypto
