// A made-up market for the test and the benchmark.
#pragma once

#include <array>
#include <cmath>
#include <random>
#include <vector>

#include "crypto/features.hpp"

class Market {
 public:
  Market(std::size_t coins, unsigned seed) : random_(seed), price_(coins, 100.0), size_(coins) {
    for (auto& f : fields_) f.resize(coins);
    for (std::size_t i = 0; i < coins; ++i) size_[i] = std::exp(14.0 + 3.0 * normal_(random_));
  }

  crypto::Bar next() {
    const double market = 0.004 * normal_(random_);
    for (std::size_t i = 0; i < price_.size(); ++i) {
      const double open = price_[i], move = market + 0.006 * normal_(random_);
      const double close = price_[i] = open * std::exp(move);
      const double dollars = size_[i] * std::exp(0.5 * normal_(random_));
      const std::array<double, 7> values{open, std::max(open, close) * 1.001,
                                         std::min(open, close) * 0.999, close, dollars,
                                         move * move, move > 0 ? dollars : -dollars};
      for (std::size_t f = 0; f < 7; ++f) fields_[f][i] = values[f];
    }
    ++hour_;
    return {hour_, fields_[0].data(), fields_[1].data(), fields_[2].data(), fields_[3].data(),
            fields_[4].data(), fields_[5].data(), fields_[6].data()};
  }

  std::vector<double>& field(std::size_t f) { return fields_[f]; }
  std::vector<double>& closes() { return fields_[3]; }

 private:
  std::mt19937_64 random_;
  std::normal_distribution<double> normal_;
  std::vector<double> price_, size_;
  std::array<std::vector<double>, 7> fields_;
  std::int64_t hour_ = 24 * 20000;
};
