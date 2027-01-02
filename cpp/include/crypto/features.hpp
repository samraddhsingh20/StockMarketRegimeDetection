// The model's inputs, updated one hourly bar at a time.
//
// `src/crypto_ml/features.py` computes the same numbers from whole tables of history. This version
// sees only the bar that has just closed, so it cannot look ahead.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "crypto/window.hpp"

namespace crypto {

// One hour for every coin. Missing coins are NaN. `hour` counts hours since 1970 and marks the end
// of the bar, UTC.
struct Bar {
  std::int64_t hour;
  const double *open, *high, *low, *close, *dollars, *variance, *signed_dollars;
};

class Features {
 public:
  static constexpr int kMonth = 720;  // hours: longest look-back, and the history a coin needs
  static constexpr std::size_t kOwn = 50, kMarket = 8, kColumns = 2 * kOwn + kMarket;

  Features(std::size_t coins, std::size_t bitcoin, std::size_t universe = 100);

  // Funding a long paid over one finished UTC day, `day` counted since 1970. Push days in order.
  void push_funding(std::int64_t day, const double* paid);
  void push(const Bar& bar);
  // Fills the table of inputs for the coins that can be traded now.
  void compute();

  // Live only. The live exchange is smaller, so a coin gets the training data's usual volume for
  // its rank, and its age counts from the hour it was first listed there (0: unknown).
  void use_live_scale(std::vector<double> size_by_rank, std::vector<std::int64_t> listed);

  bool ready() const { return seen_ > static_cast<std::size_t>(kMonth); }
  std::size_t coins() const { return coins_; }
  std::int64_t hour() const { return hour_; }
  const std::vector<std::size_t>& rows() const { return rows_; }  // the coin of each row
  const float* row(std::size_t i) const { return table_.data() + i * kColumns; }
  bool tradable(std::size_t coin) const { return tradable_[coin] != 0; }
  double volatility(std::size_t coin) const { return volatility_[coin]; }  // a day's, past week
  double beta(std::size_t coin) const { return beta_[coin]; }
  double rank(std::size_t coin) const { return rank_[coin]; }  // 1 is the most traded
  static const std::vector<std::string>& names();

 private:
  void coin_row(std::size_t coin, float* out) const;
  double week_volatility(std::size_t coin) const;

  std::size_t coins_, bitcoin_, universe_;
  std::size_t seen_ = 0, slot_ = 0;
  std::int64_t hour_ = 0;
  History close_, high_, low_, log_, move_, own_, dollars_, weighted_, variance_, signed_;
  History market_, reverse_, thin_;
  std::vector<RollingMedian> daily_dollars_;
  std::vector<double> volume_, rank_, beta_, volatility_, sum_move_, sum_product_;
  std::vector<int> count_move_, count_product_;
  std::vector<std::int64_t> age_;
  std::vector<unsigned char> tradable_;
  std::vector<double> funding_;  // the last seven days by coins
  std::vector<std::int64_t> funding_day_;
  std::vector<std::size_t> rows_, order_;
  std::vector<double> scratch_rank_;
  std::vector<float> scratch_column_, table_;
  std::vector<double> size_by_rank_;
  std::vector<std::int64_t> listed_;
};

}  // namespace crypto
