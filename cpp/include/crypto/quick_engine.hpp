// The hourly strategy, built to answer soon after a bar arrives.
//
// Work is split in two. `settle` runs after the orders are out and does everything that does not
// need the next bar: it adds up each window except its newest hour. `on_bar` then only adds that
// hour, evaluates the trees and solves for the positions. The answers are the same as from summing
// everything at once.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "crypto/engine.hpp"
#include "crypto/quick_forest.hpp"
#include "crypto/vector.hpp"

namespace crypto {

class QuickEngine : public Strategy {
 public:
  static constexpr std::size_t kInputs = Features::kOwn + Features::kMarket;

  QuickEngine(std::size_t coins, std::size_t bitcoin, std::size_t universe = 100);

  static const std::vector<std::string>& names();
  void load(const std::vector<std::string>& files, const std::vector<double>& weights);
  void use_live_scale(std::vector<double> size_by_rank, std::vector<std::int64_t> listed);
  void push_funding(std::int64_t day, const double* paid);

  // The part that is waited for. `held` are shares of capital at the bar's close. Needs a `settle`
  // since the last bar.
  const std::vector<double>& on_bar(const Bar& bar, const double* held);
  // Its three steps, which can also be called one by one.
  void inputs(const Bar& bar);
  void forecast();
  const std::vector<double>& decide(const double* held);
  const std::vector<double>& decide(const std::vector<double>& held) override {
    return decide(held.data());
  }

  // The part that is not. Call it after each bar, with the same bar.
  void settle(const Bar& bar);
  // Answers as if `bar` were the next hour, then forgets it. Doing this while waiting keeps the
  // code and the data in the processor's fastest memory, where the real bar will find them.
  const std::vector<double>& rehearse(Bar bar, const double* held);

  bool ready() const { return seen_ > static_cast<std::size_t>(Features::kMonth); }
  // Up to date after `settle`.
  double rank(std::size_t coin) const override { return rank_[coin]; }
  std::size_t coins() const { return coins_; }
  std::size_t rows() const { return count_; }
  std::size_t coin(std::size_t row) const { return slot_coin_[row_slot_[row]]; }
  float input(std::size_t row, std::size_t i) const { return table_[i * kSlots + row_slot_[row]]; }
  float forecast(std::size_t row) const { return forecast_[row_slot_[row]]; }
  double volatility(std::size_t row) const { return volatility_[row_slot_[row]]; }
  double beta(std::size_t coin) const { return beta_[coin]; }  // up to date after `settle`
  int steps() const { return steps_; }  // of the search for the last positions

 private:
  using Doubles = Array<double>;
  void choose_slots();
  void prepare();        // window sums for the coins in the slots
  void prepare_known();  // their funding and age, which the calendar decides
  double new_beta(std::size_t coin) const;

  std::size_t coins_, padded_, bitcoin_, universe_, seen_ = 0, slot_ = 0;
  std::int64_t hour_ = 0;
  bool settled_ = true;

  // Every coin.
  History high_, low_, log_, move_, own_, dollars_, weighted_, variance_, signed_, reverse_, thin_;
  History market_;
  std::vector<RollingMedian> medians_;
  Doubles last_log_, last_move_, log_now_, move_now_, volume_, key_, beta_, day_now_;
  Doubles day_sum_, day_count_, median_low_, median_mid_, median_high_, median_low2_,
      median_none_, median_half_;
  Doubles move_sum_, move_count_, product_sum_, product_count_, age_, rank_;
  std::vector<std::uint32_t> order_;

  // The coins in the slots: those that could be traded in the next hour.
  std::size_t used_ = 0;
  std::vector<std::uint32_t> slot_coin_, slot_of_, row_slot_;
  std::size_t count_ = 0;
  Doubles before_;  // what `prepare` adds up, kSlots for each quantity
  Doubles now_;     // the new bar and what is computed from it
  Array<float> table_, forecast_;
  Doubles volatility_, slot_beta_, slot_rank_;
  double market_now_ = kNaN, market_average_ = kNaN, market_spread_ = kNaN;

  std::vector<double> funding_;
  std::vector<std::int64_t> funding_day_;
  std::vector<double> size_by_rank_;
  std::vector<std::int64_t> listed_;
  QuickForest forest_;
  Limits limits_;
  std::vector<double> wanted_;
  int steps_ = 0;
};

}  // namespace crypto
