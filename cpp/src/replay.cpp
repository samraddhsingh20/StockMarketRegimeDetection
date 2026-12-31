#include "crypto/replay.hpp"

#include <cmath>

namespace crypto {
namespace {
constexpr double kDelisted = 0.02;  // lost on a position whose prices stop
}

Account::Account(std::size_t coins, Marking marking)
    : marking_(marking), units_(coins), last_(coins, kNaN), orders_(coins), held_(coins) {}

void Account::decide(Engine& engine, const double* price) {
  waiting_ = true;
  if (marking_ == Marking::kExecution || stopped_) return;
  for (std::size_t i = 0; i < units_.size(); ++i)
    held_[i] = units_[i] == 0.0 ? 0.0 : units_[i] * (std::isfinite(price[i]) ? price[i] : last_[i]);
  const std::vector<double>& wanted = engine.decide(held_);
  for (std::size_t i = 0; i < units_.size(); ++i)
    orders_[i] = std::isfinite(price[i]) ? (wanted[i] - held_[i]) / price[i] : 0.0;
}

void Account::execute(Engine& engine, const Bar& bar, const double* funding,
                      std::vector<Period>& out) {
  waiting_ = false;
  const auto price = [&bar](std::size_t i) {
    return (bar.open[i] + bar.high[i] + bar.low[i] + bar.close[i]) / 4;
  };
  // Close the period that has been running since the last trade.
  for (std::size_t i = 0; i < units_.size(); ++i) {
    const double p = price(i);
    if (units_[i] != 0.0) {
      if (std::isfinite(p)) {
        now_.price += units_[i] * (p - last_[i]);
      } else {
        now_.cost += kDelisted * std::abs(units_[i] * last_[i]);
        units_[i] = 0.0;
      }
    }
    last_[i] = p;
    held_[i] = units_[i] == 0.0 ? 0.0 : units_[i] * p;
  }
  if (open_) out.push_back(now_);
  open_ = !stopped_;
  if (stopped_) return;

  if (marking_ == Marking::kExecution) {
    const std::vector<double>& wanted = engine.decide(held_);
    for (std::size_t i = 0; i < units_.size(); ++i)
      orders_[i] = std::isfinite(last_[i]) ? (wanted[i] - held_[i]) / last_[i] : 0.0;
  }
  now_ = Period{static_cast<double>(bar.hour - 1), 0, 0, 0, 0, 0, 0, 0};
  for (std::size_t i = 0; i < units_.size(); ++i) {
    if (!std::isfinite(last_[i])) continue;
    const double size = std::abs(orders_[i]) * last_[i];
    units_[i] += orders_[i];
    now_.traded += size;
    now_.cost += size * trade_cost(engine.features().rank(i));
    now_.gross += std::abs(units_[i]) * last_[i];
    now_.exposure += units_[i] * last_[i];
    now_.coins += std::abs(units_[i]) * last_[i] > 1e-4;
    if (funding[i] == funding[i]) now_.funding -= units_[i] * last_[i] * funding[i];
  }
}

}  // namespace crypto
