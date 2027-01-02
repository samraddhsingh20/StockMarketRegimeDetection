// From forecasts to positions: the best expected profit after risk and the cost of trading.
#pragma once

#include <cstddef>
#include <vector>

namespace crypto {

// What a trade costs, by the coin's volume rank: fee, spread and impact, as a share of its size.
inline double trade_cost(double rank) {
  return rank <= 5 ? 0.0007 : rank <= 20 ? 0.0010 : 0.0015;
}

struct Limits {
  double cap = 0.05;            // most in one coin, as a share of capital
  double gross = 1.0;           // longs plus shorts
  double risk_aversion = 60.0;  // how much a day's variance counts against a day's profit
  double trade_penalty = 4.0;   // a forecast must be worth this many times the cost of using it
  double least_volatility = 0.02, most_volatility = 0.30;
  std::size_t fewest_coins = 20;
};

struct Coin {
  double held;        // now, as a share of capital
  double signal;      // the forecast. NaN when there is none
  double volatility;  // a day's
  double beta;
  double cost;        // of a trade, as a share of its size
  bool tradable;
};

// Maximises  profit'w - risk/2 * sum(variance * w^2) - penalty * cost'|w - held|
// with zero net dollars and zero beta. For fixed prices of those two limits every coin has a closed
// form: move only as far as the last trade that still pays, and otherwise stay. The two prices are
// found by damped Newton steps on a 2 by 2 system.
class Optimizer {
 public:
  explicit Optimizer(std::size_t coins, Limits limits = {});
  // Writes the wanted positions. Coins that left the universe are sold off in halves.
  void solve(const std::vector<Coin>& coins, std::vector<double>& wanted);
  int steps() const { return steps_; }  // taken by the last solve

 private:
  struct Item {
    double profit, risk, beta, held, pay, now;
    std::size_t coin;
  };
  Limits limits_;
  std::vector<Item> items_;
  int steps_ = 0;
};

}  // namespace crypto
