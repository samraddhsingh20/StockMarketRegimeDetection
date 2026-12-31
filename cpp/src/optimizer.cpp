#include "crypto/optimizer.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace crypto {

Optimizer::Optimizer(std::size_t coins, Limits limits) : limits_(limits) { items_.reserve(coins); }

void Optimizer::solve(const std::vector<Coin>& coins, std::vector<double>& wanted) {
  if (wanted.size() != coins.size()) throw std::invalid_argument("optimizer: wrong lengths");
  items_.clear();
  steps_ = 0;
  double signals = 0.0, other_dollars = 0.0, other_beta = 0.0;
  for (std::size_t i = 0; i < coins.size(); ++i) {
    const Coin& c = coins[i];
    const double beta = c.beta == c.beta ? c.beta : 1.0;
    if (c.tradable && std::isfinite(c.signal) && c.volatility > 0.002) {
      const double vol = std::clamp(c.volatility, limits_.least_volatility, limits_.most_volatility);
      items_.push_back({c.signal, vol, beta, c.held, limits_.trade_penalty * c.cost, c.held, i});
      signals += c.signal;
    } else {
      wanted[i] = c.held * 0.5;
      other_dollars += wanted[i];
      other_beta += wanted[i] * beta;
    }
  }
  if (items_.size() < limits_.fewest_coins) {
    for (const Item& x : items_) wanted[x.coin] = x.held * 0.5;
    return;
  }

  const double n = static_cast<double>(items_.size()), average = signals / n;
  double risks = 0.0;
  for (Item& x : items_) {
    const double vol = x.risk;
    x.profit = (x.profit - average) * vol;
    x.risk = limits_.risk_aversion * vol * vol;
    risks += x.risk;
  }
  const double ridge = (0.02 * n + 1e-3) / (risks / n);

  double dollar_price = 0.0, beta_price = 0.0;
  for (; steps_ < 60; ++steps_) {
    double dollars = other_dollars, beta = other_beta;
    double a = ridge, b = 0.0, d = ridge;  // the slope matrix [a b; b d]
    for (Item& x : items_) {
      const double best = (x.profit - dollar_price - x.beta * beta_price) / x.risk;
      const double up = best - x.pay / x.risk, down = best + x.pay / x.risk;
      const double aim = up > x.held ? up : down < x.held ? down : x.held;
      x.now = std::clamp(aim, -limits_.cap, limits_.cap);
      dollars += x.now;
      beta += x.beta * x.now;
      if (x.now != x.held && std::abs(x.now) < limits_.cap) {
        a += 1.0 / x.risk;
        b += x.beta / x.risk;
        d += x.beta * x.beta / x.risk;
      }
    }
    if (std::max(std::abs(dollars), std::abs(beta)) < 1e-3) break;
    const double determinant = a * d - b * b;
    dollar_price += 0.7 * (d * dollars - b * beta) / determinant;
    beta_price += 0.7 * (a * beta - b * dollars) / determinant;
  }

  double gross = 0.0;
  for (const Item& x : items_) gross += std::abs(x.now);
  const double scale = std::min(1.0, limits_.gross / std::max(gross, 1e-12));
  for (const Item& x : items_) wanted[x.coin] = x.now * scale;
}

}  // namespace crypto
