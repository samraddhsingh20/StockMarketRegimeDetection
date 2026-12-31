// The whole decision: a bar goes in, positions come out.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "crypto/features.hpp"
#include "crypto/forest.hpp"
#include "crypto/optimizer.hpp"

namespace crypto {

inline constexpr int kStep = 4;  // hours between decisions

// What an account needs to know from a strategy.
class Strategy {
 public:
  virtual ~Strategy() = default;
  // Positions as shares of capital, given what is held.
  virtual const std::vector<double>& decide(const std::vector<double>& held) = 0;
  virtual double rank(std::size_t coin) const = 0;  // by volume at the last bar, 1 is the most
};

class Engine : public Strategy {
 public:
  Engine(std::size_t coins, std::size_t bitcoin, std::size_t universe = 100);

  // Replaces the model by the average of these files.
  void load(const std::vector<std::string>& files);
  Features& features() { return features_; }
  const Features& features() const { return features_; }

  // Computes the inputs and a forecast for each coin. Other coins get NaN.
  void forecast();
  // Call after `forecast`.
  const std::vector<double>& decide(const std::vector<double>& held) override;
  double rank(std::size_t coin) const override { return features_.rank(coin); }

  const std::vector<double>& forecasts() const { return forecasts_; }
  const Optimizer& optimizer() const { return optimizer_; }

 private:
  Features features_;
  std::vector<Forest> forests_;
  Optimizer optimizer_;
  std::vector<double> forecasts_, wanted_, one_, totals_;
  std::vector<Coin> coins_;
};

}  // namespace crypto
