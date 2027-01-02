#include "crypto/engine.hpp"

#include <algorithm>
#include <stdexcept>

namespace crypto {

Engine::Engine(std::size_t coins, std::size_t bitcoin, std::size_t universe)
    : features_(coins, bitcoin, universe), optimizer_(coins), forecasts_(coins, kNaN),
      wanted_(coins), one_(coins), totals_(coins), coins_(coins) {}

void Engine::load(const std::vector<std::string>& files) {
  if (files.empty()) throw std::invalid_argument("no model files");
  std::vector<Forest> fresh;
  for (const std::string& file : files) {
    fresh.push_back(Forest::load(file));
    if (fresh.back().features() != Features::names())
      throw std::runtime_error("the model and the engine disagree about the inputs: " + file);
  }
  forests_ = std::move(fresh);
}

void Engine::forecast() {
  if (forests_.empty()) throw std::logic_error("no model is loaded");
  features_.compute();
  std::fill(forecasts_.begin(), forecasts_.end(), kNaN);
  const auto& rows = features_.rows();
  std::fill(totals_.begin(), totals_.end(), 0.0);
  // The average of the forests, each summed on its own first, as LightGBM does.
  for (const Forest& forest : forests_) {
    std::fill(one_.begin(), one_.end(), 0.0);
    forest.add(features_.row(0), rows.size(), Features::kColumns, one_.data());
    for (std::size_t j = 0; j < rows.size(); ++j) totals_[j] += one_[j];
  }
  for (std::size_t j = 0; j < rows.size(); ++j)
    forecasts_[rows[j]] = totals_[j] / static_cast<double>(forests_.size());
}

const std::vector<double>& Engine::decide(const std::vector<double>& held) {
  if (held.size() != coins_.size()) throw std::invalid_argument("held: wrong length");
  for (std::size_t i = 0; i < coins_.size(); ++i)
    coins_[i] = {held[i],
                 forecasts_[i],
                 features_.volatility(i),
                 features_.beta(i),
                 trade_cost(features_.rank(i)),
                 features_.tradable(i)};
  optimizer_.solve(coins_, wanted_);
  return wanted_;
}

}  // namespace crypto
