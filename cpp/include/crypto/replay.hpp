// Runs the engine over history, one bar at a time, and keeps the account.
#pragma once

#include <vector>

#include "crypto/engine.hpp"

namespace crypto {

// When the size of an order is fixed.
enum class Marking {
  kDecision,   // from prices known at the decision, as live trading must do
  kExecution,  // from the price it trades at, as the research code does
};

struct Period {
  double hour, price, funding, cost, traded, gross;  // shares of capital
  double exposure, coins;  // longs less shorts, and how many coins are held
};

// Capital is not compounded. An order is decided at the end of an hour and trades at the average
// of the next hour's open, high, low and close.
class Account {
 public:
  Account(std::size_t coins, Marking marking);

  // At the end of a decision hour. `price` is the close.
  void decide(Engine& engine, const double* price);
  // At the end of the next hour. `funding` is what a long pays until the next decision.
  void execute(Engine& engine, const Bar& bar, const double* funding, std::vector<Period>& out);
  bool waiting() const { return waiting_; }
  void stop() { stopped_ = true; }  // mark what is held once more, and trade no further

 private:
  Marking marking_;
  bool waiting_ = false, open_ = false, stopped_ = false;
  std::vector<double> units_, last_, orders_, held_;
  Period now_{};
};

}  // namespace crypto
