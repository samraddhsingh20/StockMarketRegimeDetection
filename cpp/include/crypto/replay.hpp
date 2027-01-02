// Runs the engine over history, one bar at a time, and keeps the account.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "crypto/engine.hpp"
#include "crypto/quick_engine.hpp"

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
  void decide(Strategy& engine, const double* price);
  // At the end of the next hour. `funding` is what a long pays until the next decision.
  void execute(Strategy& engine, const Bar& bar, const double* funding, std::vector<Period>& out);
  bool waiting() const { return waiting_; }
  void stop() { stopped_ = true; }  // mark what is held once more, and trade no further

 private:
  Marking marking_;
  bool waiting_ = false, open_ = false, stopped_ = false;
  std::vector<double> units_, last_, orders_, held_;
  Period now_{};
};

// Tables of hours (or days) by coins, row by row.
struct Past {
  std::int64_t first_hour, hours;
  const double* const* fields;  // the seven of `Bar`
  std::int64_t first_day, days;
  const double* funding;

  Bar bar(std::int64_t row, std::size_t coins) const;
};

// The models to use, each from its hour on.
struct Schedule {
  std::vector<std::int64_t> hours;
  std::vector<std::vector<std::string>> files;
  std::vector<std::vector<double>> weights;  // of the files, for the hourly strategy
};

// Trades from `start` until `stop`, which is not included, with an engine that has seen nothing.
std::vector<Period> replay(Engine& engine, const Past& past, const Schedule& models,
                           std::int64_t start, std::int64_t stop, Marking marking);
std::vector<Period> replay(QuickEngine& engine, const Past& past, const Schedule& models,
                           std::int64_t start, std::int64_t stop, Marking marking);

}  // namespace crypto
