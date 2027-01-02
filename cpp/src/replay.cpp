#include "crypto/replay.hpp"

#include <cmath>

namespace crypto {
namespace {
constexpr double kDelisted = 0.02;  // lost on a position whose prices stop
}

Account::Account(std::size_t coins, Marking marking)
    : marking_(marking), units_(coins), last_(coins, kNaN), orders_(coins), held_(coins) {}

void Account::decide(Strategy& engine, const double* price) {
  waiting_ = true;
  if (marking_ == Marking::kExecution || stopped_) return;
  for (std::size_t i = 0; i < units_.size(); ++i)
    held_[i] = units_[i] == 0.0 ? 0.0 : units_[i] * (std::isfinite(price[i]) ? price[i] : last_[i]);
  const std::vector<double>& wanted = engine.decide(held_);
  for (std::size_t i = 0; i < units_.size(); ++i)
    orders_[i] = std::isfinite(price[i]) ? (wanted[i] - held_[i]) / price[i] : 0.0;
}

void Account::execute(Strategy& engine, const Bar& bar, const double* funding,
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
    now_.cost += size * trade_cost(engine.rank(i));
    now_.gross += std::abs(units_[i]) * last_[i];
    now_.exposure += units_[i] * last_[i];
    now_.coins += std::abs(units_[i]) * last_[i] > 1e-4;
    if (funding[i] == funding[i]) now_.funding -= units_[i] * last_[i] * funding[i];
  }
}

Bar Past::bar(std::int64_t row, std::size_t coins) const {
  const auto at = static_cast<std::size_t>(row) * coins;
  return {first_hour + row, fields[0] + at, fields[1] + at, fields[2] + at,
          fields[3] + at,   fields[4] + at, fields[5] + at, fields[6] + at};
}

namespace {

// How each engine takes a bar in, and what it does once the decision is out.
struct FourHourly {
  static constexpr int kEvery = kStep;
  Engine& engine;
  std::size_t coins() const { return engine.features().coins(); }
  void funding(std::int64_t day, const double* paid) { engine.features().push_funding(day, paid); }
  void take(const Bar& bar) { engine.features().push(bar); }
  bool ready() const { return engine.features().ready(); }
  void load(const Schedule& models, std::size_t i) { engine.load(models.files[i]); }
  void finish(const Bar&) {}
};

struct Hourly {
  static constexpr int kEvery = 1;
  QuickEngine& engine;
  std::size_t coins() const { return engine.coins(); }
  void funding(std::int64_t day, const double* paid) { engine.push_funding(day, paid); }
  void take(const Bar& bar) { engine.inputs(bar); }
  bool ready() const { return engine.ready(); }
  void load(const Schedule& models, std::size_t i) {
    engine.load(models.files[i], models.weights[i]);
  }
  void finish(const Bar& bar) { engine.settle(bar); }
};

template <typename Runner>
std::vector<Period> run(Runner runner, const Past& past, const Schedule& models,
                        std::int64_t start, std::int64_t stop, Marking marking) {
  const std::size_t coins = runner.coins();
  Account account(coins, marking);
  std::vector<Period> periods;
  periods.reserve(static_cast<std::size_t>(past.hours / Runner::kEvery + 1));
  std::vector<double> rate(coins);
  std::size_t model = 0;
  for (std::int64_t h = 0; h < past.hours; ++h) {
    const Bar bar = past.bar(h, coins);
    if (account.waiting()) {
      // The research code's convention: the day's funding is spread evenly over the day.
      const std::int64_t day = (bar.hour - 1) / 24 - past.first_day;
      for (std::size_t i = 0; i < coins; ++i)
        rate[i] = day >= 0 && day < past.days
                      ? past.funding[static_cast<std::size_t>(day) * coins + i] *
                            Runner::kEvery / 24
                      : 0.0;
      account.execute(runner.engine, bar, rate.data(), periods);
      if (bar.hour > stop) break;
    }
    if (bar.hour % 24 == 0) {
      const std::int64_t ended = bar.hour / 24 - 1 - past.first_day;
      if (ended >= 0 && ended < past.days)
        runner.funding(ended + past.first_day,
                       past.funding + static_cast<std::size_t>(ended) * coins);
    }
    runner.take(bar);
    if (bar.hour % Runner::kEvery == 0 && bar.hour >= start && runner.ready()) {
      if (bar.hour >= stop) account.stop();
      while (model < models.hours.size() && models.hours[model] <= bar.hour)
        runner.load(models, model++);
      runner.engine.forecast();
      account.decide(runner.engine, bar.close);
    }
    runner.finish(bar);
  }
  return periods;
}

}  // namespace

std::vector<Period> replay(Engine& engine, const Past& past, const Schedule& models,
                           std::int64_t start, std::int64_t stop, Marking marking) {
  return run(FourHourly{engine}, past, models, start, stop, marking);
}

std::vector<Period> replay(QuickEngine& engine, const Past& past, const Schedule& models,
                           std::int64_t start, std::int64_t stop, Marking marking) {
  return run(Hourly{engine}, past, models, start, stop, marking);
}

}  // namespace crypto
