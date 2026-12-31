// Time from a finished bar to positions, on a made-up market.
// The clock starts when the bar of every coin is in memory and stops when the new positions are.
// Usage: engine_bench MODELS_DIR [COINS] [HOURS]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "../tests/market.hpp"
#include "crypto/quick_engine.hpp"

using Clock = std::chrono::steady_clock;

struct Times {
  const char* name;
  std::vector<double> micros;

  void add(Clock::time_point since) {
    micros.push_back(std::chrono::duration<double, std::micro>(Clock::now() - since).count());
  }
  void print() {
    std::sort(micros.begin(), micros.end());
    const auto at = [&](double q) {
      return micros[static_cast<std::size_t>(q * static_cast<double>(micros.size() - 1))];
    };
    std::printf("%-22s median %8.1f us   99%% %8.1f us\n", name, at(0.5), at(0.99));
  }
};

// The first engine: everything happens after the bar.
void time_first(const std::string& models, std::size_t coins, std::size_t hours) {
  Market market(coins, 1);
  crypto::Engine engine(coins, 0);
  engine.load({models + "/trees_1.txt", models + "/trees_2.txt"});
  for (int h = 0; h < 800; ++h) engine.features().push(market.next());
  Times push{"one hourly bar", {}}, model{"inputs and forecast", {}}, choose{"optimizer", {}},
      all{"bar to positions", {}};
  for (Times* t : {&push, &model, &choose, &all}) t->micros.reserve(hours);
  std::vector<double> held(coins, 0.0);
  for (std::size_t h = 0; h < hours; ++h) {
    const crypto::Bar bar = market.next();
    const auto start = Clock::now();
    engine.features().push(bar);
    push.add(start);
    const auto forecast = Clock::now();
    engine.forecast();
    model.add(forecast);
    const auto decide = Clock::now();
    held = engine.decide(held);
    choose.add(decide);
    all.add(start);
  }
  std::printf("Four-hourly engine: %zu coins, %zu traded, %zu decisions\n", coins,
              engine.features().rows().size(), hours);
  for (Times* t : {&push, &model, &choose, &all}) t->print();
}

// The hourly engine: what can be done before the bar is done before it. `rehearsals` are run while
// waiting, so that the bar finds the code and the data in the processor's caches.
void time_quick(const std::string& models, std::size_t coins, std::size_t hours, int rehearsals) {
  Market market(coins, 1);
  crypto::QuickEngine engine(coins, 0);
  std::vector<std::string> files;
  for (int i = 0; i < 4; ++i) files.push_back(models + "/hourly/trees_" + std::to_string(i) + ".txt");
  engine.load(files, {0.25, 0.25, 0.25, 0.25});
  std::vector<double> held(coins, 0.0);
  for (int h = 0; h < 800; ++h) {
    const crypto::Bar bar = market.next();
    engine.inputs(bar);
    engine.settle(bar);
  }
  Times inputs{"58 inputs", {}}, model{"forecast", {}}, choose{"optimizer", {}},
      all{"bar to positions", {}}, after{"work after orders", {}};
  for (Times* t : {&inputs, &model, &choose, &all, &after}) t->micros.reserve(hours);
  for (std::size_t h = 0; h < hours; ++h) {
    const crypto::Bar bar = market.next();
    // Rehearsed on other numbers than the real bar's, which nobody knows yet.
    const std::vector<double>& close = market.closes();
    crypto::Bar guess = bar;
    guess.open = guess.high = guess.low = close.data();
    for (int i = 0; i < rehearsals; ++i) engine.rehearse(guess, held.data());
    const auto start = Clock::now();
    engine.inputs(bar);
    inputs.add(start);
    const auto forecast = Clock::now();
    engine.forecast();
    model.add(forecast);
    const auto decide = Clock::now();
    const std::vector<double>& wanted = engine.decide(held.data());
    choose.add(decide);
    all.add(start);
    held = wanted;
    const auto rest = Clock::now();
    engine.settle(bar);
    after.add(rest);
  }
  std::printf("Hourly engine, %d rehearsals: %zu coins, %zu traded, %zu decisions\n", rehearsals,
              coins, engine.rows(), hours);
  for (Times* t : {&inputs, &model, &choose, &all, &after}) t->print();
}

int main(int argc, char** argv) {
  const std::string models = argc > 1 ? argv[1] : "models";
  const std::size_t coins = argc > 2 ? std::strtoul(argv[2], nullptr, 10) : 600;
  const std::size_t hours = argc > 3 ? std::strtoul(argv[3], nullptr, 10) : 2000;
  time_first(models, coins, hours / 4);
  time_quick(models, coins, hours, 0);
  time_quick(models, coins, hours, 2);
}
