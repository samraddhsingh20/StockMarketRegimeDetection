// Time from a finished bar to positions, on a made-up market.
// Usage: engine_bench MODELS_DIR [COINS] [HOURS]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "../tests/market.hpp"
#include "crypto/engine.hpp"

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
    std::printf("%-22s median %8.0f us   99%% %8.0f us\n", name, at(0.5), at(0.99));
  }
};

int main(int argc, char** argv) {
  const std::string models = argc > 1 ? argv[1] : "models";
  const std::size_t coins = argc > 2 ? std::strtoul(argv[2], nullptr, 10) : 600;
  const int hours = argc > 3 ? std::atoi(argv[3]) : 2000;
  Market market(coins, 1);
  crypto::Engine engine(coins, 0);
  engine.load({models + "/trees_1.txt", models + "/trees_2.txt"});
  for (int h = 0; h < 800; ++h) engine.features().push(market.next());

  Times push{"one hourly bar", {}}, inputs{"108 inputs", {}}, model{"inputs and forecast", {}},
      choose{"optimizer", {}}, all{"bar to positions", {}};
  for (Times* t : {&push, &inputs, &model, &choose, &all})
    t->micros.reserve(static_cast<std::size_t>(hours));
  std::vector<double> held(coins, 0.0);
  for (int h = 0; h < hours; ++h) {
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
    const auto again = Clock::now();
    engine.features().compute();
    inputs.add(again);
  }
  std::printf("%zu coins, %zu traded, %d decisions\n", coins, engine.features().rows().size(),
              hours);
  for (Times* t : {&push, &inputs, &model, &choose, &all}) t->print();
}
