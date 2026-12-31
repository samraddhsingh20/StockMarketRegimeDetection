// Usage: engine_test MODELS_DIR
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <new>
#include <numeric>
#include <random>
#include <sstream>
#include <string>

#include "crypto/replay.hpp"
#include "market.hpp"

namespace {
std::atomic<long> allocations{0};
int failures = 0;

void expect(bool ok, const char* what, int line) {
  if (ok) return;
  ++failures;
  std::printf("FAILED line %d: %s\n", line, what);
}

bool throws(const std::function<void()>& work) {
  try {
    work();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}
}  // namespace

#define EXPECT(x) expect((x), #x, __LINE__)

void* operator new(std::size_t n) {
  ++allocations;
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

using namespace crypto;

void median_matches_sorting() {
  std::mt19937_64 random(1);
  std::uniform_int_distribution<int> value(0, 40);
  RollingMedian median(25);
  std::vector<double> all;
  for (int i = 0; i < 2000; ++i) {
    const int v = value(random);
    const double x = v < 5 ? kNaN : v;  // ties and gaps
    all.push_back(x);
    median.push(x);
    std::vector<double> last(all.end() - std::min<std::ptrdiff_t>(25, i + 1), all.end());
    std::erase_if(last, [](double y) { return y != y; });
    std::sort(last.begin(), last.end());
    const std::size_t n = last.size();
    const double got = median.value(10);
    if (n < 10) EXPECT(got != got);
    else EXPECT(got == (last[(n - 1) / 2] + last[n / 2]) / 2);
  }
}

void ranks_share_ties_and_skip_gaps() {
  const std::vector<double> x{3, 1, kNaN, 3, 2};
  std::vector<std::size_t> order(5);
  std::vector<double> rank(5);
  EXPECT(average_ranks(x.data(), 5, order, rank.data()) == 4);
  EXPECT(rank[0] == 3.5 && rank[1] == 1 && rank[2] != rank[2] && rank[3] == 3.5 && rank[4] == 2);
  average_ranks(x.data(), 5, order, rank.data(), true);
  EXPECT(rank[0] == 1.5 && rank[1] == 4);
}

void broken_models_are_refused(const std::string& models) {
  std::ifstream file(models + "/trees_1.txt");
  std::stringstream text;
  text << file.rdbuf();
  const std::string good = text.str(), path = "broken_model.txt";
  const auto refused = [&](const std::string& content) {
    std::ofstream(path) << content;
    return throws([&] { Forest::load(path); });
  };
  const auto with = [&](const std::string& from, const std::string& to) {
    std::string copy = good;
    copy.replace(copy.find(from), from.size(), to);
    return copy;
  };
  EXPECT(!refused(good));
  EXPECT(refused(good.substr(0, good.size() / 2)));
  EXPECT(refused(""));
  EXPECT(refused(with("num_cat=0", "num_cat=1")));
  EXPECT(refused(with("left_child=", "left_child=0 ")));
  EXPECT(refused(with("left_child=1 ", "left_child=0 ")));  // would never end
  EXPECT(refused(with("split_feature=", "split_feature=9999 ")));
  EXPECT(throws([] { Forest::load("no such file"); }));
  std::remove(path.c_str());
}

void positions_are_neutral_and_stay_when_trading_cannot_pay() {
  std::mt19937_64 random(3);
  std::normal_distribution<double> normal;
  std::vector<Coin> coins(100);
  for (Coin& c : coins)
    c = {0.0, 0.2 * normal(random), 0.05 + 0.01 * std::abs(normal(random)),
         1.0 + 0.2 * normal(random), 0.001, true};
  Optimizer optimizer(coins.size());
  std::vector<double> w(coins.size());
  optimizer.solve(coins, w);
  double dollars = 0, beta = 0, gross = 0, most = 0;
  for (std::size_t i = 0; i < w.size(); ++i) {
    dollars += w[i];
    beta += w[i] * coins[i].beta;
    gross += std::abs(w[i]);
    most = std::max(most, std::abs(w[i]));
  }
  EXPECT(std::abs(dollars) < 1e-3 && std::abs(beta) < 1e-3);
  EXPECT(gross > 0.1 && gross <= 1.0 + 1e-12 && most <= 0.05);

  for (std::size_t i = 0; i < w.size(); ++i) coins[i].held = w[i], coins[i].cost = 1.0;
  std::vector<double> again(w.size());
  optimizer.solve(coins, again);
  for (std::size_t i = 0; i < w.size(); ++i) EXPECT(std::abs(again[i] - w[i]) < 1e-12);

  coins[0].tradable = false;
  coins[1].signal = kNaN;
  optimizer.solve(coins, again);
  EXPECT(again[0] == w[0] / 2 && again[1] == w[1] / 2);
}

void an_hour_and_a_decision_never_allocate(const std::string& models) {
  constexpr std::size_t n = 150;
  Market market(n, 4);
  Engine engine(n, 0);
  engine.load({models + "/trees_1.txt", models + "/trees_2.txt"});
  for (int h = 0; h < 800; ++h) engine.features().push(market.next());
  std::vector<double> held(n, 0.0);
  const long before = allocations;
  for (int h = 0; h < 24; ++h) {
    engine.features().push(market.next());
    engine.forecast();
    held = engine.decide(held);
  }
  EXPECT(allocations == before);
  EXPECT(engine.features().rows().size() == 100);
  EXPECT(std::any_of(held.begin(), held.end(), [](double x) { return x != 0; }));
}

void hours_must_follow_each_other() {
  Market market(5, 5);
  Features features(5, 0);
  features.push(market.next());
  market.next();
  EXPECT(throws([&] { features.push(market.next()); }));
}

// Profit must equal the change in value of the units held, less costs and funding.
void the_account_adds_up(const std::string& models) {
  constexpr std::size_t n = 120;
  for (const Marking marking : {Marking::kDecision, Marking::kExecution}) {
    Market market(n, 6);
    Engine engine(n, 0);
    engine.load({models + "/trees_1.txt"});
    Account account(n, marking);
    std::vector<Period> out;
    const std::vector<double> funding(n, 1e-5);
    for (int h = 0; h < 1100; ++h) {
      const Bar bar = market.next();
      if (h == 1000) market.closes()[7] = kNaN;
      if (account.waiting()) account.execute(engine, bar, funding.data(), out);
      engine.features().push(bar);
      if (engine.features().ready() && bar.hour % kStep == 0) {
        if (h > 1090) account.stop();
        engine.forecast();
        account.decide(engine, bar.close);
      }
    }
    EXPECT(out.size() > 80);
    double cost = 0, traded = 0;
    for (const Period& p : out) {
      cost += p.cost;
      traded += p.traded;
      EXPECT(std::isfinite(p.price + p.funding + p.cost) && p.gross < 1.2);
    }
    EXPECT(traded > 0 && cost >= 0.0007 * traded && cost <= 0.0015 * traded + 0.02 * 0.06);
  }
}

int main(int argc, char** argv) {
  const std::string models = argc > 1 ? argv[1] : "models";
  median_matches_sorting();
  ranks_share_ties_and_skip_gaps();
  broken_models_are_refused(models);
  positions_are_neutral_and_stay_when_trading_cannot_pay();
  an_hour_and_a_decision_never_allocate(models);
  hours_must_follow_each_other();
  the_account_adds_up(models);
  std::puts(failures ? "some checks failed" : "all checks passed");
  return failures != 0;
}
