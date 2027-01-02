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

[[gnu::noinline]] void* operator new(std::size_t n) {
  ++allocations;
  if (void* p = std::malloc(n ? n : 1)) return p;
  throw std::bad_alloc();
}
[[gnu::noinline]] void* operator new(std::size_t n, std::align_val_t align) {
  ++allocations;
  const auto a = static_cast<std::size_t>(align);
  if (void* p = std::aligned_alloc(a, (n + a) / a * a)) return p;
  throw std::bad_alloc();
}
[[gnu::noinline]] void operator delete(void* p) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete(void* p, std::size_t) noexcept { std::free(p); }
[[gnu::noinline]] void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }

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

// A made-up forest in LightGBM's format: `trees` complete trees of `levels` levels.
std::string write_forest(const std::string& path, int trees, int levels, unsigned seed) {
  std::mt19937 random(seed);
  const auto& names = QuickEngine::names();
  std::ofstream file(path);
  file << "tree\nversion=v4\nnum_class=1\nmax_feature_idx=" << names.size() - 1
       << "\nobjective=regression\nfeature_names=";
  for (std::size_t i = 0; i < names.size(); ++i) file << (i ? " " : "") << names[i];
  file << "\n\n";
  const int nodes = (1 << levels) - 1;
  for (int t = 0; t < trees; ++t) {
    std::ostringstream feature, threshold, decision, left, right, leaf;
    for (int i = 0; i < nodes; ++i) {
      feature << random() % names.size() << ' ';
      threshold << (static_cast<int>(random() % 41) - 20) * 0.1 << ' ';
      decision << (random() % 2 ? 8 : 10) << ' ';  // where missing values go
      const auto child = [&](int c) { return c < nodes ? c : -(c - nodes) - 1; };
      left << child(2 * i + 1) << ' ';
      right << child(2 * i + 2) << ' ';
    }
    for (int i = 0; i <= nodes; ++i) leaf << (static_cast<int>(random() % 2001) - 1000) * 1e-5 << ' ';
    file << "Tree=" << t << "\nnum_leaves=" << nodes + 1 << "\nnum_cat=0\nsplit_feature="
         << feature.str() << "\nthreshold=" << threshold.str() << "\ndecision_type="
         << decision.str() << "\nleft_child=" << left.str() << "\nright_child=" << right.str()
         << "\nleaf_value=" << leaf.str() << "\nshrinkage=1\n\n";
  }
  file << "end of trees\n";
  return path;
}

void fast_logarithm_is_exact_enough() {
  std::mt19937_64 random(11);
  std::uniform_real_distribution<double> power(-300, 300);
  double worst = 0;
  for (int i = 0; i < 100000; ++i) {
    const double x = i % 2 ? std::pow(10, power(random)) : 1.0 + 1e-3 * power(random) / 300;
    const double want = std::log(x);
    if (want != 0) worst = std::max(worst, std::abs(fast_log(x) / want - 1));
  }
  EXPECT(worst < 1e-15);
  EXPECT(fast_log(0.0) == -std::numeric_limits<double>::infinity() && std::isnan(fast_log(-1.0)));
  EXPECT(std::isnan(fast_log(kNaN)) && std::isinf(fast_log(1.0 / 0.0)) && fast_log(1.0) == 0);
}

void quick_trees_match_walking_them() {
  const auto& names = QuickEngine::names();
  const std::vector<std::string> files{write_forest("quick_1.txt", 70, 4, 1),
                                       write_forest("quick_2.txt", 33, 3, 2)};
  const std::vector<double> weights{0.7, 0.4};
  QuickForest quick(files, weights, names);
  EXPECT(quick.trees() == 103);
  std::mt19937_64 random(12);
  std::normal_distribution<float> normal;
  Array<float> table(names.size() * kSlots), fast(kSlots), plain(kSlots);
  for (int round = 0; round < 20; ++round) {
    // Values that fall on a threshold matter most, so many are rounded to one.
    for (float& x : table)
      x = random() % 20 == 0 ? static_cast<float>(kNaN)
          : random() % 2     ? static_cast<float>((static_cast<int>(random() % 41) - 20) * 0.1)
                             : normal(random);
    quick.predict(table.data(), fast.data());
    quick.predict_plainly(table.data(), plain.data());
    std::vector<double> want(kSlots, 0.0);
    std::vector<float> rows(table.size());
    for (std::size_t s = 0; s < kSlots; ++s)
      for (std::size_t i = 0; i < names.size(); ++i)
        rows[s * names.size() + i] = table[i * kSlots + s];
    for (std::size_t f = 0; f < files.size(); ++f) {
      std::vector<double> one(kSlots, 0.0);
      Forest::load(files[f]).add(rows.data(), kSlots, names.size(), one.data());
      for (std::size_t s = 0; s < kSlots; ++s) want[s] += weights[f] * one[s];
    }
    for (std::size_t s = 0; s < kSlots; ++s) {
      EXPECT(fast[s] == plain[s]);
      EXPECT(std::abs(fast[s] - want[s]) <= quick.rounding() + 1e-6);
    }
  }
  EXPECT(quick.rounding() < 3e-4);
  EXPECT(throws([&] { QuickForest(files, {1.0}, names); }));
  EXPECT(throws([&] { QuickForest({write_forest("quick_3.txt", 2, 5, 3)}, {1.0}, names); }));
  std::remove("quick_3.txt");
}

// The quick engine against the first one: the same inputs and the same positions, with gaps in the
// data, coins that come and go, and a rehearsal before every hour.
void the_quick_engine_matches_the_first_one() {
  constexpr std::size_t n = 170, universe = 60, own = Features::kOwn;
  Market market(n, 8);
  Engine slow(n, 0, universe);
  QuickEngine quick(n, 0, universe), rested(n, 0, universe);
  for (QuickEngine* e : {&quick, &rested}) e->load({"quick_1.txt", "quick_2.txt"}, {7.0, 4.0});
  Optimizer optimizer(n);
  std::mt19937_64 random(13);
  std::vector<int> away(n, 0);
  std::vector<double> paid(n), held(n, 0.0), wanted(n);
  double input_gap = 0, position_gap = 0;
  long compared = 0, allocated = 0;
  for (int h = 0; h < 1000; ++h) {
    const Bar bar = market.next();
    for (std::size_t i = 1; i < n; ++i) {
      if (away[i] == 0 && random() % 900 == 0) away[i] = 1 + static_cast<int>(random() % 50);
      if (away[i] == 0) continue;
      --away[i];
      for (std::size_t f = 0; f < 7; ++f) market.field(f)[i] = kNaN;
    }
    if (bar.hour % 24 == 0) {
      for (double& x : paid) x = random() % 9 ? 1e-5 * static_cast<double>(random() % 9) : kNaN;
      slow.features().push_funding(bar.hour / 24 - 1, paid.data());
      quick.push_funding(bar.hour / 24 - 1, paid.data());
      rested.push_funding(bar.hour / 24 - 1, paid.data());
    }
    if (h > 0) quick.rehearse(bar, held.data());
    const long before = allocations;
    const std::vector<double>& answer = quick.on_bar(bar, held.data());
    allocated += allocations - before;
    EXPECT(answer == rested.on_bar(bar, held.data()));
    slow.features().push(bar);
    slow.features().compute();
    const Features& f = slow.features();
    EXPECT(f.rows().size() == quick.rows());
    std::vector<Coin> coins(n);
    double dollars = 0, beta = 0, gross = 0;
    for (std::size_t i = 0; i < n; ++i) {
      gross += std::abs(answer[i]);
      coins[i] = {held[i], kNaN, 0.0, f.beta(i), 0.0015, false};
      dollars += answer[i];
      beta += answer[i] * (f.beta(i) == f.beta(i) ? f.beta(i) : 1.0);
    }
    // Shrinking to the limit on gross leaves out coins that are being sold off.
    if (h > 800 && gross < 0.99) EXPECT(std::abs(dollars) < 2e-4 && std::abs(beta) < 2e-4);
    for (std::size_t j = 0; j < quick.rows(); ++j) {
      const std::size_t coin = quick.coin(j);
      const auto at = std::find(f.rows().begin(), f.rows().end(), coin);
      EXPECT(at != f.rows().end());
      if (at == f.rows().end()) continue;
      const float* want = f.row(static_cast<std::size_t>(at - f.rows().begin()));
      for (std::size_t i = 0; i < QuickEngine::kInputs; ++i, ++compared) {
        const float a = want[i < own ? i : own + i], b = quick.input(j, i);
        if (a != a || b != b) EXPECT(a != a && b != b);
        else input_gap = std::max(input_gap, std::abs(double{a} - b) / (1 + std::abs(double{a})));
      }
      coins[coin] = {held[coin], quick.forecast(j),        f.volatility(coin),
                     f.beta(coin), trade_cost(f.rank(coin)), true};
    }
    // Two searches for the same answer. The first engine's is content with rougher nets, and does
    // not always get there.
    optimizer.solve(coins, wanted);
    for (std::size_t i = 0; i < n && optimizer.steps() < 60; ++i)
      position_gap = std::max(position_gap, std::abs(wanted[i] - answer[i]));
    held = h % 40 ? answer : std::vector<double>(n, 0.0);
    quick.settle(bar);
    rested.settle(bar);
    for (std::size_t i = 0; i < n; ++i) {
      const double a = quick.rank(i), b = f.rank(i);
      EXPECT(a == b || (a != a && b != b));
    }
  }
  EXPECT(compared > 500000 && input_gap < 1e-5 && position_gap < 2e-3);
  EXPECT(allocated == 0);
  EXPECT(std::any_of(held.begin(), held.end(), [](double x) { return x != 0; }));
  const Bar bar = market.next();
  EXPECT(throws([&] { quick.settle(bar); }));  // nothing to settle
  quick.inputs(bar);
  EXPECT(throws([&] { quick.inputs(bar); }));  // not settled yet
  EXPECT(throws([] { QuickEngine(200, 0, 128); }));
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
  fast_logarithm_is_exact_enough();
  quick_trees_match_walking_them();
  the_quick_engine_matches_the_first_one();
  std::puts(failures ? "some checks failed" : "all checks passed");
  return failures != 0;
}
