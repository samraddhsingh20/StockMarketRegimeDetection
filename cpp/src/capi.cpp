#include "crypto/capi.h"

#include <algorithm>
#include <exception>
#include <string>
#include <vector>

#include "crypto/replay.hpp"

struct CryptoEngine {
  crypto::Engine engine;
};

struct CryptoQuick {
  crypto::QuickEngine engine;
};

namespace {

thread_local std::string last_error;

template <typename F>
auto guarded(F&& work) -> decltype(work()) {
  try {
    return work();
  } catch (const std::exception& error) {
    last_error = error.what();
    return -1;
  }
}

crypto::Bar bar_at(const double* const* fields, std::int64_t row, std::size_t coins,
                   std::int64_t hour) {
  const auto at = static_cast<std::size_t>(row) * coins;
  return {hour,           fields[0] + at, fields[1] + at, fields[2] + at,
          fields[3] + at, fields[4] + at, fields[5] + at, fields[6] + at};
}

std::vector<std::string> names(const char* const* files, std::int64_t count) {
  return {files, files + count};
}

crypto::Marking marking(int at_execution) {
  return at_execution ? crypto::Marking::kExecution : crypto::Marking::kDecision;
}

crypto::Schedule schedule(const std::int64_t* hours, const char* const* files,
                          const double* weights, std::int64_t models, std::int64_t each) {
  crypto::Schedule out;
  for (std::int64_t i = 0; i < models; ++i) {
    out.hours.push_back(hours[i]);
    out.files.push_back(names(files + i * each, each));
    if (weights) out.weights.emplace_back(weights + i * each, weights + (i + 1) * each);
  }
  return out;
}

std::int64_t write(const std::vector<crypto::Period>& periods, double* out,
                   std::int64_t capacity) {
  if (static_cast<std::int64_t>(periods.size()) > capacity)
    throw std::length_error("replay: no room for the results");
  for (const crypto::Period& p : periods)
    for (const double x :
         {p.hour, p.price, p.funding, p.cost, p.traded, p.gross, p.exposure, p.coins})
      *out++ = x;
  return static_cast<std::int64_t>(periods.size());
}

}  // namespace

extern "C" {

const char* crypto_error(void) { return last_error.c_str(); }

CryptoEngine* crypto_new(int64_t coins, int64_t bitcoin, int64_t universe) {
  try {
    if (coins <= 0 || bitcoin < 0 || universe <= 0) throw std::invalid_argument("bad sizes");
    return new CryptoEngine{crypto::Engine(static_cast<std::size_t>(coins),
                                           static_cast<std::size_t>(bitcoin),
                                           static_cast<std::size_t>(universe))};
  } catch (const std::exception& error) {
    last_error = error.what();
    return nullptr;
  }
}

void crypto_free(CryptoEngine* e) { delete e; }

int crypto_load(CryptoEngine* e, const char* const* files, int64_t count) {
  return guarded([&] { return e->engine.load(names(files, count)), 0; });
}

int crypto_live_scale(CryptoEngine* e, const double* size_by_rank, int64_t ranks,
                      const int64_t* listed) {
  return guarded([&] {
    e->engine.features().use_live_scale(
        {size_by_rank, size_by_rank + ranks},
        {listed, listed + static_cast<std::ptrdiff_t>(e->engine.features().coins())});
    return 0;
  });
}

int crypto_funding(CryptoEngine* e, int64_t day, const double* paid) {
  return guarded([&] { return e->engine.features().push_funding(day, paid), 0; });
}

int crypto_push(CryptoEngine* e, int64_t first_hour, int64_t hours, const double* const* fields) {
  return guarded([&] {
    auto& features = e->engine.features();
    for (int64_t h = 0; h < hours; ++h)
      features.push(bar_at(fields, h, features.coins(), first_hour + h));
    return 0;
  });
}

int crypto_compute(CryptoEngine* e, int with_model) {
  return guarded([&] {
    if (with_model) e->engine.forecast();
    else e->engine.features().compute();
    return 0;
  });
}

int crypto_decide(CryptoEngine* e, const double* held, double* wanted) {
  return guarded([&] {
    const std::vector<double> now(held, held + e->engine.features().coins());
    const auto& answer = e->engine.decide(now);
    std::copy(answer.begin(), answer.end(), wanted);
    return 0;
  });
}

int64_t crypto_columns(void) { return static_cast<int64_t>(crypto::Features::kColumns); }

const char* crypto_column(int64_t i) {
  return crypto::Features::names().at(static_cast<std::size_t>(i)).c_str();
}

int64_t crypto_rows(const CryptoEngine* e) {
  return static_cast<int64_t>(e->engine.features().rows().size());
}

void crypto_inputs(const CryptoEngine* e, int64_t* coins, float* table) {
  const auto& f = e->engine.features();
  for (std::size_t j = 0; j < f.rows().size(); ++j) {
    coins[j] = static_cast<int64_t>(f.rows()[j]);
    std::copy(f.row(j), f.row(j) + f.kColumns, table + j * f.kColumns);
  }
}

void crypto_state(const CryptoEngine* e, double* forecast, double* volatility, double* beta,
                  double* rank) {
  const auto& f = e->engine.features();
  for (std::size_t i = 0; i < f.coins(); ++i) {
    forecast[i] = e->engine.forecasts()[i];
    volatility[i] = f.volatility(i);
    beta[i] = f.beta(i);
    rank[i] = f.rank(i);
  }
}

int64_t crypto_replay(CryptoEngine* e, int64_t first_hour, int64_t hours,
                      const double* const* fields, int64_t first_day, int64_t days,
                      const double* funding, const int64_t* model_hours, const char* const* files,
                      int64_t models, int64_t files_each, int64_t start, int64_t stop,
                      int mark_at_execution, double* out, int64_t capacity) {
  return guarded([&] {
    return write(crypto::replay(e->engine, {first_hour, hours, fields, first_day, days, funding},
                                schedule(model_hours, files, nullptr, models, files_each), start,
                                stop, marking(mark_at_execution)),
                 out, capacity);
  });
}

CryptoQuick* crypto_quick_new(int64_t coins, int64_t bitcoin, int64_t universe) {
  try {
    if (coins <= 0 || bitcoin < 0 || universe <= 0) throw std::invalid_argument("bad sizes");
    return new CryptoQuick{crypto::QuickEngine(static_cast<std::size_t>(coins),
                                               static_cast<std::size_t>(bitcoin),
                                               static_cast<std::size_t>(universe))};
  } catch (const std::exception& error) {
    last_error = error.what();
    return nullptr;
  }
}

void crypto_quick_free(CryptoQuick* e) { delete e; }

int crypto_quick_load(CryptoQuick* e, const char* const* files, const double* weights,
                      int64_t count) {
  return guarded([&] { return e->engine.load(names(files, count), {weights, weights + count}), 0; });
}

int crypto_quick_live_scale(CryptoQuick* e, const double* size_by_rank, int64_t ranks,
                            const int64_t* listed) {
  return guarded([&] {
    const auto coins = static_cast<std::ptrdiff_t>(e->engine.coins());
    e->engine.use_live_scale({size_by_rank, size_by_rank + ranks}, {listed, listed + coins});
    return 0;
  });
}

int crypto_quick_funding(CryptoQuick* e, int64_t day, const double* paid) {
  return guarded([&] { return e->engine.push_funding(day, paid), 0; });
}

int crypto_quick_inputs(CryptoQuick* e, int64_t hour, const double* const* fields) {
  return guarded([&] { return e->engine.inputs(bar_at(fields, 0, 0, hour)), 0; });
}

int crypto_quick_forecast(CryptoQuick* e) {
  return guarded([&] { return e->engine.forecast(), 0; });
}

int crypto_quick_decide(CryptoQuick* e, const double* held, double* wanted) {
  return guarded([&] {
    const auto& answer = e->engine.decide(held);
    std::copy(answer.begin(), answer.end(), wanted);
    return 0;
  });
}

int crypto_quick_settle(CryptoQuick* e, int64_t hour, const double* const* fields) {
  return guarded([&] { return e->engine.settle(bar_at(fields, 0, 0, hour)), 0; });
}

int64_t crypto_quick_columns(void) {
  return static_cast<int64_t>(crypto::QuickEngine::kInputs);
}

const char* crypto_quick_column(int64_t i) {
  return crypto::QuickEngine::names().at(static_cast<std::size_t>(i)).c_str();
}

int64_t crypto_quick_rows(const CryptoQuick* e) { return static_cast<int64_t>(e->engine.rows()); }

void crypto_quick_table(const CryptoQuick* e, int64_t* coins, float* table, double* forecast,
                        double* volatility) {
  constexpr std::size_t width = crypto::QuickEngine::kInputs;
  for (std::size_t j = 0; j < e->engine.rows(); ++j) {
    coins[j] = static_cast<int64_t>(e->engine.coin(j));
    forecast[j] = static_cast<double>(e->engine.forecast(j));
    volatility[j] = e->engine.volatility(j);
    for (std::size_t i = 0; i < width; ++i) table[j * width + i] = e->engine.input(j, i);
  }
}

void crypto_quick_state(const CryptoQuick* e, double* beta, double* rank) {
  for (std::size_t i = 0; i < e->engine.coins(); ++i) {
    beta[i] = e->engine.beta(i);
    rank[i] = e->engine.rank(i);
  }
}

int64_t crypto_quick_replay(CryptoQuick* e, int64_t first_hour, int64_t hours,
                            const double* const* fields, int64_t first_day, int64_t days,
                            const double* funding, const int64_t* model_hours,
                            const char* const* files, const double* weights, int64_t models,
                            int64_t files_each, int64_t start, int64_t stop, int mark_at_execution,
                            double* out, int64_t capacity) {
  return guarded([&] {
    return write(crypto::replay(e->engine, {first_hour, hours, fields, first_day, days, funding},
                                schedule(model_hours, files, weights, models, files_each), start,
                                stop, marking(mark_at_execution)),
                 out, capacity);
  });
}

}  // extern "C"
