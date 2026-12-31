#include "crypto/capi.h"

#include <algorithm>
#include <exception>
#include <string>
#include <vector>

#include "crypto/replay.hpp"

struct CryptoEngine {
  crypto::Engine engine;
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
  return guarded([&]() -> int64_t {
    auto& features = e->engine.features();
    const std::size_t coins = features.coins();
    crypto::Account account(coins, mark_at_execution ? crypto::Marking::kExecution
                                                     : crypto::Marking::kDecision);
    std::vector<crypto::Period> periods;
    periods.reserve(static_cast<std::size_t>(hours / crypto::kStep + 1));
    std::vector<double> rate(coins);
    int64_t model = 0;
    bool finished = false;
    for (int64_t h = 0; h < hours && !finished; ++h) {
      const crypto::Bar bar = bar_at(fields, h, coins, first_hour + h);
      if (account.waiting()) {
        // The research code's convention: the day's funding is spread evenly over the day.
        const int64_t day = (bar.hour - 1) / 24 - first_day;
        for (std::size_t i = 0; i < coins; ++i)
          rate[i] = day >= 0 && day < days
                        ? funding[static_cast<std::size_t>(day) * coins + i] * crypto::kStep / 24
                        : 0.0;
        account.execute(e->engine, bar, rate.data(), periods);
        finished = bar.hour > stop;
      }
      if (bar.hour % 24 == 0) {
        const int64_t ended = bar.hour / 24 - 1 - first_day;
        if (ended >= 0 && ended < days)
          features.push_funding(ended + first_day,
                                funding + static_cast<std::size_t>(ended) * coins);
      }
      features.push(bar);
      if (bar.hour % crypto::kStep != 0 || bar.hour < start || !features.ready()) continue;
      if (bar.hour >= stop) account.stop();
      while (model < models && model_hours[model] <= bar.hour)
        e->engine.load(names(files + files_each * model++, files_each));
      e->engine.forecast();
      account.decide(e->engine, bar.close);
    }
    if (static_cast<int64_t>(periods.size()) > capacity)
      throw std::length_error("replay: no room for the results");
    for (const crypto::Period& p : periods)
      for (const double x : {p.hour, p.price, p.funding, p.cost, p.traded, p.gross,
                             p.exposure, p.coins})
        *out++ = x;
    return static_cast<int64_t>(periods.size());
  });
}

}  // extern "C"
