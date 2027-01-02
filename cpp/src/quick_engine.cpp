#include "crypto/quick_engine.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace crypto {
namespace {

constexpr int kMonth = Features::kMonth;
constexpr std::size_t kLength = kMonth + 1;
constexpr int kMonthNeed = 480;
constexpr std::uint32_t kNowhere = ~0U;
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr std::array<int, 11> kReturns{1, 2, 4, 8, 12, 24, 48, 72, 168, 336, 720};
constexpr std::array<int, 5> kRanges{12, 24, 72, 168, 720};
constexpr std::array<int, 3> kFlows{4, 24, 168};
constexpr std::array<int, 3> kVolatilities{24, 168, 720};
constexpr std::array<int, 3> kVolatilityNeed{20, 120, 480};

constexpr int most_of(int window) {
  const int n = window * 4 / 5;  // the same as the research code's int(0.8 * window)
  return n > 1 ? n : 1;
}

// Rows of `before_`: sums and counts over each window without its newest hour.
enum Before : std::size_t {
  kLag = 0,
  kOwnSum = kLag + kReturns.size(),
  kOwnCount = kOwnSum + kReturns.size(),
  kTop = kOwnCount + kReturns.size(),
  kTopCount = kTop + kRanges.size(),
  kBottom = kTopCount + kRanges.size(),
  kBottomCount = kBottom + kRanges.size(),
  kTraded = kBottomCount + kRanges.size(),
  kTradedCount = kTraded + kFlows.size(),
  kWeighted = kTradedCount + kFlows.size(),
  kWeightedCount = kWeighted + kFlows.size(),
  kFlow = kWeightedCount + kFlows.size(),
  kFlowCount = kFlow + kFlows.size(),
  kVariance = kFlowCount + kFlows.size(),
  kVarianceCount = kVariance + kVolatilities.size(),
  kThin = kVarianceCount + kVolatilities.size(),
  kThinCount,
  kReverse,
  kReverseCount,
  kMove1,
  kMove2,
  kMove3,
  kMoveCount,
  kBest,
  kWorst,
  kExtremeCount,
  kDay,
  kDayCount,
  kSameHours,
  kLogAge,
  kFunding1,
  kFunding7,
  kLastBeta,
  kLastLog,
  kLastMove,
  kBetaMove,
  kBetaMoveCount,
  kBetaProduct,
  kBetaProductCount,
  kBeforeRows
};
// Rows of `now_`.
enum Now : std::size_t {
  kLog, kMove, kHigh, kLow, kClose, kDollars, kVar, kSigned, kOwn, kVolume,
  kWeekVol, kInverseWeekVol, kScratch, kNowRows
};

// Not-a-number passes through, as it does in pandas.
inline double clip(double x, double low, double high) { return x < low ? low : x > high ? high : x; }
inline double at_least(double x, double least) { return x > least ? x : least; }
inline double add(double sum, double x) { return sum + (x == x ? x : 0.0); }
inline double one(double x) { return x == x ? 1.0 : 0.0; }
inline double given(double value, double count, double need) { return count >= need ? value : kNaN; }

// Sums eight running lanes, so that strict floating-point rules still allow vector instructions.
struct Lanes {
  alignas(64) double lane[8] = {};
  double total() const {
    return ((lane[0] + lane[1]) + (lane[2] + lane[3])) + ((lane[4] + lane[5]) + (lane[6] + lane[7]));
  }
};

}  // namespace

QuickEngine::QuickEngine(std::size_t coins, std::size_t bitcoin, std::size_t universe)
    : coins_(coins), padded_((coins + 7) / 8 * 8), bitcoin_(bitcoin), universe_(universe),
      high_(coins, kLength), low_(coins, kLength), log_(coins, kLength), move_(coins, kLength),
      own_(coins, kLength), dollars_(coins, kLength), weighted_(coins, kLength),
      variance_(coins, kLength), signed_(coins, kLength), reverse_(coins, kLength),
      thin_(coins, kLength), market_(1, kLength),
      medians_(coins, RollingMedian(kMonth)), slot_coin_(kSlots, 0),
      slot_of_(coins, kNowhere), row_slot_(kSlots, 0), before_(kBeforeRows * kSlots),
      now_(kNowRows * kSlots, kNaN), table_(kInputs * kSlots), forecast_(kSlots),
      volatility_(kSlots), slot_beta_(kSlots), slot_rank_(kSlots, kNaN), funding_(7 * coins, kNaN),
      funding_day_(7, -1), wanted_(coins) {
  if (bitcoin >= coins) throw std::invalid_argument("bitcoin must be one of the coins");
  if (universe >= kSlots) throw std::invalid_argument("the universe must be below 128 coins");
  for (Doubles* x : {&last_log_, &last_move_, &log_now_, &move_now_, &volume_, &key_, &beta_,
                     &day_now_, &median_none_, &median_half_, &rank_})
    x->assign(padded_, kNaN);
  for (Doubles* x : {&day_sum_, &day_count_, &median_low_, &median_mid_, &median_high_,
                     &median_low2_, &move_sum_, &move_count_, &product_sum_, &product_count_,
                     &age_})
    x->assign(padded_, 0.0);
  order_.resize(coins);
  for (std::size_t i = 0; i < coins; ++i) order_[i] = static_cast<std::uint32_t>(i);
  choose_slots();
  prepare();
}

const std::vector<std::string>& QuickEngine::names() {
  static const std::vector<std::string> some = [] {
    const auto& all = Features::names();
    std::vector<std::string> out(all.begin(), all.begin() + Features::kOwn);
    out.insert(out.end(), all.end() - Features::kMarket, all.end());
    return out;
  }();
  return some;
}

void QuickEngine::load(const std::vector<std::string>& files, const std::vector<double>& weights) {
  forest_ = QuickForest(files, weights, names());
}

void QuickEngine::use_live_scale(std::vector<double> size_by_rank,
                                 std::vector<std::int64_t> listed) {
  if (size_by_rank.empty() || listed.size() != coins_)
    throw std::invalid_argument("live scale: wrong lengths");
  size_by_rank_ = std::move(size_by_rank);
  listed_ = std::move(listed);
  prepare_known();
}

void QuickEngine::push_funding(std::int64_t day, const double* paid) {
  const auto at = static_cast<std::size_t>(day % 7);
  funding_day_[at] = day;
  std::copy(paid, paid + coins_, funding_.begin() + static_cast<std::ptrdiff_t>(at * coins_));
  prepare_known();
}

void QuickEngine::inputs(const Bar& bar) {
  if (!settled_) throw std::logic_error("settle must be called after each bar");
  if (seen_ > 0 && bar.hour != hour_ + 1) throw std::invalid_argument("hours must be in order");
  settled_ = false;
  hour_ = bar.hour;

  // Every coin: the move, and the median daily volume that ranks it.
  {
    const double *close = bar.close, *dollars = bar.dollars;
    double *log = log_now_.data(), *move = move_now_.data(), *volume = volume_.data();
    double* key = key_.data();
    const double *last = last_log_.data(), *sum = day_sum_.data(), *count = day_count_.data();
    const double *low = median_low_.data(), *mid = median_mid_.data(), *high = median_high_.data();
    const double *low2 = median_low2_.data(), *half = median_half_.data();
    const double* none = median_none_.data();
    double* days = day_now_.data();
    CRYPTO_VECTOR_LOOP
    for (std::size_t i = 0; i < coins_; ++i) {
      log[i] = fast_log(close[i]);
      move[i] = clip(log[i] - last[i], -0.5, 0.5);
      const double day = given(add(sum[i], dollars[i]), count[i] + one(dollars[i]), 20);
      days[i] = day;
      // Where the new value lands between its neighbours decides the two middle values.
      const double a = day < low[i] ? low[i] : day > mid[i] ? mid[i] : day;
      const double b = day < low2[i] ? low2[i] : day > high[i] ? high[i] : day;
      const double median = half[i] * (a + b);
      volume[i] = day == day ? median : none[i];
      key[i] = ((close[i] == close[i]) & (volume[i] == volume[i])) ? volume[i] : -1.0;
    }
  }
  // The order hardly changes from hour to hour, which suits an insertion sort.
  for (std::size_t i = 1; i < coins_; ++i) {
    const std::uint32_t coin = order_[i];
    const double k = key_[coin];
    std::size_t j = i;
    for (; j > 0 && key_[order_[j - 1]] < k; --j) order_[j] = order_[j - 1];
    order_[j] = coin;
  }
  const auto traded = [&](std::uint32_t coin) {
    return age_[coin] + one(bar.close[coin]) >= kMonth;
  };
  const auto each_ranked = [&](auto&& visit) {
    for (std::size_t i = 0; i < coins_ && i < universe_ && key_[order_[i]] >= 0;) {
      std::size_t j = i;
      while (j + 1 < coins_ && key_[order_[j + 1]] == key_[order_[i]]) ++j;
      const double shared = 0.5 * static_cast<double>(i + j) + 1.0;
      for (; i <= j; ++i)
        if (shared <= static_cast<double>(universe_) && traded(order_[i])) visit(order_[i], shared);
    }
  };
  bool missing = false;
  each_ranked([&](std::uint32_t coin, double) { missing |= slot_of_[coin] == kNowhere; });
  if (missing) {  // a coin jumped into the universe from far below: rare, and only slower
    choose_slots();
    prepare();
  }
  count_ = 0;
  Sum moves;
  each_ranked([&](std::uint32_t coin, double rank) {
    const std::uint32_t slot = slot_of_[coin];
    slot_rank_[slot] = rank;
    row_slot_[count_++] = slot;
    const double x = move_now_[coin];
    if (x == x) {
      moves.total += x;
      ++moves.count;
    }
  });
  market_now_ = moves.count ? moves.total / moves.count : kNaN;
  const double market = market_now_;

  const auto old = [this](std::size_t row) { return before_.data() + row * kSlots; };
  const auto now = [this](std::size_t row) { return now_.data() + row * kSlots; };
  const std::pair<Now, const double*> wanted[] = {
      {kLog, log_now_.data()}, {kMove, move_now_.data()}, {kHigh, bar.high},
      {kLow, bar.low},         {kClose, bar.close},       {kDollars, bar.dollars},
      {kVar, bar.variance},    {kSigned, bar.signed_dollars}, {kVolume, volume_.data()}};
  for (const auto& [row, from] : wanted) {
    double* to = now(row);
    const std::uint32_t* coin = slot_coin_.data();
    for (std::size_t s = 0; s < kSlots; ++s) to[s] = from[coin[s]];
  }

  // Market sums over the month, and each coin's beta.
  const double* markets = market_.end(0, slot_);
  double month = 0.0, squares = 0.0, known = 0.0;
  if (seen_ > 0) {
    const Sum s = add_valid(markets - (kMonth - 1), markets);
    month = s.total;
    known = s.count;
    Lanes q;
    for (int k = 1; k + 7 < kMonth; k += 8)
      for (int l = 0; l < 8; ++l) {
        const double m = markets[-k - l];
        q.lane[l] += m == m ? m * m : 0.0;
      }
    squares = q.total();
    for (int k = (kMonth - 1) / 8 * 8 + 1; k < kMonth; ++k) squares = add(squares, markets[-k] * markets[-k]);
  }
  month = add(month, market);
  squares = add(squares, market * market);
  known += one(market);
  const double average = given(month / known, known, kMonthNeed);
  const double spread = given((squares - month * month / known) / (known - 1), known, kMonthNeed);
  market_average_ = average;
  market_spread_ = spread;
  {
    const double *x = now(kMove), *last = old(kLastBeta), *s = old(kBetaMove);
    const double *n = old(kBetaMoveCount), *ps = old(kBetaProduct), *pn = old(kBetaProductCount);
    double *own = now(kOwn), *beta = slot_beta_.data();
    CRYPTO_VECTOR_LOOP
    for (std::size_t i = 0; i < kSlots; ++i) {
      own[i] = x[i] - last[i] * market;
      const double product = x[i] * market, a = n[i] + one(x[i]), b = pn[i] + one(product);
      const double left = given(add(ps[i], product) / b, b, kMonthNeed);
      const double right = given(add(s[i], x[i]) / a, a, kMonthNeed);
      beta[i] = clip((left - right * average) / spread, 0.0, 3.0);
    }
  }

  // The inputs, one column at a time.
  float* out = table_.data();
  const auto next = [&out] {
    float* column = out;
    out += kSlots;
    return column;
  };
  double *week = now(kWeekVol), *over_week = now(kInverseWeekVol);
  {
    const double *x = now(kVar), *s = old(kVariance + 1), *n = old(kVarianceCount + 1);
    double* vol = volatility_.data();
    CRYPTO_VECTOR_LOOP
    for (std::size_t i = 0; i < kSlots; ++i) {
      const double c = n[i] + one(x[i]);
      week[i] = given(add(s[i], x[i]) / c, c, kVolatilityNeed[1]);  // still squared, an hour's
      vol[i] = std::sqrt(week[i] * 24);
      over_week[i] = 1.0 / vol[i];
    }
  }
  const double *log = now(kLog), *own = now(kOwn);
  for (std::size_t w = 0; w < kReturns.size(); ++w) {
    const double *lag = old(kLag + w), *s = old(kOwnSum + w), *n = old(kOwnCount + w);
    const double scale = 1.0 / std::sqrt(kReturns[w] / 24.0), need = most_of(kReturns[w]);
    float *a = next(), *b = next();
    CRYPTO_VECTOR_LOOP
    for (std::size_t i = 0; i < kSlots; ++i) {
      const double k = over_week[i] * scale;
      a[i] = static_cast<float>((log[i] - lag[i]) * k);
      b[i] = static_cast<float>(given(add(s[i], own[i]), n[i] + one(own[i]), need) * k);
    }
  }
  const double *high = now(kHigh), *low = now(kLow), *close = now(kClose);
  for (std::size_t w = 0; w < kRanges.size(); ++w) {
    const double *t = old(kTop + w), *tn = old(kTopCount + w);
    const double *b = old(kBottom + w), *bn = old(kBottomCount + w);
    const double need = kRanges[w] * 4 / 5;
    float* a = next();
    CRYPTO_VECTOR_LOOP
    for (std::size_t i = 0; i < kSlots; ++i) {
      const double top = high[i] > t[i] ? high[i] : t[i], bottom = low[i] < b[i] ? low[i] : b[i];
      const double n1 = tn[i] + one(high[i]), n2 = bn[i] + one(low[i]);
      const double x = (close[i] - bottom) / (top - bottom);
      a[i] = static_cast<float>(n1 >= need && n2 >= need ? x : kNaN);
    }
  }
  const double *dollars = now(kDollars), *sign = now(kSigned), *volume = now(kVolume);
  for (std::size_t w = 0; w < kFlows.size(); ++w) {
    const double *t = old(kTraded + w), *tn = old(kTradedCount + w);
    const double *v = old(kWeighted + w), *vn = old(kWeightedCount + w);
    const double *f = old(kFlow + w), *fn = old(kFlowCount + w);
    const double need = most_of(kFlows[w]), scale = 1.0 / std::sqrt(kFlows[w] / 24.0);
    float *a = next(), *b = next(), *c = next();
    CRYPTO_VECTOR_LOOP
    for (std::size_t i = 0; i < kSlots; ++i) {
      const double n = tn[i] + one(dollars[i]), sum = given(add(t[i], dollars[i]), n, need);
      const double paid = close[i] * dollars[i];
      const double weighted = given(add(v[i], paid), vn[i] + one(paid), need);
      const double flow = given(add(f[i], sign[i]), fn[i] + one(sign[i]), need);
      // Divisions are slow, so quotients share one: x / a and y / b from 1 / (a * b).
      const double r = 1.0 / (weighted * sum);
      a[i] = static_cast<float>(fast_log(close[i] * sum * sum * r) * over_week[i] * scale);
      b[i] = static_cast<float>(flow * weighted * r);
      c[i] = static_cast<float>(fast_log(24 * sum / (n * volume[i]) + 1e-3));
    }
  }
  {
    const double *x = now(kVar), *ds = old(kVariance), *dn = old(kVarianceCount);
    const double *ms = old(kVariance + 2), *mn = old(kVarianceCount + 2);
    float *a = next(), *b = next(), *c = next(), *d = next(), *e = next(), *f = next();
    const double *thin = old(kThin), *thin_count = old(kThinCount), *move = now(kMove);
    const double* beta = slot_beta_.data();
    CRYPTO_VECTOR_LOOP
    for (std::size_t i = 0; i < kSlots; ++i) {
      const double n1 = dn[i] + one(x[i]), n3 = mn[i] + one(x[i]);
      const double spent = at_least(dollars[i], 1.0), n = thin_count[i] + one(move[i]);
      const double p = at_least(n1, 1.0) * at_least(n3, 1.0), q = spent * at_least(n, 1.0);
      const double r = 1.0 / (p * q);
      const double day = add(ds[i], x[i]) * at_least(n3, 1.0) * q * r;
      const double month_ = add(ms[i], x[i]) * at_least(n1, 1.0) * q * r;
      const double l1 = 0.5 * fast_log(given(day, n1, kVolatilityNeed[0]) * 24);
      const double l2 = 0.5 * fast_log(week[i] * 24);
      const double l3 = 0.5 * fast_log(given(month_, n3, kVolatilityNeed[2]) * 24);
      a[i] = static_cast<float>(l1 - l2);
      b[i] = static_cast<float>(l2 - l3);
      c[i] = static_cast<float>(l3);
      d[i] = static_cast<float>(beta[i]);
      const double size = fast_log(volume[i]);
      e[i] = static_cast<float>(size);
      const double y = move[i] == move[i] ? std::abs(move[i]) : 0.0;
      f[i] = static_cast<float>(
          fast_log(given((thin[i] * spent + y) * p * r, n, 120) * volume[i]));
    }
  }
  {
    const double *x = now(kMove), *last = old(kLastMove), *n0 = old(kMoveCount);
    const double *s1 = old(kMove1), *s2 = old(kMove2), *s3 = old(kMove3);
    const double *best = old(kBest), *worst = old(kWorst), *en = old(kExtremeCount);
    const double *rs = old(kReverse), *rn = old(kReverseCount), *same = old(kSameHours);
    const double *age = old(kLogAge), *f1 = old(kFunding1), *f7 = old(kFunding7);
    float *a = next(), *b = next(), *c = next(), *d = next(), *e = next(), *f = next();
    float *g = next(), *h = next();
    CRYPTO_VECTOR_LOOP
    for (std::size_t i = 0; i < kSlots; ++i) {
      const double n = n0[i] + one(x[i]), sum2 = add(s2[i], x[i] * x[i]);
      const double move_back = x[i] * last[i], k = rn[i] + one(move_back);
      const double some = at_least(n, 1.0), others = at_least(k, 1.0), r = 1.0 / (some * others);
      const double over_n = others * r, over_k = some * r;
      const double mean = add(s1[i], x[i]) * over_n, second = sum2 * over_n;
      const double two = second - mean * mean;
      const double three =
          add(s3[i], x[i] * x[i] * x[i]) * over_n - 3 * mean * second + 2 * mean * mean * mean;
      const double wide_ = at_least(two, 1e-14);
      const double below = at_least(n - 2, 1.0) * wide_ * std::sqrt(wide_);
      const double q = 1.0 / (below * second);
      const double skew = std::sqrt(at_least(n * (n - 1), 0.0)) * three * second * q;
      a[i] = static_cast<float>(n >= 120 && two > 1e-14 ? skew : kNaN);
      const double m = en[i] + one(x[i]);
      b[i] = static_cast<float>(given(x[i] > best[i] ? x[i] : best[i], m, 20) * over_week[i]);
      c[i] = static_cast<float>(given(x[i] < worst[i] ? x[i] : worst[i], m, 20) * over_week[i]);
      const double back = given(add(rs[i], move_back) * over_k, k, 120);
      d[i] = static_cast<float>(given(back * below * q, n, 120));
      e[i] = static_cast<float>(same[i] * over_week[i]);
      f[i] = static_cast<float>(age[i]);
      g[i] = static_cast<float>(f1[i]);
      h[i] = static_cast<float>(f7[i]);
    }
  }
  if (!size_by_rank_.empty()) {
    float* size = table_.data() + 40 * kSlots;
    for (std::size_t j = 0; j < count_; ++j) {
      const auto r = static_cast<std::size_t>(slot_rank_[row_slot_[j]]);
      size[row_slot_[j]] = static_cast<float>(size_by_rank_[std::min(r, size_by_rank_.size()) - 1]);
    }
  }

  // The market's own inputs are the same for every coin.
  const auto recent = [&](const double* end, double x, int window) {
    if (seen_ == 0) return kNaN;
    const Sum s = add_valid(end - (window - 1), end);
    return s.count == window - 1 ? s.total + x : kNaN;
  };
  const double seven = recent(markets, market, 168);
  double wide = kNaN;
  if (seven == seven) {
    const double mean = seven / 168;
    wide = (market - mean) * (market - mean);
    for (int k = 1; k < 168; ++k) wide += (markets[-k] - mean) * (markets[-k] - mean);
    wide = std::sqrt(wide / 167);
  }
  Sum days;
  double around = 0.0;
  double* day = now(kScratch);
  {
    const double *x = now(kMove), *s = old(kDay), *n = old(kDayCount);
    CRYPTO_VECTOR_LOOP
    for (std::size_t i = 0; i < kSlots; ++i) day[i] = given(add(s[i], x[i]), n[i] + one(x[i]), 24);
    for (std::size_t j = 0; j < count_; ++j) {
      const double y = day[row_slot_[j]];
      if (y == y) {
        days.total += y;
        ++days.count;
      }
    }
    for (std::size_t j = 0; j < count_; ++j) {
      const double y = day[row_slot_[j]] - days.total / days.count;
      if (y == y) around += y * y;
    }
  }
  const double state[Features::kMarket] = {
      recent(markets, market, 4),
      recent(markets, market, 24),
      seven,
      wide,
      recent(move_.end(bitcoin_, slot_), move_now_[bitcoin_], 24),
      days.count > 1 ? std::sqrt(around / (days.count - 1)) : kNaN,
      static_cast<double>(hour_ % 24),
      static_cast<double>((hour_ / 24 + 3) % 7),
  };
  for (const double x : state) {
    float* a = next();
    const auto y = static_cast<float>(x);
    CRYPTO_VECTOR_LOOP
    for (std::size_t i = 0; i < kSlots; ++i) a[i] = y;
  }
}

void QuickEngine::forecast() {
  if (forest_.trees() == 0) throw std::logic_error("no model is loaded");
  forest_.predict(table_.data(), forecast_.data());
}

const std::vector<double>& QuickEngine::decide(const double* held) {
  // The same problem as `Optimizer`, for all coins at once and with a surer search.
  alignas(64) double profit[kSlots], risk[kSlots], over[kSlots], beta[kSlots], from[kSlots];
  alignas(64) double pay[kSlots], to[kSlots];
  for (std::size_t s = 0; s < kSlots; ++s) {  // an empty slot: nothing held and nothing to gain
    profit[s] = 0.0;
    risk[s] = over[s] = 1.0;
    beta[s] = from[s] = to[s] = 0.0;
    pay[s] = 1e9;
  }
  std::fill(wanted_.begin(), wanted_.end(), 0.0);
  double held_dollars = 0.0, held_beta = 0.0;
  std::size_t n = 0;
  double signals = 0.0;
  for (std::size_t j = 0; j < count_; ++j) {
    const std::uint32_t s = row_slot_[j];
    const double f = forecast_[s], v = volatility_[s];
    if (!std::isfinite(f) || !(v > 0.002)) continue;
    from[s] = held[slot_coin_[s]];
    risk[s] = std::clamp(v, limits_.least_volatility, limits_.most_volatility);
    beta[s] = slot_beta_[s] == slot_beta_[s] ? slot_beta_[s] : 1.0;
    pay[s] = 0.0;
    signals += f;
    ++n;
  }
  steps_ = 0;
  if (n < limits_.fewest_coins) {
    for (std::size_t i = 0; i < coins_; ++i) wanted_[i] = held[i] * 0.5;
    return wanted_;
  }
  for (std::size_t i = 0; i < coins_; ++i) {
    if (held[i] == 0.0) continue;
    const std::uint32_t s = slot_of_[i];
    if (s != kNowhere && pay[s] == 0.0) continue;
    // It left the universe: sold off in halves.
    wanted_[i] = held[i] * 0.5;
    const double b = s != kNowhere ? slot_beta_[s] : new_beta(i);
    held_dollars += wanted_[i];
    held_beta += wanted_[i] * (b == b ? b : 1.0);
  }
  const double average = signals / static_cast<double>(n);
  Lanes risks;
  for (std::size_t s = 0; s < kSlots; s += 8)
    for (std::size_t l = 0; l < 8; ++l) {
      const std::size_t i = s + l;
      const bool on = pay[i] == 0.0;
      const double v = risk[i], r = limits_.risk_aversion * v * v;
      const double value = (static_cast<double>(forecast_[i]) - average) * v;
      profit[i] = on ? value : 0.0;
      risk[i] = on ? r : 1.0;
      over[i] = 1.0 / risk[i];
      risks.lane[l] += on ? r : 0.0;
    }
  for (std::size_t j = 0; j < count_; ++j) {
    const std::uint32_t s = row_slot_[j];
    if (pay[s] == 0.0) pay[s] = limits_.trade_penalty * trade_cost(slot_rank_[s]) * over[s];
  }
  // For given prices of net dollars and net beta every coin has a closed form. The right prices make
  // both nets zero. Each step takes Newton's direction, and then the distance at which the nets have
  // no more to gain along it.
  const double size = static_cast<double>(n), cap = limits_.cap;
  const double ridge = 0.002 * size / (risks.total() / size);  // for when no coin would move
  struct Nets {
    double dollars, beta, a, b, d;  // and how fast they change with the prices
    double along(double x, double y) const { return dollars * x + beta * y; }
    bool small() const { return std::max(std::abs(dollars), std::abs(beta)) < 1e-4; }
  };
  const auto nets = [&](double dollar_price, double beta_price) {
    ++steps_;
    Lanes dollars, betas, a, b, d;
    for (std::size_t s = 0; s < kSlots; s += 8)
      for (std::size_t l = 0; l < 8; ++l) {
        const std::size_t i = s + l;
        const double best = (profit[i] - dollar_price - beta[i] * beta_price) * over[i];
        const double up = best - pay[i], down = best + pay[i], h = from[i];
        const double aim = up > h ? up : down < h ? down : h;
        const double x = aim < -cap ? -cap : aim > cap ? cap : aim;
        to[i] = x;
        dollars.lane[l] += x;
        betas.lane[l] += beta[i] * x;
        const double free = ((x != h) & (x < cap) & (x > -cap)) ? over[i] : 0.0;
        a.lane[l] += free;
        b.lane[l] += beta[i] * free;
        d.lane[l] += beta[i] * beta[i] * free;
      }
    return Nets{held_dollars + dollars.total(), held_beta + betas.total(), ridge + a.total(),
                b.total(), ridge + d.total()};
  };
  constexpr int kMost = 100;
  double dollar_price = 0.0, beta_price = 0.0;
  Nets now = nets(dollar_price, beta_price);
  while (!now.small() && steps_ < kMost) {
    const double determinant = now.a * now.d - now.b * now.b;
    const double x = (now.d * now.dollars - now.b * now.beta) / determinant;
    const double y = (now.a * now.beta - now.b * now.dollars) / determinant;
    const double start = now.along(x, y);
    // `low` is too near and `high` too far. Halving the value of an end that stays keeps the
    // secant from getting stuck (the Illinois rule).
    double low = 0.0, high = 0.0, at_low = start, at_high = 0.0, step = 1.0;
    for (int side = 0;;) {
      now = nets(dollar_price + step * x, beta_price + step * y);
      const double here = now.along(x, y);
      if (std::abs(here) <= 0.5 * start || now.small() || steps_ >= kMost) break;
      if (here > 0.0) {
        low = step;
        at_low = here;
        if (high == 0.0) {
          step *= 2.0;
          continue;
        }
        if (side == 1) at_high *= 0.5;
        side = 1;
      } else {
        high = step;
        at_high = here;
        if (side == -1) at_low *= 0.5;
        side = -1;
      }
      step = low + (high - low) * at_low / (at_low - at_high);
    }
    dollar_price += step * x;
    beta_price += step * y;
  }
  Lanes sizes;
  for (std::size_t s = 0; s < kSlots; s += 8)
    for (std::size_t l = 0; l < 8; ++l) sizes.lane[l] += std::abs(to[s + l]);
  const double scale = std::min(1.0, limits_.gross / std::max(sizes.total(), 1e-12));
  for (std::size_t j = 0; j < count_; ++j) {
    const std::uint32_t s = row_slot_[j];
    if (pay[s] < 1e9) wanted_[slot_coin_[s]] = to[s] * scale;
  }
  return wanted_;
}

const std::vector<double>& QuickEngine::on_bar(const Bar& bar, const double* held) {
  inputs(bar);
  forecast();
  return decide(held);
}

const std::vector<double>& QuickEngine::rehearse(Bar bar, const double* held) {
  const std::int64_t hour = hour_;
  bar.hour = seen_ > 0 ? hour + 1 : bar.hour;
  on_bar(bar, held);
  hour_ = hour;
  settled_ = true;
  return wanted_;
}

double QuickEngine::new_beta(std::size_t i) const {
  const double x = move_now_[i], product = x * market_now_;
  const double a = move_count_[i] + one(x), b = product_count_[i] + one(product);
  const double left = given(add(product_sum_[i], product) / b, b, kMonthNeed);
  const double right = given(add(move_sum_[i], x) / a, a, kMonthNeed);
  return clip((left - right * market_average_) / market_spread_, 0.0, 3.0);
}

void QuickEngine::settle(const Bar& bar) {
  if (settled_ || bar.hour != hour_) throw std::logic_error("settle: not the bar just taken in");
  settled_ = true;
  slot_ = seen_ % kLength;
  ++seen_;
  market_.write(0, slot_, market_now_);
  const double leaving_market = market_.end(0, slot_)[-kMonth];
  for (std::size_t i = 0; i < coins_; ++i) {
    const double move = move_now_[i], close = bar.close[i], dollars = bar.dollars[i];
    log_.write(i, slot_, log_now_[i]);
    move_.write(i, slot_, move);
    own_.write(i, slot_, move - beta_[i] * market_now_);
    high_.write(i, slot_, bar.high[i]);
    low_.write(i, slot_, bar.low[i]);
    dollars_.write(i, slot_, dollars);
    weighted_.write(i, slot_, close * dollars);
    variance_.write(i, slot_, bar.variance[i]);
    signed_.write(i, slot_, bar.signed_dollars[i]);
    reverse_.write(i, slot_, move * last_move_[i]);
    thin_.write(i, slot_, std::abs(move) / (dollars < 1.0 ? 1.0 : dollars));
    beta_[i] = new_beta(i);
    age_[i] += one(close);
    last_log_[i] = log_now_[i];
    last_move_[i] = move;

    // Running sums over the month, already without the hour that leaves next.
    const double old = move_.end(i, slot_)[-kMonth];
    const double product = move * market_now_, old_product = old * leaving_market;
    move_sum_[i] = add(add(move_sum_[i], move), -old);
    move_count_[i] += one(move) - one(old);
    product_sum_[i] = add(add(product_sum_[i], product), -old_product);
    product_count_[i] += one(product) - one(old_product);
    const double* traded = dollars_.end(i, slot_);
    const Sum day = add_valid(traded - 23, traded);
    day_sum_[i] = day.total;
    day_count_[i] = day.count;

    RollingMedian& median = medians_[i];
    median.add(day_now_[i]);
    median.retire();
    const auto n = static_cast<std::ptrdiff_t>(median.size()) + 1;  // once the next value is in
    median_half_[i] = n >= kMonthNeed ? 0.5 : kNaN;
    median_none_[i] = median.value(kMonthNeed);
    median_low_[i] = median.sorted((n - 1) / 2 - 1);
    median_mid_[i] = median.sorted((n - 1) / 2);
    median_low2_[i] = median.sorted(n / 2 - 1);
    median_high_[i] = median.sorted(n / 2);
  }
  std::fill(rank_.begin(), rank_.end(), kNaN);
  for (std::size_t i = 0; i < coins_ && key_[order_[i]] >= 0;) {
    std::size_t j = i;
    while (j + 1 < coins_ && key_[order_[j + 1]] == key_[order_[i]]) ++j;
    const double shared = 0.5 * static_cast<double>(i + j) + 1.0;
    for (; i <= j; ++i) rank_[order_[i]] = shared;
  }
  choose_slots();
  prepare();
}

void QuickEngine::choose_slots() {
  std::fill(slot_of_.begin(), slot_of_.end(), kNowhere);
  used_ = std::min(coins_, kSlots);
  for (std::size_t s = 0; s < used_; ++s) {
    slot_coin_[s] = order_[s];
    slot_of_[order_[s]] = static_cast<std::uint32_t>(s);
  }
}

void QuickEngine::prepare() {
  const auto put = [this](std::size_t row, std::size_t s, double x) {
    before_[row * kSlots + s] = x;
  };
  constexpr auto shorter = [](auto windows) {
    for (int& w : windows) --w;
    return windows;
  };
  std::fill(before_.begin(), before_.end(), kNaN);
  for (std::size_t s = 0; s < used_; ++s) {
    const std::size_t c = slot_coin_[s];
    put(kLastBeta, s, beta_[c]);
    put(kLastLog, s, last_log_[c]);
    put(kLastMove, s, last_move_[c]);
    put(kBetaMove, s, move_sum_[c]);
    put(kBetaMoveCount, s, move_count_[c]);
    put(kBetaProduct, s, product_sum_[c]);
    put(kBetaProductCount, s, product_count_[c]);

    const double* log = log_.end(c, slot_);
    for (std::size_t w = 0; w < kReturns.size(); ++w) put(kLag + w, s, log[-kReturns[w]]);
    const auto windows = [&](const History& of, const auto& hours, std::size_t sum,
                             std::size_t count) {
      const auto sums = nested_sums(of.end(c, slot_), shorter(hours));
      for (std::size_t w = 0; w < hours.size(); ++w) {
        put(sum + w, s, sums[w].total);
        put(count + w, s, sums[w].count);
      }
    };
    windows(own_, kReturns, kOwnSum, kOwnCount);
    windows(dollars_, kFlows, kTraded, kTradedCount);
    windows(weighted_, kFlows, kWeighted, kWeightedCount);
    windows(signed_, kFlows, kFlow, kFlowCount);
    windows(variance_, kVolatilities, kVariance, kVarianceCount);
    windows(thin_, std::array<int, 1>{168}, kThin, kThinCount);
    windows(reverse_, std::array<int, 1>{168}, kReverse, kReverseCount);
    windows(move_, std::array<int, 1>{24}, kDay, kDayCount);

    const double *high = high_.end(c, slot_), *low = low_.end(c, slot_);
    double top = -kInf, bottom = kInf, tops = 0, bottoms = 0;
    int k = 1;
    for (std::size_t w = 0; w < kRanges.size(); ++w) {
      for (; k < kRanges[w]; ++k) {
        top = high[-k] > top ? high[-k] : top;
        bottom = low[-k] < bottom ? low[-k] : bottom;
        tops += one(high[-k]);
        bottoms += one(low[-k]);
      }
      put(kTop + w, s, top);
      put(kTopCount + w, s, tops);
      put(kBottom + w, s, bottom);
      put(kBottomCount + w, s, bottoms);
    }

    const double* move = move_.end(c, slot_);
    double one_ = 0, two = 0, three = 0, count = 0, best = -kInf, worst = kInf, seen = 0;
    for (int h = 1; h < 168; ++h) {
      const double x = move[-h];
      if (x != x) continue;
      one_ += x;
      two += x * x;
      three += x * x * x;
      ++count;
      if (h < 24) {
        best = std::max(best, x);
        worst = std::min(worst, x);
        ++seen;
      }
    }
    put(kMove1, s, one_);
    put(kMove2, s, two);
    put(kMove3, s, three);
    put(kMoveCount, s, count);
    put(kBest, s, best);
    put(kWorst, s, worst);
    put(kExtremeCount, s, seen);
    Sum same;
    for (int d = 1; d <= 7; ++d) {
      const double four = add_valid(move - (24 * d - 1), move - (24 * d - 4) + 1).sum(4);
      if (four == four) {
        same.total += four;
        ++same.count;
      }
    }
    put(kSameHours, s, same.mean(1));
  }
  prepare_known();
}

void QuickEngine::prepare_known() {
  const std::int64_t hour = settled_ ? hour_ + 1 : hour_, yesterday = hour / 24 - 1;
  const auto paid = [&](std::int64_t day, std::size_t coin) {
    const auto at = static_cast<std::size_t>((day % 7 + 7) % 7);
    return day >= 0 && funding_day_[at] == day ? funding_[at * coins_ + coin] * 1e4 : kNaN;
  };
  for (std::size_t s = 0; s < used_; ++s) {
    const std::size_t c = slot_coin_[s];
    const bool dated = !listed_.empty() && listed_[c] > 0;
    const double age = dated ? static_cast<double>(std::max<std::int64_t>(hour - listed_[c], kMonth))
                             : age_[c] + 1;
    before_[kLogAge * kSlots + s] = std::log(age);
    before_[kFunding1 * kSlots + s] = paid(yesterday, c);
    Sum seven;
    for (int d = 0; d < 7; ++d) {
      const double x = paid(yesterday - d, c);
      if (x == x) {
        seven.total += x;
        ++seven.count;
      }
    }
    const bool known = funding_day_[static_cast<std::size_t>((yesterday % 7 + 7) % 7)] == yesterday;
    before_[kFunding7 * kSlots + s] = known ? seven.mean(4) : kNaN;
  }
}

}  // namespace crypto
