#include "crypto/features.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace crypto {
namespace {

constexpr std::size_t kLength = Features::kMonth + 1;
constexpr std::array<int, 11> kReturnHours{1, 2, 4, 8, 12, 24, 48, 72, 168, 336, 720};
constexpr std::array<int, 5> kRangeHours{12, 24, 72, 168, 720};
constexpr std::array<int, 3> kFlowHours{4, 24, 168};
constexpr std::array<int, 3> kVolatilityHours{24, 168, 720};
constexpr std::array<int, 3> kVolatilityNeed{20, 120, 480};
constexpr int kMonthNeed = 480;

int most_of(int window) { return std::max(1, static_cast<int>(window * 0.8)); }

// Not-a-number passes through both, as it does in pandas.
double clip(double x, double low, double high) { return x < low ? low : x > high ? high : x; }

struct Extremes {
  double most = -std::numeric_limits<double>::infinity();
  double least = std::numeric_limits<double>::infinity();
  int count = 0;

  void add(double x) {
    if (x != x) return;
    most = std::max(most, x);
    least = std::min(least, x);
    ++count;
  }
};

double full_sum(const double* end, int window) { return add_valid(end - window, end).sum(window); }

double skewness(const double* first, const double* last, int need) {
  const Sum s = add_valid(first, last);
  if (s.count < std::max(need, 3)) return kNaN;
  const double n = s.count, mean = s.total / n;
  double two = 0.0, three = 0.0;
  for (; first != last; ++first) {
    if (*first != *first) continue;
    const double d = *first - mean;
    two += d * d;
    three += d * d * d;
  }
  two /= n;
  three /= n;
  if (two <= 1e-14) return kNaN;
  return std::sqrt(n * (n - 1)) * three / ((n - 2) * two * std::sqrt(two));
}

}  // namespace

Features::Features(std::size_t coins, std::size_t bitcoin, std::size_t universe)
    : coins_(coins), bitcoin_(bitcoin), universe_(universe),
      close_(coins, kLength), high_(coins, kLength), low_(coins, kLength), log_(coins, kLength),
      move_(coins, kLength), own_(coins, kLength), dollars_(coins, kLength),
      weighted_(coins, kLength), variance_(coins, kLength), signed_(coins, kLength),
      market_(1, kLength), reverse_(coins, kLength), thin_(coins, kLength),
      daily_dollars_(coins, RollingMedian(kMonth)), volume_(coins, kNaN), rank_(coins, kNaN),
      beta_(coins, kNaN), volatility_(coins, kNaN), sum_move_(coins), sum_product_(coins),
      count_move_(coins), count_product_(coins), age_(coins), tradable_(coins),
      funding_(7 * coins, kNaN), funding_day_(7, -1), order_(coins), scratch_rank_(coins),
      scratch_column_(coins), table_(coins * kColumns) {
  if (bitcoin >= coins) throw std::invalid_argument("bitcoin must be one of the coins");
  rows_.reserve(coins);
}

const std::vector<std::string>& Features::names() {
  static const std::vector<std::string> all = [] {
    std::vector<std::string> out;
    const auto hours = [](int w) { return std::to_string(w) + "h"; };
    for (const int w : kReturnHours) {
      out.push_back("return_" + hours(w));
      out.push_back("own_" + hours(w));
    }
    for (const int w : kRangeHours) out.push_back("range_" + hours(w));
    for (const int w : kFlowHours)
      for (const char* name : {"vwap_", "flow_", "volume_"}) out.push_back(name + hours(w));
    for (const char* name :
         {"vol_day_to_week", "vol_week_to_month", "vol_month", "beta", "size", "illiquidity",
          "skew", "best_hour", "worst_hour", "reversal", "same_hours", "age", "funding_1d",
          "funding_7d"})
      out.emplace_back(name);
    const std::size_t own = out.size();
    for (std::size_t i = 0; i < own; ++i) out.push_back(out[i] + "_rank");
    for (const char* name : {"market_4h", "market_24h", "market_7d", "market_vol", "bitcoin_24h",
                             "spread_of_coins", "hour", "weekday"})
      out.emplace_back(name);
    return out;
  }();
  return all;
}

void Features::use_live_scale(std::vector<double> size_by_rank, std::vector<std::int64_t> listed) {
  if (size_by_rank.empty() || listed.size() != coins_)
    throw std::invalid_argument("live scale: wrong lengths");
  size_by_rank_ = std::move(size_by_rank);
  listed_ = std::move(listed);
}

void Features::push_funding(std::int64_t day, const double* paid) {
  const auto at = static_cast<std::size_t>(day % 7);
  funding_day_[at] = day;
  std::copy(paid, paid + coins_, funding_.begin() + static_cast<std::ptrdiff_t>(at * coins_));
}

void Features::push(const Bar& bar) {
  if (seen_ > 0 && bar.hour != hour_ + 1) throw std::invalid_argument("hours must be in order");
  hour_ = bar.hour;
  slot_ = seen_ % kLength;
  ++seen_;

  for (std::size_t i = 0; i < coins_; ++i) {
    const double close = bar.close[i], log = std::log(close);
    log_.write(i, slot_, log);
    const double* logs = log_.end(i, slot_);
    const double* moves = move_.end(i, slot_);
    const double before = seen_ > 1 ? moves[-2] : kNaN;
    const double move = seen_ > 1 ? clip(log - logs[-2], -0.5, 0.5) : kNaN;
    move_.write(i, slot_, move);
    close_.write(i, slot_, close);
    high_.write(i, slot_, bar.high[i]);
    low_.write(i, slot_, bar.low[i]);
    dollars_.write(i, slot_, bar.dollars[i]);
    weighted_.write(i, slot_, close * bar.dollars[i]);
    variance_.write(i, slot_, bar.variance[i]);
    signed_.write(i, slot_, bar.signed_dollars[i]);
    reverse_.write(i, slot_, move * before);
    const double dollars = bar.dollars[i];
    thin_.write(i, slot_, std::abs(move) / (dollars < 1.0 ? 1.0 : dollars));
    age_[i] += close == close;
    const double* traded = dollars_.end(i, slot_);
    daily_dollars_[i].push(add_valid(traded - 24, traded).sum(20));
    volume_[i] = daily_dollars_[i].value(kMonthNeed);
    scratch_rank_[i] = close == close ? volume_[i] : kNaN;
  }

  average_ranks(scratch_rank_.data(), coins_, order_, rank_.data(), true);
  double total = 0.0;
  int count = 0;
  for (std::size_t i = 0; i < coins_; ++i) {
    tradable_[i] = rank_[i] <= static_cast<double>(universe_) && age_[i] >= kMonth;
    const double move = move_.end(i, slot_)[-1];
    if (tradable_[i] && move == move) {
      total += move;
      ++count;
    }
  }
  const double market = count ? total / count : kNaN;
  market_.write(0, slot_, market);
  const double* markets = market_.end(0, slot_);
  const Sum month = add_valid(markets - kMonth, markets);
  const double average = month.mean(kMonthNeed);
  double squares = 0.0;
  for (int k = 1; k <= kMonth; ++k) {
    const double d = markets[-k] - average;
    if (d == d) squares += d * d;
  }
  const double spread = month.count >= kMonthNeed ? squares / (month.count - 1) : kNaN;

  for (std::size_t i = 0; i < coins_; ++i) {
    const double* moves = move_.end(i, slot_);
    const double move = moves[-1];
    own_.write(i, slot_, move - beta_[i] * market);  // last hour's beta
    // Running sums over the month: add this hour, drop the one that has just left.
    const auto change = [](double x, double sign, double& sum, int& n) {
      if (x != x) return;
      sum += sign * x;
      n += sign > 0 ? 1 : -1;
    };
    change(move, 1, sum_move_[i], count_move_[i]);
    change(move * market, 1, sum_product_[i], count_product_[i]);
    if (seen_ > static_cast<std::size_t>(kMonth)) {
      const double old = moves[-1 - kMonth], old_market = markets[-1 - kMonth];
      change(old, -1, sum_move_[i], count_move_[i]);
      change(old * old_market, -1, sum_product_[i], count_product_[i]);
    }
    const double product = Sum{sum_product_[i], count_product_[i]}.mean(kMonthNeed);
    const double own_average = Sum{sum_move_[i], count_move_[i]}.mean(kMonthNeed);
    beta_[i] = clip((product - own_average * average) / spread, 0.0, 3.0);
  }
}

double Features::week_volatility(std::size_t coin) const {
  const double* v = variance_.end(coin, slot_);
  return std::sqrt(add_valid(v - 168, v).mean(120) * 24);
}

void Features::coin_row(std::size_t coin, float* out) const {
  const auto keep = [&out](double x) { *out++ = static_cast<float>(x); };
  const double* log = log_.end(coin, slot_);
  const double* own = own_.end(coin, slot_);
  const double* move = move_.end(coin, slot_);
  const double* dollars = dollars_.end(coin, slot_);
  const double close = close_.end(coin, slot_)[-1], volume = volume_[coin];

  const auto variance = nested_sums(variance_.end(coin, slot_), kVolatilityHours);
  std::array<double, 3> vol;
  for (std::size_t i = 0; i < 3; ++i) vol[i] = std::sqrt(variance[i].mean(kVolatilityNeed[i]) * 24);
  const double day = vol[0], week = vol[1], month = vol[2];

  const auto own_sums = nested_sums(own, kReturnHours);
  for (std::size_t i = 0; i < kReturnHours.size(); ++i) {
    const int w = kReturnHours[i];
    const double scale = week * std::sqrt(w / 24.0);
    keep((log[-1] - log[-1 - w]) / scale);
    keep(own_sums[i].sum(most_of(w)) / scale);
  }

  const double *high = high_.end(coin, slot_), *low = low_.end(coin, slot_);
  Extremes top, bottom;
  int k = 0;
  for (const int w : kRangeHours) {
    for (; k < w; ++k) {
      top.add(high[-1 - k]);
      bottom.add(low[-1 - k]);
    }
    const int need = static_cast<int>(w * 0.8);
    const bool ok = top.count >= need && bottom.count >= need;
    keep(ok ? (close - bottom.least) / (top.most - bottom.least) : kNaN);
  }

  const auto traded = nested_sums(dollars, kFlowHours);
  const auto weighted = nested_sums(weighted_.end(coin, slot_), kFlowHours);
  const auto flow = nested_sums(signed_.end(coin, slot_), kFlowHours);
  for (std::size_t i = 0; i < kFlowHours.size(); ++i) {
    const int w = kFlowHours[i], need = most_of(w);
    const double sum = traded[i].sum(need);
    keep(std::log(close * sum / weighted[i].sum(need)) / (week * std::sqrt(w / 24.0)));
    keep(flow[i].sum(need) / sum);
    keep(std::log(traded[i].mean(need) / (volume / 24) + 1e-3));
  }

  keep(std::log(day / week));
  keep(std::log(week / month));
  keep(std::log(month));
  keep(beta_[coin]);
  keep(std::log(volume));
  const double* thin = thin_.end(coin, slot_);
  keep(std::log(add_valid(thin - 168, thin).mean(120) * volume));
  keep(skewness(move - 168, move, 120));
  Extremes hours;
  for (int h = 1; h <= 24; ++h) hours.add(move[-h]);
  keep(hours.count >= 20 ? hours.most / week : kNaN);
  keep(hours.count >= 20 ? hours.least / week : kNaN);

  const double* reverse = reverse_.end(coin, slot_);
  Sum squares;
  for (int h = 1; h <= 168; ++h) {
    const double x = move[-h];
    if (x == x) {
      squares.total += x * x;
      ++squares.count;
    }
  }
  keep(add_valid(reverse - 168, reverse).mean(120) / squares.mean(120));

  // The move in the same four hours of each of the past seven days.
  Sum same;
  for (int d = 1; d <= 7; ++d) {
    const double four = full_sum(move - (24 * d - 4), 4);
    if (four == four) {
      same.total += four;
      ++same.count;
    }
  }
  keep(same.mean(1) / week);
  keep(std::log(static_cast<double>(age_[coin])));

  const std::int64_t yesterday = hour_ / 24 - 1;
  const auto paid = [&](std::int64_t d) {
    const auto at = static_cast<std::size_t>(d % 7);
    return funding_day_[at] == d ? funding_[at * coins_ + coin] * 1e4 : kNaN;
  };
  keep(paid(yesterday));
  Sum seven;
  if (funding_day_[static_cast<std::size_t>(yesterday % 7)] == yesterday) {
    for (int d = 0; d < 7; ++d) {
      const double x = paid(yesterday - d);
      if (x == x) {
        seven.total += x;
        ++seven.count;
      }
    }
  }
  keep(seven.mean(4));
}

void Features::compute() {
  rows_.clear();
  for (std::size_t i = 0; i < coins_; ++i) {
    volatility_[i] = week_volatility(i);
    if (tradable_[i]) rows_.push_back(i);
  }
  const std::size_t n = rows_.size();
  for (std::size_t j = 0; j < n; ++j) coin_row(rows_[j], table_.data() + j * kColumns);

  constexpr std::size_t kSize = 40, kAge = 47;
  if (!listed_.empty())
    for (std::size_t j = 0; j < n; ++j)
      if (const std::int64_t first = listed_[rows_[j]]; first > 0)
        table_[j * kColumns + kAge] = static_cast<float>(
            std::log(static_cast<double>(std::max<std::int64_t>(hour_ - first, kMonth))));

  for (std::size_t f = 0; f < kOwn; ++f) {
    for (std::size_t j = 0; j < n; ++j) scratch_column_[j] = table_[j * kColumns + f];
    const std::size_t m = average_ranks(scratch_column_.data(), n, order_, scratch_rank_.data());
    for (std::size_t j = 0; j < n; ++j)
      table_[j * kColumns + kOwn + f] =
          static_cast<float>(scratch_rank_[j] / static_cast<double>(m)) - 0.5F;
  }
  if (!size_by_rank_.empty())
    for (std::size_t j = 0; j < n; ++j) {
      const auto r = static_cast<std::size_t>(rank_[rows_[j]]);
      table_[j * kColumns + kSize] =
          static_cast<float>(size_by_rank_[std::min(r, size_by_rank_.size()) - 1]);
    }

  const double* market = market_.end(0, slot_);
  const Sum week = add_valid(market - 168, market);
  double squares = 0.0;
  for (int h = 1; h <= 168; ++h) {
    const double d = market[-h] - week.total / week.count;
    squares += d * d;
  }
  // The spread between the coins' moves over the past day.
  Sum moves;
  for (std::size_t j = 0; j < n; ++j) {
    const double x = full_sum(move_.end(rows_[j], slot_), 24);
    scratch_rank_[j] = x;
    if (x == x) {
      moves.total += x;
      ++moves.count;
    }
  }
  double wide = 0.0;
  for (std::size_t j = 0; j < n; ++j)
    if (scratch_rank_[j] == scratch_rank_[j]) {
      const double d = scratch_rank_[j] - moves.total / moves.count;
      wide += d * d;
    }
  const std::array<double, kMarket> state{
      full_sum(market, 4),
      full_sum(market, 24),
      week.sum(168),
      week.count == 168 ? std::sqrt(squares / 167) : kNaN,
      full_sum(move_.end(bitcoin_, slot_), 24),
      moves.count > 1 ? std::sqrt(wide / (moves.count - 1)) : kNaN,
      static_cast<double>(hour_ % 24),
      static_cast<double>((hour_ / 24 + 3) % 7),  // 1 January 1970 was a Thursday. Monday is 0
  };
  for (std::size_t j = 0; j < n; ++j)
    for (std::size_t s = 0; s < kMarket; ++s)
      table_[j * kColumns + 2 * kOwn + s] = static_cast<float>(state[s]);
}

}  // namespace crypto
