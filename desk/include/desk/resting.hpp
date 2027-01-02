#pragma once
// Trades a small amount by waiting for others to come to us, and crosses the spread if they do not.
//
// The order rests at the best price, or one tick better when there is room. It moves when somebody
// outbids it, and steps back when the coin's price elsewhere says that a fill here would be a bad
// one. At the deadline what is left is bought or sold at once.
//
// The market is not changed by our order: a fill is only assumed when somebody traded through our
// price, or at our price after everything that was waiting there before us.
#include <algorithm>
#include <cmath>
#include <optional>

#include "desk/market.hpp"

namespace desk {

struct Policy {
    bool improve = true;                       // go one tick better than the best price
    std::optional<double> guard;               // stay this many basis points on the safe side of fair
    std::int64_t latency = 100'000'000;        // ns until the exchange acts on what we send
    std::int64_t patience = 900'000'000'000;   // ns until the rest is traded at once
    std::int64_t pause = 250'000'000;          // ns between moves that are not urgent
};

// One coin's market, as seen so far.
class Market {
public:
    void on(const Event& e) {
        if (e.kind == Kind::quote) { bid = e.a; ask = e.b; bid_size = e.x; ask_size = e.y; }
        if (e.kind == Kind::index) index = e.a;
        if (e.kind == Kind::gap) { *this = Market{}; return; }
        if (e.kind == Kind::trade || !open() || index <= 0) return;
        // How far this exchange usually stands from the others, over the last minute or so.
        const double now = std::log(middle() / static_cast<double>(index));
        const double passed = static_cast<double>(e.time - when_) * 1e-9;
        basis_ = when_ < 0 ? now : basis_ + (now - basis_) * (1.0 - std::exp(-std::max(passed, 0.0) / 60.0));
        when_ = e.time;
    }
    bool open() const { return bid > 0 && ask > bid; }
    double middle() const { return 0.5 * static_cast<double>(bid + ask); }
    double fair() const { return when_ < 0 ? 0.0 : static_cast<double>(index) * std::exp(basis_); }

    Price bid = 0, ask = 0, index = 0;
    std::uint32_t bid_size = 0, ask_size = 0;

private:
    double basis_ = 0;
    std::int64_t when_ = -1;  // not known yet
};

class Resting {
public:
    enum class State : std::uint8_t { working, rested, crossed, lost };

    Resting(int side, std::uint32_t lots, Price tick, const Policy& policy, const Market& m, std::int64_t now)
        : side_(side), lots_(lots), tick_(tick), policy_(policy), started_(now), middle_(m.middle()) { think(m, now); }

    // `m` is the market before `e`. Call it for every event of this coin, in order.
    State before(const Market& m, const Event& e) {
        if (state_ != State::working) return state_;
        if (e.kind == Kind::gap) return finish(State::lost, 0, e.time);  // no idea what happened meanwhile
        arrive(m, e.time);
        if (e.time >= started_ + policy_.patience + policy_.latency && m.open())
            return finish(State::crossed, side_ > 0 ? m.ask : m.bid, e.time);
        if (price_ == 0) return state_;
        if (e.kind == Kind::trade && e.side == -side_) {  // somebody in a hurry on the other side
            if (better(price_, e.a)) return finish(State::rested, price_, e.time);
            if (e.a == price_ && known_) {
                ahead_ -= e.x;
                if (ahead_ <= -static_cast<std::int64_t>(lots_)) return finish(State::rested, price_, e.time);
            }
        }
        if (e.kind == Kind::quote) {
            const Price other = side_ > 0 ? e.b : e.a;
            if (other > 0 && !better(other, price_)) return finish(State::rested, price_, e.time);  // they came to our price
            look(side_ > 0 ? e.a : e.b, side_ > 0 ? e.x : e.y);
        }
        return state_;
    }
    // And this right after, with the market that includes the event.
    void after(const Market& m, std::int64_t now) { if (state_ == State::working) think(m, now); }

    State state() const { return state_; }
    Price resting_at() const { return price_; }
    int side() const { return side_; }
    std::int64_t started() const { return started_; }
    std::int64_t took() const { return ended_ - started_; }
    int moves() const { return moves_; }
    // Price paid against the middle at the start, in basis points, without fees. Less is better.
    double cost() const { return side_ * (static_cast<double>(got_) / middle_ - 1.0) * 1e4; }

private:
    // Is `a` further on the other side than `b`? For a buyer: is `b` cheaper than `a`?
    bool better(Price a, Price b) const { return side_ > 0 ? a > b : a < b; }

    State finish(State s, Price at, std::int64_t now) { got_ = at; ended_ = now; return state_ = s; }

    // What waits in front of us. It can only shrink: newcomers queue behind.
    void look(Price best, std::uint32_t size) {
        if (best != price_) return;
        ahead_ = known_ ? std::min<std::int64_t>(ahead_, size) : size;
        known_ = true;
    }
    // The exchange has now acted on our last message.
    void arrive(const Market& m, std::int64_t now) {
        if (!sent_ || now < lands_) return;
        sent_ = false;
        price_ = next_;
        known_ = false;
        ahead_ = 0;
        if (price_ == 0) return;
        const Price best = side_ > 0 ? m.bid : m.ask, other = side_ > 0 ? m.ask : m.bid;
        if (!m.open() || !better(other, price_)) { price_ = 0; return; }  // post only: refused
        if (better(price_, best)) known_ = true;  // alone in front
        else look(best, side_ > 0 ? m.bid_size : m.ask_size);
    }
    void send(Price p, std::int64_t now) {
        next_ = p;
        sent_ = true;
        sent_at_ = now;
        lands_ = now + policy_.latency;
        ++moves_;
    }
    void think(const Market& m, std::int64_t now) {
        if (sent_ || !m.open()) return;
        const Price best = side_ > 0 ? m.bid : m.ask;
        Price limit = 0;  // the worst price at which a fill is welcome
        if (policy_.guard) {
            const double fair = m.fair();
            if (fair <= 0) return;
            const double x = fair * (1.0 - side_ * *policy_.guard * 1e-4) / static_cast<double>(tick_);
            limit = static_cast<Price>(side_ > 0 ? std::floor(x) : std::ceil(x)) * tick_;
        }
        if (price_ != 0) {
            const bool danger = limit != 0 && better(price_, limit);
            const bool beaten = better(best, price_) && (limit == 0 || better(limit, price_));
            if (!danger && !(beaten && now - sent_at_ >= policy_.pause)) return;
        } else if (moves_ > 0 && now - sent_at_ < policy_.pause) {
            return;
        }
        Price want = best;
        if (policy_.improve && m.ask - m.bid >= 2 * tick_) want += side_ * tick_;
        if (limit != 0 && better(want, limit)) want = limit;
        if (want > 0 && want != price_) send(want, now);
    }

    int side_;
    std::uint32_t lots_;
    Price tick_;
    Policy policy_;
    std::int64_t started_, ended_ = 0;
    double middle_;
    State state_ = State::working;
    Price price_ = 0, next_ = 0, got_ = 0;  // a price of zero is no order
    std::int64_t ahead_ = 0, lands_ = 0, sent_at_ = 0;
    bool sent_ = false, known_ = false;
    int moves_ = 0;
};

}  // namespace desk
