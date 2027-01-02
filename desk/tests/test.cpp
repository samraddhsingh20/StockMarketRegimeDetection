#include <cmath>
#include <functional>
#include <iostream>

#include "desk/resting.hpp"
#include "desk/tape.hpp"

using namespace desk;

static int failures = 0;
#define CHECK(x) do { if (!(x)) { ++failures; std::cerr << __FILE__ << ':' << __LINE__ << ": " #x "\n"; } } while (0)

static bool throws(const std::function<void()>& f) { try { f(); } catch (const std::exception&) { return true; } return false; }

constexpr std::int64_t kMs = 1'000'000, kS = 1'000 * kMs;
constexpr Price kTick = 100;

static Event quote(std::int64_t t, Price bid, Price ask, std::uint32_t x = 50, std::uint32_t y = 50) { Event e; e.time = t; e.a = bid; e.b = ask; e.x = x; e.y = y; return e; }
static Event trade(std::int64_t t, Price p, std::uint32_t lots, int side) { Event e; e.time = t; e.kind = Kind::trade; e.a = p; e.x = lots; e.side = static_cast<std::int8_t>(side); return e; }
static Event elsewhere(std::int64_t t, Price p) { Event e; e.time = t; e.kind = Kind::index; e.a = p; return e; }

static void prices() {
    CHECK(parse_price("0.0004789") == 4'789'000);
    CHECK(parse_price("4.789e-4") == 4'789'000);
    CHECK(parse_price("4.7e4") == 470'000'000'000'000);
    CHECK(parse_price("46984.5") == 469'845'000'000'000);
    CHECK(parse_price("0.000000000149") == 1);
    for (const char* bad : {"", "-1", "abc", "1.2.3", "1e", "1e5x", "99999999999", "."}) CHECK(throws([&] { parse_price(bad); }));
}

static void messages() {
    Decoder d({{"AUSD", ".DEA", kTick, 1}, {"BUSD", ".DEB", kTick, 1}});
    std::vector<Event> got;
    const auto read = [&](const char* m) { got.clear(); d.read(m, 7, [&](const Event& e) { got.push_back(e); }); };
    read(R"({"ap":"0.04586","as":"956","bp":"0.04583","bs":"965","lts":1,"sy":"BUSD","ts":1798894660159704,"type":"ob_l1"})");
    CHECK(got.size() == 1 && got[0].symbol == 1 && got[0].a == 458'300'000 && got[0].b == 458'600'000 && got[0].x == 965 && got[0].y == 956);
    CHECK(got[0].exchange == 1798894660159704 && got[0].time == 7);
    read(R"({"p":"4.7e4","r":"m","s":10.0,"sy":"AUSD","t":5,"ts":6,"type":"trades"})");
    CHECK(got.size() == 1 && got[0].kind == Kind::trade && got[0].side == -1 && got[0].x == 10 && got[0].exchange == 5);
    read(R"({"p":0.045,"sy":".DEA","ts":null,"type":"spot_price"})");
    CHECK(got.size() == 1 && got[0].kind == Kind::index && got[0].a == 450'000'000);
    read(R"({"ap":null,"as":null,"bp":"1","bs":"2","sy":"AUSD","ts":1,"type":"ob_l1"})");
    CHECK(got.size() == 1 && got[0].b == 0 && got[0].a == 10'000'000'000);
    read(R"({"channels":[{"name":"x","symbols":["a","]}"]}],"type":"subscriptions"})");
    CHECK(got.empty());
    read(R"({"ap":"1","as":"1","bp":"1","bs":"1","sy":"OTHER","ts":1,"type":"ob_l1"})");
    CHECK(got.empty());
    for (const char* bad : {"", "[]", "{\"a\":", "{\"a\"", "{\"a\":1", "{\"a\":\"x"}) CHECK(throws([&] { read(bad); }));
}

static void tapes() {
    const std::string path = "test.tape";
    std::filesystem::remove(path);
    const std::vector<Product> two = {{"AUSD", "", 5, 0.1}, {"BUSD", "", 7, 10}};
    { TapeWriter w(path, two); w.write(quote(1, 100, 200)); w.write(trade(2, 300, 4, 1)); w.flush(); }
    std::ofstream(path, std::ios::binary | std::ios::app) << "half a record";
    { TapeWriter w(path, two); w.write(trade(3, 500, 6, -1)); w.flush(); }
    CHECK(throws([&] { TapeWriter w(path, {two[0]}); }));
    Tape t(path);
    CHECK(t.products().size() == 2 && t.products()[1].tick == 7 && t.products()[1].lot == 10);
    Event e;
    std::vector<std::int64_t> times;
    while (t.next(e)) times.push_back(e.time);
    CHECK((times == std::vector<std::int64_t>{1, 2, 3}));
    std::filesystem::remove(path);
}

// Runs one order through events.
struct Run {
    Run(int side, Policy p, std::uint32_t lots = 1, Price bid = 10'000, Price ask = 10'500) {
        step(quote(0, bid, ask));
        step(elsewhere(0, 10'250));
        order.emplace(side, lots, kTick, p, m, 0);
    }
    Resting::State step(const Event& e) {
        if (order) order->before(m, e);
        m.on(e);
        if (order) order->after(m, e.time);
        return order ? order->state() : Resting::State::working;
    }
    Market m;
    std::optional<Resting> order;
};

static void resting() {
    using S = Resting::State;
    Policy join, better;
    join.improve = false;
    {  // waits its turn behind what was there, and an early trade cannot fill an order still on its way
        Run r(1, join);
        CHECK(r.step(trade(50 * kMs, 10'000, 500, -1)) == S::working);
        CHECK(r.step(trade(200 * kMs, 10'000, 50, -1)) == S::working);
        CHECK(r.step(trade(201 * kMs, 10'000, 1, -1)) == S::rested);
        CHECK(std::abs(r.order->cost() + 250.0 / 10'250 * 1e4) < 1e-9);
    }
    {  // cancels in front of us help, new orders behind us do not hurt
        Run r(1, join);
        r.step(quote(200 * kMs, 10'000, 10'500, 5));
        r.step(quote(300 * kMs, 10'000, 10'500, 90));
        CHECK(r.step(trade(400 * kMs, 10'000, 6, -1)) == S::rested);
    }
    {  // one tick better: first in line. A buyer in a hurry does not fill a buyer
        Run r(1, better);
        r.step(quote(200 * kMs, 10'000, 10'500));
        CHECK(r.order->resting_at() == 10'100);
        CHECK(r.step(trade(201 * kMs, 10'500, 9, 1)) == S::working);
        CHECK(r.step(trade(202 * kMs, 10'000, 1, -1)) == S::rested);
        CHECK(std::abs(r.order->cost() + 150.0 / 10'250 * 1e4) < 1e-9);
    }
    {  // the same for a seller
        Run r(-1, better);
        r.step(quote(200 * kMs, 10'000, 10'500));
        CHECK(r.order->resting_at() == 10'400);
        CHECK(r.step(trade(202 * kMs, 10'400, 1, 1)) == S::rested);
        CHECK(std::abs(r.order->cost() + 150.0 / 10'250 * 1e4) < 1e-9);
    }
    {  // nobody comes: trades at once at the deadline, and pays for it
        Run r(1, better);
        r.step(quote(10 * kS, 10'000, 10'500));
        CHECK(r.step(quote(901 * kS, 10'600, 10'700)) == S::crossed);
        CHECK(r.order->cost() > 0);
    }
    {  // the market falls through the order while a move is on its way: the bad fill counts
        Policy p = join;
        p.guard = 0;
        Run r(1, p);
        r.step(quote(200 * kMs, 10'000, 10'500));
        CHECK(r.order->resting_at() == 10'000);
        r.step(elsewhere(300 * kMs, 9'000));
        CHECK(r.step(quote(350 * kMs, 9'000, 9'500)) == S::rested);
        Run fast(1, p);  // with enough warning it has stepped back
        fast.step(quote(200 * kMs, 10'000, 10'500));
        fast.step(elsewhere(300 * kMs, 9'000));
        fast.step(quote(450 * kMs, 10'000, 10'500));
        CHECK(fast.order->resting_at() < 9'100);
        CHECK(fast.step(quote(460 * kMs, 9'200, 9'500)) == S::working);
    }
    {  // outbid: follows, after the pause
        Run r(1, join);
        r.step(quote(200 * kMs, 10'000, 10'500));
        r.step(quote(300 * kMs, 10'200, 10'500));
        r.step(quote(500 * kMs, 10'200, 10'500));
        r.step(quote(700 * kMs, 10'200, 10'500));
        CHECK(r.order->resting_at() == 10'200);
    }
    {  // a break in the feed ends the test of this order
        Run r(1, join);
        Event g;
        g.time = kS;
        g.kind = Kind::gap;
        CHECK(r.step(g) == S::lost && !r.m.open());
    }
}

int main() {
    prices();
    messages();
    tapes();
    resting();
    std::cout << (failures ? "FAILED\n" : "all passed\n");
    return failures != 0;
}
