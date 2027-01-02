// What would small orders have cost on a recorded tape: resting first, against trading at once?
// rest <tape> <out.csv> [--every SECONDS] [--latency MS]
// Every few minutes one order to buy and one to sell start in every coin, so that the market's own
// direction cancels out. Costs are in basis points of the middle price at the start, without fees.
#include <iostream>

#include "desk/resting.hpp"
#include "desk/tape.hpp"

int main(int argc, char** argv) try {
    if (argc < 3) { std::cerr << "rest <tape> <out.csv> [--every SECONDS] [--latency MS]\n"; return 2; }
    std::int64_t every = 300, latency = 100;
    for (int i = 3; i + 1 < argc; i += 2) {
        const std::string k = argv[i];
        if (k == "--every") every = std::stoll(argv[i + 1]);
        else if (k == "--latency") latency = std::stoll(argv[i + 1]);
        else throw std::invalid_argument("unknown option " + k);
    }
    struct Named { std::string name; desk::Policy policy; };
    std::vector<Named> tries;
    for (const int minutes : {5, 15, 30})
        for (const bool improve : {false, true})
            for (const double guard : {-1.0, 0.0, 3.0}) {
                desk::Policy p;
                p.improve = improve;
                if (guard >= 0) p.guard = guard;
                p.latency = latency * 1'000'000;
                p.patience = std::int64_t{60'000'000'000} * minutes;
                tries.push_back({std::string(improve ? "improve" : "join") + (guard < 0 ? "" : guard == 0 ? " guard 0" : " guard 3") + "," + std::to_string(minutes), p});
            }
    struct Job { std::size_t policy; double half; desk::Resting order; };
    desk::Tape tape(argv[1]);
    const auto& products = tape.products();
    std::vector<desk::Market> markets(products.size());
    std::vector<std::vector<Job>> jobs(products.size());
    std::vector<std::int64_t> next(products.size(), 0);
    std::ofstream out(argv[2]);
    out << "policy,minutes,symbol,start,side,half,cost,state,seconds,moves\n";
    desk::Event e;
    long events = 0;
    std::int64_t first = 0;
    const auto handle = [&](std::size_t i) {
        auto& m = markets[i];
        for (std::size_t j = 0; j < jobs[i].size();) {
            Job& job = jobs[i][j];
            const auto state = job.order.before(m, e);
            if (state == desk::Resting::State::working) { ++j; continue; }
            static constexpr const char* kNames[] = {"", "rested", "crossed", "lost"};
            if (state != desk::Resting::State::lost)
                out << tries[job.policy].name << ',' << products[i].symbol << ',' << job.order.started() / 1'000'000'000 << ',' << job.order.side() << ','
                    << job.half << ',' << job.order.cost() << ',' << kNames[static_cast<int>(state)] << ',' << static_cast<double>(job.order.took()) * 1e-9
                    << ',' << job.order.moves() << '\n';
            if (j + 1 != jobs[i].size()) jobs[i][j] = std::move(jobs[i].back());
            jobs[i].pop_back();
        }
        m.on(e);
        for (Job& job : jobs[i]) job.order.after(m, e.time);
    };
    while (tape.next(e)) {
        ++events;
        if (first == 0) first = e.time;
        if (e.kind == desk::Kind::gap) { for (std::size_t i = 0; i < markets.size(); ++i) handle(i); continue; }
        const std::size_t i = e.symbol;
        handle(i);
        const auto& m = markets[i];
        if (e.time < first + 120'000'000'000 || e.time < next[i] || !m.open() || m.fair() <= 0) continue;  // two minutes to learn the usual gap
        next[i] = e.time + every * 1'000'000'000;
        const double half = static_cast<double>(m.ask - m.bid) / m.middle() * 0.5e4;
        for (std::size_t k = 0; k < tries.size(); ++k)
            for (const int side : {1, -1}) jobs[i].push_back({k, half, desk::Resting(side, 1, products[i].tick, tries[k].policy, m, e.time)});
    }
    std::cout << events << " events\n";
} catch (const std::exception& x) {
    std::cerr << "error: " << x.what() << std::endl;
    return 1;
}
