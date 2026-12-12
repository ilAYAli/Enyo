#include <algorithm>
#include <vector>
#include <limits>
#include <iostream>

#include "config.hpp"
#include "thread.hpp"

using namespace enyo;

[[nodiscard]] bool Worker::time_expired()
{
    if (thread::pool.stop.load(std::memory_order_relaxed)) {
        return true;
    }

    if (id != 0)
        return false;

    // The watchdog still observes hard deadlines every millisecond.
    if ((si.nodes & 1023U) != 0)
        return false;

    const bool out_of_nodes =
        si.nodes_limit != 0 && thread::pool.get_nodes() >= si.nodes_limit;
    const bool has_time_limit =
        si.stoptime != std::chrono::high_resolution_clock::time_point::max();
    const bool out_of_time = !out_of_nodes && has_time_limit
        && thread::pool.first_iteration_done.load(std::memory_order_relaxed)
        && si.time_expired();
    if (out_of_time || out_of_nodes) {
        thread::pool.stop = true;
        return true;
    }

    return false;
}

void Worker::start()
{
    search_position(*this);
    finished.store(true, std::memory_order_release);
}

namespace thread {
Pool pool;

uint64_t Pool::get_nps() const
{
    using namespace std::chrono;
    const auto elapsed = pool_[0]->si.elapsed_time;
    const auto s = static_cast<double>(duration_cast<milliseconds>(elapsed).count()) / 1000.0;
    return s > 0
        ? static_cast<uint64_t>(static_cast<double>(get_nodes()) / s)
        : 0;
}

uint64_t Pool::get_nodes() const
{
    return std::accumulate(
        std::ranges::begin(pool_),
        std::ranges::end(pool_),
        uint64_t{0},
        [](uint64_t total, const auto & st) {
            return total + st->si.nodes;
        }
    );
}

void Pool::wait()
{
    (void)wait_and_get_nodes();
}

uint64_t Pool::wait_and_get_nodes()
{
    std::ranges::for_each(threads_, [](auto& th) {
        if (th.joinable()) {
            th.join();
        }
    });
    const uint64_t nodes = pool_.empty() ? 0 : get_nodes();
    pool_.clear();
    threads_.clear();
    return nodes;
}

void Pool::reset_saved_stats()
{
    enyo::clear_search_states();
}

void Pool::await_helpers()
{
    stop = true;
    for (size_t i = 1; i < pool_.size(); ++i)
        while (!pool_[i]->finished.load(std::memory_order_acquire))
            std::this_thread::yield();
}

Move Pool::voted_move(Move fallback) const
{
    if (pool_.size() < 2)
        return fallback;
    int worst = std::numeric_limits<int>::max();
    for (const auto & w : pool_)
        if (w->completed_move && w->completed_value != Value::none)
            worst = std::min(worst, static_cast<int>(w->completed_value));
    if (worst == std::numeric_limits<int>::max())
        return fallback;

    std::vector<std::pair<Move, int64_t>> votes;
    for (const auto & w : pool_) {
        if (!w->completed_move || w->completed_value == Value::none)
            continue;
        const int64_t weight = int64_t{static_cast<int>(w->completed_value) - worst + 7} * w->completed_depth;
        auto it = std::ranges::find_if(votes, [&](const auto & v) { return v.first == w->completed_move; });
        if (it == votes.end())
            votes.emplace_back(w->completed_move, weight);
        else
            it->second += weight;
    }
    Move best = fallback;
    int64_t best_votes = -1;
    for (const auto & [move, count] : votes)
        if (count > best_votes || (count == best_votes && move == fallback)) {
            best = move;
            best_votes = count;
        }
    return best;
}

void Pool::kill()
{
    stop = true;
    wait();
}

void Pool::init_threads(const SearchInfo & si, int num_threads)
{
    assert(threads_.empty());

    stop = false;
    first_iteration_done = false;
    pool_.clear();
    threads_.clear();

    tt::ttable.disabled = cfgmgr.tt_off != 0;
    tt::ttable.replace_same_key_only = cfgmgr.tt_replace_fix != 0;
    tt::ttable.prepare();

    pool_.reserve(num_threads);
    threads_.reserve(num_threads);

    for (int i = 0; i < num_threads; ++i) {
        auto worker = std::make_unique<enyo::Worker>(si, i);
        pool_.emplace_back(std::move(worker));
    }

    std::ranges::for_each(pool_, [this](const auto & wptr) {
        threads_.emplace_back([this, id = wptr->id] {
            pool_[id]->start();
        });
    });

}

} // thread ns
