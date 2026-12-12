#pragma once

#include <atomic>
#include <iostream>
#include <thread>
#include <vector>

#include "movelist.hpp"
#include "search.hpp"

namespace thread {

class Pool {
public:
    uint64_t get_nodes() const;
    uint64_t get_nps() const;

    void init_threads(const enyo::SearchInfo & si, int num_threads);

    void kill();
    void wait();
    uint64_t wait_and_get_nodes();

    void reset_saved_stats();

    void await_helpers();
    enyo::Move voted_move(enyo::Move fallback) const;

    std::atomic_bool stop { false };
    // Time stops wait for it: an interrupted depth 1 leaves no searched move,
    // only the first legal one.
    std::atomic_bool first_iteration_done { false };

private:
    std::vector<std::unique_ptr<enyo::Worker>> pool_;
    std::vector<std::thread> threads_;
};

extern Pool pool;

}
