#include "benchmark.hpp"
#include "benchmark_positions.hpp"

#include "uci.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <string_view>

namespace enyo {

BenchmarkResult run_search_benchmark(Uci & uci, int depth)
{
    uci.prepare_benchmark();

    const auto start = std::chrono::steady_clock::now();
    uint64_t nodes = 0;
    for (const auto fen : benchmark_fens)
        nodes += uci.benchmark_position(fen, depth);

    const auto elapsed = std::max(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - start),
        std::chrono::milliseconds{1});
    const auto nodes_per_second = static_cast<uint64_t>(
        static_cast<long double>(nodes) * 1000.0L
        / static_cast<long double>(elapsed.count()));

    return {
        .nodes = nodes,
        .nodes_per_second = nodes_per_second,
        .elapsed = elapsed,
        .positions = benchmark_fens.size(),
    };
}

} // namespace enyo
