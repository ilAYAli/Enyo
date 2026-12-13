#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <memory>
#include <mutex>
#include <thread>
#include <string>
#include <string_view>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <utility>
#include <vector>
#include <format>
#include <print>

#include "config.hpp"
#include "search.hpp"
#include "thread.hpp"
#include "fen.hpp"
#include "uci.hpp"
#include "perft.hpp"
#include "movegen_helper.hpp"
#include "movegen.hpp"
#include "tt.hpp"
#include "version.hpp"
#include "eventlog.hpp"
#include "probe.hpp"
#include "nnue.hpp"
#include "nnue/enyo/enyo_nn_loader.hpp"
#include "nnue/evaluator.hpp"
#include "pgn.hpp"

using namespace enyo;
using namespace eventlog;

int enyo::uci_cp(int score, const Board & root)
{
    if (std::abs(score) >= Value::tb_win_in_max_ply - MAX_PLY)
        return score;
    const auto count = [&](PieceType p) {
        return count_bits(root.pt_bb[white][p] | root.pt_bb[black][p]);
    };
    const int material = count(pawn) + 3 * count(knight) + 3 * count(bishop)
        + 5 * count(rook) + 9 * count(queen);
    // The model is fitted for material 17..78 and anchored at 58; `a` is the
    // score, in the net's internal units, of an even win/draw chance.
    const double m = std::clamp(material, 17, 78) / 58.0;
    constexpr std::array a_coefficients {-72.32565836, 185.93832038, -144.58862193, 416.44950446};
    double a = 0.0;
    for (const double coefficient : a_coefficients)
        a = a * m + coefficient;
    // One Enyo centipawn is 2.08 of the net's internal units.
    constexpr double net_units_per_cp = 2.08;
    return static_cast<int>(std::lround(100.0 * score * net_units_per_cp / a));
}

namespace {

namespace fs = std::filesystem;

std::string expand_home_path(std::string path)
{
    if (path == "~" || path.starts_with("~/")) {
        if (const char * home = std::getenv("HOME")) {
            if (path.size() == 1)
                return home;
            return std::string(home) + path.substr(1);
        }
    }
    return path;
}

std::string proven_path(const fs::path & path)
{
    std::error_code ec;
    auto result = fs::weakly_canonical(path, ec);
    if (!ec)
        return result.string();
    result = fs::absolute(path, ec);
    return ec ? path.string() : result.lexically_normal().string();
}

Value active_static_eval(Board & b, nnue::Net & nnue)
{
    return static_cast<Value>(nnue.evaluate(b));
}

// Shown even without debug logging, unlike ucilog's other info strings.
void print_info(const std::string & msg, eventlog::Log level = eventlog::Log::info)
{
    std::print("{}", msg);
    std::fflush(stdout);
    if (level == eventlog::Log::error)
        eventlog::log<eventlog::Log::error>("{}", msg);
    else
        eventlog::log<eventlog::Log::info>("{}", msg);
}

// For `netinfo`; a successful load prints nothing.
std::string active_net_info;

void note_native_net()
{
    const auto & metadata = nnue::loaded_net_metadata();
    active_net_info = std::format("evaluator=enyo-nnue net={} trained={} architecture={}",
        metadata.name.empty() ? "unnamed" : metadata.name,
        metadata.trained.empty() ? "unknown" : metadata.trained,
        metadata.architecture);
}

void load_embedded_default_eval()
{
    const auto * data = nnue::embedded_network_data();
    const auto   size = nnue::embedded_network_size();
    if (!data) {
        print_info("info string ERROR: enyo.nn is not beside enyo.exe; "
            "keep all files of the download in one folder\n", eventlog::Log::error);
        // std::exit would wait on Windows for the thread that reads stdin.
        std::_Exit(EXIT_FAILURE);
    }
    const auto enyo = nnue::load_enyo_network(data, size);
    if (enyo.status == nnue::LoadStatus::loaded) {
        note_native_net();
        return;
    }

    // The INCBIN blob is not a loadable net: a build defect, exit is correct.
    print_info(std::format("info string ERROR: embedded net: {}\n",
        enyo.error.empty() ? "not an Enyo net" : enyo.error), eventlog::Log::error);
    // std::exit would wait on Windows for the thread that reads stdin.
    std::_Exit(EXIT_FAILURE);
}

// A rejected file leaves the current evaluator in place, or the embedded
// default when none is loaded yet, so the engine stays usable.
bool reject_eval_file(const std::string & path, std::string_view reason)
{
    print_info(std::format(
        "info string ERROR: nnue_file '{}': {}; keeping the current net\n",
        path, reason), eventlog::Log::error);
    if (!nnue::enabled())
        load_embedded_default_eval();
    return false;
}

bool load_eval_file(const std::string & value)
{
    if (value.empty()) {
        load_embedded_default_eval();
        return true;
    }

    const auto raw_path = fs::path(expand_home_path(value));
    const auto path = proven_path(raw_path);
    std::error_code ec;
    if (!fs::exists(raw_path, ec) || ec)
        return reject_eval_file(path, "not found/readable");


    const auto enyo = nnue::load_enyo_network(path.c_str());
    if (enyo.status == nnue::LoadStatus::loaded) {
        note_native_net();
        return true;
    }
    if (enyo.status == nnue::LoadStatus::invalid)
        return reject_eval_file(path, enyo.error);

    const auto nnue_file = nnue::load_network(path.c_str());
    if (nnue_file.status == nnue::LoadStatus::loaded) {
        active_net_info = std::format("evaluator=nnue_file-nnue net={}",
            raw_path.filename().string());
        return true;
    }
    if (nnue_file.status == nnue::LoadStatus::invalid)
        return reject_eval_file(path, nnue_file.error);

    return reject_eval_file(path, enyo.error.empty()
        ? std::string("not an Enyo net")
        : std::format("not an Enyo net ({})", enyo.error));
}

std::string first_token(const std::string & line) {
    std::string token;
    std::istringstream(line) >> token;
    std::ranges::transform(token, token.begin(), ::tolower);
    return token;
}

// `go` returns only when its search is over, so a thread of its own reads the
// input: it can stop the search that the main thread waits for.
class Input {
public:
    void read(std::istream & in) {
        for (std::string line; std::getline(in, line);) {
            const std::string token = first_token(line);
            const bool quit = token == "quit";
            {
                // One lock for both, so a stop already taken from the queue
                // cannot reach the next search.
                const std::lock_guard lock(mutex_);
                if (quit || token == "stop") {
                    ++pending_stops_;
                    thread::pool.stop = true;
                }
                lines_.push_back(std::move(line));
                if (searching_)
                    answer_isready();
            }
            ready_.notify_one();
            if (quit)
                break;
        }
        const std::lock_guard lock(mutex_);
        ended_ = true;
        if (endless_search_)
            thread::pool.stop = true;
        ready_.notify_one();
    }

    std::optional<std::string> next() {
        std::unique_lock lock(mutex_);
        ready_.wait(lock, [this] { return ended_ || !lines_.empty(); });
        if (lines_.empty())
            return std::nullopt;
        std::string line = std::move(lines_.front());
        lines_.pop_front();
        if (const std::string token = first_token(line); token == "stop" || token == "quit")
            --pending_stops_;
        return line;
    }

    // Starting a search clears the pool's stop flag, which may lose a stop
    // that was read just before. An endless search also ends with the input:
    // nobody is left to stop it.
    void search_started(bool endless) {
        const std::lock_guard lock(mutex_);
        endless_search_ = endless;
        if (pending_stops_ > 0 || (endless && ended_))
            thread::pool.stop = true;
        searching_ = true;
        answer_isready();
    }

    void search_ended() {
        const std::lock_guard lock(mutex_);
        searching_ = false;
    }

    void reset() {
        lines_.clear();
        pending_stops_ = 0;
        ended_ = endless_search_ = searching_ = false;
    }

private:
    // A search runs only when the hash, net and threads are ready, so there is
    // nothing to prepare. Behind another command it keeps its place: that
    // command may change what has to be ready.
    void answer_isready() {
        while (!lines_.empty() && first_token(lines_.front()) == "isready") {
            lines_.pop_front();
            ucilog("readyok\n");
        }
    }

    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<std::string> lines_;
    int pending_stops_ = 0;
    bool ended_ = false;
    bool endless_search_ = false;
    bool searching_ = false;
};

Input input;

struct TimeAllocation {
    std::chrono::milliseconds soft{-1};  // optimum — between-iteration stop
    std::chrono::milliseconds hard{-1};  // maximum — emergency stop
};

constexpr bool is_no_increment_low_clock(int uci_time, int uci_inc)
{
    return uci_inc == 0 && uci_time >= 0 && uci_time <= 60'000;
}

constexpr int clock_move_overhead_ms(int uci_time, int uci_inc)
{
    if (uci_inc > 0)
        return 50;
    return is_no_increment_low_clock(uci_time, uci_inc) ? 500 : 250;
}

constexpr int last_resort_move_threshold_ms(int uci_time, int uci_inc)
{
    if (uci_inc > 0)
        return 50;
    return is_no_increment_low_clock(uci_time, uci_inc) ? 1000 : 250;
}

std::chrono::milliseconds safe_clock_hard_cap(int uci_time, int uci_inc)
{
    return std::chrono::milliseconds(std::max(0, uci_time - clock_move_overhead_ms(uci_time, uci_inc)));
}

std::chrono::milliseconds clock_managed_hard_cap(int uci_time, int uci_inc)
{
    using namespace std::chrono;

    constexpr milliseconds min_time(100);
    constexpr milliseconds max_rapid_move(30000);
    constexpr int rapid_clock_ms = 15 * 60 * 1000;

    const auto by_clock = milliseconds(std::max(0, uci_time) / 20 + std::max(0, uci_inc));
    const auto absolute = uci_time <= rapid_clock_ms
        ? max_rapid_move
        : milliseconds(std::max(0, uci_time) / 6);
    return std::max(min_time, std::min(by_clock, absolute));
}

void cap_clock_managed_allocation(TimeAllocation & alloc, int uci_time, int uci_inc)
{
    const auto hard_cap = std::min(
        clock_managed_hard_cap(uci_time, uci_inc),
        safe_clock_hard_cap(uci_time, uci_inc));
    alloc.hard = std::min(alloc.hard, hard_cap);
    alloc.soft = std::min(alloc.soft, alloc.hard);
}

// Without increment every move pays GUI or network overhead and nothing
// refills the clock, so spend much less; with increment, spend part of it,
// since it returns. The hard limit stays below the clock minus that overhead:
// the increment arrives only after the move.
TimeAllocation calculate_time_allocation(const SearchInfo & si, int uci_time, int uci_inc)
{
    using namespace std::chrono;

    const bool no_increment_low_clock = is_no_increment_low_clock(uci_time, uci_inc);
    const milliseconds min_time(no_increment_low_clock ? 5 : (uci_inc > 0 ? 100 : 20));
    const milliseconds lag(clock_move_overhead_ms(uci_time, uci_inc));

    if (si.movetime != -1) {
        auto t = std::max(milliseconds(1), milliseconds(si.movetime - cfgmgr.move_overhead));
        return { t, t };
    }
    if (uci_time == -1) {
        return { milliseconds(-1), milliseconds(-1) };
    }
    if (uci_time <= last_resort_move_threshold_ms(uci_time, uci_inc)) {
        return { milliseconds(0), milliseconds(0) };
    }

    const int time_budget = uci_time - static_cast<int>(lag.count());
    if (time_budget < min_time.count()) {
        return { milliseconds(time_budget), milliseconds(time_budget) };
    }

    milliseconds soft;
    milliseconds hard;
    if (si.movestogo > 0) {
        // Classical: spread the clock across the mandated moves, plus a small
        // buffer so we don't exactly hit zero on the last move.
        const int per_move = time_budget / (si.movestogo + 2) + uci_inc;
        soft = milliseconds(per_move);
        hard = std::min(milliseconds(time_budget / 4), soft * 4);
    } else if (uci_inc == 0) {
        if (no_increment_low_clock) {
            soft = milliseconds(time_budget / 150);
            hard = std::min(milliseconds(time_budget / 30), soft * 2);
        } else {
            // Above 60s the clock is no danger: time/100 left a third of
            // a 10+0 clock unused after 100 moves. time/40 still shrinks
            // the clock geometrically; the low-clock branch takes over
            // below 60s.
            soft = milliseconds(time_budget / 40);
            hard = std::min(milliseconds(time_budget / 10), soft * 3);
        }
    } else {
        soft = milliseconds(time_budget / cfgmgr.tm_inc_time_div + uci_inc * cfgmgr.tm_inc_frac / 100);
        hard = std::min(milliseconds(time_budget / 6), soft * 3);
    }

    soft = std::max(min_time, soft);
    hard = std::max(soft, hard);
    TimeAllocation alloc { soft, hard };
    if (si.movestogo == 0)
        cap_clock_managed_allocation(alloc, uci_time, uci_inc);
    else if (alloc.hard.count() >= 0) {
        alloc.hard = std::min(alloc.hard, safe_clock_hard_cap(uci_time, uci_inc));
        alloc.soft = std::min(alloc.soft, alloc.hard);
    }
    return alloc;
}

// Sudden death with increment: the optimum grows with the game ply, the
// maximum leaves room for several optima in unstable positions, and the
// search decides when to stop between the two. Enyo's earlier split spent
// 22% less than this one in the first 20 moves after the book (331 vs 422 ms
// at 10+0.1) and more late, at equal strength per node.
TimeAllocation inc_allocation(const Board & b, int uci_time, int uci_inc)
{
    using namespace std::chrono;
    const double move_overhead = cfgmgr.move_overhead;
    const bool started_black = (b.side == black) != ((b.histply & 1) != 0);
    const int ply = 2 * (static_cast<int>(b.gamestate.full_moves) - 1) + static_cast<int>(b.histply)
                  + (started_black ? 1 : 0);
    const int mtg = uci_time < 1000 ? static_cast<int>(uci_time * 0.05) : 50;
    const double time_left = std::max(
        1.0, uci_time + static_cast<double>(uci_inc) * (mtg - 1) - move_overhead * (2 + mtg));
    auto & history = time_history();
    if (history.original_time_adjust < 0)
        history.original_time_adjust = 0.3272 * std::log10(time_left) - 0.4141;
    const double log_time = std::log10(std::max(1, uci_time) / 1000.0);
    const double opt_constant = std::min(0.0029869 + 0.00033554 * log_time, 0.004905);
    const double max_constant = std::max(3.3744 + 3.0608 * log_time, 3.1441);
    const double opt_scale = std::min(0.012112 + std::pow(ply + 3.22713, 0.46866) * opt_constant,
                                      0.19404 * uci_time / time_left)
                           * history.original_time_adjust;
    const double max_scale = std::min(6.873, max_constant + ply / 12.352);
    const double optimum = std::max(1.0, opt_scale * time_left);
    // One move never takes more than a quarter of the clock plus the
    // increment, and always leaves 250 ms for network lag. Without it the
    // maximum is 81% of the clock: at 60+1 on lichess a move took 4.1 s of
    // 6.4 s and the next one lost on time.
    constexpr double lag_reserve = 250;
    const double cap = std::min(uci_time / 4.0 + uci_inc, uci_time - lag_reserve) - move_overhead;
    const double maximum = std::max(
        1.0, std::min({0.8097 * uci_time - move_overhead, max_scale * optimum, cap}));
    return {milliseconds(static_cast<int64_t>(std::min(optimum, maximum))),
            milliseconds(static_cast<int64_t>(maximum))};
}

TimeAllocation handle_time_management(Board& b, SearchInfo & si)
{
    si.inc_time = false;
    if (si.nodes_limit != 0) {
        si.stoptime      = std::chrono::high_resolution_clock::time_point::max();
        si.soft_stoptime = std::chrono::high_resolution_clock::time_point::max();
        return { std::chrono::milliseconds(-1), std::chrono::milliseconds(-1) };
    }

    bool have_time_limit = si.wtime != -1 || si.btime != -1 || si.movetime != -1;
    if (!have_time_limit) {
        si.stoptime      = std::chrono::high_resolution_clock::time_point::max();
        si.soft_stoptime = std::chrono::high_resolution_clock::time_point::max();
        return { std::chrono::milliseconds(-1), std::chrono::milliseconds(-1) };
    }

    int uci_time = si.wtime;
    int uci_inc = si.winc != -1 ? si.winc : 0;
    if (b.side == black) {
        uci_time = si.btime;
        uci_inc = si.binc != -1 ? si.binc : 0;
    }
    auto alloc = calculate_time_allocation(si, uci_time, uci_inc);
    si.inc_time = alloc.hard.count() > 0 && si.movetime == -1 && si.movestogo == 0 && uci_inc > 0;
    if (si.inc_time) {
        alloc = inc_allocation(b, uci_time, uci_inc);
        alloc.hard = std::min(alloc.hard, safe_clock_hard_cap(uci_time, uci_inc));
        alloc.soft = std::min(alloc.soft, alloc.hard);
    }
    if (!si.inc_time && alloc.hard.count() != -1 && si.movetime == -1 && si.movestogo == 0 && uci_inc > 0 && uci_time >= 3000) {
        const auto legal_count = b.side == white
            ? generate_legal_moves<white>(b).size()
            : generate_legal_moves<black>(b).size();
        if (legal_count <= 4) {
            const auto budget = std::chrono::milliseconds(std::max(0, uci_time - 50));
            alloc.soft = std::min(budget / 2, std::max(alloc.soft * 8, alloc.hard));
            alloc.hard = std::min(budget * 3 / 4, std::max(alloc.hard, alloc.soft * 2));
        }
    }
    if (!si.inc_time && alloc.hard.count() != -1 && si.movetime == -1 && si.movestogo == 0)
        cap_clock_managed_allocation(alloc, uci_time, uci_inc);
    if (alloc.hard.count() == -1) {
        si.stoptime      = std::chrono::high_resolution_clock::time_point::max();
        si.soft_stoptime = std::chrono::high_resolution_clock::time_point::max();
    } else {
        si.stoptime      = si.starttime + alloc.hard;
        si.soft_stoptime = si.starttime + alloc.soft;
        si.soft_time_budget = alloc.soft;
    }

    return alloc;
}

int active_clock_ms(Board const & b, SearchInfo const & si)
{
    return b.side == white ? si.wtime : si.btime;
}

int active_increment_ms(Board const & b, SearchInfo const & si)
{
    return b.side == white
        ? (si.winc != -1 ? si.winc : 0)
        : (si.binc != -1 ? si.binc : 0);
}

PieceType get_promo_piece(std::string const & token)
{
    if (token.length() == 5) {
        if (token[4] == 'q') {
            return PieceType::queen;
        } else if (token[4] == 'r') {
            return PieceType::rook;
        } else if (token[4] == 'b') {
            return PieceType::bishop;
        } else if (token[4] == 'n') {
            return PieceType::knight;
        }
    }
    return PieceType::no_piece_type;
}

} // anon ns


Uci::Uci(enyo::Board & board)
    : b(board)
{ }

void Uci::prepare_benchmark()
{
    thread::pool.kill();
    ensure_eval_loaded();
}

uint64_t Uci::benchmark_position(std::string_view fen, int depth)
{
    thread::pool.kill();
    b.set(std::string{fen});
    tt::ttable.clear();

    SearchInfo si{b, depth};
    si.starttime = std::chrono::high_resolution_clock::now();
    si.stoptime = std::chrono::high_resolution_clock::time_point::max();
    si.soft_stoptime = std::chrono::high_resolution_clock::time_point::max();

    thread::pool.init_threads(si, 1);
    return thread::pool.wait_and_get_nodes();
}

void Uci::ensure_eval_loaded()
{
    if (eval_loaded)
        return;
    eval_load_failed = !load_eval_file(cfgmgr.nnue_file);
    eval_loaded = true;
}

int Uci::operator()(const std::string& command)
{
    if (command.length() == 0)
        return 1;

    eventlog::log<Log::uci>("{}\n", command);

    std::istringstream iss(command);
    std::string token;

    iss >> token;
    std::transform(std::begin(token), std::end(token), std::begin(token), ::tolower);
    if (token == "uci") {
        uci();
    } else if (token == "debug") {
        debug(iss);
    } else if (token == "isready") {
        isready();
    } else if (token == "ucinewgame") {
        newgame();
    } else if (token == "position") {
        position(iss);
    } else if (token == "go") {
        go(iss);
    } else if (token == "bench") {
        bench(iss);
    } else if (token == "setoption") {
        setoption(iss);
    } else if (token == "quit") {
        quit();
    } else if (token == "stop") {
        stop();
    } else { // non-UCI commands:
        auto is_comment = [](const std::string & str) {
            auto first_non_ws = std::find_if_not(str.begin(), str.end(), [](unsigned char c) {
                return std::isspace(c);
            });
            return (first_non_ws != str.end()) && (*first_non_ws == '#');
        };

        if (is_comment(token)) {
            return 0;
        } else if (token == "print" || token == "d") {
            std::print("{}\n", b.str());
        } else if (token == "hash") {
            std::print("hash {:016X}\n", b.hash);
        } else if (token == "eval") {
            std::string side_token;
            iss >> side_token;

            ensure_eval_loaded();
            SearchInfo si(b, 1);
            const auto side = side_token == "white"
                ? white
                : side_token == "black"
                    ? black
                    : b.side;
            const auto stm_score = active_static_eval(b, si.nnue);
            const auto score = side == b.side ? stm_score : static_cast<Value>(-stm_score);
            std::print("eval {}\n", score);
        } else if (token == "netinfo") {
            ensure_eval_loaded();
            std::print("netinfo {}\n", active_net_info);
        } else if (token == "nnuecheck") {
            ensure_eval_loaded();
            SearchInfo si(b, 1);
            const auto inc = active_static_eval(b, si.nnue);
            si.nnue.refresh();
            const auto full = active_static_eval(b, si.nnue);
            std::print("nnue inc {} full {}\n", inc, full);
        } else if (token == "evalnet") {
            // Network evaluation from fresh accumulators, bypassing the
            // incremental path and the eval cache: a cross-check for `eval`.
            ensure_eval_loaded();
            nnue::State fresh;
            std::print("evalnet {} cp (stm={})\n", fresh.evaluate(b, 0),
                       b.side == white ? "white" : "black");
        } else if (token == "evalraw") {
            // The unscaled net terms, comparable with the trainer's graph
            // output times 600 (tools/bullet/train eval).
            ensure_eval_loaded();
            nnue::State fresh;
            const auto [psqt, positional] = fresh.evaluate_terms(b, 0);
            std::print("evalraw psqt {} positional {} (stm={})\n", psqt, positional,
                       b.side == white ? "white" : "black");
        } else if (token == "pgn") {
            pgn();
        } else if (token == "move") { // non-UCI command
            std::string to;
            iss >> token;
            iss >> to;

            auto src = str2sq(token.substr(0, 2).c_str());
            auto dst = str2sq(token.substr(2, 4).c_str());
            auto pp = get_promo_piece(token);

            if (b.side == white) {
                constexpr Color Us = white;
                auto piece = get_piece_type<Us>(b, src);
                if (piece == PieceType::no_piece_type) {
                    std::print("Error, no {} piece at {}\n", Us, sq2str(src));
                    return 0;
                }
                auto m = resolve_move<Us>(b, piece, src, dst);
                if (pp != PieceType::no_piece_type)
                    m.set_promo_piece(pp);
                apply_move<Us>(b, m);
            } else {
                constexpr Color Us = black;
                auto piece = get_piece_type<Us>(b, src);
                if (piece == PieceType::no_piece_type) {
                    std::print("Error, no {} piece at {}\n", Us, sq2str(src));
                    return 0;
                }
                auto m = resolve_move<Us>(b, piece, src, dst);
                if (pp != PieceType::no_piece_type)
                    m.set_promo_piece(pp);
                apply_move<Us>(b, m);
            }
        } else {
            std::print("unknown command: '{}'\n", token);
        }
    }
    return 0;
}

void Uci::uci()
{
    auto & config = cfgmgr;

    ucilog("id name {}\n", g_version);
    ucilog("id author Petter Wahlman\n\n");
    ucilog("{}", config.allopts());
    ucilog("\n");
    ucilog("uciok\n");
}

void Uci::setoption(std::istringstream& iss)
{
    std::string rest;
    std::getline(iss >> std::ws, rest);
    if (rest.empty())
        return;

    auto lower = rest;
    std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);

    constexpr std::string_view name_prefix = "name ";
    if (!lower.starts_with(name_prefix))
        return;

    const auto value_pos = lower.find(" value ", name_prefix.size());
    const auto name_end = value_pos == std::string::npos ? rest.size() : value_pos;
    auto name = rest.substr(name_prefix.size(), name_end - name_prefix.size());
    auto value = value_pos == std::string::npos ? std::string{} : rest.substr(value_pos + 7);

    if (name.empty())
        return;

    if (!cfgmgr.setopt(name, value))
        return;

    auto lower_name = name;
    std::transform(lower_name.begin(), lower_name.end(), lower_name.begin(), ::tolower);
    if (lower_name == "logfile" || lower_name == "debug log file")
        eventlog::reopen_logfile(cfgmgr.logfile, true);
    if (lower_name == "nnue_file") {
        eval_load_failed = !load_eval_file(cfgmgr.nnue_file);
        eval_loaded = true;
    }
    if (lower_name == "hash")
        ensure_hash_size();
#if ENYO_USE_SYZYGY
    if (lower_name == "use_syzygy") {
        ucilog("info string Syzygy probing {}\n", cfgmgr.use_syzygy ? "enabled" : "disabled");
        const auto path = syzygy::resolve_path(cfgmgr.syzygy_path);
        if (cfgmgr.use_syzygy && !path.empty() && syzygy::init(path))
            ucilog("info string Syzygy tablebases loaded from '{}' (up to {}-man)\n",
                path, syzygy::largest());
    }
    if (lower_name == "syzygypath" && cfgmgr.use_syzygy && !cfgmgr.syzygy_path.empty()) {
        const auto path = syzygy::resolve_path(cfgmgr.syzygy_path);
        if (syzygy::init(path))
            ucilog("info string Syzygy tablebases loaded from '{}' (up to {}-man)\n",
                path, syzygy::largest());
        else
            ucilog("info string warning: no Syzygy tablebases found at '{}'\n",
                path);
    }
#endif
}

void Uci::debug(std::istringstream& iss)
{
    std::string token;
    iss >> token;
    if (token == "on") {
        ucilog("info string debug: on\n");
        eventlog::uci_debug_log = true;
    } else if (token == "off") {
        ucilog("info string debug: off\n");
        eventlog::uci_debug_log = false;
    }
}

void Uci::isready()
{
    ensure_hash_size();
    // Left to the first go, the net (~300 ms) and each thread's histories and
    // buffers (tens of MB, 30-50 ms, 620 ms on a loaded host) came off the
    // game clock.
    ensure_eval_loaded();
    enyo::prepare_search_states(cfgmgr.num_threads);
    ucilog("readyok\n");
}

void Uci::ensure_hash_size()
{
    if (tt::ttable.size_mb() == cfgmgr.hash_size)
        return;
    if (tt::ttable.set_size(cfgmgr.hash_size)) {
        ucilog("info string hash table resized to {} MB\n", tt::ttable.size_mb());
        return;
    }
    ucilog("info string WARNING: failed to resize hash table to {} MB; keeping {} MB\n",
        cfgmgr.hash_size,
        tt::ttable.size_mb());
    cfgmgr.hash_size = tt::ttable.size_mb();
}

void Uci::newgame()
{
    b.set();
    tt::ttable.clear();
    thread::pool.kill();
    time_history() = {};
    thread::pool.reset_saved_stats();
}

void Uci::position(std::istringstream& iss)
{
    std::string token;
    iss >> token;

    if (token == "startpos") {
        if (iss >> token && token != "moves") {
            eventlog::log<Log::debug>("Error, unexpected token after startpos: {}\n", token);
            return;
        }
        b.set();
    }  else if (token == "kiwi") { // perft
        b.set("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
    }  else if (token == "wac2") { // b3b2 (depth 23)
        b.set("8/7p/5k2/5p2/p1p2P2/Pr1pPK2/1P1R3P/8 b - - 0 1");
    }  else if (token == "lct1") { // endgame: d5d6 (depth 21)
        b.set("r3kb1r/3n1pp1/p6p/2pPp2q/Pp2N3/3B2PP/1PQ2P2/R3K2R w KQkq -");
    }  else if (token == "fine70") { // a1b1 (depth 29)
        b.set("8/k7/3p4/p2P1p2/P2P1P2/8/8/K7 w -");
    } else if (token == "fen") {
        std::string fen;
        while (iss >> token && token != "moves")
            fen += token + " ";
        if (!fen.empty()) {
            fen.pop_back();
            if (!fen.empty() && fen.front() == '"')
                fen.erase(fen.begin());
            if (!fen.empty() && fen.back() == '"')
                fen.pop_back();
            b.set(fen);
        }
    } else {
        eventlog::log<Log::error>("unknown position type: {}\n", token);
        return;
    }

    while (iss >> token) {
        if (token == "moves")
            continue;

        auto src = str2sq(token.substr(0, 2).c_str());
        auto dst = str2sq(token.substr(2, 4).c_str());
        auto pp = get_promo_piece(token);

        const auto legal = b.side == white
            ? generate_legal_moves<white>(b)
            : generate_legal_moves<black>(b);
        bool is_legal = false;
        for (const auto& mv : legal) {
            if (mv.src_sq() == src && mv.dst_sq() == dst
                && (pp == PieceType::no_piece_type || mv.promo_piece() == pp)) {
                is_legal = true;
                break;
            }
        }
        if (!is_legal) {
            eventlog::log<Log::error>(
                "Rejecting illegal move '{}' in position command; FEN='{}'\n",
                token, b.fen());
            std::print("info string rejecting illegal move '{}' in position; FEN='{}'\n",
                       token, b.fen());
            fflush(stdout);
            return;
        }

        if (b.side == enyo::white) {
            const auto piece = get_piece_type<white>(b, src);
            auto m = resolve_move<white>(b, piece, src, dst);
            if (pp != PieceType::no_piece_type)
                m.set_promo_piece(pp);
            apply_move<white>(b, m);
        } else {
            const auto piece = get_piece_type<black>(b, src);
            auto m = resolve_move<black>(b, piece, src, dst);
            if (pp != PieceType::no_piece_type)
                m.set_promo_piece(pp);
            apply_move<black>(b, m);
        }
    }
}

void Uci::go(std::istringstream & iss)
{
    thread::pool.kill();

    enyo::SearchInfo si{};
    std::string token;
    std::vector<std::string> searchmoves;

    if (!(b.color_bb[white] | b.color_bb[black]))
        b.set();

    while (iss >> token) {
        if (token == "depth" && (iss >> si.depth)) {
        } else if (token == "wtime" && (iss >> si.wtime)) {
        } else if (token == "btime" && (iss >> si.btime)) {
        } else if (token == "winc" && (iss >> si.winc)) {
        } else if (token == "binc" && (iss >> si.binc)) {
        } else if (token == "movetime" && (iss >> si.movetime)) {
        } else if (token == "movestogo" && (iss >> si.movestogo)) {
        } else if (token == "nodes") {
            int64_t nodes = 0;
            if (iss >> nodes && nodes > 0)
                si.nodes_limit = static_cast<uint64_t>(nodes);
        } else if (token == "perft" && (iss >> si.depth)) {
            perft<true>(b, si.depth);
            return;
        } else if (token == "searchmoves") {
            while (iss >> token)
                searchmoves.push_back(token);
            break;
        }
    }

    ensure_hash_size();

    const auto legal = b.side == white
        ? generate_legal_moves<white>(b)
        : generate_legal_moves<black>(b);
    Movelist filtered;
    if (!searchmoves.empty()) {
        for (const auto& move_str : searchmoves) {
            auto src = str2sq(move_str.substr(0, 2).c_str());
            auto dst = str2sq(move_str.substr(2, 2).c_str());
            auto pp = get_promo_piece(move_str);
            for (const auto move : legal) {
                if (move.src_sq() == src && move.dst_sq() == dst) {
                    if (pp == PieceType::no_piece_type || move.promo_piece() == pp)
                        filtered.emplace(move);
                }
            }
        }

        if (!filtered.empty()) {
            si.searchmoves = filtered;
            si.has_searchmoves = true;
        }
    }

    const auto active_clock = active_clock_ms(b, si);
    const auto last_resort_move_ms = last_resort_move_threshold_ms(active_clock, active_increment_ms(b, si));
    if (si.nodes_limit == 0
        && si.movetime == -1
        && si.depth == MAX_PLY
        && active_clock >= 0
        && active_clock <= last_resort_move_ms) {
        const auto& moves = si.has_searchmoves ? si.searchmoves : legal;
        if (moves.empty()) {
            eventlog::log<eventlog::Log::warning>(
                "emergency move: no legal move clock={} threshold={}\n",
                active_clock,
                last_resort_move_ms);
            ucilog("info depth 1 score cp 0 nodes 0 nps 0 time 0 hashfull {} pv 0000\n",
                tt::ttable.get_hashfull());
            ucilog("bestmove 0000\n");
        } else {
            eventlog::log<eventlog::Log::warning>(
                "emergency move: clock={} threshold={} move={}\n",
                active_clock,
                last_resort_move_ms,
                moves[0]);
            ucilog("info depth 1 score cp 0 nodes 0 nps 0 time 0 hashfull {} pv {}\n",
                tt::ttable.get_hashfull(), moves[0]);
            ucilog("bestmove {}\n", moves[0]);
        }
        return;
    }

    ensure_eval_loaded();

    si.starttime = std::chrono::high_resolution_clock::now();
    const auto alloc = handle_time_management(b, si);
    si.board = b;
    si.nnue.refresh();

    std::print(
        "info string threads:{},soft:{},hard:{},movetime:{},wtime:{},btime:{},"
        "winc:{},binc:{},movestogo:{},depth:{},nodes:{}\n",
        cfgmgr.num_threads,
        alloc.soft.count(),
        alloc.hard.count(),
        si.movetime,
        si.wtime,
        si.btime,
        si.winc,
        si.binc,
        si.movestogo,
        si.depth,
        si.nodes_limit);

    const bool endless = alloc.hard.count() < 0 && si.nodes_limit == 0 && si.depth == MAX_PLY;
    thread::pool.init_threads(std::move(si), cfgmgr.num_threads);
    input.search_started(endless);

    std::atomic_bool watchdog_stop{false};
    auto watchdog = alloc.hard.count() >= 0
        ? std::optional<std::thread>(std::in_place, [deadline = std::chrono::high_resolution_clock::now() + alloc.hard,
                                                     hard_ms = alloc.hard.count(),
                                                     &watchdog_stop] {
            while (!watchdog_stop.load(std::memory_order_relaxed)) {
                if (std::chrono::high_resolution_clock::now() >= deadline
                    && thread::pool.first_iteration_done.load(std::memory_order_relaxed)) {
                    thread::pool.stop = true;
                    eventlog::log<eventlog::Log::error>(
                        "watchdog fired at deadline ({}ms budget)\n", hard_ms);
                    return;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        })
        : std::nullopt;

    // bestmove must be out before the next command runs.
    thread::pool.wait();
    input.search_ended();
    if (watchdog) {
        watchdog_stop.store(true, std::memory_order_relaxed);
        watchdog->join();
    }
}

void Uci::bench(std::istringstream & iss)
{
    int depth = 5;
    std::string token;
    while (iss >> token) {
        if (token == "depth" && (iss >> depth))
            break;
    }
    perft<true>(b, depth);
}


void Uci::pgn()
{
    enyo::print_pgn(b);
}

void Uci::stop() {
    thread::pool.kill();
}

void Uci::quit() {
    thread::pool.kill();
    quitting = true;
}

void enyo::run_uci(Uci & uci, std::istream & in)
{
    input.reset();
    std::thread reader([&in] { input.read(in); });
    while (!uci.quitting) {
        const auto line = input.next();
        if (!line)
            break;
        uci(*line);
    }
    reader.join();
}
