#pragma once

#include <fstream>
#include <istream>
#include <sstream>
#include <string>
#include <string_view>

#include "fen.hpp"
#include "eventlog.hpp"
#include "thread.hpp"
#include "movelist.hpp"
#include "version.hpp"

extern bool UCILogEnabled;

using namespace eventlog;

namespace enyo {

// Display only: 100 = a 50% win chance at the material of `root` (uci.cpp's
// model). Mate and tablebase scores pass through.
int uci_cp(int score, const Board & root);

class Uci {
public:
    explicit Uci(Board & board);

    void parse(std::string const & command);
    int operator()(const std::string & command);
    void prepare_benchmark();
    uint64_t benchmark_position(std::string_view fen, int depth);

    Board & b;
    std::string white_player = "?";
    std::string black_player = "?";
    bool quitting = false;
    // nnue_file lazy-load latch; tests pre-set it to pin an evaluator.
    bool eval_loaded = false;
    // The last nnue_file load was rejected (a net is still active).
    bool eval_load_failed = false;

private:
    void uci();
    void setoption(std::istringstream& iss);
    void debug(std::istringstream& iss);
    void isready();
    void newgame();
    void position(std::istringstream& iss);
    void go(std::istringstream& iss);
    void bench(std::istringstream& iss);
    void pgn();
    void stop();
    void quit();
    void ensure_eval_loaded();
    void ensure_hash_size();
};

// Runs the commands of `in` until quit or its end.
void run_uci(Uci & uci, std::istream & in);

}
