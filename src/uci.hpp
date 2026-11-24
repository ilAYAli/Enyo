#pragma once

#include <fstream>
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

// A search score as UCI shows it: Enyo's centipawns converted to Stockfish's
// normalised centipawns, where 100 means a 50% chance to win under SF19's
// win-rate model at the material of `root`. Mate and tablebase scores pass
// through unchanged. Display only; the search keeps its own units.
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

}
