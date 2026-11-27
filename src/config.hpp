#pragma once
#include <format>
#include <print>
// turn off threading with: setoption name threads value 0

#include "types.hpp"

#include <string>
#include <fstream>
#include <filesystem>
#include <utility>
#include <vector>
#include <nlohmann/json.hpp>

#ifndef ENYO_USE_SYZYGY
#define ENYO_USE_SYZYGY 0
#endif


// Release builds (NDEBUG) compile the checks out; debug builds stop in the
// debugger.
#ifdef NDEBUG
    #define BREAKPOINT(message) do {} while (0)
#elif defined(__aarch64__) || defined(__arm64__)
    #define BREAKPOINT(message) do { \
        std::print(stderr, "BREAKPOINT: {}\n", message); \
        asm volatile("BRK 0"); \
    } while (0)
#elif defined(__x86_64__) || defined(__i386__)
    #define BREAKPOINT(message) do { \
        std::print(stderr, "BREAKPOINT: {}\n", message); \
        __asm__("int3"); \
    } while (0)
#else
    #define BREAKPOINT(message) do { \
        std::print(stderr, "BREAKPOINT: {}\n", message); \
        __builtin_trap(); \
    } while (0)
#endif


using json = nlohmann::json;
namespace fs = std::filesystem;

namespace enyo {


namespace Constexpr {
    static constexpr bool use_syzygy                 = ENYO_USE_SYZYGY != 0;
    static constexpr int mate_value                  = 30000;

    #ifndef CONSTEXPR_ASSERT
        #define CONSTEXPR_ASSERT false
    #endif
    constexpr bool constexpr_assert                  = CONSTEXPR_ASSERT;
}

inline constexpr Value mate_in(int ply)
{
    return static_cast<Value>(Value::mate - 1 - ply);
}

inline constexpr Value mated_in(int ply)
{
    return static_cast<Value>(-Constexpr::mate_value + 1 + ply);
}

inline constexpr int mate_in_moves(int v)
{
    constexpr auto mate_in_max_ply = Constexpr::mate_value - MAX_PLY;
    if ((std::abs(v) > Constexpr::mate_value) || (std::abs(v) < mate_in_max_ply))
        return 0;
    return (v > 0
        ? Constexpr::mate_value - v + 1
        : -Constexpr::mate_value - v) / 2;
}

class ConfigManager {
public:
    int num_threads         = 1;
    int hash_size           = 1024;
    int root_repetition_contempt = 24;
    // Denominator of the halfmove-clock eval decay: a score is scaled by
    // (rule50_eval_scale - clock) / rule50_eval_scale, so it stands unchanged
    // at clock 0 and is roughly halved as the 50-move rule closes in. Raising
    // it weakens the decay; at 10000 it is effectively off.
    int rule50_eval_scale = 200;
    // Divisor of the static-eval correction: (2 * pawn + white non-pawn +
    // black non-pawn + previous move) / corr_hist_div. At 512 the pawn table
    // reads at 1/256 and each other table at 1/512.
    int corr_hist_div = 523;
    // Score swing (cp) between iterations that counts as instability for
    // the soft-time extension. TODO Track 1: SPRT 60/80/150 variants.
    int tm_volatility_threshold = 96;
    // Sudden death with increment: soft = time / tm_inc_time_div
    // + inc * tm_inc_frac / 100; hard = min(time / 6, soft * 3).
    int tm_inc_time_div = 30;
    int tm_inc_frac = 75;
    // Shaping of a Stockfish-format net's output (see ScaleNetOutput).
    int eval_psqt_weight = 127;          // /128
    int eval_positional_weight = 129;    // /128
    int eval_complexity_div = 17911;
    int eval_material_base = 78480;
    int eval_material_pawn = 542;
    // Optimism, Stockfish's root-score bias of the eval: at the start of each
    // root iteration a thread sets optimism_scale * avg / (|avg| +
    // optimism_offset) cp for the side to move and its negation for the
    // other, avg being the running average root score in cp. The eval grows
    // it by disagreement / optimism_complexity_div and weighs it with
    // (optimism_material_base + material) / eval_material_base. Stockfish's
    // 137 and 81 internal units are 66 and 39 cp.
    int optimism_scale = 66;
    int optimism_offset = 39;
    int optimism_complexity_div = 476;
    int optimism_material_base = 7191;
    // LMR formula constants used by init_search() to precompute the
    // [depth][move_count] reduction table. Stored *100 so UCI spin can
    // express fractions (e.g. lmr_base 125 -> 1.25). Changing either
    // forces a rebuild of the table via init_search().
    int lmr_base = 139;
    int lmr_divisor = 175;
    // Set when either lmr_* knob is touched at runtime; consumers must
    // re-run init_search() and clear it. Kept out of setopt's return so
    // callers don't have to special-case the recompute.
    bool lmr_dirty = false;
    // Search defaults promoted from SPSA; UCI options may override them.
    int razor_depth = 3;
    int razor_margin = 55;
    int razor_depth_factor = 200;
    int rfp_depth = 18;
    int rfp_margin = 70;
    int rfp_improving = 64;
    // Optional reverse-futility shapes, off by default (each tested alone):
    // rfp_margin_step > 0: per-ply margin min(rfp_margin_base +
    // rfp_margin_step * depth, rfp_margin) instead of rfp_margin;
    // rfp_no_tt: per-ply margin reduction without a TT entry;
    // rfp_beta_weight: return (w * beta + (1024 - w) * eval) / 1024 (512 = midpoint).
    int rfp_margin_base = 45;
    int rfp_margin_step = 0;
    int rfp_no_tt = 0;
    int rfp_beta_weight = 512;
    // rfp_skip_tt_quiet: no RFP when the TT move is quiet (Stockfish Step 9).
    int rfp_skip_tt_quiet = 1;
    // rfp_skip_ttpv 1: no RFP at ttPv nodes (Stockfish Step 9).
    int rfp_skip_ttpv = 0;
    // improving_static 1: `improving` from static evals (Stockfish) instead of TT-adjusted evals.
    int improving_static = 1;
    int nmp_base = 7;
    int nmp_depth_div = 4;
    int nmp_eval_div = 184;
    int probcut_margin = 138;
    int futility_depth = 6;
    int futility_margin = 129;
    // Stockfish Step 14/15 futility shapes, off by default (each tested alone):
    // futility_lmr: margin and depth limit on the LMR depth (depth - 1 -
    // reduction, + history / futility_hist_div when that is > 0) instead of depth;
    // futility_base / futility_above_alpha: margin += base + above_alpha * (eval > alpha);
    // futility_best_value: a pruned quiet raises best_value to its futility value.
    int futility_lmr = 0;
    int futility_hist_div = 0;
    int futility_base = 0;
    int futility_above_alpha = 0;
    int futility_best_value = 1;
    int corr_bonus_div = 7;
    int hist_prune_mult = 4111;
    int probcut_reduction = 4;
    int see_prune_depth = 5;
    int see_prune_margin = 102;
    int lmp_depth = 5;
    int lmp_base = 5;
    int lmp_improving_base = 8;
    // lmp_sf 1: Stockfish's LMP count (lmp_sf_base + d^2) / (2 - improving), up to lmp_sf_depth.
    int lmp_sf = 0;
    int lmp_sf_base = 3;
    int lmp_sf_depth = 63;
    int lmp_sf_min_depth = 1;
    int se_depth = 6;
    int se_margin_mult = 2;
    int se_entry_slack = 2;
    int se_double_margin = 31;
    // Optional singular refinements, off by default: +3 when the verification
    // misses singular_beta by more than se_triple_margin; on ttPv non-PV nodes
    // the margin multiplier grows by se_margin_ttpv.
    int se_triple_margin = 0;
    int se_margin_ttpv = 0;
    int se_double_cap = 4;
    // Negative extension of a non-singular TT move at an expected cut node.
    int se_cut_node_reduction = 2;
    int lmr_cutoff_cnt = 4;
    // Extra LMR plies at expected cut nodes.
    int lmr_cut_node = 2;
    // Stockfish Step 17 shapes; defaults keep Enyo's LMR.
    // lmr_min_moves / lmr_pv_extra / lmr_min_depth: reduce moves after the
    // first lmr_min_moves (+ lmr_pv_extra at PV nodes) at depth >= lmr_min_depth
    // (Stockfish: 1, 0, 2).
    int lmr_min_moves = 3;
    int lmr_pv_extra = 2;
    int lmr_min_depth = 3;
    // Minimum depth for the cut-node internal iterative reduction.
    int iir_cut_depth = 8;
    int lmr_hist_div = 6706;
    int hist_bonus_cap = 1762;
    // hist_malus_lin 1: quiet malus min(mult * depth - sub, cap) * 1159/1024, decaying by
    // 921/1024 per earlier quiet (Stockfish's values x 2.28 for Enyo's 16384 range).
    // hist_bonus_lin 1: quiet bonus min(mult * depth - sub, cap) + tt * (best move = TT move)
    // (Stockfish's values x 2.28).
    int hist_bonus_lin = 0;
    int hist_bonus_mult = 303;
    int hist_bonus_sub = 185;
    int hist_bonus_lin_cap = 3390;
    int hist_bonus_tt = 830;
    // hist_prior_fl: on a fail-low, bonus (this % of the cutoff bonus) to the opponent's
    // quiet move that led here; hist_prior_refute: malus (this %) to the opponent's
    // continuation entry when its first quiet move is refuted. 0 = off.
    int hist_prior_fl = 100;
    int hist_prior_refute = 100;
    // hist_malus_pct: malus for earlier quiets as % of the cutoff bonus (default 50).
    int hist_malus_pct = 50;
    int hist_malus_lin = 0;
    int hist_malus_mult = 2207;
    int hist_malus_sub = 536;
    int hist_malus_cap = 5117;
    // Optional non-PV TT cutoff refinements, off by default:
    // tt_cut_depth_slack: an upper bound at or below beta may be that many
    // plies shallower; tt_cut_rule50: no TT cutoff once the halfmove clock
    // reaches it (0 = off); tt_cut_hist_bonus: a quiet TT move that cuts gets
    // that percentage of the normal cutoff history bonus (0 = off).
    int tt_cut_depth_slack = 0;
    // Diagnostics: tt_off disables the TT; tt_stats prints TT counters per go.
    int tt_off = 0;
    // The NonPV TT-miss depth reduction (search.cpp, since 0.1.0): on/off and
    // the lowest depth it applies at (1 = every depth, as always).
    int tt_miss_reduce = 0;
    int tt_miss_reduce_min_depth = 1;
    // Feature switches for ablation studies (1 = on, the normal search).
    int feature_singular = 1;
    int feature_rfp = 1;
    int feature_futility = 1;
    int feature_nmp = 1;
    int feature_probcut = 1;
    int feature_razoring = 1;
    int feature_iir = 1;
    int feature_lmp = 1;
    int feature_see_prune = 1;
    int feature_hist_prune = 1;
    int feature_lmr = 1;
    int feature_corrhist = 1;
    int feature_extensions = 1;
    // TT utilization switches (off by default): tt_replace_fix keeps a deeper
    // entry only against a store for the same position; qs_standpat_store
    // stores qsearch stand-pat cutoffs (lower bound, depth 0);
    // tt_store_prune stores the bound of reverse-futility and null-move
    // cutoffs; iir_tt_move reduces nodes without a TT move instead of
    // nodes without a TT entry.
    int tt_replace_fix = 1;
    int qs_standpat_store = 0;
    // Stockfish's qsearch pruning (Enyo units), off by default: qs_movecount N skips plain
    // captures after N; qs_futility M skips captures with eval + M + victim <= alpha;
    // qs_see_gap 1 (with qs_futility) skips captures that cannot win alpha - (eval + M).
    int qs_movecount = 0;
    int qs_futility = 0;
    int qs_see_gap = 0;
    int tt_store_prune = 1;
    int iir_tt_move = 1;
    int tt_stats = 0;
    // late_dump N > 0 (with tt_stats): print every Nth depth-1 late quiet cutoff.
    int late_dump = 0;
    int tt_cut_rule50 = 0;
    int tt_cut_hist_bonus = 0;
    // Continuation history from 3, 4 and 6 plies back in quiet ordering and
    // updates (weights 0..4, 0 = off). Ply 3 shares the counter-move table,
    // plies 4 and 6 the follow-up table, keyed by that earlier move.
    int cont_hist_ply3 = 1;
    // Move-ordering weights (defaults reproduce the fixed values): quiet score =
    // ord_w_main% main history + ord_w_cmh% / ord_w_fmh% continuation histories +
    // ord_threat * piece value * escapes + ord_check for a safe check; capture victim
    // weight ord_cap_victim * piece value; ord_bad_quiet N > 0 puts quiets below -N
    // after the losing captures.
    int ord_w_main = 100;
    int ord_w_cmh = 100;
    int ord_w_fmh = 100;
    int ord_threat = 24;
    int ord_check = 16000;
    int ord_cap_victim = 16;
    int ord_bad_quiet = 0;
    // ord_killer_band 0: killers / counter move as quiets plus ord_killer_bonus /
    // ord_counter_bonus instead of fixed bands (1, default).
    int ord_killer_band = 1;
    int ord_killer_bonus = 8000;
    int ord_counter_bonus = 4000;
    int cont_hist_ply4 = 0;
    int cont_hist_ply6 = 0;
    int hist_bonus_scale = 33;
    int asp_delta = 15;
    int asp_depth = 5;
    // Node-fraction time management: once an iteration reaches
    // node_tm_depth_gate, the next iteration's soft deadline is rescaled by
    // (node_tm_scale_base - node_tm_scale_mult * node_fraction) / 100,
    // clamped to [0.5, 1.5], where node_fraction is the best root move's
    // share of the iteration's total nodes. High fraction (search agrees) ->
    // shrink the budget; low fraction (contested) -> keep or extend it.
    int node_tm_depth_gate = 8;
    int node_tm_scale_base = 150;
    int node_tm_scale_mult = 120;
    bool use_syzygy         = true;
    std::string nnue_file     = "";  // empty = embedded default
    std::string logfile     = "/tmp/enyo.log";
    std::string syzygy_path = "";
    std::vector<std::pair<std::string, std::string>> uci_options;

    static ConfigManager& instance() {
        static ConfigManager instance;
        return instance;
    }

    bool load_config(const std::string& filename) {
        uci_options.clear();
        if (!fs::exists(filename) || !fs::is_regular_file(filename))
            return false;

        std::ifstream config_file(filename);
        if (!config_file)
            return false;

        try {
            json config;
            config_file >> config;
            if (!config.is_object()
                || config.size() != 1
                || !config.contains("uci_options")
                || !config["uci_options"].is_object()) {
                std::print(stderr,
                    "error: config '{}' must contain only an object named 'uci_options'\n",
                    filename);
                return false;
            }

            ConfigManager validated = *this;
            for (auto it = config["uci_options"].begin();
                 it != config["uci_options"].end(); ++it) {
                if (!it.value().is_primitive()) {
                    std::print(stderr,
                        "error: UCI option '{}' in '{}' must be a scalar value\n",
                        it.key(), filename);
                    uci_options.clear();
                    return false;
                }
                const auto value = json_value_to_string(it.value());
                if (!validated.setopt(it.key(), value)) {
                    std::print(stderr,
                        "error: unknown UCI option '{}' in '{}'\n",
                        it.key(), filename);
                    uci_options.clear();
                    return false;
                }
                uci_options.emplace_back(it.key(), value);
            }
            return true;
        } catch (const json::exception& e) {
            std::print(stderr, "error: failed to parse config '{}': {}\n", filename, e.what());
            uci_options.clear();
            return false;
        } catch (const std::exception& e) {
            std::print(stderr, "error: invalid option in config '{}': {}\n", filename, e.what());
            uci_options.clear();
            return false;
        }
    }

    std::string allopts() const {
        return
            concat("Threads",       "spin", num_threads, int(1), int(64)) +
            concat("Hash",          "spin", hash_size, int(1), int(33554432)) +
            concat("root_repetition_contempt", "spin", root_repetition_contempt, int(0), int(1000)) +
            concat("rule50_eval_scale", "spin", rule50_eval_scale, int(101), int(10000)) +
            concat("corr_hist_div", "spin", corr_hist_div, int(64), int(8192)) +
            concat("tm_volatility_threshold", "spin", tm_volatility_threshold, int(1), int(10000)) +
            concat("tm_inc_time_div", "spin", tm_inc_time_div, int(8), int(200)) +
            concat("tm_inc_frac", "spin", tm_inc_frac, int(0), int(100)) +
            concat("eval_psqt_weight", "spin", eval_psqt_weight, int(64), int(192)) +
            concat("eval_positional_weight", "spin", eval_positional_weight, int(64), int(192)) +
            concat("eval_complexity_div", "spin", eval_complexity_div, int(2000), int(100000)) +
            concat("eval_material_base", "spin", eval_material_base, int(10000), int(400000)) +
            concat("eval_material_pawn", "spin", eval_material_pawn, int(0), int(2000)) +
            concat("optimism_scale", "spin", optimism_scale, int(0), int(500)) +
            concat("optimism_offset", "spin", optimism_offset, int(1), int(1000)) +
            concat("optimism_complexity_div", "spin", optimism_complexity_div, int(50), int(10000)) +
            concat("optimism_material_base", "spin", optimism_material_base, int(0), int(100000)) +
            concat("lmr_base", "spin", lmr_base, int(1), int(500)) +
            concat("lmr_divisor", "spin", lmr_divisor, int(50), int(1000)) +
            concat("razor_depth", "spin", razor_depth, int(1), int(10)) +
            concat("razor_margin", "spin", razor_margin, int(1), int(500)) +
            concat("razor_depth_factor", "spin", razor_depth_factor, int(1), int(1000)) +
            concat("rfp_depth", "spin", rfp_depth, int(1), int(20)) +
            concat("tt_miss_reduce", "spin", tt_miss_reduce, int(0), int(1)) +
            concat("tt_miss_reduce_min_depth", "spin", tt_miss_reduce_min_depth, int(1), int(20)) +
            concat("feature_singular", "spin", feature_singular, int(0), int(1)) +
            concat("feature_rfp", "spin", feature_rfp, int(0), int(1)) +
            concat("feature_futility", "spin", feature_futility, int(0), int(1)) +
            concat("feature_nmp", "spin", feature_nmp, int(0), int(1)) +
            concat("feature_probcut", "spin", feature_probcut, int(0), int(1)) +
            concat("feature_razoring", "spin", feature_razoring, int(0), int(1)) +
            concat("feature_iir", "spin", feature_iir, int(0), int(1)) +
            concat("feature_lmp", "spin", feature_lmp, int(0), int(1)) +
            concat("feature_see_prune", "spin", feature_see_prune, int(0), int(1)) +
            concat("feature_hist_prune", "spin", feature_hist_prune, int(0), int(1)) +
            concat("feature_lmr", "spin", feature_lmr, int(0), int(1)) +
            concat("feature_corrhist", "spin", feature_corrhist, int(0), int(1)) +
            concat("feature_extensions", "spin", feature_extensions, int(0), int(1)) +
            concat("tt_replace_fix", "spin", tt_replace_fix, int(0), int(1)) +
            concat("qs_standpat_store", "spin", qs_standpat_store, int(0), int(1)) +
            concat("qs_movecount", "spin", qs_movecount, int(0), int(16)) +
            concat("qs_futility", "spin", qs_futility, int(0), int(1000)) +
            concat("qs_see_gap", "spin", qs_see_gap, int(0), int(1)) +
            concat("tt_store_prune", "spin", tt_store_prune, int(0), int(1)) +
            concat("iir_tt_move", "spin", iir_tt_move, int(0), int(1)) +
            concat("tt_off", "spin", tt_off, int(0), int(1)) +
            concat("tt_stats", "spin", tt_stats, int(0), int(1)) +
            concat("late_dump", "spin", late_dump, int(0), int(100000)) +
            concat("se_triple_margin", "spin", se_triple_margin, int(0), int(500)) +
            concat("se_margin_ttpv", "spin", se_margin_ttpv, int(0), int(10)) +
            concat("tt_cut_depth_slack", "spin", tt_cut_depth_slack, int(0), int(2)) +
            concat("tt_cut_rule50", "spin", tt_cut_rule50, int(0), int(100)) +
            concat("tt_cut_hist_bonus", "spin", tt_cut_hist_bonus, int(0), int(200)) +
            concat("cont_hist_ply3", "spin", cont_hist_ply3, int(0), int(4)) +
            concat("ord_w_main", "spin", ord_w_main, int(0), int(400)) +
            concat("ord_w_cmh", "spin", ord_w_cmh, int(0), int(400)) +
            concat("ord_w_fmh", "spin", ord_w_fmh, int(0), int(400)) +
            concat("ord_threat", "spin", ord_threat, int(0), int(100)) +
            concat("ord_check", "spin", ord_check, int(0), int(64000)) +
            concat("ord_cap_victim", "spin", ord_cap_victim, int(0), int(64)) +
            concat("ord_bad_quiet", "spin", ord_bad_quiet, int(0), int(64000)) +
            concat("ord_killer_band", "spin", ord_killer_band, int(0), int(1)) +
            concat("ord_killer_bonus", "spin", ord_killer_bonus, int(0), int(64000)) +
            concat("ord_counter_bonus", "spin", ord_counter_bonus, int(0), int(64000)) +
            concat("cont_hist_ply4", "spin", cont_hist_ply4, int(0), int(4)) +
            concat("cont_hist_ply6", "spin", cont_hist_ply6, int(0), int(4)) +
            concat("rfp_margin", "spin", rfp_margin, int(1), int(300)) +
            concat("rfp_improving", "spin", rfp_improving, int(0), int(300)) +
            concat("rfp_margin_base", "spin", rfp_margin_base, int(0), int(300)) +
            concat("rfp_margin_step", "spin", rfp_margin_step, int(0), int(50)) +
            concat("rfp_no_tt", "spin", rfp_no_tt, int(-40), int(100)) +
            concat("rfp_beta_weight", "spin", rfp_beta_weight, int(0), int(1024)) +
            concat("rfp_skip_tt_quiet", "spin", rfp_skip_tt_quiet, int(0), int(1)) +
            concat("rfp_skip_ttpv", "spin", rfp_skip_ttpv, int(0), int(1)) +
            concat("improving_static", "spin", improving_static, int(0), int(1)) +
            concat("nmp_base", "spin", nmp_base, int(1), int(10)) +
            concat("nmp_depth_div", "spin", nmp_depth_div, int(1), int(20)) +
            concat("nmp_eval_div", "spin", nmp_eval_div, int(50), int(1000)) +
            concat("probcut_margin", "spin", probcut_margin, int(50), int(500)) +
            concat("futility_depth", "spin", futility_depth, int(1), int(15)) +
            concat("futility_margin", "spin", futility_margin, int(20), int(500)) +
            concat("futility_lmr", "spin", futility_lmr, int(0), int(1)) +
            concat("futility_hist_div", "spin", futility_hist_div, int(0), int(20000)) +
            concat("futility_base", "spin", futility_base, int(-200), int(400)) +
            concat("futility_above_alpha", "spin", futility_above_alpha, int(0), int(300)) +
            concat("futility_best_value", "spin", futility_best_value, int(0), int(1)) +
            concat("corr_bonus_div", "spin", corr_bonus_div, int(1), int(64)) +
            concat("hist_prune_mult", "spin", hist_prune_mult, int(500), int(12000)) +
            concat("probcut_reduction", "spin", probcut_reduction, int(1), int(8)) +
            concat("see_prune_depth", "spin", see_prune_depth, int(1), int(12)) +
            concat("see_prune_margin", "spin", see_prune_margin, int(20), int(400)) +
            concat("lmp_depth", "spin", lmp_depth, int(1), int(15)) +
            concat("lmp_base", "spin", lmp_base, int(0), int(20)) +
            concat("lmp_improving_base", "spin", lmp_improving_base, int(0), int(20)) +
            concat("lmp_sf", "spin", lmp_sf, int(0), int(1)) +
            concat("lmp_sf_base", "spin", lmp_sf_base, int(0), int(12)) +
            concat("lmp_sf_depth", "spin", lmp_sf_depth, int(1), int(63)) +
            concat("lmp_sf_min_depth", "spin", lmp_sf_min_depth, int(1), int(63)) +
            concat("se_depth", "spin", se_depth, int(4), int(16)) +
            concat("se_margin_mult", "spin", se_margin_mult, int(1), int(10)) +
            concat("se_entry_slack", "spin", se_entry_slack, int(0), int(10)) +
            concat("se_double_margin", "spin", se_double_margin, int(5), int(300)) +
            concat("se_double_cap", "spin", se_double_cap, int(0), int(16)) +
            concat("se_cut_node_reduction", "spin", se_cut_node_reduction, int(0), int(3)) +
            concat("lmr_cutoff_cnt", "spin", lmr_cutoff_cnt, int(1), int(10)) +
            concat("lmr_cut_node", "spin", lmr_cut_node, int(0), int(4)) +
            concat("lmr_min_moves", "spin", lmr_min_moves, int(1), int(8)) +
            concat("lmr_pv_extra", "spin", lmr_pv_extra, int(0), int(4)) +
            concat("lmr_min_depth", "spin", lmr_min_depth, int(1), int(6)) +
            concat("iir_cut_depth", "spin", iir_cut_depth, int(2), int(20)) +
            concat("lmr_hist_div", "spin", lmr_hist_div, int(1024), int(65536)) +
            concat("hist_bonus_cap", "spin", hist_bonus_cap, int(256), int(8192)) +
            concat("hist_bonus_lin", "spin", hist_bonus_lin, int(0), int(1)) +
            concat("hist_bonus_mult", "spin", hist_bonus_mult, int(0), int(4000)) +
            concat("hist_bonus_sub", "spin", hist_bonus_sub, int(0), int(4000)) +
            concat("hist_bonus_lin_cap", "spin", hist_bonus_lin_cap, int(0), int(16384)) +
            concat("hist_bonus_tt", "spin", hist_bonus_tt, int(0), int(4000)) +
            concat("hist_prior_fl", "spin", hist_prior_fl, int(0), int(400)) +
            concat("hist_prior_refute", "spin", hist_prior_refute, int(0), int(400)) +
            concat("hist_malus_pct", "spin", hist_malus_pct, int(0), int(400)) +
            concat("hist_malus_lin", "spin", hist_malus_lin, int(0), int(1)) +
            concat("hist_malus_mult", "spin", hist_malus_mult, int(0), int(8000)) +
            concat("hist_malus_sub", "spin", hist_malus_sub, int(0), int(4000)) +
            concat("hist_malus_cap", "spin", hist_malus_cap, int(0), int(16384)) +
            concat("hist_bonus_scale", "spin", hist_bonus_scale, int(4), int(128)) +
            concat("asp_delta", "spin", asp_delta, int(4), int(100)) +
            concat("asp_depth", "spin", asp_depth, int(1), int(12)) +
            concat("node_tm_depth_gate", "spin", node_tm_depth_gate, int(1), int(30)) +
            concat("node_tm_scale_base", "spin", node_tm_scale_base, int(100), int(300)) +
            concat("node_tm_scale_mult", "spin", node_tm_scale_mult, int(0), int(300)) +
            concat("use_syzygy",    "check", use_syzygy) +
            concat("nnue_file",     "string", nnue_file) +
            concat("logfile",       "string", logfile) +
            concat("SyzygyPath",    "string", syzygy_path);
    }

    bool setopt(const std::string& opt, const std::string& value)
    {
        std::string lc = opt;
        std::transform(std::begin(lc), std::end(lc), std::begin(lc), ::tolower);

        bool found = true;
        if (lc == "threads")
            num_threads = std::stoi(value);
        else if (lc == "hash")
            hash_size = std::stoi(value);
        else if (lc == "root_repetition_contempt")
            root_repetition_contempt = std::max(0, std::stoi(value));
        else if (lc == "rule50_eval_scale")
            rule50_eval_scale = std::max(101, std::stoi(value));
        else if (lc == "corr_hist_div")
            corr_hist_div = std::clamp(std::stoi(value), 64, 8192);
        else if (lc == "tm_volatility_threshold")
            tm_volatility_threshold = std::max(1, std::stoi(value));
        else if (lc == "tm_inc_time_div")
            tm_inc_time_div = std::clamp(std::stoi(value), 8, 200);
        else if (lc == "tm_inc_frac")
            tm_inc_frac = std::clamp(std::stoi(value), 0, 100);
        else if (lc == "eval_psqt_weight")
            eval_psqt_weight = std::clamp(std::stoi(value), 64, 192);
        else if (lc == "eval_positional_weight")
            eval_positional_weight = std::clamp(std::stoi(value), 64, 192);
        else if (lc == "eval_complexity_div")
            eval_complexity_div = std::clamp(std::stoi(value), 2000, 100000);
        else if (lc == "eval_material_base")
            eval_material_base = std::clamp(std::stoi(value), 10000, 400000);
        else if (lc == "eval_material_pawn")
            eval_material_pawn = std::clamp(std::stoi(value), 0, 2000);
        else if (lc == "optimism_scale")
            optimism_scale = std::clamp(std::stoi(value), 0, 500);
        else if (lc == "optimism_offset")
            optimism_offset = std::clamp(std::stoi(value), 1, 1000);
        else if (lc == "optimism_complexity_div")
            optimism_complexity_div = std::clamp(std::stoi(value), 50, 10000);
        else if (lc == "optimism_material_base")
            optimism_material_base = std::clamp(std::stoi(value), 0, 100000);
        else if (lc == "lmr_base") {
            lmr_base = std::max(1, std::stoi(value));
            lmr_dirty = true;
        }
        else if (lc == "lmr_divisor") {
            lmr_divisor = std::max(50, std::stoi(value));
            lmr_dirty = true;
        }
        else if (lc == "razor_depth")
            razor_depth = std::max(1, std::stoi(value));
        else if (lc == "razor_margin")
            razor_margin = std::max(1, std::stoi(value));
        else if (lc == "razor_depth_factor")
            razor_depth_factor = std::max(1, std::stoi(value));
        else if (lc == "se_triple_margin")
            se_triple_margin = std::clamp(std::stoi(value), 0, 500);
        else if (lc == "se_margin_ttpv")
            se_margin_ttpv = std::clamp(std::stoi(value), 0, 10);
        else if (lc == "tt_cut_depth_slack")
            tt_cut_depth_slack = std::clamp(std::stoi(value), 0, 2);
        else if (lc == "tt_cut_rule50")
            tt_cut_rule50 = std::clamp(std::stoi(value), 0, 100);
        else if (lc == "tt_cut_hist_bonus")
            tt_cut_hist_bonus = std::clamp(std::stoi(value), 0, 200);
        else if (lc == "cont_hist_ply3")
            cont_hist_ply3 = std::clamp(std::stoi(value), 0, 4);
        else if (lc == "ord_w_main")
            ord_w_main = std::clamp(std::stoi(value), 0, 400);
        else if (lc == "ord_w_cmh")
            ord_w_cmh = std::clamp(std::stoi(value), 0, 400);
        else if (lc == "ord_w_fmh")
            ord_w_fmh = std::clamp(std::stoi(value), 0, 400);
        else if (lc == "ord_threat")
            ord_threat = std::clamp(std::stoi(value), 0, 100);
        else if (lc == "ord_check")
            ord_check = std::clamp(std::stoi(value), 0, 64000);
        else if (lc == "ord_cap_victim")
            ord_cap_victim = std::clamp(std::stoi(value), 0, 64);
        else if (lc == "ord_bad_quiet")
            ord_bad_quiet = std::clamp(std::stoi(value), 0, 64000);
        else if (lc == "ord_killer_band")
            ord_killer_band = std::clamp(std::stoi(value), 0, 1);
        else if (lc == "ord_killer_bonus")
            ord_killer_bonus = std::clamp(std::stoi(value), 0, 64000);
        else if (lc == "ord_counter_bonus")
            ord_counter_bonus = std::clamp(std::stoi(value), 0, 64000);
        else if (lc == "cont_hist_ply4")
            cont_hist_ply4 = std::clamp(std::stoi(value), 0, 4);
        else if (lc == "cont_hist_ply6")
            cont_hist_ply6 = std::clamp(std::stoi(value), 0, 4);
        else if (lc == "tt_off")
            tt_off = std::clamp(std::stoi(value), 0, 1);
        else if (lc == "tt_stats")
            tt_stats = std::clamp(std::stoi(value), 0, 1);
        else if (lc == "late_dump")
            late_dump = std::clamp(std::stoi(value), 0, 100000);
        else if (lc == "tt_replace_fix")
            tt_replace_fix = std::clamp(std::stoi(value), 0, 1);
        else if (lc == "qs_standpat_store")
            qs_standpat_store = std::clamp(std::stoi(value), 0, 1);
        else if (lc == "qs_movecount")
            qs_movecount = std::clamp(std::stoi(value), 0, 16);
        else if (lc == "qs_futility")
            qs_futility = std::clamp(std::stoi(value), 0, 1000);
        else if (lc == "qs_see_gap")
            qs_see_gap = std::clamp(std::stoi(value), 0, 1);
        else if (lc == "tt_store_prune")
            tt_store_prune = std::clamp(std::stoi(value), 0, 1);
        else if (lc == "iir_tt_move")
            iir_tt_move = std::clamp(std::stoi(value), 0, 1);
        else if (lc == "feature_singular")
            feature_singular = std::clamp(std::stoi(value), 0, 1);
        else if (lc == "feature_rfp")
            feature_rfp = std::clamp(std::stoi(value), 0, 1);
        else if (lc == "feature_futility")
            feature_futility = std::clamp(std::stoi(value), 0, 1);
        else if (lc == "feature_nmp")
            feature_nmp = std::clamp(std::stoi(value), 0, 1);
        else if (lc == "feature_probcut")
            feature_probcut = std::clamp(std::stoi(value), 0, 1);
        else if (lc == "feature_razoring")
            feature_razoring = std::clamp(std::stoi(value), 0, 1);
        else if (lc == "feature_iir")
            feature_iir = std::clamp(std::stoi(value), 0, 1);
        else if (lc == "feature_lmp")
            feature_lmp = std::clamp(std::stoi(value), 0, 1);
        else if (lc == "feature_see_prune")
            feature_see_prune = std::clamp(std::stoi(value), 0, 1);
        else if (lc == "feature_hist_prune")
            feature_hist_prune = std::clamp(std::stoi(value), 0, 1);
        else if (lc == "feature_lmr")
            feature_lmr = std::clamp(std::stoi(value), 0, 1);
        else if (lc == "feature_corrhist")
            feature_corrhist = std::clamp(std::stoi(value), 0, 1);
        else if (lc == "feature_extensions")
            feature_extensions = std::clamp(std::stoi(value), 0, 1);
        else if (lc == "tt_miss_reduce")
            tt_miss_reduce = std::clamp(std::stoi(value), 0, 1);
        else if (lc == "tt_miss_reduce_min_depth")
            tt_miss_reduce_min_depth = std::clamp(std::stoi(value), 1, 20);
        else if (lc == "rfp_depth")
            rfp_depth = std::max(1, std::stoi(value));
        else if (lc == "rfp_margin")
            rfp_margin = std::max(1, std::stoi(value));
        else if (lc == "rfp_improving")
            rfp_improving = std::max(0, std::stoi(value));
        else if (lc == "rfp_margin_base")
            rfp_margin_base = std::max(0, std::stoi(value));
        else if (lc == "rfp_margin_step")
            rfp_margin_step = std::max(0, std::stoi(value));
        else if (lc == "rfp_no_tt")
            rfp_no_tt = std::clamp(std::stoi(value), -40, 100);
        else if (lc == "rfp_beta_weight")
            rfp_beta_weight = std::clamp(std::stoi(value), 0, 1024);
        else if (lc == "rfp_skip_tt_quiet")
            rfp_skip_tt_quiet = std::clamp(std::stoi(value), 0, 1);
        else if (lc == "rfp_skip_ttpv")
            rfp_skip_ttpv = std::clamp(std::stoi(value), 0, 1);
        else if (lc == "improving_static")
            improving_static = std::clamp(std::stoi(value), 0, 1);
        else if (lc == "nmp_base")
            nmp_base = std::max(1, std::stoi(value));
        else if (lc == "nmp_depth_div")
            nmp_depth_div = std::max(1, std::stoi(value));
        else if (lc == "nmp_eval_div")
            nmp_eval_div = std::max(50, std::stoi(value));
        else if (lc == "probcut_margin")
            probcut_margin = std::max(50, std::stoi(value));
        else if (lc == "futility_depth")
            futility_depth = std::max(1, std::stoi(value));
        else if (lc == "futility_margin")
            futility_margin = std::max(20, std::stoi(value));
        else if (lc == "futility_lmr")
            futility_lmr = std::clamp(std::stoi(value), 0, 1);
        else if (lc == "futility_hist_div")
            futility_hist_div = std::clamp(std::stoi(value), 0, 20000);
        else if (lc == "futility_base")
            futility_base = std::clamp(std::stoi(value), -200, 400);
        else if (lc == "futility_above_alpha")
            futility_above_alpha = std::clamp(std::stoi(value), 0, 300);
        else if (lc == "futility_best_value")
            futility_best_value = std::clamp(std::stoi(value), 0, 1);
        else if (lc == "corr_bonus_div")
            corr_bonus_div = std::clamp(std::stoi(value), 1, 64);
        else if (lc == "hist_prune_mult")
            hist_prune_mult = std::clamp(std::stoi(value), 500, 12000);
        else if (lc == "probcut_reduction")
            probcut_reduction = std::clamp(std::stoi(value), 1, 8);
        else if (lc == "see_prune_depth")
            see_prune_depth = std::max(1, std::stoi(value));
        else if (lc == "see_prune_margin")
            see_prune_margin = std::max(20, std::stoi(value));
        else if (lc == "lmp_depth")
            lmp_depth = std::max(1, std::stoi(value));
        else if (lc == "lmp_base")
            lmp_base = std::max(0, std::stoi(value));
        else if (lc == "lmp_improving_base")
            lmp_improving_base = std::max(0, std::stoi(value));
        else if (lc == "lmp_sf")
            lmp_sf = std::clamp(std::stoi(value), 0, 1);
        else if (lc == "lmp_sf_base")
            lmp_sf_base = std::clamp(std::stoi(value), 0, 12);
        else if (lc == "lmp_sf_depth")
            lmp_sf_depth = std::clamp(std::stoi(value), 1, 63);
        else if (lc == "lmp_sf_min_depth")
            lmp_sf_min_depth = std::clamp(std::stoi(value), 1, 63);
        else if (lc == "se_depth")
            se_depth = std::max(4, std::stoi(value));
        else if (lc == "se_margin_mult")
            se_margin_mult = std::max(1, std::stoi(value));
        else if (lc == "se_entry_slack")
            se_entry_slack = std::max(0, std::stoi(value));
        else if (lc == "se_double_margin")
            se_double_margin = std::max(5, std::stoi(value));
        else if (lc == "se_double_cap")
            se_double_cap = std::max(0, std::stoi(value));
        else if (lc == "se_cut_node_reduction")
            se_cut_node_reduction = std::clamp(std::stoi(value), 0, 3);
        else if (lc == "lmr_cutoff_cnt")
            lmr_cutoff_cnt = std::max(1, std::stoi(value));
        else if (lc == "lmr_cut_node")
            lmr_cut_node = std::clamp(std::stoi(value), 0, 4);
        else if (lc == "lmr_min_moves")
            lmr_min_moves = std::clamp(std::stoi(value), 1, 8);
        else if (lc == "lmr_pv_extra")
            lmr_pv_extra = std::clamp(std::stoi(value), 0, 4);
        else if (lc == "lmr_min_depth")
            lmr_min_depth = std::clamp(std::stoi(value), 1, 6);
        else if (lc == "iir_cut_depth")
            iir_cut_depth = std::clamp(std::stoi(value), 2, 20);
        else if (lc == "lmr_hist_div")
            lmr_hist_div = std::max(1024, std::stoi(value));
        else if (lc == "hist_bonus_cap")
            hist_bonus_cap = std::max(256, std::stoi(value));
        else if (lc == "hist_bonus_lin")
            hist_bonus_lin = std::clamp(std::stoi(value), 0, 1);
        else if (lc == "hist_bonus_mult")
            hist_bonus_mult = std::clamp(std::stoi(value), 0, 4000);
        else if (lc == "hist_bonus_sub")
            hist_bonus_sub = std::clamp(std::stoi(value), 0, 4000);
        else if (lc == "hist_bonus_lin_cap")
            hist_bonus_lin_cap = std::clamp(std::stoi(value), 0, 16384);
        else if (lc == "hist_bonus_tt")
            hist_bonus_tt = std::clamp(std::stoi(value), 0, 4000);
        else if (lc == "hist_prior_fl")
            hist_prior_fl = std::clamp(std::stoi(value), 0, 400);
        else if (lc == "hist_prior_refute")
            hist_prior_refute = std::clamp(std::stoi(value), 0, 400);
        else if (lc == "hist_malus_pct")
            hist_malus_pct = std::clamp(std::stoi(value), 0, 400);
        else if (lc == "hist_malus_lin")
            hist_malus_lin = std::clamp(std::stoi(value), 0, 1);
        else if (lc == "hist_malus_mult")
            hist_malus_mult = std::clamp(std::stoi(value), 0, 8000);
        else if (lc == "hist_malus_sub")
            hist_malus_sub = std::clamp(std::stoi(value), 0, 4000);
        else if (lc == "hist_malus_cap")
            hist_malus_cap = std::clamp(std::stoi(value), 0, 16384);
        else if (lc == "hist_bonus_scale")
            hist_bonus_scale = std::max(4, std::stoi(value));
        else if (lc == "asp_delta")
            asp_delta = std::max(4, std::stoi(value));
        else if (lc == "asp_depth")
            asp_depth = std::max(1, std::stoi(value));
        else if (lc == "node_tm_depth_gate")
            node_tm_depth_gate = std::max(1, std::stoi(value));
        else if (lc == "node_tm_scale_base")
            node_tm_scale_base = std::max(100, std::stoi(value));
        else if (lc == "node_tm_scale_mult")
            node_tm_scale_mult = std::max(0, std::stoi(value));
        else if (lc == "use_syzygy")
            use_syzygy = (value == "true");
        else if (lc == "nnue_file")
            nnue_file = value;
        else if (lc == "logfile" || lc == "debug log file")
            logfile = value;
        else if (lc == "syzygypath")
            syzygy_path = value;
        else
            found = false;
        return found;
    }

    const std::vector<std::pair<std::string, std::string>>& configured_uci_options() const
    {
        return uci_options;
    }

private:
    static std::string json_value_to_string(const json& value)
    {
        if (value.is_string())
            return value.get<std::string>();
        if (value.is_boolean())
            return value.get<bool>() ? "true" : "false";
        if (value.is_number_integer())
            return std::format("{}", value.get<int64_t>());
        if (value.is_number_unsigned())
            return std::format("{}", value.get<uint64_t>());
        if (value.is_number_float())
            return std::format("{}", value.get<double>());
        if (value.is_null())
            return "";
        return value.dump();
    }

    template <typename T>
    std::string concat(
        const std::string& name,
        const std::string& type,
        const T& value,
        T min = T{},
        T max = T{}) const {
        return std::format("option name {} type {} default {}", name, type, value)
            + (type == "spin" ? std::format(" min {} max {}", min, max) : "") + '\n';
    }
};


inline ConfigManager& cfgmgr = ConfigManager::instance();

} // enyo
