#pragma once

#include <array>

// Search parameters. A tuning build (cmake -DENYO_TUNE=ON) exposes them as
// UCI spin options for SPSA; a release build compiles them as constants, so
// the search reads immediates instead of globals. The defaults are the
// values the search plays with; margins are in centipawns.
//
// X(name, default, min, max)
#define ENYO_SEARCH_PARAMS(X)                \
    X(qs_futility_base,     147,    0,   481) \
    X(qs_see_margin,         36,    0,   192) \
    X(razor_mult,           233,   48,   721) \
    X(rfp_mult_base,         20,    5,    48) \
    X(rfp_mult_cap,          41,   14,    96) \
    X(rfp_tt_miss,           10,    0,    29) \
    X(rfp_improving,       2684,    0,  6000) \
    X(rfp_worsening,        336,    0,  1500) \
    X(rfp_beta_weight,      660,  256,   900) \
    X(nmp_depth_mult,         6,    0,    24) \
    X(nmp_improving,         23,    0,    96) \
    X(nmp_base,             168,    0,   481) \
    X(nmp_r_base,             6,    3,    12) \
    X(nmp_r_div,              3,    1,     8) \
    X(probcut_margin,       115,   24,   288) \
    X(probcut_improving,     31,    0,    96) \
    X(probcut_tt_margin,    207,   48,   481) \
    X(fut_cap_base,         112,    0,   385) \
    X(fut_cap_mult,         117,   24,   288) \
    X(fut_cap_hist,          64,    0,   192) \
    X(see_cap_mult,          85,   24,   192) \
    X(see_cap_hist,          16,    0,    48) \
    X(hist_prune,          4060, 1000, 10000) \
    X(hist_main_mult,        69,   16,   128) \
    X(fut_mult,              54,   14,   144) \
    X(fut_above_alpha,       44,    0,   144) \
    X(fut_base,              79,    0,   240) \
    X(see_quiet_mult,        11,    2,    29) \
    X(se_margin_base,        28,   10,    72) \
    X(se_margin_ttpv,        32,    0,    96) \
    X(se_double_pv,          98,    0,   240) \
    X(se_double_quiet,       73,    0,   192) \
    X(se_triple_base,        34,    0,   144) \
    X(se_triple_pv,         135,    0,   288) \
    X(se_triple_quiet,       90,    0,   240) \
    X(lmr_ttpv,            3010,    0,  6000) \
    X(lmr_ttpv_pv,         1006,    0,  3000) \
    X(lmr_base,             1080,    0,  2000) \
    X(lmr_move_count,        67,    0,   200) \
    X(lmr_cut,             3343,    0,  8000) \
    X(lmr_cut_no_tt,        928,    0,  3000) \
    X(lmr_tt_capture,      1072,    0,  3000) \
    X(lmr_cutoff,           264,    0,  1500) \
    X(lmr_cutoff_cnt,      1104,    0,  3000) \
    X(lmr_all_node,        1139,    0,  3000) \
    X(lmr_tt_move,         2182,    0,  5000) \
    X(lmr_quiet_stat,        32,    0,   200) \
    X(lmr_capture_stat,      64,    0,   200) \
    X(lmr_check,            550,    0,  2500) \
    X(lmr_deeper_margin,     25,    0,    96) \
    X(hist_bonus_mult,      133,   40,   300) \
    X(hist_bonus_base,       81,    0,   300) \
    X(hist_bonus_max,      1487,  500,  3000) \
    X(hist_bonus_tt,        364,    0,  1000) \
    X(hist_bonus_stat_div,    28,    8,   100) \
    X(hist_malus_mult,      968,  300,  2000) \
    X(hist_malus_base,      235,    0,   800) \
    X(hist_malus_max,      2244,  800,  5000) \
    X(hist_quiet_bonus,     899,  400,  1600) \
    X(hist_quiet_malus,    1159,  500,  2000) \
    X(hist_malus_even,      512,    0,  1024) \
    X(hist_malus_effort,    320,    0,  1024) \
    X(hist_malus_top,      1280,  512,  3000) \
    X(hist_capt_bonus,     1427,  500,  2500) \
    X(hist_prior_malus,     713,  200,  1500) \
    X(hist_capt_malus,     1489,  500,  2500) \
    X(hist_low_ply,         712,  200,  1500) \
    X(hist_cont,            750,  300,  1500) \
    X(hist_pawn_bonus,     1104,  400,  2000) \
    X(hist_pawn_malus,      459,  100,  1200) \
    X(tt_cut_bonus_mult,    112,    0,   300) \
    X(tt_cut_bonus_max,     695,    0,  2000) \
    X(tt_cut_malus,        2210,    0,  5000) \
    X(eval_diff_main,        23,    0,    80) \
    X(eval_diff_pawn,        27,    0,    80) \
    X(prior_base,           241, -300,   800) \
    X(prior_depth,           59,    0,   200) \
    X(prior_depth_cap,      420,    0,  1200) \
    X(prior_late,           186,    0,   500) \
    X(prior_cont,           263,   50,   800) \
    X(prior_main,           215,   50,   800) \
    X(prior_pawn,           324,   50,  1000) \
    X(prior_capt,           892,    0,  2500) \
    X(ttmh_good,            918,    0,  2500) \
    X(ttmh_bad,             747,    0,  2500) \
    X(research_cont,       1334,    0,  4000) \
    X(lmr_delta,            590,  200,  1500) \
    X(lmr_not_improving,    197,    0,   500) \
    X(lmr_offset,           982,    0,  2500) \
    X(lmr_ttpv_base,        929,    0,  2500) \
    X(lmr_ttpv_alpha,       885,    0,  2500) \
    X(lmr_ttpv_depth,       816,    0,  2500) \
    X(lmr_ttpv_cut,         940,    0,  2500) \
    X(lmr_corr_div,       27278, 8000, 80000) \
    X(stat_capt_value,     1816,  500,  4000) \
    X(stat_main,           2252,  800,  4000) \
    X(stat_cont0,          1126,  400,  2500) \
    X(stat_cont1,          1093,  400,  2500) \
    X(lmr_eval_gap,          25,    0,    80) \
    X(lmr_all_node_scale,   276,    0,   800) \
    X(lmr_no_tt_research,  1127,    0,  3000) \
    X(ttmh_multicut_base,   421,    0,  1500) \
    X(ttmh_multicut_depth,   110,    0,   400) \
    X(se_corr_bonus,        368,    0,  1000) \
    X(se_triple_ttpv,        39,    0,   150) \
    X(hindsight_margin,      80,    0,   300) \
    X(corr_pawn,          13713, 5000, 30000) \
    X(corr_minor,          9816, 3000, 25000) \
    X(corr_non_pawn,      12508, 3000, 25000) \
    X(corr_cont,           8339, 2000, 20000) \
    X(corr_bonus_best,       25,    5,    80) \
    X(corr_bonus_none,       37,    5,   100) \
    X(corr_update,          966,  400,  2000) \
    X(optimism_mult,         55,   10,   150) \
    X(optimism_div,          41,   10,   150)

namespace enyo::params {

#if ENYO_TUNE
#define ENYO_PARAM_VARIABLE(name, def, lo, hi) inline int name = def;
#else
#define ENYO_PARAM_VARIABLE(name, def, lo, hi) inline constexpr int name = def;
#endif
ENYO_SEARCH_PARAMS(ENYO_PARAM_VARIABLE)
#undef ENYO_PARAM_VARIABLE

struct Param {
    const char * name;
    int * value;
    int min;
    int max;
};

#if ENYO_TUNE
inline const Param all[] = {
#define ENYO_PARAM_ENTRY(name, def, lo, hi) {#name, &name, lo, hi},
    ENYO_SEARCH_PARAMS(ENYO_PARAM_ENTRY)
#undef ENYO_PARAM_ENTRY
};
#else
inline constexpr std::array<Param, 0> all {};
#endif

} // namespace enyo::params
