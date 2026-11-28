#pragma once

// Search parameters exposed as UCI spin options so SPSA can tune them; the
// defaults are the values the search plays with.
//
// X(name, default, min, max)
#define ENYO_SEARCH_PARAMS(X)                \
    X(qs_futility_base,     306,    0,  1000) \
    X(qs_see_margin,         74,    0,   400) \
    X(razor_mult,           482,  100,  1500) \
    X(rfp_mult_base,         41,   10,   100) \
    X(rfp_mult_cap,          85,   30,   200) \
    X(rfp_tt_miss,           20,    0,    60) \
    X(rfp_improving,       2684,    0,  6000) \
    X(rfp_worsening,        335,    0,  1500) \
    X(rfp_beta_weight,      661,  256,   900) \
    X(nmp_depth_mult,        13,    0,    50) \
    X(nmp_improving,         47,    0,   200) \
    X(nmp_base,             349,    0,  1000) \
    X(nmp_r_base,             6,    3,    12) \
    X(nmp_r_div,              3,    1,     8) \
    X(probcut_margin,       241,   50,   600) \
    X(probcut_improving,     64,    0,   200) \
    X(probcut_tt_margin,    428,  100,  1000) \
    X(fut_cap_base,         234,    0,   800) \
    X(fut_cap_mult,         247,   50,   600) \
    X(fut_cap_hist,         134,    0,   400) \
    X(see_cap_mult,         177,   50,   400) \
    X(see_cap_hist,          34,    0,   100) \
    X(hist_prune,          4051, 1000, 10000) \
    X(hist_main_mult,        69,   16,   128) \
    X(fut_mult,             112,   30,   300) \
    X(fut_above_alpha,       90,    0,   300) \
    X(fut_base,             165,    0,   500) \
    X(see_quiet_mult,        23,    5,    60) \
    X(se_margin_base,        58,   20,   150) \
    X(se_margin_ttpv,        66,    0,   200) \
    X(se_double_pv,         204,    0,   500) \
    X(se_double_quiet,      152,    0,   400) \
    X(se_triple_base,        70,    0,   300) \
    X(se_triple_pv,         279,    0,   600) \
    X(se_triple_quiet,      188,    0,   500) \
    X(lmr_ttpv,            3023,    0,  6000) \
    X(lmr_ttpv_pv,         1004,    0,  3000) \
    X(lmr_base,             730,    0,  2000) \
    X(lmr_move_count,        68,    0,   200) \
    X(lmr_cut,             4117,    0,  8000) \
    X(lmr_cut_no_tt,        933,    0,  3000) \
    X(lmr_tt_capture,      1079,    0,  3000) \
    X(lmr_cutoff,           264,    0,  1500) \
    X(lmr_cutoff_cnt,      1095,    0,  3000) \
    X(lmr_all_node,        1138,    0,  3000) \
    X(lmr_tt_move,         2179,    0,  5000) \
    X(lmr_stat_div,         430,  100,  1000) \
    X(lmr_deeper_margin,     53,    0,   200)

namespace enyo::params {

#define ENYO_PARAM_VARIABLE(name, def, lo, hi) inline int name = def;
ENYO_SEARCH_PARAMS(ENYO_PARAM_VARIABLE)
#undef ENYO_PARAM_VARIABLE

struct Param {
    const char * name;
    int * value;
    int min;
    int max;
};

inline const Param all[] = {
#define ENYO_PARAM_ENTRY(name, def, lo, hi) {#name, &name, lo, hi},
    ENYO_SEARCH_PARAMS(ENYO_PARAM_ENTRY)
#undef ENYO_PARAM_ENTRY
};

} // namespace enyo::params
