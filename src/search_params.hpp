#pragma once

// Search parameters exposed as UCI spin options so SPSA can tune them; the
// defaults are the values the search plays with.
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
    X(lmr_base,             730,    0,  2000) \
    X(lmr_move_count,        67,    0,   200) \
    X(lmr_cut,             4067,    0,  8000) \
    X(lmr_cut_no_tt,        928,    0,  3000) \
    X(lmr_tt_capture,      1072,    0,  3000) \
    X(lmr_cutoff,           264,    0,  1500) \
    X(lmr_cutoff_cnt,      1104,    0,  3000) \
    X(lmr_all_node,        1139,    0,  3000) \
    X(lmr_tt_move,         2182,    0,  5000) \
    X(lmr_stat_div,         430,  100,  1000) \
    X(lmr_deeper_margin,     25,    0,    96)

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
