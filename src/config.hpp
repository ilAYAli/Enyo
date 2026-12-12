#pragma once
#include "search_params.hpp"
#include <format>
#include <print>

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

#ifndef ENYO_RELEASE
#define ENYO_RELEASE 0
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
    // A numbered release must not take a GB or write a log nobody asked for.
    int hash_size           = ENYO_RELEASE ? 64 : 1024;
    // Centipawns a draw is worth less than equality to the engine (0: no
    // contempt); the lichess bot sets it per game from the rating difference.
    int root_repetition_contempt = 0;
    // Denominator of the halfmove-clock eval decay: a score is scaled by
    // (rule50_eval_scale - clock) / rule50_eval_scale, so it stands unchanged
    // at clock 0 and is roughly halved as the 50-move rule closes in. Raising
    // it weakens the decay; at 10000 it is effectively off.
    int rule50_eval_scale = 200;
    // Score swing (cp) between iterations that counts as instability for
    // the soft-time extension.
    int tm_volatility_threshold = 96;
    // Sudden death with increment: soft = time / tm_inc_time_div
    // + inc * tm_inc_frac / 100; hard = min(time / 6, soft * 3).
    int tm_inc_time_div = 22;
    int tm_inc_frac = 75;
    // Milliseconds the ported sudden-death allocation sets aside per move for
    // the time between bestmove and the clock stopping. 10 suits local
    // matches; online play loses more to network lag: on lichess the maximum
    // of 81% of the clock left too little and lost games on time.
    int move_overhead = 10;
    // Shaping of the net's output (see scale_net_output).
    int eval_psqt_weight = 127;          // /128
    int eval_positional_weight = 129;    // /128
    int eval_complexity_div = 17911;
    int eval_material_base = 78480;
    int eval_material_pawn = 542;
    // The eval grows the search's optimism by disagreement /
    // optimism_complexity_div and weighs it with (optimism_material_base +
    // material) / eval_material_base.
    int optimism_complexity_div = 476;
    int optimism_material_base = 7191;
    // Diagnostics: tt_off disables the TT.
    int tt_off = 0;
    int tt_replace_fix = 1;
    // From node_tm_depth_gate on, the soft deadline scales by
    // (node_tm_scale_base - node_tm_scale_mult * node_fraction) / 100, clamped to
    // [0.5, 1.5]: a best move that takes most of the nodes needs less time.
    int node_tm_depth_gate = 8;
    int node_tm_scale_base = 150;
    int node_tm_scale_mult = 120;
    bool use_syzygy         = true;
    std::string nnue_file     = "";  // empty = embedded default
    std::string logfile     = ENYO_RELEASE ? "" : "/tmp/enyo.log";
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
        // The others stay settable (settings.json, setoption) but unlisted, so
        // GUIs do not offer tuning and diagnostic switches to users.
        if constexpr (ENYO_RELEASE)
            return concat("Threads",       "spin", num_threads, int(1), int(64)) +
                   concat("Hash",          "spin", hash_size, int(1), int(33554432)) +
                   concat("move_overhead", "spin", move_overhead, int(0), int(5000)) +
                   concat("SyzygyPath",    "string", syzygy_path);
        std::string search_params;
        for (const auto & param : params::all)
            search_params += concat(param.name, "spin", *param.value, param.min, param.max);
        return search_params +
            concat("Threads",       "spin", num_threads, int(1), int(64)) +
            concat("Hash",          "spin", hash_size, int(1), int(33554432)) +
            concat("root_repetition_contempt", "spin", root_repetition_contempt, int(0), int(1000)) +
            concat("rule50_eval_scale", "spin", rule50_eval_scale, int(101), int(10000)) +
            concat("tm_volatility_threshold", "spin", tm_volatility_threshold, int(1), int(10000)) +
            concat("tm_inc_time_div", "spin", tm_inc_time_div, int(8), int(200)) +
            concat("tm_inc_frac", "spin", tm_inc_frac, int(0), int(100)) +
            concat("move_overhead", "spin", move_overhead, int(0), int(5000)) +
            concat("eval_psqt_weight", "spin", eval_psqt_weight, int(64), int(192)) +
            concat("eval_positional_weight", "spin", eval_positional_weight, int(64), int(192)) +
            concat("eval_complexity_div", "spin", eval_complexity_div, int(2000), int(100000)) +
            concat("eval_material_base", "spin", eval_material_base, int(10000), int(400000)) +
            concat("eval_material_pawn", "spin", eval_material_pawn, int(0), int(2000)) +
            concat("optimism_complexity_div", "spin", optimism_complexity_div, int(50), int(10000)) +
            concat("optimism_material_base", "spin", optimism_material_base, int(0), int(100000)) +
            concat("tt_replace_fix", "spin", tt_replace_fix, int(0), int(1)) +
            concat("tt_off", "spin", tt_off, int(0), int(1)) +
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
            root_repetition_contempt = std::clamp(std::stoi(value), 0, 1000);
        else if (lc == "rule50_eval_scale")
            rule50_eval_scale = std::max(101, std::stoi(value));
        else if (lc == "tm_volatility_threshold")
            tm_volatility_threshold = std::max(1, std::stoi(value));
        else if (lc == "tm_inc_time_div")
            tm_inc_time_div = std::clamp(std::stoi(value), 8, 200);
        else if (lc == "tm_inc_frac")
            tm_inc_frac = std::clamp(std::stoi(value), 0, 100);
        else if (lc == "move_overhead")
            move_overhead = std::clamp(std::stoi(value), 0, 5000);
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
        else if (lc == "optimism_complexity_div")
            optimism_complexity_div = std::clamp(std::stoi(value), 50, 10000);
        else if (lc == "optimism_material_base")
            optimism_material_base = std::clamp(std::stoi(value), 0, 100000);
        else if (lc == "tt_off")
            tt_off = std::clamp(std::stoi(value), 0, 1);
        else if (lc == "tt_replace_fix")
            tt_replace_fix = std::clamp(std::stoi(value), 0, 1);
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
        else {
            found = false;
            for (const auto & param : params::all)
                if (lc == param.name) {
                    *param.value = std::clamp(std::stoi(value), param.min, param.max);
                    found = true;
                }
        }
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
