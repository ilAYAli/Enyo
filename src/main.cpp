#include <format>
#include <print>
#include "board.hpp"
#include "benchmark.hpp"
#include "uci.hpp"
#include "pgn.hpp"
#include "exepath.hpp"
#include "getopt.h"
#include "thread.hpp"
#include "tt.hpp"
#include "version.hpp"
#include "eventlog.hpp"
#include "nnue.hpp"
#include "nnue/enyo/enyo_nn_loader.hpp"

#include <algorithm>
#include <iostream>
#include <cstdio>
#include <cctype>
#include <filesystem>
#include <string_view>

#if defined(__GLIBC__)
#include <malloc.h>
#endif


using namespace enyo;

// ", using enyo-23.0.0-rc7 trained 22/11-26" for a native net, empty
// otherwise (Stockfish nets carry no name). The trained date is stored as
// 2026-11-22T11:58Z.
static std::string describe_native_net(const std::string & path)
{
    const auto metadata = path.empty()
        ? Network::PeekNetMetadata(NNUE::EmbeddedNetworkData(), NNUE::EmbeddedNetworkSize())
        : Network::PeekNetMetadata(path.c_str());
    if (!metadata)
        return {};
    std::string text = " using net: " + (metadata->name.empty() ? std::string{"unnamed"} : metadata->name);
    const auto & t = metadata->trained;
    if (t.size() >= 10 && t[4] == '-' && t[7] == '-')
        text += std::format(" trained {}/{}-{}", t.substr(8, 2), t.substr(5, 2), t.substr(2, 2));
    else if (!t.empty())
        text += " trained " + t;
    return text;
}

namespace {

namespace fs = std::filesystem;

std::string lowercase(std::string value)
{
    std::ranges::transform(value, value.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return value;
}

enum class RunMode {
    uci,
    search_benchmark,
    perft_benchmark,
};

constexpr std::string_view perft_benchmark_fen =
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 10";

std::string get_default_config_file_path() {
    // Precedence:
    // 1) ~/.config/enyo/settings.json — user's personal config
    // 2) <exepath>/../settings.json   — shipped next to the binary as a
    //                                   fallback so a fresh clone (replay
    //                                   harness, SPRT worker, unpacked
    //                                   release) finds a working default.
    const char * home_directory = getenv("HOME");
    if (home_directory) {
        const std::string user_config = std::string(home_directory) + "/.config/enyo/settings.json";
        if (fs::exists(user_config))
            return user_config;
    }
    const auto exe = fs::path(get_exe_path());
    if (!exe.empty()) {
        const auto next_to_binary = exe.parent_path() / "settings.json";
        if (fs::exists(next_to_binary))
            return next_to_binary.string();
    }
    return "";
}

void read_input_from_stdin(Uci& uci) {
    std::string input;
    while (std::getline(std::cin, input)) {
        if (!input.empty()) {
            uci(input);
            if (uci.quitting)
                break;
        }
    }
}

void apply_configured_uci_options(Uci & uci)
{
    const auto apply = [&](std::string_view selected_name) {
        for (const auto& [name, value] : cfgmgr.configured_uci_options()) {
            if (lowercase(name) == selected_name)
                uci(std::format("setoption name {} value {}", name, value));
        }
    };

    apply("use_syzygy");
    for (const auto& [name, value] : cfgmgr.configured_uci_options()) {
        const auto lower_name = lowercase(name);
        if (lower_name == "hash") {
            cfgmgr.setopt(name, value);
            continue;
        }
        if (lower_name != "use_syzygy" && lower_name != "syzygypath")
            uci(std::format("setoption name {} value {}", name, value));
    }
    apply("syzygypath");
}

} // anon ns

// setoption name Ponder value false
int main(int argc, char **argv)
{
#if defined(__GLIBC__)
    // Every search builds a Net whose eval cache and accumulator stack take
    // ~9 MB. glibc's default thresholds hand these out as fresh mmaps (or trim
    // them off the heap again), so each search page-faults them back in: about
    // 10% of bench NPS. Whether the dynamic threshold happened to rise used to
    // depend on the size of the net file read at startup; pin it instead.
    mallopt(M_MMAP_THRESHOLD, 32 << 20);
    mallopt(M_TRIM_THRESHOLD, 64 << 20);
#endif
    Board b{"startpos"};
    Uci uci(b);

    const char* const short_opts = "hb:d:f:n:p:t:c:l:W:B:";
    const option long_opts[] = {
        { "help",    no_argument,        nullptr, 'h' },
        { "perft",   no_argument,        nullptr, 'b' },
        { "depth",   required_argument,  nullptr, 'd' },
        { "fen",     required_argument,  nullptr, 'f' },
        { "net",     required_argument,  nullptr, 'n' },
        { "threads", required_argument,  nullptr, 't' },
        { "config",  required_argument,  nullptr, 'c' },
        { "logfile", required_argument,  nullptr, 'l' },
        { "pgn",     required_argument,  nullptr, 'p' },
        { "white",   required_argument,  nullptr, 'W' },
        { "black",   required_argument,  nullptr, 'B' },
        { nullptr,   no_argument,        nullptr, 0 }
    };

    int opt = 0;
    int depth = 0;
    std::string fen;
    std::string net_file;
    std::string pgnfile;
    bool print_help = false;
    bool perft = false;

    std::string config_file_path;
    opterr = 0;
    while ((opt = getopt_long(argc, argv, short_opts, long_opts, nullptr)) != -1) {
        switch (opt) {
            case 'h':
                print_help = true;
                break;
            case 'b':
                perft = true;
                break;
            case 'd':
                depth = std::stoi(optarg);
                break;
            case 'f':
                fen = optarg;
                break;
            case 'n':
                net_file = optarg;
                break;
            case 'p':
                pgnfile = optarg;
                break;
            case 't':
                cfgmgr.num_threads = std::stoi(optarg);
                break;
            case 'c':
                config_file_path = optarg;
                config_file_path.erase(
                    std::remove_if(std::begin(config_file_path),
                        std::end(config_file_path), ::isspace),
                        std::end(config_file_path)
                );
                break;
            case 'l':
                cfgmgr.logfile = optarg;
                break;
            case 'W':
                pgn.white_player = optarg;
                break;
            case 'B':
                pgn.black_player = optarg;
                break;
            case '?':
                if (optopt != 0) {
                    std::print(stderr, "error: option requires an argument: '-{}'\n",
                        static_cast<char>(optopt));
                } else if (optind > 0 && optind <= argc) {
                    std::print(stderr, "error: invalid option: '{}'\n",
                        argv[optind - 1]);
                } else {
                    std::print(stderr, "error: invalid command-line option\n");
                }
                std::print(stderr, "Usage: {} [options]\n", argv[0]);
                return 1;
            default:
                std::print(stderr, "error: invalid command-line option\n");
                std::print(stderr, "Usage: {} [options]\n", argv[0]);
                return 1;
        }
    }

    if (print_help) {
        std::print("Usage: {} [OPTIONS]\n", argv[0]);
        std::print("       {} bench [--depth=VALUE]\n", argv[0]);
        std::print("       {} bench perft [--depth=VALUE] [--fen=FEN]\n\n", argv[0]);
        std::print("Options:\n");
        std::print("  -h, --help            Show this help message\n");
        std::print("  -b, --perft           Run perft test\n");
        std::print("  -d, --depth=VALUE     Set search/perft depth\n");
        std::print("  -f, --fen=VALUE       Set position from FEN string\n");
        std::print("  -n, --net=VALUE       Load NNUE network file (overrides config)\n");
        std::print("  -t, --threads=VALUE   Set number of threads\n");
        std::print("  -c, --config=VALUE    Path to settings.json config file\n");
        std::print("  -l, --logfile=VALUE   Set log file path\n");
        std::print("  -p, --pgn=VALUE       Load game from PGN file\n");
        std::print("  -W, --white=VALUE     Set white player name\n");
        std::print("  -B, --black=VALUE     Set black player name\n");
        return 0;
    }

    RunMode run_mode = RunMode::uci;
    if (optind < argc) {
        if (std::string_view{argv[optind]} != "bench") {
            std::print(stderr, "error: unknown command '{}'\n", argv[optind]);
            return 1;
        }
        run_mode = RunMode::search_benchmark;
        ++optind;
        if (optind < argc && std::string_view{argv[optind]} == "perft") {
            run_mode = RunMode::perft_benchmark;
            ++optind;
        }
        if (optind < argc) {
            std::print(stderr, "error: unexpected argument '{}'\n", argv[optind]);
            return 1;
        }
    }

    if (perft && run_mode != RunMode::uci) {
        std::print(stderr, "error: --perft cannot be combined with the bench command\n");
        return 1;
    }

    if (!config_file_path.empty()) {
        if (!cfgmgr.load_config(config_file_path)) {
            std::print("error: failed to load config file: '{}'\n", config_file_path);
            return 1;
        }
    } else {
        config_file_path = get_default_config_file_path();
        if (!config_file_path.empty() && !cfgmgr.load_config(config_file_path)) {
            std::print("error: failed to load config file: '{}'\n", config_file_path);
            return 1;
        }
    }

    // After the config and --net are known, so the banner names the native net
    // that will be used. Only the header is read; the net loads lazily as before.
    const auto banner = g_version
        + describe_native_net(net_file.empty() ? cfgmgr.nnue_file : net_file);
    std::print("id {}\n", banner);
    if (!config_file_path.empty())
        std::print("Using config file: '{}'\n", config_file_path);

    eventlog::init();
    eventlog::log<eventlog::Log::info>(
        "loaded engine: {}\n", get_resolved_exe_name());
    eventlog::log<eventlog::Log::info>("id {}\n", banner);

    if (run_mode == RunMode::search_benchmark) {
        if (!fen.empty()) {
            std::print(stderr, "error: --fen is only valid with 'bench perft'\n");
            return 1;
        }

        for (const auto& [name, value] : cfgmgr.configured_uci_options()) {
            const auto lower_name = lowercase(name);
            if (lower_name != "threads"
                && lower_name != "hash"
                && lower_name != "use_syzygy"
                && lower_name != "syzygypath") {
                uci(std::format("setoption name {} value {}", name, value));
            }
        }
        if (!net_file.empty())
            uci(std::format("setoption name nnue_file value {}", net_file));
        // A bench on a fallback net would report the wrong node count.
        if (uci.eval_load_failed)
            return 1;

        cfgmgr.num_threads = 1;
        cfgmgr.hash_size = benchmark_hash_size_mb;
        cfgmgr.use_syzygy = false;
        if (!tt::ttable.set_size(benchmark_hash_size_mb)) {
            std::print(stderr, "error: failed to allocate {} MB benchmark hash\n",
                benchmark_hash_size_mb);
            return 1;
        }

        init_search();
        const int benchmark_depth = depth > 0 ? depth : default_benchmark_depth;
        const auto result = run_search_benchmark(uci, benchmark_depth);
        std::print("Benchmark depth: {}\n", benchmark_depth);
        std::print("Positions: {}\n", result.positions);
        std::print("Total time (ms): {}\n", result.elapsed.count());
        std::print("Nodes searched: {}\n", result.nodes);
        std::print("Nodes/second: {}\n", result.nodes_per_second);
        return 0;
    }

    if (run_mode == RunMode::perft_benchmark) {
        uci(std::format("position fen {}", fen.empty() ? perft_benchmark_fen : fen));
        return uci(std::format("go perft {}", depth > 0 ? depth : 5));
    }

    if (!pgnfile.empty()) {
        load_pgn(b, pgnfile);
    }

    if (!fen.empty())
        uci(std::format("position fen {}", fen));

    if (perft)
        return uci(std::format("go perft {}", depth > 0 ? depth : 1));

    uci(std::format("setoption name Threads value {}", cfgmgr.num_threads));

    apply_configured_uci_options(uci);
    if (!net_file.empty())
        uci(std::format("setoption name nnue_file value {}", net_file));

    init_search();

    read_input_from_stdin(uci);

    return 0;
}
