// cppcheck-suppress knownConditionTrueFalse

#include <format>
#include <print>
#include <gtest/gtest.h>
#include <map>

#include "types.hpp"
#include "board.hpp"
#include "movegen.hpp"
#include "movegen_helper.hpp"
#include "uci.hpp"
#include "perft.hpp"
#include "zobrist.hpp"
#include "nnue.hpp"
#include "nnue/model.hpp"
#include "nnue/full_threats.hpp"
#include "nnue/enyo/enyo_halfka.hpp"
#include "nnue/enyo/enyo_nn_loader.hpp"
#include "nnue/halfka_v2_hm.hpp"
#include "probe.hpp"
#include "search.hpp"
#include "thread.hpp"
#include "tt.hpp"
#include "pgn.hpp"

#include <algorithm>
#include <chrono>
#include <array>
#include <bit>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <optional>
#include <random>
#include <ranges>
#include <tuple>
#include <vector>
#include <sstream>

using namespace enyo;
using namespace nlohmann;

TEST(nnue, full_threats_match_the_pawn_contract) {
    Board board{"4k3/8/8/4p3/4P3/8/8/4K3 w - - 0 1"};
    const auto features = nnue::full_threats::get_active_features(board);

    EXPECT_EQ(nnue::full_threats::dimensions, 59'808);
    EXPECT_EQ(features[white].size, 0);
    EXPECT_EQ(features[black].size, 0);
}

template <Color Us>
bool full_threat_delta_matches_refresh(Board board, Move move) {
    using namespace nnue;
    using namespace nnue::full_threats;

    const auto before = get_active_features(board);

    enyo::PieceType captured = move.dst_piece();
    square_t captured_square = move.dst_sq();
    if (move.flags() == Move::Flags::enpassant) {
        captured = pawn;
        captured_square = static_cast<square_t>(move.dst_sq() + (Us == white ? -8 : 8));
    }
    apply_move<Us, true, false>(board, move, nullptr);

    std::array<IncrementalDelta, 2> deltas;
    update_active_features_incrementally(
        board, move, captured, captured_square, {&deltas[white], &deltas[black]});
    const auto expected = get_active_features(board);
    // The accumulator only needs before - removed + added == after, counting
    // each feature; a pair removed and re-added may stay in both lists.
    for (int side = white; side <= black; ++side) {
        const auto & delta = deltas[side];
        std::map<FeatureIndex, int> count;
        for (size_t i = 0; i < before[side].size; ++i)
            ++count[before[side].values[i]];
        for (size_t i = 0; i < delta.removed_size; ++i)
            --count[delta.removed[i]];
        for (size_t i = 0; i < delta.added_size; ++i)
            ++count[delta.added[i]];
        for (size_t i = 0; i < expected[side].size; ++i)
            --count[expected[side].values[i]];
        for (const auto & [index, n] : count)
            if (n != 0)
                return false;
    }
    return true;
}

TEST(nnue, full_threat_incremental_delta_matches_refresh) {
    {
        Board board{"startpos"};
        EXPECT_TRUE(full_threat_delta_matches_refresh<white>(
            board, resolve_move<white>(board, pawn, e2, e4)));
    }
    {
        Board board{"rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"};
        EXPECT_TRUE(full_threat_delta_matches_refresh<white>(
            board, resolve_move<white>(board, pawn, e4, d5)));
    }
    {
        Board board{"rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3"};
        Move ep{};
        for (const auto move : generate_legal_moves<white>(board))
            if (move.flags() == Move::Flags::enpassant)
                ep = move;
        ASSERT_TRUE(ep);
        EXPECT_TRUE(full_threat_delta_matches_refresh<white>(board, ep));
    }
    {
        Board board{"1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1"};
        Move promotion{};
        for (const auto move : generate_legal_moves<white>(board)) {
            if (move.flags() == Move::Flags::promote && move.dst_sq() == b8
                && move.promo_piece() == queen)
                promotion = move;
        }
        ASSERT_TRUE(promotion);
        EXPECT_TRUE(full_threat_delta_matches_refresh<white>(board, promotion));
    }
    {
        Board board{"r3k2r/pppqppbp/2np1np1/8/8/2NP1NP1/PPPQPPBP/R3K2R w KQkq - 0 1"};
        Move castle{};
        for (const auto move : generate_legal_moves<white>(board)) {
            if (move.flags() == Move::Flags::castle && move.dst_sq() < move.src_sq())
                castle = move;
        }
        ASSERT_TRUE(castle);
        EXPECT_TRUE(full_threat_delta_matches_refresh<white>(board, castle));
    }
}

std::string get_default_config_file_path() {
    const char * home_directory = getenv("HOME");
    if (home_directory) {
        const std::string default_config_path = std::string(home_directory) + "/.config/enyo/settings json";
        if (fs::exists(default_config_path))
            return default_config_path;
    }
    return "";
}

bool load_config() {
    auto config_file_path = get_default_config_file_path();
    if (cfgmgr.load_config(config_file_path)) {
        std::print("Using config file: '{}'\n", config_file_path);
        return true;
    }
    return false;
}

TEST(tt, packed_entry_round_trips_search_fields)
{
    Move promotion {a7, white, pawn, a8};
    promotion.set_flags(Move::Flags::promote);
    promotion.set_promo_piece(queen);

    struct EntryCase {
        Move move;
        Value value;
        tt::type flag;
        int depth;
        uint8_t age;
    };

    const std::array cases {
        EntryCase {Move {}, Value::draw, tt::ExactBound, -5, 0},
        EntryCase {promotion, static_cast<Value>(-1234), tt::LowerBound, 0, 90},
        // age is 7 bits since the wasPv bit widened the flag field
        EntryCase {promotion, Value::none, tt::UpperBound, MAX_PLY - 1, 127},
    };

    EXPECT_EQ(sizeof(tt::SMPentry), 16U);
    for (const auto & expected : cases) {
        const auto data = tt::pack_entry(
            expected.move,
            expected.value,
            expected.flag,
            expected.depth,
            expected.age);
        const auto actual = tt::unpack_entry(data);

        EXPECT_EQ(actual.move, expected.move);
        EXPECT_EQ(actual.value, expected.value);
        EXPECT_EQ(actual.flag, expected.flag);
        EXPECT_EQ(actual.depth, expected.depth);
        EXPECT_EQ(tt::unpack_age(data), expected.age);
    }
}

TEST(tt, hash_size_matches_allocated_entry_capacity)
{
    constexpr size_t bytes_per_megabyte = 1024ULL * 1024ULL;
    const auto & table = tt::ttable;

    EXPECT_EQ(
        table.buckets * sizeof(tt::SMPentry),
        static_cast<size_t>(table.size_mb()) * bytes_per_megabyte);
}

TEST(tt, packed_table_preserves_replacement_contract)
{
    auto & table = tt::ttable;
    table.clear();
    table.prepare();

    Move original {e2, white, pawn, e4};
    const uint64_t key = 0x123456789ABCDEF0ULL;
    table.store(key, original, static_cast<Value>(321), tt::LowerBound, MAX_PLY - 1);

    auto hit = table.probe(key);
    ASSERT_TRUE(hit.has_value());
    EXPECT_EQ(hit->move, original);
    EXPECT_EQ(hit->value, static_cast<Value>(321));
    EXPECT_EQ(hit->flag, tt::LowerBound);
    EXPECT_EQ(hit->depth, MAX_PLY - 1);

    Move shallower {d2, white, pawn, d4};
    table.store(key, shallower, static_cast<Value>(123), tt::UpperBound, -5);
    hit = table.probe(key);
    ASSERT_TRUE(hit.has_value());
    EXPECT_EQ(hit->move, original);
    EXPECT_EQ(hit->depth, MAX_PLY - 1);

    table.store(key, shallower, static_cast<Value>(-456), tt::ExactBound, -5);
    hit = table.probe(key);
    ASSERT_TRUE(hit.has_value());
    EXPECT_EQ(hit->move, shallower);
    EXPECT_EQ(hit->value, static_cast<Value>(-456));
    EXPECT_EQ(hit->flag, tt::ExactBound);
    EXPECT_EQ(hit->depth, -5);
}

bool init_test_syzygy(int min_pieces)
{
    std::vector<std::string> candidates;
    if (const char * env_path = std::getenv("ENYO_TEST_SYZYGY_PATH"); env_path && *env_path)
        candidates.emplace_back(env_path);
    if (!cfgmgr.syzygy_path.empty())
        candidates.push_back(cfgmgr.syzygy_path);
    candidates.emplace_back("~/assets/tablebases");

    for (const auto & path : candidates) {
        if (syzygy::init(path) && static_cast<int>(syzygy::largest()) >= min_pieces)
            return true;
    }
    return false;
}

// A partial 6-man set passes init_test_syzygy(6) while lacking most tables. A
// tablebase test only means something if its position and every reply within
// the tables' piece count can be probed.
bool tables_cover(Board b)
{
    if (syzygy::WDL_probe(b) == syzygy::Status::Error)
        return false;
    const auto moves = b.side == white ? generate_legal_moves<white>(b) : generate_legal_moves<black>(b);
    for (const auto move : moves) {
        Board child{b};
        if (b.side == white)
            apply_move<white>(child, move);
        else
            apply_move<black>(child, move);
        if (count_bits(child.color_bb[white] | child.color_bb[black]) <= static_cast<int>(syzygy::largest())
            && syzygy::WDL_probe(child) == syzygy::Status::Error)
            return false;
    }
    return true;
}

fs::path expand_test_path(std::string path)
{
    if (path.starts_with("~/")) {
        if (const char * home = std::getenv("HOME"); home && *home)
            return fs::path(home) / path.substr(2);
    }
    return path;
}

fs::path find_test_tablebase_file(std::string_view filename)
{
    std::vector<std::string> candidates;
    if (const char * env_path = std::getenv("ENYO_TEST_SYZYGY_PATH"); env_path && *env_path)
        candidates.emplace_back(env_path);
    if (!cfgmgr.syzygy_path.empty())
        candidates.push_back(cfgmgr.syzygy_path);
    candidates.emplace_back("~/assets/tablebases");

    for (const auto & path : candidates) {
        const auto root = expand_test_path(path);
        std::error_code ec;
        if (!fs::exists(root, ec) || ec)
            continue;
        for (fs::recursive_directory_iterator it(root, fs::directory_options::skip_permission_denied, ec), end;
             !ec && it != end;
             it.increment(ec)) {
            if (it->path().filename().string() == filename)
                return it->path();
        }
    }
    return {};
}

bool link_wdl_table_files(const fs::path & source_dir, const fs::path & target_dir)
{
    std::error_code ec;
    for (fs::directory_iterator it(source_dir, fs::directory_options::skip_permission_denied, ec), end;
         !ec && it != end;
         it.increment(ec)) {
        if (it->path().extension() != ".rtbw")
            continue;

        const auto target = target_dir / it->path().filename();
        if (fs::exists(target, ec)) {
            ec.clear();
            continue;
        }
        fs::create_symlink(it->path(), target, ec);
        if (ec)
            return false;
    }
    return !ec;
}

std::optional<uint64_t> uci_nodes_at_depth(std::string_view output, int depth)
{
    const auto needle = std::format("info depth {} score ", depth);
    const auto line_begin = output.find(needle);
    if (line_begin == std::string_view::npos)
        return std::nullopt;

    const auto line_end = output.find('\n', line_begin);
    const auto line_limit = line_end == std::string_view::npos ? output.size() : line_end;
    const auto nodes_pos = output.find(" nodes ", line_begin);
    if (nodes_pos == std::string_view::npos
        || nodes_pos >= line_limit)
        return std::nullopt;

    const auto nodes_begin = nodes_pos + std::string_view(" nodes ").size();
    auto nodes_end = output.find(' ', nodes_begin);
    if (nodes_end == std::string_view::npos || nodes_end > line_limit)
        nodes_end = line_limit;
    if (nodes_begin >= nodes_end)
        return std::nullopt;

    return static_cast<uint64_t>(std::stoull(
        std::string(output.substr(nodes_begin, nodes_end - nodes_begin))));
}

template <Color Us>
void expect_tactical_moves_match_filtered_legal_moves(std::string_view fen)
{
    Board all_board(fen);
    Board tactical_board(fen);
    Movelist all_moves;
    Movelist tactical_moves;
    Movelist expected;
    generate_legal_moves<Us>(all_board, all_moves);
    generate_legal_tactical_moves<Us>(tactical_board, tactical_moves);

    for (const auto move : all_moves) {
        if (move.dst_piece() || (move.flags() & Move::Flags::promote))
            expected.emplace(move);
    }

    ASSERT_EQ(expected.size(), tactical_moves.size()) << fen;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(expected[i], tactical_moves[i])
            << "fen=" << fen << " index=" << i;
    }
}

TEST(movegen, tactical_moves_match_filtered_legal_moves) {
    expect_tactical_moves_match_filtered_legal_moves<white>(
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
    expect_tactical_moves_match_filtered_legal_moves<black>(
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1");
    expect_tactical_moves_match_filtered_legal_moves<white>(
        "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1");
    expect_tactical_moves_match_filtered_legal_moves<white>(
        "4k2r/6P1/8/8/8/8/8/4K3 w - - 0 1");
    expect_tactical_moves_match_filtered_legal_moves<white>(
        "4r1k1/8/8/8/8/8/4R3/4K3 w - - 0 1");
    expect_tactical_moves_match_filtered_legal_moves<white>(
        "6k1/8/8/8/8/8/4r3/4K3 w - - 0 1");
}
TEST(hash, recompute_matches_initial_position) {
    Board b{"startpos"};
    EXPECT_EQ(b.hash, zobrist::generate_hash(b));
}

TEST(config, loads_only_uci_options)
{
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto path = fs::temp_directory_path() / std::format("enyo_config_{}.json", stamp);
    {
        std::ofstream out(path);
        out << R"({"uci_options":{"Threads":4,"Hash":128,"use_syzygy":false}})";
    }

    ConfigManager config;
    ASSERT_TRUE(config.load_config(path.string()));
    const auto & options = config.configured_uci_options();
    const auto value_of = [&](std::string_view name) -> std::optional<std::string> {
        const auto it = std::ranges::find_if(options, [&](const auto & option) {
            return option.first == name;
        });
        return it == options.end()
            ? std::nullopt
            : std::optional<std::string>{it->second};
    };

    EXPECT_EQ(value_of("Threads"), "4");
    EXPECT_EQ(value_of("Hash"), "128");
    EXPECT_EQ(value_of("use_syzygy"), "false");
    EXPECT_EQ(config.num_threads, 1);
    EXPECT_EQ(config.hash_size, 1024);
    fs::remove(path);
}

TEST(config, rejects_legacy_and_unknown_configuration)
{
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto path = fs::temp_directory_path() / std::format("enyo_legacy_config_{}.json", stamp);
    {
        std::ofstream out(path);
        out << R"({"constants":{"threads":4},"toggles":{"use_lmr":true}})";
    }

    ConfigManager config;
    testing::internal::CaptureStderr();
    EXPECT_FALSE(config.load_config(path.string()));
    const auto error = testing::internal::GetCapturedStderr();
    EXPECT_NE(error.find("must contain only an object named 'uci_options'"), std::string::npos);
    EXPECT_FALSE(config.setopt("use_tt", "false"));
    EXPECT_FALSE(config.setopt("use_lmr", "false"));
    EXPECT_FALSE(config.setopt("use_nnue", "false"));

    {
        std::ofstream out(path, std::ios::trunc);
        out << R"({"uci_options":{"not_an_option":1}})";
    }
    testing::internal::CaptureStderr();
    EXPECT_FALSE(config.load_config(path.string()));
    const auto unknown_error = testing::internal::GetCapturedStderr();
    EXPECT_NE(unknown_error.find("unknown UCI option 'not_an_option'"), std::string::npos);
    fs::remove(path);
}

TEST(hash, apply_revert_restores_hash) {
    Board b{"startpos"};
    const auto initial_hash = b.hash;

    auto move = resolve_move<white>(b, pawn, e2, e4);
    apply_move<white>(b, move);
    const auto applied_recomputed = zobrist::generate_hash(b);
    EXPECT_EQ(b.hash, applied_recomputed) << std::format("after apply fen={} inc={:016X} rec={:016X}", b.fen(), b.hash, applied_recomputed);

    revert_move<white>(b);
    const auto reverted_recomputed = zobrist::generate_hash(b);
    EXPECT_EQ(b.hash, reverted_recomputed) << std::format("after revert fen={} inc={:016X} rec={:016X}", b.fen(), b.hash, reverted_recomputed);
    EXPECT_EQ(b.hash, initial_hash) << std::format("initial={:016X} reverted={:016X}", initial_hash, b.hash);
}

TEST(hash, enpassant_double_push_matches_recompute) {
    Board b{"8/8/8/8/3p1p2/8/4P3/4K2k w - - 0 1"};
    auto move = resolve_move<white>(b, pawn, e2, e4);
    apply_move<white>(b, move);

    ASSERT_NE(0, b.gamestate.enpassant_square);
    const auto recomputed = zobrist::generate_hash(b);
    EXPECT_EQ(b.hash, recomputed) << std::format("fen={} inc={:016X} rec={:016X} ep={}", b.fen(), b.hash, recomputed, sq2str(b.gamestate.enpassant_square));
}

TEST(hash, compare_single_push_vs_double_push_delta) {
    Board single{"8/8/8/8/3p1p2/8/4P3/4K2k w - - 0 1"};
    Board dbl{single};

    auto e2e3 = resolve_move<white>(single, pawn, e2, e3);
    auto e2e4 = resolve_move<white>(dbl, pawn, e2, e4);
    apply_move<white>(single, e2e3);
    apply_move<white>(dbl, e2e4);

    const auto single_recomputed = zobrist::generate_hash(single);
    const auto double_recomputed = zobrist::generate_hash(dbl);

    EXPECT_EQ(single.hash, single_recomputed);
    EXPECT_EQ(double_recomputed ^ single_recomputed, dbl.hash ^ single.hash)
        << std::format("single={:016X}/{:016X} double={:016X}/{:016X}", single.hash, single_recomputed, dbl.hash, double_recomputed);
}

TEST(hash, castling_rights_mask_hash_matches_recompute) {
    Board b{"r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"};
    EXPECT_EQ(b.hash, zobrist::generate_hash(b));

    auto move = resolve_move<white>(b, rook, h1, h2);
    apply_move<white>(b, move);
    EXPECT_EQ(b.hash, zobrist::generate_hash(b));

    revert_move<white>(b);
    EXPECT_EQ(b.hash, zobrist::generate_hash(b));
}

TEST(fen, round_trips_fullmove_counter) {
    Board b{"1r3rk1/p1q1pp1p/1np1b1p1/2Q5/8/1PNB1P2/P1P3PP/2KR3R b - - 0 17"};

    EXPECT_EQ(b.fen(), "1r3rk1/p1q1pp1p/1np1b1p1/2Q5/8/1PNB1P2/P1P3PP/2KR3R b - - 0 17");
}

// From a black-to-move FEN, black's first move completes a full move.
TEST(fen, fullmove_counter_advances_correctly_from_black_to_move_start) {
    // White-to-move baseline: counter ticks after each black move (even ply).
    {
        Board b{"4k3/8/8/8/8/8/8/4K3 w - - 0 5"};
        EXPECT_EQ(b.fen(), "4k3/8/8/8/8/8/8/4K3 w - - 0 5");
        apply_move<white>(b, resolve_move<white>(b, king, e1, e2));
        EXPECT_EQ(b.fen(), "4k3/8/8/8/8/8/4K3/8 b - - 1 5");  // white moved; still move 5
        apply_move<black>(b, resolve_move<black>(b, king, e8, e7));
        EXPECT_EQ(b.fen(), "8/4k3/8/8/8/8/4K3/8 w - - 2 6");  // black completed move 5; now 6
    }
    // Black-to-move start: counter must tick after black's first move.
    {
        Board b{"4k3/8/8/8/8/8/8/4K3 b - - 0 5"};
        EXPECT_EQ(b.fen(), "4k3/8/8/8/8/8/8/4K3 b - - 0 5");
        apply_move<black>(b, resolve_move<black>(b, king, e8, e7));
        EXPECT_EQ(b.fen(), "8/4k3/8/8/8/8/8/4K3 w - - 1 6");  // black completed move 5; now 6
        apply_move<white>(b, resolve_move<white>(b, king, e1, e2));
        EXPECT_EQ(b.fen(), "8/4k3/8/8/8/8/4K3/8 b - - 2 6");  // white moved; still 6
        apply_move<black>(b, resolve_move<black>(b, king, e7, e8));
        EXPECT_EQ(b.fen(), "4k3/8/8/8/8/8/4K3/8 w - - 3 7");  // black completed move 6; now 7
    }
}

// A zeroing move must clear the FEN-parsed clock base too: Syzygy reads the
// sum and refused probes with a stale base.
TEST(fen, halfmove_clock_resets_to_zero_with_nonzero_fen_base) {
    struct Case {
        const char * fen;
        square_t     src;
        square_t     dst;
        PieceType    src_piece;
        PieceType    promo;       // no_piece_type for non-promotion
        const char * post_fen;
        const char * label;
    };
    const Case cases[] = {
        {"4k3/8/8/8/8/8/4P3/4K3 w - - 7 12", e2, e4, pawn, no_piece_type,
         "4k3/8/8/8/4P3/8/8/4K3 b - - 0 12", "pawn double-push"},
        {"4k3/8/8/3p4/4P3/8/8/4K3 w - - 7 12", e4, d5, pawn, no_piece_type,
         "4k3/8/8/3P4/8/8/8/4K3 b - - 0 12", "pawn capture"},
        {"4k3/8/8/3pP3/8/8/8/4K3 w - d6 7 12", e5, d6, pawn, no_piece_type,
         "4k3/8/3P4/8/8/8/8/4K3 b - - 0 12", "en-passant"},
        {"4k3/P7/8/8/8/8/8/4K3 w - - 7 12", a7, a8, pawn, queen,
         "Q3k3/8/8/8/8/8/8/4K3 b - - 0 12", "promotion without capture"},
    };
    for (const auto & c : cases) {
        Board b{c.fen};
        auto m = resolve_move<white>(b, c.src_piece, c.src, c.dst);
        if (c.promo != no_piece_type)
            m.set_promo_piece(c.promo);
        apply_move<white>(b, m);
        EXPECT_EQ(b.fen(), c.post_fen) << c.label;
    }

    // Counter-check: castle and quiet king moves must still carry the
    // FEN base forward, incrementing rather than resetting.
    {
        Board b{"r3k2r/pppq1ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPPQ1PPP/R3K2R w KQkq - 7 12"};
        apply_move<white>(b, resolve_move<white>(b, king, e1, g1));
        EXPECT_EQ(b.fen(), "r3k2r/pppq1ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPPQ1PPP/R4RK1 b kq - 8 12");
    }
    {
        Board b{"4k3/8/8/8/8/5N2/8/4K3 w - - 7 12"};
        apply_move<white>(b, resolve_move<white>(b, knight, f3, e5));
        EXPECT_EQ(b.fen(), "4k3/8/8/4N3/8/8/8/4K3 b - - 8 12");
    }
}

TEST(pgn, uci_to_algebra_formats_check_without_mutating_board) {
    Board b{"4k3/8/8/8/8/8/8/3R3K w - - 0 1"};
    const auto before = b.fen();

    auto move = uci_to_move(b, "d1d8");
    ASSERT_TRUE(move.has_value());
    EXPECT_EQ("Rd8+", move_to_algebra(b, *move));
    EXPECT_EQ("Rd8+", uci_to_algebra(b, "d1d8"));
    EXPECT_EQ(before, b.fen());
}

TEST(movegen, lichess_fjmp5yck_endgame_sequence_preserves_position) {
    Board b{"1r6/2K5/R6p/1P5P/3b2k1/8/8/8 w - - 0 118"};
    const auto initial_hash = b.hash;
    const auto initial_fen = b.fen();

    apply_move<white>(b, resolve_move<white>(b, king, c7, b8));
    EXPECT_EQ(b.fen(), "1K6/8/R6p/1P5P/3b2k1/8/8/8 b - - 0 118");

    apply_move<black>(b, resolve_move<black>(b, king, g4, h5));
    EXPECT_EQ(b.fen(), "1K6/8/R6p/1P5k/3b4/8/8/8 w - - 0 119");

    apply_move<white>(b, resolve_move<white>(b, rook, a6, d6));
    EXPECT_EQ(b.fen(), "1K6/8/3R3p/1P5k/3b4/8/8/8 b - - 1 119");

    apply_move<black>(b, resolve_move<black>(b, bishop, d4, e3));
    EXPECT_EQ(b.fen(), "1K6/8/3R3p/1P5k/8/4b3/8/8 w - - 2 120");

    apply_move<white>(b, resolve_move<white>(b, rook, d6, d5));
    EXPECT_EQ(b.fen(), "1K6/8/7p/1P1R3k/8/4b3/8/8 b - - 3 120");

    apply_move<black>(b, resolve_move<black>(b, king, h5, g4));
    EXPECT_EQ(b.fen(), "1K6/8/7p/1P1R4/6k1/4b3/8/8 w - - 4 121");

    revert_move<black>(b);
    revert_move<white>(b);
    revert_move<black>(b);
    revert_move<white>(b);
    revert_move<black>(b);
    revert_move<white>(b);

    EXPECT_EQ(b.fen(), initial_fen);
    EXPECT_EQ(b.hash, initial_hash);
}

TEST(movegen, castle_updates_rights_and_hash_white_kingside) {
    Board b{"r3k2r/pppq1ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPPQ1PPP/R3K2R w KQkq - 0 1"};
    const auto before_hash = b.hash;
    const auto before_fen = b.fen();

    apply_move<white>(b, resolve_move<white>(b, king, e1, g1));
    EXPECT_FALSE(b.gamestate.can_castle(CastlingRights::white_oo));
    EXPECT_FALSE(b.gamestate.can_castle(CastlingRights::white_ooo));
    EXPECT_TRUE(b.gamestate.can_castle(CastlingRights::black_oo));
    EXPECT_TRUE(b.gamestate.can_castle(CastlingRights::black_ooo));
    EXPECT_EQ(b.hash, zobrist::generate_hash(b));

    revert_move<white>(b);
    EXPECT_EQ(b.hash, before_hash);
    EXPECT_EQ(b.fen(), before_fen);
}

TEST(movegen, castle_updates_rights_and_hash_white_queenside) {
    Board b{"r3k2r/pppq1ppp/2np1n2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w KQkq - 0 1"};
    const auto before_hash = b.hash;
    const auto before_fen = b.fen();

    apply_move<white>(b, resolve_move<white>(b, king, e1, c1));
    EXPECT_FALSE(b.gamestate.can_castle(CastlingRights::white_oo));
    EXPECT_FALSE(b.gamestate.can_castle(CastlingRights::white_ooo));
    EXPECT_TRUE(b.gamestate.can_castle(CastlingRights::black_oo));
    EXPECT_TRUE(b.gamestate.can_castle(CastlingRights::black_ooo));
    EXPECT_EQ(b.hash, zobrist::generate_hash(b));

    revert_move<white>(b);
    EXPECT_EQ(b.hash, before_hash);
    EXPECT_EQ(b.fen(), before_fen);
}

TEST(movegen, castle_updates_rights_and_hash_black_kingside) {
    Board b{"r3k2r/pppq1ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPPQ1PPP/R3K2R b KQkq - 0 1"};
    const auto before_hash = b.hash;
    const auto before_fen = b.fen();

    apply_move<black>(b, resolve_move<black>(b, king, e8, g8));
    EXPECT_FALSE(b.gamestate.can_castle(CastlingRights::black_oo));
    EXPECT_FALSE(b.gamestate.can_castle(CastlingRights::black_ooo));
    EXPECT_TRUE(b.gamestate.can_castle(CastlingRights::white_oo));
    EXPECT_TRUE(b.gamestate.can_castle(CastlingRights::white_ooo));
    EXPECT_EQ(b.hash, zobrist::generate_hash(b));

    revert_move<black>(b);
    EXPECT_EQ(b.hash, before_hash);
    EXPECT_EQ(b.fen(), before_fen);
}

TEST(movegen, castle_updates_rights_and_hash_black_queenside) {
    Board b{"r3k2r/pppqbppp/2np1n2/4p3/2B1P3/2NP1N2/PPPQ1PPP/R3K2R b KQkq - 0 1"};
    const auto before_hash = b.hash;
    const auto before_fen = b.fen();

    apply_move<black>(b, resolve_move<black>(b, king, e8, c8));
    EXPECT_FALSE(b.gamestate.can_castle(CastlingRights::black_oo));
    EXPECT_FALSE(b.gamestate.can_castle(CastlingRights::black_ooo));
    EXPECT_TRUE(b.gamestate.can_castle(CastlingRights::white_oo));
    EXPECT_TRUE(b.gamestate.can_castle(CastlingRights::white_ooo));
    EXPECT_EQ(b.hash, zobrist::generate_hash(b));

    revert_move<black>(b);
    EXPECT_EQ(b.hash, before_hash);
    EXPECT_EQ(b.fen(), before_fen);
}

// A cleared opposite-side right must not be XOR'd into the hash.
TEST(movegen, castle_does_not_touch_cleared_opposite_side_rights) {
    struct Case {
        const char * fen;
        const char * post_castle_fen;
    };
    // Each case: one-sided pre-castle rights; exercising the side that still
    // has rights must not XOR or set the already-cleared opposite bit, and
    // apply/revert must round-trip hash and FEN exactly.
    const Case cases[] = {
        {"4k3/pppq1ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPPQ1PPP/R3K2R w K - 0 1",
         "4k3/pppq1ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPPQ1PPP/R4RK1 b - - 1 1"},  // W OO, W-OOO already cleared
        {"4k3/pppq1ppp/2np1n2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w Q - 0 1",
         "4k3/pppq1ppp/2np1n2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/2KR3R b - - 1 1"},  // W OOO, W-OO already cleared
        {"r3k2r/pppq1ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPPQ1PPP/4K3 b k - 0 1",
         "r4rk1/pppq1ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPPQ1PPP/4K3 w - - 1 2"},  // B OO, B-OOO already cleared
        {"r3k2r/pppqbppp/2np1n2/4p3/2B1P3/2NP1N2/PPPQ1PPP/4K3 b q - 0 1",
         "2kr3r/pppqbppp/2np1n2/4p3/2B1P3/2NP1N2/PPPQ1PPP/4K3 w - - 1 2"},    // B OOO, B-OO already cleared
    };
    for (const auto & c : cases) {
        Board b{c.fen};
        const auto expected_before = zobrist::generate_hash(b);
        ASSERT_EQ(b.hash, expected_before) << c.fen;
        if (b.side == white) {
            const auto dst = b.gamestate.can_castle(CastlingRights::white_oo) ? g1 : c1;
            apply_move<white>(b, resolve_move<white>(b, king, e1, dst));
            EXPECT_EQ(b.fen(), c.post_castle_fen) << "apply: " << c.fen;
            EXPECT_EQ(b.hash, zobrist::generate_hash(b)) << "apply: " << c.fen;
            revert_move<white>(b);
        } else {
            const auto dst = b.gamestate.can_castle(CastlingRights::black_oo) ? g8 : c8;
            apply_move<black>(b, resolve_move<black>(b, king, e8, dst));
            EXPECT_EQ(b.fen(), c.post_castle_fen) << "apply: " << c.fen;
            EXPECT_EQ(b.hash, zobrist::generate_hash(b)) << "apply: " << c.fen;
            revert_move<black>(b);
        }
        EXPECT_EQ(b.fen(), c.fen) << "revert: " << c.fen;
        EXPECT_EQ(b.hash, expected_before) << "revert: " << c.fen;
        EXPECT_EQ(b.hash, zobrist::generate_hash(b)) << "revert: " << c.fen;
    }
}

// Otherwise the same position hashes differently by how the rook left.
TEST(movegen, captured_home_rook_clears_castling_rights) {
    struct Case {
        const char * fen;
        square_t     src;
        square_t     dst;
        const char * post_fen;   // expected FEN after the capture
        Color        mover;
    };
    const Case cases[] = {
        // White knight b6 captures black rook on a8 — black queenside right clears.
        {"r3k2r/2pq1ppp/pN1p1n2/4p3/8/2N5/PPPQ1PPP/R3K2R w KQkq - 0 1", b6, a8,
         "N3k2r/2pq1ppp/p2p1n2/4p3/8/2N5/PPPQ1PPP/R3K2R b KQk - 0 1", white},
        // White knight g6 captures black rook on h8 — black kingside right clears.
        {"r3k2r/ppp2pp1/3p1nNp/4p3/8/2N5/PPPQ1PPP/R3K2R w KQkq - 0 1", g6, h8,
         "r3k2N/ppp2pp1/3p1n1p/4p3/8/2N5/PPPQ1PPP/R3K2R b KQq - 0 1", white},
        // Black queen a2 captures white rook on a1 — white queenside right clears.
        {"r3k2r/pppq1ppp/2np1n2/4p3/8/2N5/qPPQ1PPP/R3K2R b KQkq - 0 1", a2, a1,
         "r3k2r/pppq1ppp/2np1n2/4p3/8/2N5/1PPQ1PPP/q3K2R w Kkq - 0 2", black},
        // Black queen h5 captures white rook on h1 — white kingside right clears.
        {"r3k2r/pppq1pp1/2np1n2/4p2q/8/2N5/PPPQ1PP1/R3K2R b KQkq - 0 1", h5, h1,
         "r3k2r/pppq1pp1/2np1n2/4p3/8/2N5/PPPQ1PP1/R3K2q w Qkq - 0 2", black},
    };
    for (const auto & c : cases) {
        Board b{c.fen};
        const auto before_hash = b.hash;
        ASSERT_EQ(b.hash, zobrist::generate_hash(b)) << c.fen;
        if (c.mover == white) {
            const auto pt = get_piece_type<white>(b, c.src);
            apply_move<white>(b, resolve_move<white>(b, pt, c.src, c.dst));
        } else {
            const auto pt = get_piece_type<black>(b, c.src);
            apply_move<black>(b, resolve_move<black>(b, pt, c.src, c.dst));
        }
        EXPECT_EQ(b.fen(), c.post_fen) << "apply: " << c.fen;
        EXPECT_EQ(b.hash, zobrist::generate_hash(b)) << "apply: " << c.fen;
        if (c.mover == white) revert_move<white>(b); else revert_move<black>(b);
        EXPECT_EQ(b.fen(), c.fen) << "revert: " << c.fen;
        EXPECT_EQ(b.hash, before_hash) << "revert: " << c.fen;
    }
}

// Promotion captures take their own path (apply_promotion).
TEST(movegen, promotion_capture_home_rook_clears_castling_rights) {
    struct Case {
        const char * fen;
        square_t     src;
        square_t     dst;
        const char * post_fen;   // expected FEN after the promotion capture
        Color        mover;
    };
    const Case cases[] = {
        // White pawn b7 captures black rook on a8, promoting to queen — black queenside right clears.
        {"r3k2r/1P6/8/8/8/8/8/4K3 w kq - 0 1", b7, a8,
         "Q3k2r/8/8/8/8/8/8/4K3 b k - 0 1", white},
        // White pawn g7 captures black rook on h8, promoting to queen — black kingside right clears.
        {"r3k2r/6P1/8/8/8/8/8/4K3 w kq - 0 1", g7, h8,
         "r3k2Q/8/8/8/8/8/8/4K3 b q - 0 1", white},
        // Black pawn b2 captures white rook on a1, promoting to queen — white queenside right clears.
        {"4k3/8/8/8/8/8/1p6/R3K2R b KQ - 0 1", b2, a1,
         "4k3/8/8/8/8/8/8/q3K2R w K - 0 2", black},
        // Black pawn g2 captures white rook on h1, promoting to queen — white kingside right clears.
        {"4k3/8/8/8/8/8/6p1/R3K2R b KQ - 0 1", g2, h1,
         "4k3/8/8/8/8/8/8/R3K2q w Q - 0 2", black},
    };
    for (const auto & c : cases) {
        Board b{c.fen};
        const auto before_hash = b.hash;
        ASSERT_EQ(b.hash, zobrist::generate_hash(b)) << c.fen;
        if (c.mover == white) {
            auto m = resolve_move<white>(b, pawn, c.src, c.dst);
            m.set_promo_piece(PieceType::queen);
            apply_move<white>(b, m);
        } else {
            auto m = resolve_move<black>(b, pawn, c.src, c.dst);
            m.set_promo_piece(PieceType::queen);
            apply_move<black>(b, m);
        }
        EXPECT_EQ(b.fen(), c.post_fen) << "apply: " << c.fen;
        EXPECT_EQ(b.hash, zobrist::generate_hash(b)) << "apply: " << c.fen;
        if (c.mover == white) revert_move<white>(b); else revert_move<black>(b);
        EXPECT_EQ(b.fen(), c.fen) << "revert: " << c.fen;
        EXPECT_EQ(b.hash, before_hash) << "revert: " << c.fen;
    }
}

// Edge-file double pushes must not see a pawn on the adjacent rank as a
// neighbour (a bogus ep square).
TEST(movegen, double_push_does_not_wrap_ep_to_opposite_file) {
    struct Case {
        const char * fen;
        square_t     src;
        square_t     dst;
        const char * post_fen;   // expected FEN after the double push (no ep)
        Color        mover;
    };
    const Case cases[] = {
        // White a2-a4 with a black pawn on h5: pre-fix, (a4+1)=h5 hit the
        // black pawn and spuriously set ep_square=a3.
        {"4k3/8/8/7p/8/8/P7/4K3 w - - 0 1", a2, a4,
         "4k3/8/8/7p/P7/8/8/4K3 b - - 0 1", white},
        // White h2-h4 with a black pawn on a3: pre-fix, (h4-1)=a3 hit it.
        {"4k3/8/8/8/8/p7/7P/4K3 w - - 0 1", h2, h4,
         "4k3/8/8/8/7P/p7/8/4K3 b - - 0 1", white},
        // Black a7-a5 with a white pawn on h6: pre-fix, (a5+1)=h6 hit it.
        {"4k3/p7/7P/8/8/8/8/4K3 b - - 0 1", a7, a5,
         "4k3/8/7P/p7/8/8/8/4K3 w - - 0 2", black},
        // Black h7-h5 with a white pawn on a4: pre-fix, (h5-1)=a4 hit it.
        {"4k3/7p/8/8/P7/8/8/4K3 b - - 0 1", h7, h5,
         "4k3/8/8/7p/P7/8/8/4K3 w - - 0 2", black},
    };
    for (const auto & c : cases) {
        Board b{c.fen};
        const auto before_hash = b.hash;
        ASSERT_EQ(b.hash, zobrist::generate_hash(b)) << c.fen;
        if (c.mover == white) {
            apply_move<white>(b, resolve_move<white>(b, pawn, c.src, c.dst));
        } else {
            apply_move<black>(b, resolve_move<black>(b, pawn, c.src, c.dst));
        }
        EXPECT_EQ(b.fen(), c.post_fen) << "apply: " << c.fen;
        EXPECT_EQ(b.hash, zobrist::generate_hash(b)) << "apply: " << c.fen;
        EXPECT_EQ(b.gamestate.enpassant_square, 0) << "apply: " << c.fen;
        if (c.mover == white) revert_move<white>(b); else revert_move<black>(b);
        EXPECT_EQ(b.fen(), c.fen) << "revert: " << c.fen;
        EXPECT_EQ(b.hash, before_hash) << "revert: " << c.fen;
    }
}

// Castling does not reset the clock; a reset also hid repetitions across it.
TEST(movegen, castle_does_not_reset_halfmove_clock) {
    struct Case {
        const char * fen;
        square_t     src;
        square_t     dst;
        Color        mover;
        const char * label;
    };
    const Case cases[] = {
        {"r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 5 10", e1, g1, white, "white O-O"},
        {"r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 5 10", e1, c1, white, "white O-O-O"},
        {"r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 5 10", e8, g8, black, "black O-O"},
        {"r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 5 10", e8, c8, black, "black O-O-O"},
    };
    for (const auto & c : cases) {
        Board b{c.fen};
        const int before_counter = b.half_moves + b.gamestate.half_moves;
        if (c.mover == white)
            apply_move<white>(b, resolve_move<white>(b, king, c.src, c.dst));
        else
            apply_move<black>(b, resolve_move<black>(b, king, c.src, c.dst));
        const int after_counter = b.half_moves + b.gamestate.half_moves;
        EXPECT_EQ(after_counter, before_counter + 1) << c.label;
    }
}

TEST(search, repetition_detects_claimable_third_occurrence) {
    Board b{"startpos"};

    apply_move<white>(b, resolve_move<white>(b, knight, g1, f3));
    apply_move<black>(b, resolve_move<black>(b, knight, g8, f6));
    apply_move<white>(b, resolve_move<white>(b, knight, f3, g1));
    apply_move<black>(b, resolve_move<black>(b, knight, f6, g8));
    apply_move<white>(b, resolve_move<white>(b, knight, g1, f3));
    apply_move<black>(b, resolve_move<black>(b, knight, g8, f6));
    apply_move<white>(b, resolve_move<white>(b, knight, f3, g1));
    apply_move<black>(b, resolve_move<black>(b, knight, f6, g8));

    EXPECT_TRUE(is_repetition(b, 1));
    EXPECT_FALSE(is_repetition(b, 2));
}

TEST(search, repetition_parity_scan_matches_full_history_scan) {
    const auto reference = [](const Board & board, int draw) {
        if (board.half_moves < 2)
            return false;

        const int begin = board.histply - board.half_moves;
        int matches = 0;
        for (int index = begin; index < board.histply; ++index)
            matches += board.history[index].hash == board.hash;
        return matches > draw;
    };

    Board b {"startpos"};
    const auto expect_matches_reference = [&] {
        for (int draw = 0; draw <= 6; ++draw)
            EXPECT_EQ(is_repetition(b, draw), reference(b, draw));
    };

    for (int cycle = 0; cycle < 8; ++cycle) {
        apply_move<white>(b, resolve_move<white>(b, knight, g1, f3));
        expect_matches_reference();

        apply_move<black>(b, resolve_move<black>(b, knight, g8, f6));
        expect_matches_reference();

        apply_move<white>(b, resolve_move<white>(b, knight, f3, g1));
        expect_matches_reference();

        apply_move<black>(b, resolve_move<black>(b, knight, f6, g8));
        expect_matches_reference();
    }
}

TEST(search, pv_setlen_clears_stale_bestmove) {
    Board b{"startpos"};
    QuadraticPV pv;
    const auto move = resolve_move<white>(b, pawn, e2, e4);

    pv.setmove(move, 0);
    ASSERT_EQ(pv.bestmove(), move);
    ASSERT_EQ(pv.str(), "e2e4");

    pv.setlen(0);

    EXPECT_EQ(pv.bestmove(), Move {});
    EXPECT_EQ(pv.str(), "");
}

TEST(search, pv_setmove_without_tail_does_not_copy_stale_child) {
    Board b{"startpos"};
    QuadraticPV pv;

    pv.table[1][1] = resolve_move<black>(b, pawn, a7, a6);
    pv.len[1] = 2;

    const auto move = resolve_move<white>(b, pawn, e2, e4);
    pv.setmove(move, 0, false);

    EXPECT_EQ(pv.bestmove(), move);
    EXPECT_EQ(pv.len[0], 1);
    EXPECT_EQ(pv.str(), "e2e4");
}

TEST(search, hypersion_check_net_root_evasions_find_safer_defenses) {
    const struct {
        std::string_view fen;
        std::string_view bestmove;
    } cases[] = {
        {"2k4R/1p6/4p3/3pP3/8/2P1KB2/3Q4/1q4r1 b - - 16 53", "bestmove c8c7"},
        {"7R/1p6/8/4Q3/8/8/1k3K2/1q1r4 b - - 3 62", "bestmove b2c1"},
    };

    const int old_threads = cfgmgr.num_threads;
    cfgmgr.num_threads = 1;

    for (const auto & c : cases) {
        Board b{std::string{c.fen}};
        SearchInfo si{b, 18};
        si.board = b;
        si.nnue.refresh();
        si.starttime = std::chrono::high_resolution_clock::now();
        si.stoptime = si.starttime + std::chrono::hours(1);
        si.soft_stoptime = si.stoptime;

        tt::ttable.clear();
        testing::internal::CaptureStdout();
        thread::pool.init_threads(si, 1);
        thread::pool.wait();
        const auto out = testing::internal::GetCapturedStdout();

        EXPECT_NE(out.find(c.bestmove), std::string::npos) << c.fen << "\n" << out;
    }

    cfgmgr.num_threads = old_threads;
}

// Head of the last reported PV, bound lines included: since the partial-
// iteration change (ae79ed5) an interrupted iteration that found a better
// move reports it on a lowerbound line and plays it.
static std::optional<std::string> last_pv_head(std::string_view out)
{
    std::optional<std::string> head;
    size_t line_start = 0;
    while (line_start < out.size()) {
        const size_t line_end = out.find('\n', line_start);
        const auto line = out.substr(
            line_start,
            line_end == std::string_view::npos ? out.size() - line_start : line_end - line_start);
        if (line.starts_with("info ") && line.find(" pv ") != std::string_view::npos) {
            const size_t pv = line.find(" pv ") + 4;
            const size_t move_end = line.find(' ', pv);
            head = std::string(line.substr(pv, move_end == std::string_view::npos ? line.size() - pv : move_end - pv));
        }
        if (line_end == std::string_view::npos)
            break;
        line_start = line_end + 1;
    }
    return head;
}

static std::optional<std::string> final_bestmove(std::string_view out)
{
    const size_t pos = out.rfind("bestmove ");
    if (pos == std::string_view::npos)
        return std::nullopt;
    const size_t move = pos + 9;
    const size_t move_end = out.find_first_of(" \n\r\t", move);
    return std::string(out.substr(move, move_end == std::string_view::npos ? out.size() - move : move_end - move));
}

static int pv_move_count(std::string_view line)
{
    const size_t pv = line.find(" pv ");
    if (pv == std::string_view::npos)
        return 0;

    std::istringstream iss{std::string{line.substr(pv + 4)}};
    int count = 0;
    for (std::string token; iss >> token;)
        ++count;
    return count;
}

TEST(search, root_lmr_does_not_hide_c7c6_defense) {
    const int old_threads = cfgmgr.num_threads;
    const bool old_use_syzygy = cfgmgr.use_syzygy;
    const auto old_nnue_file = cfgmgr.nnue_file;

    cfgmgr.num_threads = 1;
    cfgmgr.use_syzygy = false;

    Board b;
    Uci uci{b};
    testing::internal::CaptureStdout();
    uci(std::format("setoption name nnue_file value {}", EVAL_FILE));
    (void)testing::internal::GetCapturedStdout();
    uci("position fen r1bq1b1r/1pp3pk/p2p3B/1P1Q4/8/6R1/1PP2PPP/4R1K1 b - - 0 18");

    thread::pool.stop = false;
    tt::ttable.clear();
    testing::internal::CaptureStdout();
    uci("go depth 20");
    const auto out = testing::internal::GetCapturedStdout();
    const auto best = final_bestmove(out);

    testing::internal::CaptureStdout();
    uci(std::format("setoption name nnue_file value {}", old_nnue_file));
    (void)testing::internal::GetCapturedStdout();
    cfgmgr.num_threads = old_threads;
    cfgmgr.use_syzygy = old_use_syzygy;

    ASSERT_TRUE(best.has_value()) << out;
    EXPECT_EQ(*best, "c7c6") << out;
    EXPECT_EQ(out.find("bestmove d8f6"), std::string::npos) << out;
}

TEST(search, pv_stops_at_fifty_move_rule) {
    const int old_threads = cfgmgr.num_threads;
    const bool old_use_syzygy = cfgmgr.use_syzygy;
    cfgmgr.num_threads = 1;
    cfgmgr.use_syzygy = false;

    Board b;
    Uci uci{b};
    uci("position fen 7k/8/8/8/8/8/8/R3K3 w - - 99 1");

    thread::pool.stop = false;
    tt::ttable.clear();
    testing::internal::CaptureStdout();
    uci("go depth 4");
    const auto out = testing::internal::GetCapturedStdout();

    int pv_lines = 0;
    size_t line_start = 0;
    while (line_start < out.size()) {
        const size_t line_end = out.find('\n', line_start);
        const auto line = std::string_view{out}.substr(
            line_start,
            line_end == std::string::npos ? out.size() - line_start : line_end - line_start);
        if (line.starts_with("info ")
            && line.find(" pv ") != std::string_view::npos
            && line.find(" lowerbound ") == std::string_view::npos
            && line.find(" upperbound ") == std::string_view::npos) {
            ++pv_lines;
            EXPECT_LE(pv_move_count(line), 1) << line << "\n" << out;
        }
        if (line_end == std::string::npos)
            break;
        line_start = line_end + 1;
    }

    EXPECT_GT(pv_lines, 0) << out;
    cfgmgr.num_threads = old_threads;
    cfgmgr.use_syzygy = old_use_syzygy;
}

// The 50-move rule reached the search only through the PV printer, so a
// position one halfmove from the draw still scored as if the extra queen
// counted -- cp 2045 for what is about to be a dead draw. White is a queen up
// with no mate in one, so every move here runs the clock out.
TEST(search, fifty_move_rule_draws_a_position_the_clock_has_run_out_on) {
    const int old_threads = cfgmgr.num_threads;
    const bool old_use_syzygy = cfgmgr.use_syzygy;
    cfgmgr.num_threads = 1;
    cfgmgr.use_syzygy = false;   // 3 men would otherwise be a tablebase hit

    Board b;
    Uci uci{b};
    uci("position fen 8/8/8/4k3/8/8/3Q4/3K4 w - - 99 200");

    thread::pool.stop = false;
    tt::ttable.clear();
    testing::internal::CaptureStdout();
    uci("go depth 6");
    const auto expiring = testing::internal::GetCapturedStdout();

    // Same position with the clock reset: the queen is worth having again.
    uci("position fen 8/8/8/4k3/8/8/3Q4/3K4 w - - 0 200");
    thread::pool.stop = false;
    tt::ttable.clear();
    testing::internal::CaptureStdout();
    uci("go depth 6");
    const auto fresh = testing::internal::GetCapturedStdout();

    cfgmgr.num_threads = old_threads;
    cfgmgr.use_syzygy = old_use_syzygy;

    const auto score_of = [](std::string_view out) -> std::optional<int> {
        const auto at = out.rfind("score cp ");
        if (at == std::string_view::npos)
            return std::nullopt;
        return std::atoi(std::string{out.substr(at + 9, 12)}.c_str());
    };

    const auto expiring_score = score_of(expiring);
    const auto fresh_score = score_of(fresh);
    ASSERT_TRUE(expiring_score.has_value()) << expiring;
    ASSERT_TRUE(fresh_score.has_value()) << fresh;
    EXPECT_LE(std::abs(*expiring_score), 100) << expiring;
    EXPECT_GT(*fresh_score, 500) << fresh;
}

TEST(uci_root, checkmated_root_reports_score_and_bestmove_0000) {
    const int old_threads = cfgmgr.num_threads;
    const bool old_use_syzygy = cfgmgr.use_syzygy;
    cfgmgr.num_threads = 1;
    cfgmgr.use_syzygy = true;

    Board b;
    Uci uci{b};
    uci("position fen 7k/5KQ1/8/8/8/8/8/8 b - - 0 1");

    thread::pool.stop = false;
    tt::ttable.clear();
    testing::internal::CaptureStdout();
    uci("go depth 4");
    const auto out = testing::internal::GetCapturedStdout();

    EXPECT_NE(out.find("info depth 0 score cp -30000"), std::string::npos) << out;
    EXPECT_NE(out.find("bestmove 0000"), std::string::npos) << out;
    EXPECT_EQ(out.find("bestmove h1h1"), std::string::npos) << out;

    cfgmgr.num_threads = old_threads;
    cfgmgr.use_syzygy = old_use_syzygy;
}

TEST(uci_root, expired_root_still_reports_score_before_bestmove) {
    const int old_threads = cfgmgr.num_threads;
    const bool old_use_syzygy = cfgmgr.use_syzygy;
    cfgmgr.num_threads = 1;
    cfgmgr.use_syzygy = false;

    Board b{"rn1qkbnr/ppp1pppp/3p4/8/8/3P4/PPP1PPPP/RNBQKBNR w KQkq - 0 2"};
    SearchInfo si{b, MAX_PLY};
    si.board = b;
    si.nnue.refresh();
    const auto now = std::chrono::high_resolution_clock::now();
    si.starttime = now - std::chrono::milliseconds(2);
    si.stoptime = now - std::chrono::milliseconds(1);
    si.soft_stoptime = si.stoptime;

    thread::pool.stop = false;
    tt::ttable.clear();
    testing::internal::CaptureStdout();
    thread::pool.init_threads(si, 1);
    thread::pool.wait();
    const auto out = testing::internal::GetCapturedStdout();

    const auto score_pos = out.find("info depth 1 score cp ");
    const auto bestmove_pos = out.find("bestmove ");
    ASSERT_NE(score_pos, std::string::npos) << out;
    ASSERT_NE(bestmove_pos, std::string::npos) << out;
    EXPECT_LT(score_pos, bestmove_pos) << out;
    EXPECT_EQ(out.find("bestmove 0000"), std::string::npos) << out;
    // Depth 1 completes despite the expired clock, so the move played is the
    // searched one, not the first legal move.
    const auto pv_pos = out.find(" pv ", score_pos);
    ASSERT_NE(pv_pos, std::string::npos) << out;
    EXPECT_EQ(out.substr(pv_pos + 4, 4), out.substr(bestmove_pos + 9, 4)) << out;

    cfgmgr.num_threads = old_threads;
    cfgmgr.use_syzygy = old_use_syzygy;
}

TEST(search, timed_root_bestmove_matches_last_reported_pv) {
    const int old_threads = cfgmgr.num_threads;
    const bool old_use_syzygy = cfgmgr.use_syzygy;
    cfgmgr.num_threads = 1;
    cfgmgr.use_syzygy = false;

    Board b;
    Uci uci{b};
    uci("position fen r2qk1nr/ppp1b1p1/2n2p2/3pp1Pp/6bP/2PP1N2/PP2PP2/RNBQKB1R w KQkq - 2 8 moves e2e3");

    thread::pool.stop = false;
    tt::ttable.clear();
    testing::internal::CaptureStdout();
    uci("go movetime 20");
    const auto out = testing::internal::GetCapturedStdout();

    const auto pv_head = last_pv_head(out);
    const auto best = final_bestmove(out);
    ASSERT_TRUE(pv_head.has_value()) << out;
    ASSERT_TRUE(best.has_value()) << out;
    EXPECT_EQ(*best, *pv_head) << out;

    cfgmgr.num_threads = old_threads;
    cfgmgr.use_syzygy = old_use_syzygy;
}

TEST(search, movetime_spends_all_but_move_overhead) {
    const int old_threads = cfgmgr.num_threads;
    const bool old_use_syzygy = cfgmgr.use_syzygy;
    cfgmgr.num_threads = 1;
    cfgmgr.use_syzygy = false;

    Board b;
    Uci uci{b};
    uci("position startpos");

    thread::pool.stop = false;
    tt::ttable.clear();
    testing::internal::CaptureStdout();
    uci("go movetime 100");
    const auto out = testing::internal::GetCapturedStdout();

    EXPECT_NE(out.find(std::format("soft:{},hard:{},", 100 - cfgmgr.move_overhead, 100 - cfgmgr.move_overhead)),
              std::string::npos) << out;

    cfgmgr.num_threads = old_threads;
    cfgmgr.use_syzygy = old_use_syzygy;
}

TEST(search, repeated_check_root_keeps_legal_previous_bestmove) {
    const int old_threads = cfgmgr.num_threads;
    const bool old_use_syzygy = cfgmgr.use_syzygy;
    cfgmgr.num_threads = 1;
    cfgmgr.use_syzygy = false;

    Board b;
    Uci uci{b};
    uci("position startpos moves e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6 c1e3 e7e5 d4b3 c8e6 f2f3 h7h5 c3d5 e6d5 e4d5 b8d7 d1d2 g7g6 e1c1 d7b6 c1b1 b6d5 e3g5 f8e7 f1d3 d8c7 h1e1 f6d7 f3f4 e7g5 f4g5 d5b6 d3e4 b6c4 d2b4 a8b8 b3d2 c4b6 d2f1 d7c5 f1e3 c5e4 b4e4 e8g8 e1f1 f8d8 c2c4 b8c8 h2h4 c7c6 e4d3 b6c4 e3d5 c6b5 f1f2 c8c5 d5e7 g8f8 d3f3 c4a3 b1a1 a3c2 a1b1 c2a3 f3a3 f8e7 a3f3 b5c4 f3f6 e7e8 f6h8 e8e7 h8f6");

    thread::pool.stop = false;
    tt::ttable.clear();
    testing::internal::CaptureStdout();
    uci("go nodes 200000");
    const auto out = testing::internal::GetCapturedStdout();

    EXPECT_NE(out.find("bestmove e7e8"), std::string::npos) << out;
    EXPECT_EQ(out.find("bestmove e7d7"), std::string::npos) << out;
    EXPECT_EQ(out.find(" pv h1g8"), std::string::npos) << out;

    cfgmgr.num_threads = old_threads;
    cfgmgr.use_syzygy = old_use_syzygy;
}

// --- Native network (format 3) ----------------------------------------------
// Native nets load into the same model as .nnue nets, so the incremental
// audits below cover both.

namespace {

void write_u32_le(std::vector<char> & bytes, size_t offset, uint32_t value) {
    for (size_t i = 0; i < 4; ++i)
        bytes[offset + i] = static_cast<char>((value >> (8 * i)) & 0xff);
}

void load_default_net() {
    const auto loaded = nnue::load_enyo_network(
        nnue::embedded_network_data(), nnue::embedded_network_size());
    EXPECT_EQ(loaded.status, nnue::LoadStatus::loaded) << loaded.error;
}

// The rest of the suite evaluates with the embedded default, so a test that
// loads another net puts it back however it exits.
struct RestoreDefaultNet {
    RestoreDefaultNet() = default;
    RestoreDefaultNet(const RestoreDefaultNet &) = delete;
    RestoreDefaultNet & operator=(const RestoreDefaultNet &) = delete;
    ~RestoreDefaultNet() { load_default_net(); }
};

// Container tests run on an in-memory copy of the embedded net.
std::vector<unsigned char> embedded_net_bytes() {
    const auto * data = nnue::embedded_network_data();
    return {data, data + nnue::embedded_network_size()};
}

void patch_u32(std::vector<unsigned char> & bytes, size_t offset, uint32_t value) {
    for (size_t i = 0; i < 4; ++i)
        bytes[offset + i] = static_cast<unsigned char>((value >> (8 * i)) & 0xff);
}

uint32_t read_u32(const std::vector<unsigned char> & bytes, size_t offset) {
    uint32_t value = 0;
    std::memcpy(&value, bytes.data() + offset, sizeof(value));
    return value;
}

size_t payload_offset(const std::vector<unsigned char> & net) {
    return nnue::NET_HEADER_SIZE + read_u32(net, 16);
}

// Test blobs: nets the twin tests below build and load through the model
// directly, without resealing the header.
constexpr size_t layout_block = nnue::NET_LAYOUT_SIZE;

std::vector<unsigned char> embedded_blob() {
    return embedded_net_bytes();
}

// A field of a net's layout block (input_set, threats, hidden, psqt_buckets,
// stacks, fc0_out, fc1_out, bucket_scheme).
uint32_t layout_field(const std::vector<unsigned char> & blob, size_t index) {
    return read_u32(blob, payload_offset(blob) + 4 * index);
}

size_t hidden_of(const std::vector<unsigned char> & blob) {
    return layout_field(blob, 2);
}

// The widening tests turn a 1024-wide net into a 1280-wide one.
bool embedded_is_narrow() {
    return hidden_of(embedded_blob()) == nnue::hidden_size;
}

nnue::LoadResult load_blob(const std::vector<unsigned char> & blob) {
    const size_t payload = payload_offset(blob);
    nnue::NetLayout layout;
    std::memcpy(&layout, blob.data() + payload, layout_block);
    auto model = std::make_unique<nnue::Model>();
    const auto loaded = model->load_enyo_payload(
        layout, {blob.data() + payload + layout_block, blob.size() - payload - layout_block});
    if (loaded.status == nnue::LoadStatus::loaded)
        nnue::activate(std::move(model));
    return loaded;
}

void reseal(std::vector<unsigned char> & net) {
    const size_t payload = payload_offset(net);
    patch_u32(net, 20, static_cast<uint32_t>(net.size() - payload));
    const uint64_t checksum = nnue::net_checksum(net.data() + payload, net.size() - payload);
    std::memcpy(net.data() + 24, &checksum, sizeof(checksum));
}

nnue::LoadResult load_net_bytes(const std::vector<unsigned char> & bytes) {
    return nnue::load_enyo_network(bytes.data(), bytes.size());
}

TEST(network_loader, embedded_default_loads) {
    const RestoreDefaultNet restore;
    const auto bytes = embedded_net_bytes();
    EXPECT_EQ(read_u32(bytes, 8), nnue::NET_FORMAT_VERSION);
    const auto generation = nnue::generation();
    const auto loaded = load_net_bytes(bytes);
    ASSERT_EQ(loaded.status, nnue::LoadStatus::loaded) << loaded.error;
    EXPECT_EQ(nnue::generation(), generation + 1);
    EXPECT_TRUE(nnue::enabled());
    EXPECT_FALSE(nnue::loaded_net_metadata().name.empty());
}

TEST(network_loader, parses_metadata_and_ignores_unknown_keys) {
    const RestoreDefaultNet restore;
    auto bytes = embedded_net_bytes();
    const uint32_t old_size = read_u32(bytes, 16);
    const std::string metadata = "colour=blue\nname=test-net\r\nnot a pair\ntrained=2026-01-02T03:04Z\n";
    bytes.erase(bytes.begin() + 40, bytes.begin() + 40 + old_size);
    bytes.insert(bytes.begin() + 40, metadata.begin(), metadata.end());
    patch_u32(bytes, 16, static_cast<uint32_t>(metadata.size()));

    const auto loaded = load_net_bytes(bytes);
    ASSERT_EQ(loaded.status, nnue::LoadStatus::loaded) << loaded.error;
    EXPECT_EQ(nnue::loaded_net_metadata().name, "test-net");
    EXPECT_EQ(nnue::loaded_net_metadata().trained, "2026-01-02T03:04Z");
    const auto peeked = nnue::peek_net_metadata(bytes.data(), bytes.size());
    ASSERT_TRUE(peeked);
    EXPECT_EQ(peeked->name, "test-net");
}

// The architecture number is a label: any number loads and is reported.
TEST(network_loader, reports_the_architecture_number_of_the_header) {
    const RestoreDefaultNet restore;
    auto bytes = embedded_net_bytes();
    for (const uint32_t architecture : {0u, 29u, 1234u}) {
        patch_u32(bytes, 12, architecture);
        const auto result = load_net_bytes(bytes);
        ASSERT_EQ(result.status, nnue::LoadStatus::loaded) << architecture << ": " << result.error;
        EXPECT_EQ(nnue::loaded_net_metadata().architecture, architecture);
        EXPECT_EQ(nnue::peek_net_metadata(bytes.data(), bytes.size())->architecture, architecture);
    }
}

TEST(network_loader, rejects_with_precise_errors_and_keeps_the_active_net) {
    const RestoreDefaultNet restore;
    const auto good = embedded_net_bytes();
    ASSERT_EQ(load_net_bytes(good).status, nnue::LoadStatus::loaded);
    const auto generation = nnue::generation();

    const auto expect_invalid = [&](const std::vector<unsigned char> & bytes, std::string_view error) {
        const auto result = load_net_bytes(bytes);
        EXPECT_EQ(result.status, nnue::LoadStatus::invalid) << error;
        EXPECT_EQ(result.error, error);
        EXPECT_EQ(nnue::generation(), generation) << error;
        EXPECT_TRUE(nnue::enabled()) << error;
    };

    auto bytes = good;
    for (const uint32_t version : {1u, 2u}) {
        bytes = good;
        patch_u32(bytes, 8, version);
        expect_invalid(bytes, std::format("old Enyo net container (format {}); convert it to format 3", version));
    }
    bytes = good;
    patch_u32(bytes, 8, 4);
    expect_invalid(bytes, "unsupported net format version 4 (this build reads 3)");

    bytes = good;
    bytes[bytes.size() / 2] ^= 0x40;
    expect_invalid(bytes, "net checksum mismatch");

    bytes = good;
    bytes.push_back(0);
    expect_invalid(bytes, std::format("net size mismatch: header declares {} bytes, file has {}",
                                      good.size(), good.size() + 1));

    bytes = good;
    bytes.resize(20);
    expect_invalid(bytes, "net is truncated: 20 bytes, the header alone is 40");

    bytes = good;
    bytes[36] = 1;
    expect_invalid(bytes, "net header reserved bytes are not zero");

    const size_t payload = payload_offset(good);

    bytes.assign(good.begin(), good.begin() + static_cast<std::ptrdiff_t>(payload + 16));
    reseal(bytes);
    expect_invalid(bytes, "net payload is 16 bytes, too small for the layout block");

    bytes.assign(good.begin(), good.begin() + static_cast<std::ptrdiff_t>(payload + layout_block + 16));
    reseal(bytes);
    expect_invalid(bytes, "net payload is truncated in feature biases");

    // Each field outside what the model runs is named with the whole layout.
    const std::string loadable = "input_set 0|1 threats 1|2 hidden 1024|1280 psqt_buckets 8 stacks 8 "
                                 "fc0_out 32|64 fc1_out 32 bucket_scheme 0|1";
    for (const auto & [field, value] : {std::pair{0, 2u}, {1, 0u}, {1, 3u}, {2, 2048u}, {3, 4u}, {4, 4u},
                                        {5, 48u}, {6, 16u}, {7, 2u}}) {
        bytes = good;
        patch_u32(bytes, payload + 4 * static_cast<size_t>(field), value);
        reseal(bytes);
        const auto result = load_net_bytes(bytes);
        EXPECT_EQ(result.status, nnue::LoadStatus::invalid) << field;
        EXPECT_TRUE(result.error.starts_with("unsupported net layout ")) << result.error;
        EXPECT_TRUE(result.error.ends_with("(this build loads " + loadable + ")")) << result.error;
    }

    bytes = good;
    bytes.pop_back();
    reseal(bytes);
    expect_invalid(bytes, "net payload is truncated in fc2 weights");

    bytes = good;
    bytes.push_back(0);
    reseal(bytes);
    expect_invalid(bytes, "net payload has 1 bytes after the last layer stack");

    // The HalfKA weights follow the layout block and the int16 biases.
    const size_t leb = payload + layout_block + 2 * hidden_of(good);
    const uint32_t leb_size = read_u32(good, leb);

    bytes = good;
    patch_u32(bytes, leb, leb_size + 1);
    reseal(bytes);
    expect_invalid(bytes, "invalid LEB128 in HalfKA weights");

    // A continuation bit on the last byte runs the final value off the end of
    // the stream.
    bytes = good;
    bytes[leb + 4 + leb_size - 1] |= 0x80;
    reseal(bytes);
    expect_invalid(bytes, "invalid LEB128 in HalfKA weights");

    // Four-byte varints cannot encode an int16.
    bytes = good;
    std::fill_n(bytes.begin() + static_cast<std::ptrdiff_t>(leb + 4), 4, 0x80);
    reseal(bytes);
    expect_invalid(bytes, "invalid LEB128 in HalfKA weights");

    // 0x80 0x80 0x02 is 32768, outside int16.
    bytes = good;
    bytes[leb + 4] = 0x80;
    bytes[leb + 5] = 0x80;
    bytes[leb + 6] = 0x02;
    reseal(bytes);
    expect_invalid(bytes, "invalid LEB128 in HalfKA weights");

    bytes = good;
    std::memcpy(bytes.data(), "ENYONN8", 8);
    auto result = load_net_bytes(bytes);
    EXPECT_EQ(result.status, nnue::LoadStatus::not_recognized);
    EXPECT_EQ(result.error, "old Enyo net container; convert it to format 3");

    bytes = good;
    bytes[0] = 'X';
    result = load_net_bytes(bytes);
    EXPECT_EQ(result.status, nnue::LoadStatus::not_recognized);
    EXPECT_TRUE(result.error.empty());
    EXPECT_EQ(nnue::generation(), generation);
}

TEST(nnue_model, architecture_hashes) {
    EXPECT_EQ(nnue::architecture_hash(), 0x63337116U);
    EXPECT_EQ(nnue::legacy_feature_transformer_hash(), 0x6165ddc9U);
    EXPECT_EQ(nnue::legacy_network_hash(), 0x0256acdfU);
    EXPECT_EQ(nnue::pawn_pair_feature_transformer_hash(), 0xcb685313U);
    EXPECT_EQ(nnue::pawn_pair_network_hash(), 0xa85b2205U);
}

TEST(nnue_model, format_probe_distinguishes_invalid_from_unknown) {
    const auto path = fs::temp_directory_path() / "enyo_probe.nnue";
    std::vector<char> bytes(12, 0);
    write_u32_le(bytes, 0, nnue::format_version);
    write_u32_le(bytes, 4, nnue::legacy_network_hash() ^ 1U);
    write_u32_le(bytes, 8, 0);
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    }

    auto result = nnue::load_network(path.string().c_str());
    EXPECT_EQ(result.status, nnue::LoadStatus::invalid);
    EXPECT_EQ(result.error, "unsupported .nnue architecture hash");

    write_u32_le(bytes, 0, nnue::format_version ^ 1U);
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    }
    result = nnue::load_network(path.string().c_str());
    EXPECT_EQ(result.status, nnue::LoadStatus::not_recognized);
    fs::remove(path);
}

// Scores under Enyo's tuned eval shaping, not the net's raw output: they
// pin the net's inference and change only when the shaping knobs do.
TEST(nnue_model, production_net_matches_reference_evaluations) {
    const char * path = std::getenv("ENYO_NNUE_TEST_FILE");
    if (!path || !fs::exists(path))
        GTEST_SKIP() << "ENYO_NNUE_TEST_FILE is not available";

    const auto loaded = nnue::load_network(path);
    ASSERT_EQ(loaded.status, nnue::LoadStatus::loaded) << loaded.error;
    const RestoreDefaultNet restore;

    struct PositionCase {
        const char * fen;
        int expected;
    };
    constexpr PositionCase cases[] = {
        {"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 6},
        {"r3k2r/p1ppqpb1/bn2pnp1/2pP4/1p2P3/2N2N2/PPP1BPPP/R2Q1RK1 w kq - 0 10", -566},
        {"rnbqkbnr/pp1ppppp/8/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 1 2", 108},
        {"8/2p5/3p4/1P1Pp1k1/4P3/5K2/8/8 w - - 0 40", -208},
    };

    for (const auto & test : cases) {
        Board board(test.fen);
        nnue::State state;
        EXPECT_EQ(state.evaluate(board, 0), test.expected) << test.fen;
    }
}

TEST(nnue_model, sfnnv16_net_matches_reference_evaluations) {
    const char * path = std::getenv("ENYO_NNUE_V16_TEST_FILE");
    if (!path || !fs::exists(path))
        GTEST_SKIP() << "ENYO_NNUE_V16_TEST_FILE is not available";

    const auto loaded = nnue::load_network(path);
    ASSERT_EQ(loaded.status, nnue::LoadStatus::loaded) << loaded.error;
    ASSERT_TRUE(nnue::uses_pawn_pairs());
    const RestoreDefaultNet restore;

    constexpr std::pair<const char *, int> cases[] = {
        {"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 0},
        {"r3k2r/p1ppqpb1/bn2pnp1/2pP4/1p2P3/2N2N2/PPP1BPPP/R2Q1RK1 w kq - 0 10", -910},
        {"rnbqkbnr/pp1ppppp/8/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 1 2", 75},
        {"8/2p5/3p4/1P1Pp1k1/4P3/5K2/8/8 w - - 0 40", -302},
    };

    for (const auto & [fen, expected] : cases) {
        Board board(fen);
        nnue::State state;
        EXPECT_EQ(state.evaluate(board, 0), expected) << fen;
    }
}

template <Color Us>
void expect_move_matches_refresh(Board & board, Move move) {
    nnue::Net live;
    live.refresh();
    (void)live.evaluate(board);

    apply_move<Us, true, true>(board, move, &live);
    const int incremental = live.evaluate(board);

    nnue::Net fresh;
    fresh.refresh();
    EXPECT_EQ(incremental, fresh.evaluate(board))
        << board.fen() << " after " << std::format("{}", move);
}

TEST(nnue_model, special_moves_match_fresh_accumulators) {
    const char * path = std::getenv("ENYO_NNUE_TEST_FILE");
    if (!path || !fs::exists(path))
        GTEST_SKIP() << "ENYO_NNUE_TEST_FILE is not available";

    const auto loaded = nnue::load_network(path);
    ASSERT_EQ(loaded.status, nnue::LoadStatus::loaded) << loaded.error;
    const RestoreDefaultNet restore;

    {
        Board board{"r3k2r/pppqppbp/2np1np1/8/8/2NP1NP1/PPPQPPBP/R3K2R w KQkq - 0 1"};
        expect_move_matches_refresh<white>(
            board, resolve_move<white>(board, king, e1, g1));
    }
    {
        Board board{"rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3"};
        expect_move_matches_refresh<white>(
            board, resolve_move<white>(board, pawn, e5, f6));
    }
    {
        Board board{"1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1"};
        Move promotion{};
        for (const Move move : generate_legal_moves<white>(board))
            if (move.flags() == Move::Flags::promote
                && move.dst_sq() == b8
                && move.promo_piece() == queen) {
                promotion = move;
                break;
            }
        ASSERT_TRUE(promotion);
        expect_move_matches_refresh<white>(board, promotion);
    }

}

TEST(nnue_model, null_move_preserves_parent_accumulator) {
    const char * path = std::getenv("ENYO_NNUE_TEST_FILE");
    if (!path || !fs::exists(path))
        GTEST_SKIP() << "ENYO_NNUE_TEST_FILE is not available";

    const auto loaded = nnue::load_network(path);
    ASSERT_EQ(loaded.status, nnue::LoadStatus::loaded) << loaded.error;
    const RestoreDefaultNet restore;

    Board board{"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"};
    nnue::Net live;
    live.refresh();
    (void)live.evaluate(board);
    live.push(board);
    apply_null_move<white>(board);
    (void)live.evaluate(board);
    revert_null_move<white>(board);
    live.pop();

    const Move move = resolve_move<white>(board, pawn, e2, e4);
    apply_move<white, true, true>(board, move, &live);
    const int incremental = live.evaluate(board);
    nnue::Net fresh;
    fresh.refresh();
    EXPECT_EQ(incremental, fresh.evaluate(board));
}

TEST(nnue_model, incremental_accumulator_matches_refresh) {
    const char * path = std::getenv("ENYO_NNUE_TEST_FILE");
    if (!path || !fs::exists(path))
        GTEST_SKIP() << "ENYO_NNUE_TEST_FILE is not available";

    const auto loaded = nnue::load_network(path);
    ASSERT_EQ(loaded.status, nnue::LoadStatus::loaded) << loaded.error;
    const RestoreDefaultNet restore;

    Board board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    nnue::Net live;
    live.refresh();
    EXPECT_EQ(live.evaluate(board), 6);

    const auto verify = [&] {
        nnue::Net refreshed;
        refreshed.refresh();
        EXPECT_EQ(live.evaluate(board), refreshed.evaluate(board));
    };

    apply_move<white, true, true>(
        board, resolve_move<white>(board, pawn, e2, e4), &live);
    verify();
    apply_move<black, true, true>(
        board, resolve_move<black>(board, pawn, c7, c5), &live);
    verify();
    apply_move<white, true, true>(
        board, resolve_move<white>(board, knight, g1, f3), &live);
    verify();
    apply_move<black, true, true>(
        board, resolve_move<black>(board, pawn, d7, d6), &live);
    verify();
    apply_move<white, true, true>(
        board, resolve_move<white>(board, pawn, d2, d4), &live);
    verify();
    apply_move<black, true, true>(
        board, resolve_move<black>(board, pawn, c5, d4), &live);
    verify();

}

// Search-shaped walk for .nnue threat nets: apply/revert, null moves,
// nodes that skip evaluation (so a child's parent may be unevaluated), and
// positions rich in captures, castling, en passant and promotions. Every
// evaluated node must match a from-scratch refresh exactly.
template <Color Us>
void audit_tree(Board & b, nnue::Net & live, std::mt19937 & rng, int depth, int & checked)
{
    if (std::uniform_int_distribution<int>(0, 9)(rng) < 6) {
        const int incremental = live.evaluate(b);
        const auto fresh = std::make_unique<nnue::Net>();   // far too big for the stack
        fresh->refresh();
        ASSERT_EQ(incremental, fresh->evaluate(b)) << b.fen();
        ++checked;
    }
    if (depth == 0)
        return;

    if (!is_check<Us>(b) && std::uniform_int_distribution<int>(0, 9)(rng) == 0) {
        live.push(b);
        apply_null_move<Us>(b);
        audit_tree<~Us>(b, live, rng, depth - 1, checked);
        revert_null_move<Us>(b);
        live.pop();
    }

    auto moves = generate_legal_moves<Us>(b);
    std::vector<Move> order(moves.begin(), moves.end());
    std::shuffle(order.begin(), order.end(), rng);
    const size_t width = std::min<size_t>(order.size(), depth > 2 ? 3 : 2);
    for (size_t i = 0; i < width; ++i) {
        apply_move<Us, true, true>(b, order[i], &live);
        audit_tree<~Us>(b, live, rng, depth - 1, checked);
        revert_move<Us, true, true>(b, &live);
        if (::testing::Test::HasFatalFailure())
            return;
    }
}

// Walks seeded trees from tactical start positions with the active net;
// returns how many nodes were checked against a refresh.
int audit_random_trees() {
    const char * fens[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbqkb1r/pp1p1ppp/5n2/2pPp3/8/8/PPP1PPPP/RNBQKBNR w KQkq e6 0 4",
        "8/2P1P3/8/8/1k6/8/3p1p2/4K3 w - - 0 1",
        "4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1",
    };
    int checked = 0;
    for (int seed = 0; seed < 6; ++seed) {
        for (const char * fen : fens) {
            std::mt19937 rng(static_cast<unsigned>(seed * 97 + 1));
            Board b{fen};
            const auto live = std::make_unique<nnue::Net>();
            live->refresh();
            if (b.side == white)
                audit_tree<white>(b, *live, rng, 5, checked);
            else
                audit_tree<black>(b, *live, rng, 5, checked);
            if (::testing::Test::HasFatalFailure()) {
                ADD_FAILURE() << "diverged from " << fen;
                return checked;
            }
        }
    }
    return checked;
}

TEST(nnue_model, random_tree_incremental_matches_refresh) {
    const char * env[] = {"ENYO_NNUE_TEST_FILE", "ENYO_NNUE_V16_TEST_FILE"};
    const RestoreDefaultNet restore;
    int nets = 0;
    for (const char * name : env) {
        const char * path = std::getenv(name);
        if (!path || !fs::exists(path))
            continue;
        const auto loaded = nnue::load_network(path);
        ASSERT_EQ(loaded.status, nnue::LoadStatus::loaded) << loaded.error;
        ++nets;
        EXPECT_GT(audit_random_trees(), 1000) << name;
    }
    if (nets == 0)
        GTEST_SKIP() << "ENYO_NNUE_TEST_FILE / _V16_TEST_FILE not available";
}

TEST(native_net, random_tree_incremental_matches_refresh) {
    load_default_net();
    EXPECT_GT(audit_random_trees(), 1000);
}

// A ply's accumulator update is kept until an evaluation needs it. The same
// position reached at the same ply through another parent (1. Nf3 Nf6 2. Nc3
// against 1. Nc3 Nf6 2. Nf3) must not reuse the update derived from the first.
TEST(native_net, transposed_ply_does_not_reuse_pending_update) {
    load_default_net();
    Board board("startpos");
    nnue::Net live;
    live.refresh();
    const auto play = [&](PieceType white_first, square_t white_first_from, square_t white_first_to,
                          PieceType white_second, square_t white_second_from, square_t white_second_to) {
        apply_move<white, true, true>(
            board, resolve_move<white>(board, white_first, white_first_from, white_first_to), &live);
        apply_move<black, true, true>(board, resolve_move<black>(board, knight, g8, f6), &live);
        apply_move<white, true, true>(
            board, resolve_move<white>(board, white_second, white_second_from, white_second_to), &live);
    };
    const auto unplay = [&] {
        revert_move<white, true, true>(board, &live);
        revert_move<black, true, true>(board, &live);
        revert_move<white, true, true>(board, &live);
    };

    play(knight, g1, f3, knight, b1, c3);
    apply_move<black, true, true>(board, resolve_move<black>(board, pawn, e7, e6), &live);
    revert_move<black, true, true>(board, &live);
    unplay();

    play(knight, b1, c3, knight, g1, f3);
    nnue::Net fresh;
    fresh.refresh();
    EXPECT_EQ(live.evaluate(board), fresh.evaluate(board));
}

std::vector<std::string> parity_positions() {
    std::vector<std::string> fens = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/2pP4/1p2P3/2N2N2/PPP1BPPP/R2Q1RK1 w kq - 0 10",
        "rnbqkbnr/pp1ppppp/8/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 1 2",
        "8/2p5/3p4/1P1Pp1k1/4P3/5K2/8/8 w - - 0 40",
    };
    std::mt19937 rng(11);
    for (int game = 0; game < 20; ++game) {
        Board b{"startpos"};
        for (int ply = 0; ply < 80; ++ply) {
            const auto moves = b.side == white
                ? generate_legal_moves<white>(b)
                : generate_legal_moves<black>(b);
            if (moves.empty())
                break;
            const Move move = *std::next(moves.begin(), rng() % moves.size());
            if (b.side == white) apply_move<white, true, false>(b, move);
            else                 apply_move<black, true, false>(b, move);
            fens.push_back(b.fen());
        }
    }
    return fens;
}

std::vector<int> fresh_evaluations(const std::vector<std::string> & fens) {
    std::vector<int> evals;
    for (const auto & fen : fens) {
        Board b{fen};
        nnue::State state;
        evals.push_back(state.evaluate(b, 0));
    }
    return evals;
}

// An architecture-26 net converted from a .nnue must evaluate every
// position exactly as its source does.
TEST(native_net, matches_its_nnue_source) {
    const char * net = std::getenv("ENYO_NNUE_TEST_FILE");
    const char * source = std::getenv("ENYO_NNUE_TEST_SOURCE");
    if (!net || !source || !fs::exists(net) || !fs::exists(source))
        GTEST_SKIP() << "ENYO_NNUE_TEST_FILE (architecture 26) and ENYO_NNUE_TEST_SOURCE "
                        "(the .nnue it was converted from) are not available";
    const RestoreDefaultNet restore;
    const auto fens = parity_positions();

    const auto from_source = nnue::load_network(source);
    ASSERT_EQ(from_source.status, nnue::LoadStatus::loaded) << from_source.error;
    const auto expected = fresh_evaluations(fens);

    const auto from_net = nnue::load_enyo_network(net);
    ASSERT_EQ(from_net.status, nnue::LoadStatus::loaded) << from_net.error;
    const auto actual = fresh_evaluations(fens);

    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < fens.size(); ++i)
        ASSERT_EQ(actual[i], expected[i]) << fens[i];
    EXPECT_GT(audit_random_trees(), 1000);
}

// --- Architecture-26 input_set 1 (Enyo HalfKA 32x12) --------------------------

// FeatureIdxFormula of architectures 24/25 (src/nnue/enyo/enyo_halfka_model.hpp
// at 6fba1be), verbatim: input_set 1 is defined to reproduce it.
constexpr std::array<uint16_t, 64> ARCH25_KING_BUCKETS = {
    31, 30, 29, 28, 28, 29, 30, 31,
    27, 26, 25, 24, 24, 25, 26, 27,
    23, 22, 21, 20, 20, 21, 22, 23,
    19, 18, 17, 16, 16, 17, 18, 19,
    15, 14, 13, 12, 12, 13, 14, 15,
    11, 10,  9,  8,  8,  9, 10, 11,
     7,  6,  5,  4,  4,  5,  6,  7,
     3,  2,  1,  0,  0,  1,  2,  3,
};

constexpr int arch25_feature_index(int pt, int piece_color, int enyo_sq, int enyo_kingsq, int view) {
    const int sq      = enyo_sq ^ 63;
    const int kingsq  = enyo_kingsq ^ 63;
    const int piece   = ((pt - 1) << 1) | piece_color;
    const int channel = 6 * ((piece ^ view) & 0x1) + (piece >> 1);
    const int orient  = (7 * !(kingsq & 4)) ^ (56 * view);
    return ARCH25_KING_BUCKETS[static_cast<size_t>(orient ^ kingsq)] * 12 * 64
        + channel * 64 + (orient ^ sq);
}

TEST(enyo_halfka, matches_the_architecture_25_feature_index) {
    using nnue::enyo_halfka::make_index;
    int mismatches = 0;
    for (int view = white; view <= black; ++view)
        for (int king_sq = 0; king_sq < 64; ++king_sq)
            for (int color = white; color <= black; ++color)
                for (int pt = pawn; pt <= static_cast<int>(king); ++pt)
                    for (int sq = 0; sq < 64; ++sq) {
                        const auto index = make_index(
                            static_cast<Color>(view), static_cast<square_t>(sq),
                            static_cast<PieceType>(pt), static_cast<Color>(color),
                            static_cast<square_t>(king_sq));
                        mismatches += static_cast<int>(index)
                            != arch25_feature_index(pt, color, sq, king_sq, view);
                        EXPECT_LT(index, nnue::enyo_halfka::dimensions);
                    }
    EXPECT_EQ(mismatches, 0);
    EXPECT_EQ(nnue::enyo_halfka::dimensions, 24'576U);
}

TEST(enyo_halfka, worked_examples) {
    using nnue::enyo_halfka::make_index;
    // White pawn e2, white king e1, white's view: bucket 0, own pawn plane,
    // square e2 (a8 = 0) = 52.
    EXPECT_EQ(make_index(white, e2, pawn, white, e1), 52U);
    // Black's view mirrors it: black pawn e7, black king e8.
    EXPECT_EQ(make_index(black, e7, pawn, black, e8), 52U);
    // Opponent pieces sit six planes up.
    EXPECT_EQ(make_index(white, e7, pawn, black, e1), 6U * 64 + 12);
    // King on d1: files mirror (e2 -> d2 = 51), bucket stays 0.
    EXPECT_EQ(make_index(white, e2, pawn, white, d1), 51U);
    // King g3: rank 3 from white's side, file g -> bucket 4 * 2 + 2 = 10;
    // the two kings keep separate planes (own 5, opponent 11).
    EXPECT_EQ(make_index(white, g3, king, white, g3), 10U * 768 + 5 * 64 + 46);
    EXPECT_EQ(make_index(white, g8, king, black, g3), 10U * 768 + 11 * 64 + 6);
    // The same position from black's side (king g6): bucket 10 again.
    EXPECT_EQ(make_index(black, g6, king, black, g6), 10U * 768 + 5 * 64 + 46);
}

namespace {

template <typename T>
std::vector<T> decode_leb128(const unsigned char * p, size_t size, size_t count) {
    std::vector<T> values;
    values.reserve(count);
    size_t i = 0;
    while (i < size) {
        int64_t value = 0;
        int shift = 0;
        unsigned byte = 0;
        do {
            byte = p[i++];
            value |= static_cast<int64_t>(byte & 0x7f) << shift;
            shift += 7;
        } while (byte & 0x80);
        if (byte & 0x40)
            value -= int64_t{1} << shift;
        values.push_back(static_cast<T>(value));
    }
    EXPECT_EQ(values.size(), count);
    return values;
}

template <typename T>
void append_leb128(std::vector<unsigned char> & out, const std::vector<T> & values) {
    std::vector<unsigned char> encoded;
    for (const T v : values) {
        int64_t value = v;
        for (;;) {
            const auto byte = static_cast<unsigned char>(value & 0x7f);
            value >>= 7;
            if ((value == 0 && !(byte & 0x40)) || (value == -1 && (byte & 0x40))) {
                encoded.push_back(byte);
                break;
            }
            encoded.push_back(byte | 0x80);
        }
    }
    const auto size = static_cast<uint32_t>(encoded.size());
    for (size_t i = 0; i < 4; ++i)
        out.push_back(static_cast<unsigned char>((size >> (8 * i)) & 0xff));
    out.insert(out.end(), encoded.begin(), encoded.end());
}

size_t threat_rows_of(const std::vector<unsigned char> & blob) {
    const bool pairs = read_u32(blob, payload_offset(blob) + 4) == nnue::THREATS_FULL_AND_PAWN_PAIRS;
    return nnue::full_threats::dimensions + (pairs ? nnue::pawn_pairs::dimensions : 0);
}

// The embedded default (input_set 0) rewritten as an input_set-1 net: every
// Enyo HalfKA row takes the HalfKAv2_hm row of the same (oriented king,
// piece, square), both kings the shared king plane. The two nets compute the
// same function, so the twin must evaluate every position as its source.
const std::vector<unsigned char> & enyo_halfka_twin_of_default() {
    static const std::vector<unsigned char> twin = [] {
        constexpr size_t buckets = nnue::output_buckets;
        const auto good = embedded_blob();
        const size_t hidden = hidden_of(good);
        const size_t layout = payload_offset(good);
        const size_t biases = layout + layout_block;
        size_t offset = biases + 2 * hidden;

        const uint32_t weights_size = read_u32(good, offset);
        const auto weights = decode_leb128<int16_t>(
            good.data() + offset + 4, weights_size, nnue::halfka_v2_hm::dimensions * hidden);
        offset += 4 + weights_size;
        const uint32_t psqt_size = read_u32(good, offset);
        const auto psqt = decode_leb128<int32_t>(
            good.data() + offset + 4, psqt_size, nnue::halfka_v2_hm::dimensions * buckets);
        offset += 4 + psqt_size;

        constexpr size_t rows = nnue::enyo_halfka::dimensions;
        std::vector<int64_t> source(rows, -1);
        int conflicts = 0;
        for (int view = white; view <= black; ++view)
            for (int king_sq = 0; king_sq < 64; ++king_sq)
                for (int color = white; color <= black; ++color)
                    for (int pt = pawn; pt <= static_cast<int>(king); ++pt)
                        for (int sq = 0; sq < 64; ++sq) {
                            const auto args = std::tuple{
                                static_cast<Color>(view), static_cast<square_t>(sq),
                                static_cast<PieceType>(pt), static_cast<Color>(color),
                                static_cast<square_t>(king_sq)};
                            const auto e = std::apply(nnue::enyo_halfka::make_index, args);
                            const auto f = std::apply(nnue::halfka_v2_hm::make_index, args);
                            if (source[e] >= 0 && source[e] != f)
                                ++conflicts;
                            source[e] = f;
                        }
        EXPECT_EQ(conflicts, 0);
        EXPECT_EQ(std::ranges::count(source, -1), 0);

        std::vector<int16_t> twin_weights(rows * hidden);
        std::vector<int32_t> twin_psqt(rows * buckets);
        for (size_t row = 0; row < rows; ++row) {
            const auto from = static_cast<size_t>(source[row]);
            std::copy_n(weights.begin() + static_cast<std::ptrdiff_t>(from * hidden), hidden,
                        twin_weights.begin() + static_cast<std::ptrdiff_t>(row * hidden));
            std::copy_n(psqt.begin() + static_cast<std::ptrdiff_t>(from * buckets), buckets,
                        twin_psqt.begin() + static_cast<std::ptrdiff_t>(row * buckets));
        }

        std::vector<unsigned char> net(good.begin(), good.begin() + static_cast<std::ptrdiff_t>(offset - 4 - psqt_size - 4 - weights_size));
        patch_u32(net, layout, nnue::INPUT_SET_ENYO_HALFKA);
        append_leb128(net, twin_weights);
        append_leb128(net, twin_psqt);
        net.insert(net.end(), good.begin() + static_cast<std::ptrdiff_t>(offset), good.end());
        reseal(net);
        return net;
    }();
    return twin;
}

} // namespace

std::vector<unsigned char> default_with_pair_rows(std::optional<int> weight_range) {
    constexpr size_t buckets = nnue::output_buckets;
    constexpr size_t threats = nnue::full_threats::dimensions;
    const auto good = embedded_blob();
    const size_t hidden = hidden_of(good);
    const size_t layout = payload_offset(good);
    const size_t rows = threat_rows_of(good);
    size_t offset = layout + layout_block + 2 * hidden;
    for (int section = 0; section < 2; ++section)
        offset += 4 + read_u32(good, offset);
    std::vector<unsigned char> net(
        good.begin(), good.begin() + static_cast<std::ptrdiff_t>(offset + threats * hidden));
    offset += rows * hidden;
    const uint32_t psqt_size = read_u32(good, offset);
    auto psqt = decode_leb128<int32_t>(good.data() + offset + 4, psqt_size, rows * buckets);
    psqt.resize(threats * buckets);

    patch_u32(net, layout + 4, weight_range ? nnue::THREATS_FULL_AND_PAWN_PAIRS : nnue::THREATS_FULL);
    if (weight_range) {
        constexpr size_t pairs = nnue::pawn_pairs::dimensions;
        std::mt19937 rng(11);
        std::uniform_int_distribution<int> weight(-*weight_range, *weight_range);
        for (size_t i = 0; i < pairs * hidden; ++i)
            net.push_back(static_cast<unsigned char>(static_cast<int8_t>(weight(rng))));
        for (size_t i = 0; i < pairs * buckets; ++i)
            psqt.push_back(100 * weight(rng));
    }
    append_leb128(net, psqt);
    net.insert(net.end(), good.begin() + static_cast<std::ptrdiff_t>(offset + 4 + psqt_size), good.end());
    reseal(net);
    return net;
}

TEST(native_net, empty_pawn_pairs_evaluate_as_their_parent) {
    const RestoreDefaultNet restore;
    const auto fens = parity_positions();
    auto loaded = load_net_bytes(default_with_pair_rows(std::nullopt));
    ASSERT_EQ(loaded.status, nnue::LoadStatus::loaded) << loaded.error;
    EXPECT_FALSE(nnue::uses_pawn_pairs());
    const auto expected = fresh_evaluations(fens);
    loaded = load_net_bytes(default_with_pair_rows(0));
    ASSERT_EQ(loaded.status, nnue::LoadStatus::loaded) << loaded.error;
    EXPECT_TRUE(nnue::uses_pawn_pairs());
    EXPECT_EQ(fresh_evaluations(fens), expected);
}

TEST(native_net, pawn_pairs_random_tree_incremental_matches_refresh) {
    const RestoreDefaultNet restore;
    const auto fens = parity_positions();
    auto loaded = load_net_bytes(default_with_pair_rows(std::nullopt));
    ASSERT_EQ(loaded.status, nnue::LoadStatus::loaded) << loaded.error;
    EXPECT_FALSE(nnue::uses_pawn_pairs());
    const auto without = fresh_evaluations(fens);
    loaded = load_net_bytes(default_with_pair_rows(8));
    ASSERT_EQ(loaded.status, nnue::LoadStatus::loaded) << loaded.error;
    EXPECT_NE(fresh_evaluations(fens), without);
    EXPECT_GT(audit_random_trees(), 1000);
    for (const char * fen : {
             "4k3/2p1p3/8/1P1P1P2/2p1p1p1/8/1P1P1P2/4K3 b - - 0 1",
             "3k4/1P3P2/8/2pPp3/8/8/1p3p2/3K4 w - c6 0 1"}) {
        Board b{fen};
        const auto live = std::make_unique<nnue::Net>();
        live->refresh();
        int checked = 0;
        std::mt19937 rng(5);
        if (b.side == white)
            audit_tree<white>(b, *live, rng, 4, checked);
        else
            audit_tree<black>(b, *live, rng, 4, checked);
        EXPECT_GT(checked, 0) << fen;
    }
}

TEST(native_net, enyo_halfka_twin_evaluates_as_its_source) {
    const RestoreDefaultNet restore;
    const auto fens = parity_positions();
    load_default_net();
    const auto expected = fresh_evaluations(fens);

    const auto & twin = enyo_halfka_twin_of_default();
    const auto loaded = load_blob(twin);
    ASSERT_EQ(loaded.status, nnue::LoadStatus::loaded) << loaded.error;
    EXPECT_GT(twin.size(), embedded_blob().size());
    const auto actual = fresh_evaluations(fens);
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < fens.size(); ++i)
        ASSERT_EQ(actual[i], expected[i]) << fens[i];
}

TEST(native_net, enyo_halfka_random_tree_incremental_matches_refresh) {
    const RestoreDefaultNet restore;
    const auto loaded = load_blob(enyo_halfka_twin_of_default());
    ASSERT_EQ(loaded.status, nnue::LoadStatus::loaded) << loaded.error;
    EXPECT_GT(audit_random_trees(), 1000);
    // King moves that keep the bucket but flip the files (d1-e1), cross the
    // board's centre, castle and capture.
    const char * fens[] = {
        "4k3/8/8/8/8/8/3PPP2/3K4 w - - 0 1",
        "r3k2r/pppqppbp/2np1np1/8/8/2NP1NP1/PPPQPPBP/R3K2R w KQkq - 0 1",
        "8/8/2k5/3pP3/3Kp3/8/8/8 w - - 0 1",
    };
    for (const char * fen : fens) {
        Board b{fen};
        const auto live = std::make_unique<nnue::Net>();
        live->refresh();
        int checked = 0;
        std::mt19937 rng(5);
        if (b.side == white)
            audit_tree<white>(b, *live, rng, 4, checked);
        else
            audit_tree<black>(b, *live, rng, 4, checked);
        EXPECT_GT(checked, 0) << fen;
    }
}

// A trained input_set-1 net (e.g. the trainer's smoke export) through the
// same search-shaped incremental audit.
TEST(native_net, trained_enyo_halfka_net_incremental_matches_refresh) {
    const char * path = std::getenv("ENYO_NNUE_INPUT_SET1_TEST_FILE");
    if (!path || !fs::exists(path))
        GTEST_SKIP() << "ENYO_NNUE_INPUT_SET1_TEST_FILE (an architecture-26 input_set-1 net) is not available";
    const RestoreDefaultNet restore;
    const auto loaded = nnue::load_enyo_network(path);
    ASSERT_EQ(loaded.status, nnue::LoadStatus::loaded) << loaded.error;
    EXPECT_GT(audit_random_trees(), 1000);
}

// A net that is input_set 1 on disk must not load as input_set 0, and the
// reverse: the HalfKA row counts differ, so the payload cannot fit a layout
// block that says otherwise.
TEST(network_loader, payload_of_another_layout_is_rejected) {
    const RestoreDefaultNet restore;
    auto net = enyo_halfka_twin_of_default();
    patch_u32(net, payload_offset(net), nnue::INPUT_SET_HALFKAV2_HM);
    reseal(net);
    const auto generation = nnue::generation();
    EXPECT_EQ(load_net_bytes(net).status, nnue::LoadStatus::invalid);
    EXPECT_EQ(nnue::generation(), generation);
}

// --- Architecture-26 fc0_out 64 and bucket_scheme 1 ----------------------------

TEST(layer_stack_bucket, piece_count_and_phase) {
    using nnue::BucketScheme;
    using nnue::layer_stack_bucket;
    const auto buckets = [](const char * fen) {
        const Board b{fen};
        return std::pair{layer_stack_bucket(BucketScheme::piece_count, b),
                         layer_stack_bucket(BucketScheme::phase, b)};
    };
    // 32 pieces, phase 24.
    EXPECT_EQ(buckets("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
              std::pair(size_t{7}, size_t{7}));
    // Pawn ending: 8 pieces, phase 0.
    EXPECT_EQ(buckets("8/2p5/3p4/1P1Pp1k1/4P3/5K2/8/8 w - - 0 40"),
              std::pair(size_t{1}, size_t{0}));
    // Queens and rooks with pawns: 18 pieces, phase 2 * 4 + 2 * 2 = 12.
    EXPECT_EQ(buckets("3rk3/pppq1ppp/8/8/8/8/PPPQ1PPP/3RK3 w - - 0 1"),
              std::pair(size_t{4}, size_t{3}));
    // Bare kings and one knight: phase 1, bucket 0; phase 3 still 0, 4 is 1.
    EXPECT_EQ(buckets("4k3/8/8/8/8/8/8/3NK3 w - - 0 1").second, 0U);
    EXPECT_EQ(buckets("4k3/8/8/8/8/8/8/2BNK1N1 w - - 0 1").second, 0U);
    EXPECT_EQ(buckets("4k3/8/8/8/8/8/8/2RNK1N1 w - - 0 1").second, 1U);
    // Promoted queens clamp at 24: four queens on top of the start material.
    EXPECT_EQ(buckets("qqbqkbnr/pp1ppppp/8/8/8/8/PP1PPPPP/QQBQKBNR w Kk - 0 1").second, 7U);
    // Phase 21 is bucket 6, 22 bucket 7.
    EXPECT_EQ(buckets("r1bqkb1r/pppppppp/8/8/8/8/PPPPPPPP/R1BQKBNR w KQkq - 0 1").second, 6U);
    EXPECT_EQ(buckets("r1bqkbnr/pppppppp/8/8/8/8/PPPPPPPP/R1BQKBNR w KQkq - 0 1").second, 7U);
}

namespace {

// `source` (a 32-wide architecture-26 net) rewritten with fc0_out 64: fc0
// outputs 0-29 keep their rows, the passthrough pair 30/31 moves to 62/63,
// outputs 30-61 are zero, and fc1/fc2 read every moved activation from its
// new column. A zero output contributes nothing, so the wide net computes the
// same function as its source.
std::vector<unsigned char> widened_fc0(const std::vector<unsigned char> & source) {
    const size_t hidden = hidden_of(source);
    constexpr size_t narrow = nnue::LayerStack::fc0_out;
    constexpr size_t wide = nnue::WideLayerStack::fc0_out;
    constexpr size_t fc1_out = nnue::LayerStack::fc1_out;
    const size_t layout = payload_offset(source);
    EXPECT_EQ(read_u32(source, layout + 20), narrow);

    size_t offset = layout + layout_block + 2 * hidden;
    offset += 4 + read_u32(source, offset);            // HalfKA weights
    offset += 4 + read_u32(source, offset);            // HalfKA PSQT
    offset += threat_rows_of(source) * hidden;
    offset += 4 + read_u32(source, offset);            // threat PSQT
    std::vector<unsigned char> net(source.begin(), source.begin() + static_cast<std::ptrdiff_t>(offset));
    patch_u32(net, layout + 20, static_cast<uint32_t>(wide));

    const auto moved = [](size_t output) { return output < narrow - 2 ? output : output + wide - narrow; };
    for (size_t stack = 0; stack < nnue::output_buckets; ++stack) {
        const unsigned char * from = source.data() + offset;
        const auto take = [&from](size_t bytes) {
            const unsigned char * at = from;
            from += bytes;
            return at;
        };
        const auto * fc0_biases = take(4 * narrow);
        const auto * fc0_weights = take(narrow * hidden);
        const auto * fc1_biases = take(4 * fc1_out);
        const auto * fc1_weights = take(fc1_out * 2 * narrow);
        const auto * fc2_bias = take(4);
        const auto * fc2_weights = take(2 * narrow + 2 * fc1_out);
        offset = static_cast<size_t>(from - source.data());

        std::vector<unsigned char> biases(4 * wide), weights(wide * hidden);
        std::vector<unsigned char> fc1(fc1_out * 2 * wide), fc2(2 * wide + 2 * fc1_out);
        for (size_t o = 0; o < narrow; ++o) {
            std::memcpy(biases.data() + 4 * moved(o), fc0_biases + 4 * o, 4);
            std::memcpy(weights.data() + moved(o) * hidden, fc0_weights + o * hidden, hidden);
            for (size_t r = 0; r < fc1_out; ++r) {
                fc1[r * 2 * wide + moved(o)] = fc1_weights[r * 2 * narrow + o];
                fc1[r * 2 * wide + wide + moved(o)] = fc1_weights[r * 2 * narrow + narrow + o];
            }
            fc2[moved(o)] = fc2_weights[o];
            fc2[wide + moved(o)] = fc2_weights[narrow + o];
        }
        std::copy_n(fc2_weights + 2 * narrow, 2 * fc1_out, fc2.begin() + 2 * wide);

        net.insert(net.end(), biases.begin(), biases.end());
        net.insert(net.end(), weights.begin(), weights.end());
        net.insert(net.end(), fc1_biases, fc1_biases + 4 * fc1_out);
        net.insert(net.end(), fc1.begin(), fc1.end());
        net.insert(net.end(), fc2_bias, fc2_bias + 4);
        net.insert(net.end(), fc2.begin(), fc2.end());
    }
    EXPECT_EQ(offset, source.size());
    reseal(net);
    return net;
}

std::vector<unsigned char> with_bucket_scheme(std::vector<unsigned char> net, uint32_t scheme) {
    patch_u32(net, payload_offset(net) + 28, scheme);
    reseal(net);
    return net;
}

} // namespace

TEST(native_net, fc0_64_twin_evaluates_as_its_source) {
    const RestoreDefaultNet restore;
    const auto fens = parity_positions();
    load_default_net();
    const auto expected = fresh_evaluations(fens);

    const auto wide = widened_fc0(embedded_blob());
    const auto loaded = load_blob(wide);
    ASSERT_EQ(loaded.status, nnue::LoadStatus::loaded) << loaded.error;
    const auto actual = fresh_evaluations(fens);
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < fens.size(); ++i)
        ASSERT_EQ(actual[i], expected[i]) << fens[i];
    EXPECT_GT(audit_random_trees(), 1000);
}

TEST(native_net, fc0_64_enyo_halfka_twin_evaluates_as_its_source) {
    const RestoreDefaultNet restore;
    const auto fens = parity_positions();
    load_default_net();
    const auto expected = fresh_evaluations(fens);

    const auto loaded = load_blob(widened_fc0(enyo_halfka_twin_of_default()));
    ASSERT_EQ(loaded.status, nnue::LoadStatus::loaded) << loaded.error;
    const auto actual = fresh_evaluations(fens);
    for (size_t i = 0; i < fens.size(); ++i)
        ASSERT_EQ(actual[i], expected[i]) << fens[i];
}

// The default under the other bucket scheme picks other stacks, so it must
// evaluate as the default exactly where both schemes pick the same bucket and
// differ elsewhere; the same holds for its fc0-64 twin.
TEST(native_net, phase_buckets_select_stack_and_psqt) {
    using nnue::BucketScheme;
    using nnue::layer_stack_bucket;
    const RestoreDefaultNet restore;
    const auto fens = parity_positions();
    load_default_net();
    const auto expected = fresh_evaluations(fens);

    const auto bytes = embedded_blob();
    const uint32_t other = read_u32(bytes, payload_offset(bytes) + 28) == nnue::BUCKET_SCHEME_PHASE
        ? nnue::BUCKET_SCHEME_PIECE_COUNT
        : nnue::BUCKET_SCHEME_PHASE;
    const auto switched = with_bucket_scheme(bytes, other);
    for (const auto & net : {switched, widened_fc0(switched)}) {
        const auto loaded = load_blob(net);
        ASSERT_EQ(loaded.status, nnue::LoadStatus::loaded) << loaded.error;
        const auto actual = fresh_evaluations(fens);
        int same_bucket = 0;
        int differ = 0;
        for (size_t i = 0; i < fens.size(); ++i) {
            const Board b{fens[i]};
            if (layer_stack_bucket(BucketScheme::piece_count, b) == layer_stack_bucket(BucketScheme::phase, b)) {
                ++same_bucket;
                ASSERT_EQ(actual[i], expected[i]) << fens[i];
            } else {
                differ += actual[i] != expected[i];
            }
        }
        EXPECT_GT(same_bucket, 50);
        EXPECT_GT(differ, 50);
        EXPECT_GT(audit_random_trees(), 1000);
    }
}

// --- Architecture-26 hidden 1280 ------------------------------------------------

namespace {

// `source` (a 1024-wide architecture-26 net, any input set, fc0_out and
// bucket scheme) rewritten with hidden 1280. Accumulator lane i of the first
// half stays at i, lane 512 + i of the second moves to 640 + i, and fc0 reads
// each moved product from its new column; the new lanes 512-639 and 1152-1279
// are zero, so their products are zero and the twin computes its source's
// function. With `fill` the new lanes copy lanes 0-127 and 512-639 and fc0
// reads their products like those of lanes 0-127: a different function, but
// one whose every lane is live, for incremental-versus-refresh audits.
std::vector<unsigned char> widened_hidden(const std::vector<unsigned char> & source, bool fill) {
    constexpr size_t narrow = nnue::hidden_size;
    constexpr size_t wide = nnue::hidden_size_1280;
    constexpr size_t fc1_out = nnue::LayerStack::fc1_out;
    const size_t layout = payload_offset(source);
    EXPECT_EQ(read_u32(source, layout + 8), narrow);
    const size_t fc0_out = read_u32(source, layout + 20);
    const size_t rows = read_u32(source, layout) == nnue::INPUT_SET_ENYO_HALFKA
        ? size_t{nnue::enyo_halfka::dimensions}
        : size_t{nnue::halfka_v2_hm::dimensions};

    // Lane `to` of the wide accumulator and the narrow lane it takes, if any.
    const auto lane_source = [fill](size_t to) -> std::optional<size_t> {
        const size_t half = to < wide / 2 ? 0 : 1;
        const size_t i = to - half * wide / 2;
        if (i < narrow / 2)
            return half * narrow / 2 + i;
        if (fill)
            return half * narrow / 2 + i - narrow / 2;
        return std::nullopt;
    };
    // Same for fc0's input columns: per perspective the products of lanes
    // [0, H/2), which follow the first half's lanes.
    const auto column_source = [&](size_t to) -> std::optional<size_t> {
        const size_t perspective = to < wide / 2 ? 0 : 1;
        const auto lane = lane_source(to - perspective * wide / 2);
        if (!lane)
            return std::nullopt;
        return perspective * narrow / 2 + *lane;
    };
    const auto widen_rows = [&]<typename T>(const T * from, size_t count) {
        std::vector<T> out(count * wide);
        for (size_t row = 0; row < count; ++row)
            for (size_t to = 0; to < wide; ++to)
                if (const auto lane = lane_source(to))
                    out[row * wide + to] = from[row * narrow + *lane];
        return out;
    };
    const auto append = [](std::vector<unsigned char> & net, const auto & values) {
        const auto * bytes = reinterpret_cast<const unsigned char *>(values.data());
        net.insert(net.end(), bytes, bytes + values.size() * sizeof(values[0]));
    };

    size_t offset = layout + layout_block;
    std::vector<unsigned char> net(source.begin(), source.begin() + static_cast<std::ptrdiff_t>(offset));
    patch_u32(net, layout + 8, static_cast<uint32_t>(wide));

    std::vector<int16_t> biases(narrow);
    std::memcpy(biases.data(), source.data() + offset, 2 * narrow);
    offset += 2 * narrow;
    append(net, widen_rows(biases.data(), 1));

    const uint32_t weights_size = read_u32(source, offset);
    const auto weights = decode_leb128<int16_t>(source.data() + offset + 4, weights_size, rows * narrow);
    offset += 4 + weights_size;
    append_leb128(net, widen_rows(weights.data(), rows));

    const uint32_t psqt_size = read_u32(source, offset);
    net.insert(net.end(), source.begin() + static_cast<std::ptrdiff_t>(offset),
               source.begin() + static_cast<std::ptrdiff_t>(offset + 4 + psqt_size));
    offset += 4 + psqt_size;

    const auto * threats = reinterpret_cast<const int8_t *>(source.data() + offset);
    const size_t threat_rows = threat_rows_of(source);
    append(net, widen_rows(threats, threat_rows));
    offset += threat_rows * narrow;
    const uint32_t threat_psqt_size = read_u32(source, offset);
    net.insert(net.end(), source.begin() + static_cast<std::ptrdiff_t>(offset),
               source.begin() + static_cast<std::ptrdiff_t>(offset + 4 + threat_psqt_size));
    offset += 4 + threat_psqt_size;

    const size_t rest = 4 * fc1_out + fc1_out * 2 * fc0_out + 4 + 2 * fc0_out + 2 * fc1_out;
    for (size_t stack = 0; stack < nnue::output_buckets; ++stack) {
        net.insert(net.end(), source.begin() + static_cast<std::ptrdiff_t>(offset),
                   source.begin() + static_cast<std::ptrdiff_t>(offset + 4 * fc0_out));
        offset += 4 * fc0_out;
        const auto * fc0 = reinterpret_cast<const int8_t *>(source.data() + offset);
        std::vector<int8_t> rows_wide(fc0_out * wide);
        for (size_t o = 0; o < fc0_out; ++o)
            for (size_t to = 0; to < wide; ++to)
                if (const auto column = column_source(to))
                    rows_wide[o * wide + to] = fc0[o * narrow + *column];
        append(net, rows_wide);
        offset += fc0_out * narrow;
        net.insert(net.end(), source.begin() + static_cast<std::ptrdiff_t>(offset),
                   source.begin() + static_cast<std::ptrdiff_t>(offset + rest));
        offset += rest;
    }
    EXPECT_EQ(offset, source.size());
    reseal(net);
    return net;
}

} // namespace

TEST(native_net, hidden_1280_twin_evaluates_as_its_source) {
    if (!embedded_is_narrow())
        GTEST_SKIP() << "the embedded net is already 1280 wide, so every other test runs the 1280 path";
    const RestoreDefaultNet restore;
    const auto fens = parity_positions();
    load_default_net();
    const auto expected = fresh_evaluations(fens);

    const auto phase = with_bucket_scheme(embedded_blob(), nnue::BUCKET_SCHEME_PHASE);
    ASSERT_EQ(load_blob(phase).status, nnue::LoadStatus::loaded);
    const auto expected_phase = fresh_evaluations(fens);

    const std::pair<std::vector<unsigned char>, const std::vector<int> *> sources[] = {
        {embedded_blob(), &expected},
        {widened_fc0(embedded_blob()), &expected},
        {enyo_halfka_twin_of_default(), &expected},
        {widened_fc0(phase), &expected_phase},
    };
    for (const auto & [source, evals] : sources) {
        const auto twin = widened_hidden(source, false);
        const auto loaded = load_blob(twin);
        ASSERT_EQ(loaded.status, nnue::LoadStatus::loaded) << loaded.error;
        const auto actual = fresh_evaluations(fens);
        ASSERT_EQ(actual.size(), evals->size());
        for (size_t i = 0; i < fens.size(); ++i)
            ASSERT_EQ(actual[i], (*evals)[i]) << fens[i];
    }
    EXPECT_GT(audit_random_trees(), 1000);
}

// Every lane of the filled twin is live, so the new lanes go through the
// incremental updates, the pairwise product and fc0 too.
TEST(native_net, hidden_1280_all_lanes_incremental_matches_refresh) {
    if (!embedded_is_narrow())
        GTEST_SKIP() << "the embedded net is already 1280 wide, so every other test runs the 1280 path";
    const RestoreDefaultNet restore;
    const auto fens = parity_positions();
    load_default_net();
    const auto narrow = fresh_evaluations(fens);
    for (const auto & source : {embedded_blob(), widened_fc0(enyo_halfka_twin_of_default())}) {
        const auto loaded = load_blob(widened_hidden(source, true));
        ASSERT_EQ(loaded.status, nnue::LoadStatus::loaded) << loaded.error;
        const auto wide = fresh_evaluations(fens);
        size_t differ = 0;
        for (size_t i = 0; i < fens.size(); ++i)
            differ += wide[i] != narrow[i];
        EXPECT_GT(differ, fens.size() / 2);
        EXPECT_GT(audit_random_trees(), 1000);
    }
}

// Switching between nets of both widths in one State reallocates its plies
// and evaluates each net as a fresh State does.
TEST(native_net, hidden_switch_reuses_state) {
    if (!embedded_is_narrow())
        GTEST_SKIP() << "the embedded net is already 1280 wide, so every other test runs the 1280 path";
    const RestoreDefaultNet restore;
    const auto fens = parity_positions();
    const auto wide_net = widened_hidden(embedded_blob(), true);
    ASSERT_EQ(load_blob(wide_net).status, nnue::LoadStatus::loaded);
    const auto wide = fresh_evaluations(fens);
    load_default_net();
    const auto narrow = fresh_evaluations(fens);

    nnue::State state;
    for (int round = 0; round < 2; ++round) {
        for (size_t i = 0; i < 20; ++i)
            ASSERT_EQ(state.evaluate(Board{fens[i]}, 0), narrow[i]) << fens[i];
        ASSERT_EQ(load_blob(wide_net).status, nnue::LoadStatus::loaded);
        for (size_t i = 0; i < 20; ++i)
            ASSERT_EQ(state.evaluate(Board{fens[i]}, 0), wide[i]) << fens[i];
        load_default_net();
    }
}

// Trained nets of the other layouts (e.g. the trainer's smoke exports),
// colon-separated, through the search-shaped incremental audit.
TEST(native_net, trained_layout_variants_incremental_match_refresh) {
    const char * paths = std::getenv("ENYO_NNUE_VARIANT_TEST_FILES");
    if (!paths || !*paths)
        GTEST_SKIP() << "ENYO_NNUE_VARIANT_TEST_FILES (architecture-26 nets, colon-separated) is not set";
    const RestoreDefaultNet restore;
    for (const auto part : std::views::split(std::string_view{paths}, ':')) {
        const std::string path(part.begin(), part.end());
        const auto loaded = nnue::load_enyo_network(path.c_str());
        ASSERT_EQ(loaded.status, nnue::LoadStatus::loaded) << path << ": " << loaded.error;
        EXPECT_GT(audit_random_trees(), 1000) << path;
    }
}

// A random line biased to king moves, evaluated at every ply by `live` and by
// a fresh Net. The fresh one's refresh cache is empty, so it adds every row
// to the biases: the uncached computation.
template <Color Us>
void walk_king_line(Board & b, nnue::Net & live, std::mt19937 & rng, int plies, int & checked)
{
    const int incremental = live.evaluate(b);
    const auto fresh = std::make_unique<nnue::Net>();
    fresh->refresh();
    ASSERT_EQ(incremental, fresh->evaluate(b)) << b.fen();
    ++checked;
    if (plies == 0)
        return;

    const auto moves = generate_legal_moves<Us>(b);
    if (moves.empty())
        return;
    std::vector<Move> kings;
    for (const Move move : moves)
        if (move.src_piece() == king)
            kings.push_back(move);
    const bool king_move = !kings.empty() && rng() % 4 != 0;
    const Move move = king_move
        ? kings[rng() % kings.size()]
        : *std::next(moves.begin(), static_cast<std::ptrdiff_t>(rng() % moves.size()));
    apply_move<Us, true, true>(b, move, &live);
    walk_king_line<~Us>(b, live, rng, plies - 1, checked);
    revert_move<Us, true, true>(b, &live);
}

// Many lines from each start through one live Net, so the refresh cache holds
// entries left by earlier lines, by other positions and by the other side.
int walk_king_lines(nnue::Net & live, unsigned seed) {
    const char * fens[] = {
        "r3k2r/pppqppbp/2np1np1/8/8/2NP1NP1/PPPQPPBP/R3K2R w KQkq - 0 1",
        "4k3/8/8/8/8/8/3PPP2/3K4 w - - 0 1",
        "8/8/2k5/3pP3/3Kp3/8/8/8 w - - 0 1",
        "r4rk1/1pp2ppp/p1n1bn2/4p3/4P3/1NN1B3/PPP2PPP/2KR3R b - - 0 12",
        "8/5pk1/6p1/3R4/1r6/6P1/5PK1/8 w - - 0 40",
    };
    int checked = 0;
    std::mt19937 rng(seed);
    for (int line = 0; line < 12; ++line) {
        for (const char * fen : fens) {
            Board b{fen};
            if (b.side == white)
                walk_king_line<white>(b, live, rng, 24, checked);
            else
                walk_king_line<black>(b, live, rng, 24, checked);
            if (::testing::Test::HasFatalFailure()) {
                ADD_FAILURE() << "diverged on a line from " << fen;
                return checked;
            }
        }
    }
    return checked;
}

// The refresh cache must give exactly the uncached accumulators for every
// width and input set, and must not carry entries over a net change: each
// net follows one of the same width in the same live Net, so a stale entry
// would show.
TEST(native_net, refresh_cache_matches_uncached_evaluation) {
    const RestoreDefaultNet restore;
    std::vector<std::vector<unsigned char>> nets = {embedded_blob(), enyo_halfka_twin_of_default()};
    if (embedded_is_narrow()) {
        nets.push_back(widened_hidden(embedded_blob(), true));
        nets.push_back(widened_hidden(enyo_halfka_twin_of_default(), true));
    }
    nets.push_back(embedded_blob());
    const auto live = std::make_unique<nnue::Net>();
    live->refresh();
    unsigned seed = 1;
    for (const auto & net : nets) {
        const auto loaded = load_blob(net);
        ASSERT_EQ(loaded.status, nnue::LoadStatus::loaded) << loaded.error;
        EXPECT_GT(walk_king_lines(*live, seed++), 1000);
    }
    for (const char * name : {"ENYO_NNUE_TEST_FILE", "ENYO_NNUE_V16_TEST_FILE"}) {
        const char * path = std::getenv(name);
        if (!path || !fs::exists(path))
            continue;
        const auto loaded = nnue::load_network(path);
        ASSERT_EQ(loaded.status, nnue::LoadStatus::loaded) << loaded.error;
        EXPECT_GT(walk_king_lines(*live, seed++), 1000) << name;
    }
}

} // anon ns

// Syzygy uses a1 = bit 0, Enyo h1 = bit 0.
TEST(syzygy_bbconv, startpos_bitboards) {
    Board b{"startpos"};
    auto p = syzygy::board2pos(b);

    // Ranks 1 and 2 are all white, ranks 7 and 8 all black.
    EXPECT_EQ(p.white,   0x000000000000FFFFULL);
    EXPECT_EQ(p.black,   0xFFFF000000000000ULL);
    // Kings on e1, e8 → bits 4 and 60.
    EXPECT_EQ(p.kings,   (1ULL << 4) | (1ULL << 60));
    // Queens on d1, d8 → bits 3 and 59.
    EXPECT_EQ(p.queens,  (1ULL << 3) | (1ULL << 59));
    // Rooks on a1, h1, a8, h8.
    EXPECT_EQ(p.rooks,   (1ULL << 0) | (1ULL << 7) | (1ULL << 56) | (1ULL << 63));
    // Bishops on c1, f1, c8, f8.
    EXPECT_EQ(p.bishops, (1ULL << 2) | (1ULL << 5) | (1ULL << 58) | (1ULL << 61));
    // Knights on b1, g1, b8, g8.
    EXPECT_EQ(p.knights, (1ULL << 1) | (1ULL << 6) | (1ULL << 57) | (1ULL << 62));
    // Pawns span ranks 2 and 7.
    EXPECT_EQ(p.pawns,   0x00FF00000000FF00ULL);
    EXPECT_TRUE(p.turn);
}

TEST(syzygy_bbconv, asymmetric_a1_bishop) {
    // Only a white bishop on a1. If bbconv mirrored files incorrectly (a1↔h1)
    // this would come out as bit 7 instead of bit 0.
    Board b{"8/8/8/8/8/8/8/B6k w - - 0 1"};
    auto p = syzygy::board2pos(b);

    EXPECT_EQ(p.white,   1ULL << 0);
    EXPECT_EQ(p.bishops, 1ULL << 0);
    EXPECT_EQ(p.pawns, 0ULL);
}

TEST(syzygy_bbconv, asymmetric_h8_bishop) {
    // Black bishop on h8 (plus kings on a1, h1 to keep the FEN legal).
    Board b{"7b/8/8/8/8/8/8/K6k w - - 0 1"};
    auto p = syzygy::board2pos(b);

    // Black set: bishop on h8 (bit 63) + black king on h1 (bit 7).
    EXPECT_EQ(p.black,   (1ULL << 63) | (1ULL << 7));
    EXPECT_EQ(p.bishops, 1ULL << 63);
    // Kings: white on a1 (bit 0), black on h1 (bit 7).
    EXPECT_EQ(p.kings,   (1ULL << 0) | (1ULL << 7));
}

TEST(syzygy_bbconv, krvk_winning_position) {
    // Standard KR vs K sanity position: White K on e1, R on h1, black K on e8.
    Board b{"4k3/8/8/8/8/8/8/4K2R w - - 0 1"};
    auto p = syzygy::board2pos(b);

    EXPECT_EQ(p.white,   (1ULL << 4) | (1ULL << 7));   // e1 | h1
    EXPECT_EQ(p.black,   1ULL << 60);                  // e8
    EXPECT_EQ(p.kings,   (1ULL << 4) | (1ULL << 60));
    EXPECT_EQ(p.rooks,   1ULL << 7);
    EXPECT_EQ(p.queens,  0ULL);
    EXPECT_EQ(p.pawns,   0ULL);
    EXPECT_TRUE(p.turn);
}

// The board keeps an en-passant square only when a capture there is legal,
// so the d4 pawn is needed for e3 to reach the tablebase position.
TEST(syzygy_bbconv, ep_square_conversion) {
    Board capture{"rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3"};
    // e3 in the tablebase's A1=0 layout: rank index 2, file 4.
    EXPECT_EQ(syzygy::board2pos(capture).ep, 20u);

    Board no_capture{"rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"};
    EXPECT_EQ(syzygy::board2pos(no_capture).ep, 0u);
}

TEST(syzygy_bbconv, no_ep_square_stays_tablebase_sentinel) {
    Board b{"startpos"};
    auto p = syzygy::board2pos(b);

    EXPECT_EQ(p.ep, 0u);
}

TEST(syzygy_root, filters_root_promotions_that_lose_wdl) {
    if (!init_test_syzygy(6))
        GTEST_SKIP() << "6-man Syzygy tablebases not available";

    Board b{"8/8/8/8/1k6/2n1KP2/p7/5R2 b - - 0 77"};
    if (!tables_cover(b))
        GTEST_SKIP() << "the 6-man tables for this position are incomplete";
    const auto legal = generate_legal_moves<black>(b);
    const auto winning = syzygy::root_WDL_filter(b, legal);

    auto knight_move = uci_to_move(b, "c3b1");
    auto promotion = uci_to_move(b, "a2a1q");
    ASSERT_TRUE(knight_move);
    ASSERT_TRUE(promotion);

    const auto contains = [&](Move move) {
        return std::ranges::any_of(winning, [&](Move candidate) {
            return candidate == move;
        });
    };

    EXPECT_TRUE(contains(*knight_move));
    EXPECT_FALSE(contains(*promotion));
    EXPECT_EQ(b.fen(), "8/8/8/8/1k6/2n1KP2/p7/5R2 b - - 0 77");
}

TEST(syzygy_root, dtz_returns_move_for_lost_root_position) {
    if (!init_test_syzygy(3))
        GTEST_SKIP() << "Syzygy tablebases not available";

    Board b{"6k1/2Q5/5K2/8/8/8/8/8 b - - 10 96"};
    syzygy::Status status = syzygy::Status::Error;
    const auto [score, move] = syzygy::DTZ_probe(b, status);

    EXPECT_EQ(status, syzygy::Status::Loss);
    EXPECT_EQ(score, Value::tb_loss_in_max_ply);
    ASSERT_TRUE(move);
    const auto legal = generate_legal_moves<black>(b);
    EXPECT_TRUE(std::ranges::any_of(legal, [&](Move candidate) {
        return candidate == move;
    }));
}

TEST(syzygy_root, root_moves_reports_complete_dtz_candidates) {
    if (!init_test_syzygy(3))
        GTEST_SKIP() << "Syzygy tablebases not available";

    Board b{"6k1/2Q5/5K2/8/8/8/8/8 b - - 10 96"};
    const auto legal = generate_legal_moves<black>(b);
    bool complete = false;
    const auto moves = syzygy::root_moves(b, legal, &complete);

    ASSERT_TRUE(complete);
    ASSERT_EQ(moves.size(), legal.size());
    EXPECT_TRUE(std::ranges::all_of(moves, [](const auto & move) {
        return move.dtz >= 0;
    }));
    EXPECT_TRUE(std::ranges::any_of(moves, [](const auto & move) {
        return move.status == syzygy::Status::Loss;
    }));
}

TEST(syzygy_root, piece_count_boundaries) {
    if (!init_test_syzygy(6))
        GTEST_SKIP() << "6-man Syzygy tablebases not available";
    ASSERT_LT(syzygy::largest(), 7u);

    {
        Board b{"8/8/8/3n4/1k6/5P2/4K3/R7 b - - 0 79"};
        if (!tables_cover(b))
            GTEST_SKIP() << "the 6-man tables for this position are incomplete";
        ASSERT_EQ(count_bits(b.color_bb[white] | b.color_bb[black]), 5);

        syzygy::Status status = syzygy::Status::Error;
        const auto [score, move] = syzygy::DTZ_probe(b, status);

        EXPECT_EQ(syzygy::WDL_probe(b), syzygy::Status::Loss);
        EXPECT_EQ(status, syzygy::Status::Loss);
        EXPECT_EQ(score, Value::tb_loss_in_max_ply);
        EXPECT_TRUE(move);
    }

    {
        Board b{"8/8/8/8/1k6/2n1KP2/p7/5R2 b - - 0 77"};
        ASSERT_EQ(count_bits(b.color_bb[white] | b.color_bb[black]), 6);

        syzygy::Status status = syzygy::Status::Error;
        const auto [score, move] = syzygy::DTZ_probe(b, status);
        const auto legal = generate_legal_moves<black>(b);
        bool filter_complete = false;
        const auto filtered = syzygy::root_WDL_filter(b, legal, &filter_complete);

        EXPECT_EQ(syzygy::WDL_probe(b), syzygy::Status::Win);
        if (move) {
            EXPECT_EQ(status, syzygy::Status::Win);
            EXPECT_EQ(score, Value::tb_win_in_max_ply);
            EXPECT_TRUE(std::ranges::any_of(legal, [&](Move candidate) {
                return candidate == move;
            }));
        } else {
            EXPECT_EQ(status, syzygy::Status::Error);
            EXPECT_EQ(score, 0);
        }
        EXPECT_TRUE(filter_complete);
        EXPECT_EQ(filtered.size(), 1u);
    }

    {
        Board b{"8/8/8/8/1k6/2n1KP2/p7/4NR2 b - - 0 77"};
        ASSERT_EQ(count_bits(b.color_bb[white] | b.color_bb[black]), 7);

        syzygy::Status status = syzygy::Status::Error;
        const auto [score, move] = syzygy::DTZ_probe(b, status);
        const auto legal = generate_legal_moves<black>(b);
        bool filter_complete = true;
        const auto filtered = syzygy::root_WDL_filter(b, legal, &filter_complete);

        EXPECT_EQ(syzygy::WDL_probe(b), syzygy::Status::Error);
        EXPECT_EQ(status, syzygy::Status::Error);
        EXPECT_EQ(score, 0);
        EXPECT_FALSE(move);
        EXPECT_FALSE(filter_complete);
        EXPECT_EQ(filtered.size(), legal.size());
    }
}

TEST(syzygy_root, resolve_path_ignores_hidden_staging_dirs) {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto root = fs::temp_directory_path() / std::format("enyo_tb_root_{}", stamp);
    const auto hidden = root / ".6-dtz";
    const auto visible = root / "6-wdl";
    const auto nested_visible = root / "6-dtz" / "6-dtz";
    fs::create_directories(hidden);
    fs::create_directories(visible);
    fs::create_directories(nested_visible);

    {
        std::ofstream file(hidden / "KQvK.rtbw", std::ios::binary);
        file << std::string(16, '\0');
    }
    {
        std::ofstream file(visible / "KRvK.rtbw", std::ios::binary);
        file << std::string(16, '\0');
    }
    {
        std::ofstream file(nested_visible / "KQvK.rtbz", std::ios::binary);
        file << std::string(16, '\0');
    }

    const auto resolved = syzygy::resolve_path(root.string());
    EXPECT_NE(resolved.find(visible.string()), std::string::npos) << resolved;
    EXPECT_NE(resolved.find(nested_visible.string()), std::string::npos) << resolved;
    EXPECT_EQ(resolved.find(hidden.string()), std::string::npos) << resolved;

    fs::remove_all(root);
}

TEST(syzygy_root, init_rejects_explicit_incomplete_tablebase_dir) {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto root = fs::temp_directory_path() / std::format("enyo_incomplete_tb_{}", stamp);
    fs::create_directories(root);
    {
        std::ofstream file(root / "KQvK.rtbw", std::ios::binary);
        file.put('\0');
    }

    EXPECT_FALSE(syzygy::init(root.string()));

    fs::remove_all(root);
}

TEST(syzygy_root, init_rejects_nested_incomplete_tablebase_dir) {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto root = fs::temp_directory_path() / std::format("enyo_nested_incomplete_tb_{}", stamp);
    const auto nested = root / "6-dtz" / "6-dtz";
    fs::create_directories(nested);
    {
        std::ofstream file(nested / "KQvK.rtbz", std::ios::binary);
        file.put('\0');
    }

    EXPECT_FALSE(syzygy::init(root.string()));

    fs::remove_all(root);
}

TEST(syzygy_root, six_piece_win_root_searches_winning_moves) {
    if (!init_test_syzygy(6))
        GTEST_SKIP() << "6-man Syzygy tablebases not available";

    Board b{"6k1/8/5K2/8/8/8/P1QBB3/8 w - - 0 1"};
    if (!tables_cover(b))
        GTEST_SKIP() << "the 6-man tables for this position are incomplete";
    ASSERT_EQ(count_bits(b.color_bb[white] | b.color_bb[black]), 6);

    syzygy::Status status = syzygy::Status::Error;
    const auto [score, dtz_move] = syzygy::DTZ_probe(b, status);
    const auto legal = generate_legal_moves<white>(b);
    bool filter_complete = false;
    const auto filtered = syzygy::root_WDL_filter(b, legal, &filter_complete);

    if (dtz_move) {
        EXPECT_EQ(status, syzygy::Status::Win);
        EXPECT_EQ(score, Value::tb_win_in_max_ply);
    } else {
        EXPECT_EQ(status, syzygy::Status::Error);
        EXPECT_EQ(score, 0);
    }
    ASSERT_EQ(syzygy::WDL_probe(b), syzygy::Status::Win);
    ASSERT_TRUE(filter_complete);
    ASSERT_FALSE(filtered.empty());

    const int old_threads = cfgmgr.num_threads;
    const bool old_use_syzygy = cfgmgr.use_syzygy;
    cfgmgr.num_threads = 1;
    cfgmgr.use_syzygy = true;

    SearchInfo si{b, 2};
    si.board = b;
    si.nnue.refresh();
    si.starttime = std::chrono::high_resolution_clock::now();
    si.stoptime = si.starttime + std::chrono::hours(1);
    si.soft_stoptime = si.stoptime;

    thread::pool.stop = false;
    tt::ttable.clear();
    testing::internal::CaptureStdout();
    thread::pool.init_threads(si, 1);
    thread::pool.wait();
    const auto out = testing::internal::GetCapturedStdout();

    EXPECT_NE(out.find("string tbhit win"), std::string::npos) << out;
    EXPECT_NE(out.find("bestmove "), std::string::npos) << out;
    EXPECT_EQ(out.find("WDL root move"), std::string::npos) << out;
    EXPECT_TRUE(out.find("score cp ") != std::string::npos
             || out.find("score mate ") != std::string::npos) << out;

    cfgmgr.num_threads = old_threads;
    cfgmgr.use_syzygy = old_use_syzygy;
}

TEST(syzygy_root, available_six_piece_dtz_returns_root_move) {
    if (!init_test_syzygy(6))
        GTEST_SKIP() << "6-man Syzygy tablebases not available";

    Board b{"7k/8/5KQ1/8/2BB4/8/P7/8 w - - 0 1"};
    ASSERT_EQ(count_bits(b.color_bb[white] | b.color_bb[black]), 6);

    syzygy::Status status = syzygy::Status::Error;
    const auto [score, move] = syzygy::DTZ_probe(b, status);
    if (!move)
        GTEST_SKIP() << "selected 6-man DTZ material is not installed";

    EXPECT_EQ(status, syzygy::Status::Win);
    EXPECT_EQ(score, Value::tb_win_in_max_ply);
    const auto legal = generate_legal_moves<white>(b);
    EXPECT_TRUE(std::ranges::any_of(legal, [&](Move candidate) {
        return candidate == move;
    }));
}

TEST(syzygy_root, immediate_mate_reports_mate_before_tablebase_cp) {
    if (!init_test_syzygy(3))
        GTEST_SKIP() << "Syzygy tablebases not available";

    const int old_threads = cfgmgr.num_threads;
    const bool old_use_syzygy = cfgmgr.use_syzygy;
    cfgmgr.num_threads = 1;
    cfgmgr.use_syzygy = true;

    Board b{"7k/8/5KQ1/8/8/8/8/8 w - - 0 1"};
    SearchInfo si{b, 8};
    si.board = b;
    si.nnue.refresh();
    si.starttime = std::chrono::high_resolution_clock::now();
    si.stoptime = si.starttime + std::chrono::hours(1);
    si.soft_stoptime = si.stoptime;

    thread::pool.stop = false;
    tt::ttable.clear();
    testing::internal::CaptureStdout();
    thread::pool.init_threads(si, 1);
    thread::pool.wait();
    const auto out = testing::internal::GetCapturedStdout();

    EXPECT_NE(out.find("score mate 1"), std::string::npos) << out;
    EXPECT_NE(out.find("bestmove g6g7"), std::string::npos) << out;
    EXPECT_EQ(out.find("string tbhit win"), std::string::npos) << out;

    cfgmgr.num_threads = old_threads;
    cfgmgr.use_syzygy = old_use_syzygy;
}

TEST(uci_root, lost_tablebase_root_does_not_search_after_tbhit) {
    if (!init_test_syzygy(3))
        GTEST_SKIP() << "Syzygy tablebases not available";

    const int old_threads = cfgmgr.num_threads;
    const bool old_use_syzygy = cfgmgr.use_syzygy;
    cfgmgr.num_threads = 1;
    cfgmgr.use_syzygy = true;

    Board b;
    Uci uci{b};
    uci("position fen 6k1/2Q5/5K2/8/8/8/8/8 b - - 10 96");

    thread::pool.stop = false;
    tt::ttable.clear();
    testing::internal::CaptureStdout();
    uci("go wtime 82790 btime 68419 winc 5000 binc 5000");
    const auto out = testing::internal::GetCapturedStdout();

    EXPECT_NE(out.find("string tbhit loss"), std::string::npos) << out;
    EXPECT_NE(out.find("bestmove "), std::string::npos) << out;
    EXPECT_EQ(out.find("info depth 2 score"), std::string::npos) << out;
    EXPECT_NE(out.find("score cp -20000"), std::string::npos) << out;
    EXPECT_EQ(out.find("score mate "), std::string::npos) << out;

    cfgmgr.num_threads = old_threads;
    cfgmgr.use_syzygy = old_use_syzygy;
}

TEST(uci_root, wdl_only_lost_tablebase_root_keeps_cutoffs_fast) {
    const auto wdl_file = find_test_tablebase_file("KQRRvKQ.rtbw");
    if (wdl_file.empty())
        GTEST_SKIP() << "KQRRvKQ WDL tablebase not available";
    const auto child_wdl_file = find_test_tablebase_file("KQvK.rtbw");
    if (child_wdl_file.empty())
        GTEST_SKIP() << "3-5 piece WDL tablebases not available";

    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto root = fs::temp_directory_path() / std::format("enyo_wdl_only_tb_{}", stamp);
    std::error_code ec;
    fs::create_directories(root, ec);
    if (ec)
        GTEST_SKIP() << "could not create temporary Syzygy directory: " << ec.message();
    if (!link_wdl_table_files(wdl_file.parent_path(), root)
        || !link_wdl_table_files(child_wdl_file.parent_path(), root)) {
        fs::remove_all(root);
        GTEST_SKIP() << "could not prepare WDL-only Syzygy directory";
    }

    const int old_threads = cfgmgr.num_threads;
    const bool old_use_syzygy = cfgmgr.use_syzygy;
    const auto old_syzygy_path = cfgmgr.syzygy_path;

    cfgmgr.num_threads = 1;
    cfgmgr.use_syzygy = true;
    cfgmgr.syzygy_path = root.string();
    if (!syzygy::init(root.string())) {
        cfgmgr.num_threads = old_threads;
        cfgmgr.use_syzygy = old_use_syzygy;
        cfgmgr.syzygy_path = old_syzygy_path;
        fs::remove_all(root);
        GTEST_SKIP() << "could not initialize WDL-only Syzygy directory";
    }

    const auto run_search = [](bool use_syzygy) {
        cfgmgr.use_syzygy = use_syzygy;
        Board b;
        Uci uci{b};
        uci("ucinewgame");
        uci("position fen 8/2RQ4/1K6/4R3/8/5q2/k7/8 b - - 0 1");

        thread::pool.stop = false;
        tt::ttable.clear();
        testing::internal::CaptureStdout();
        uci("go depth 6");
        return testing::internal::GetCapturedStdout();
    };

    const auto tb_out = run_search(true);

    EXPECT_NE(tb_out.find("string tbhit loss"), std::string::npos) << tb_out;

    const auto tb_nodes = uci_nodes_at_depth(tb_out, 6);
    EXPECT_TRUE(tb_nodes.has_value()) << tb_out;
    // Guards 271e335: suppressed TB cutoffs balloon the searched tree.
    if (tb_nodes)
        EXPECT_LT(*tb_nodes, 20000u) << tb_out;

    cfgmgr.num_threads = old_threads;
    cfgmgr.use_syzygy = old_use_syzygy;
    cfgmgr.syzygy_path = old_syzygy_path;
    if (old_use_syzygy && !old_syzygy_path.empty())
        syzygy::init(old_syzygy_path);
    fs::remove_all(root);
}

TEST(uci_root, wdl_only_root_does_not_repeat_first_filtered_move) {
    if (!init_test_syzygy(6))
        GTEST_SKIP() << "6-man Syzygy tablebases not available";

    const int old_threads = cfgmgr.num_threads;
    const bool old_use_syzygy = cfgmgr.use_syzygy;
    cfgmgr.num_threads = 1;
    cfgmgr.use_syzygy = true;

    Board b;
    Uci uci{b};
    uci("ucinewgame");
    uci("position startpos moves g1f3 d7d5 g2g3 c7c5 f1g2 a7a6 e1g1 b8c6 d2d4 h7h6 c2c4 e7e6 c1e3 g8e7 d4c5 e7f5 e3d4 f5d4 f3d4 f8c5 d4b3 c5a7 c4d5 e6d5 d1d5 d8d5 g2d5 c8g4 f1c1 e8g8 e2e3 f8d8 d5g2 a8b8 g2c6 b7c6 b1d2 g4e6 c1c6 a6a5 d2c4 a5a4 b3d2 d8c8 c6c8 b8c8 a1c1 c8b8 g1f1 g7g6 f1e2 a7c5 c1c2 c5f8 e3e4 b8c8 b2b3 a4b3 a2b3 c8b8 c4e3 g8g7 c2c1 f8b4 d2c4 b4c5 c1c3 c5d4 c3d3 d4c5 e3d5 b8a8 c4e3 a8a2 d3d2 a2a3 b3b4 c5e3 d5e3 a3b3 d2d4 b3b2 e2f3 g7f6 d4d6 f6e5 d6b6 h6h5 h2h4 b2b3 b6b5 e5d4 b5g5 d4c3 b4b5 c3d3 g3g4 h5g4 e3g4 d3d2 f3f4 b3h3 f4e5 h3h4 g4f6 h4h1 e5d6 d2e2 g5c5 e2f2 b5b6 h1b1 d6c7 e6c8 f6e8 c8g4 b6b7 f2f3 e8d6 b1b7 d6b7 f3e4 b7d6 e4f4 d6f7 g4e6 f7g5 e6f5 g5h7 g6g5 h7f6 f5h3 f6h5 f4g4");
    if (!tables_cover(b))
        GTEST_SKIP() << "the 6-man tables for this position are incomplete";

    const Board root{b};
    const auto winning = syzygy::root_WDL_filter(b, generate_legal_moves<white>(b));

    thread::pool.stop = false;
    tt::ttable.clear();
    testing::internal::CaptureStdout();
    uci("go depth 8");
    const auto out = testing::internal::GetCapturedStdout();

    EXPECT_NE(out.find("string tbhit win"), std::string::npos) << out;
    EXPECT_EQ(out.find("WDL root move"), std::string::npos) << out;
    EXPECT_NE(out.find("score cp "), std::string::npos) << out;
    const auto pos = out.find("bestmove ");
    EXPECT_NE(pos, std::string::npos) << out;
    if (pos != std::string::npos) {
        const auto best = uci_to_move(root, out.substr(pos + 9, out.find_first_of(" \n", pos + 9) - pos - 9));
        EXPECT_TRUE(best) << out;
        if (best)
            EXPECT_TRUE(std::ranges::find(winning, *best) != winning.end()) << out;
    }

    cfgmgr.num_threads = old_threads;
    cfgmgr.use_syzygy = old_use_syzygy;
}

// DTZ measures the distance to the next zeroing move, so in KQR vs K it rates
// Qd8+ Kxd8 (a capture next ply) above every mate in two. Ranking root moves on
// DTZ alone therefore hands the queen over; the root ordering has to notice that
// the move does not survive a quiescence search. https://lichess.org/eUY18I92
TEST(uci_root, winning_tablebase_root_does_not_sacrifice_for_dtz) {
    if (!init_test_syzygy(5))
        GTEST_SKIP() << "5-man Syzygy tablebases not available";

    const int old_threads = cfgmgr.num_threads;
    const bool old_use_syzygy = cfgmgr.use_syzygy;
    cfgmgr.num_threads = 1;
    cfgmgr.use_syzygy = true;

    Board b;
    Uci uci{b};
    uci("position fen 7Q/3k4/6R1/8/6K1/8/8/8 w - - 3 102");

    thread::pool.stop = false;
    tt::ttable.clear();
    testing::internal::CaptureStdout();
    uci("go depth 8");
    const auto out = testing::internal::GetCapturedStdout();

    EXPECT_NE(out.find("string tbhit win"), std::string::npos) << out;
    EXPECT_EQ(out.find("bestmove h8d8"), std::string::npos) << out;
    EXPECT_NE(out.find("bestmove h8h7"), std::string::npos) << out;

    cfgmgr.num_threads = old_threads;
    cfgmgr.use_syzygy = old_use_syzygy;
}

// https://lichess.org/2Ug5ZCcK: Enyo (White) reached a won KPPvKP and drew the
// KPvK by threefold. Here the first 136 plies; the defender shuffles Kg7-Kh7.
constexpr std::string_view lichess_2Ug5ZCcK_moves =
    "e2e4 c7c5 g1f3 e7e6 b1c3 a7a6 f1e2 b7b5 e1g1 c8b7 d2d4 c5d4 d1d4 b8c6 d4e3 d8c7 f1d1 g8f6 "
    "a2a4 c6b4 f3e1 b5a4 a1a4 b7c6 a4a1 d7d6 e3g3 h7h6 c1e3 a8b8 e2a6 b4a6 a1a6 b8b2 e1d3 c6b7 "
    "a6a7 c7c3 d3b2 c3b2 f2f3 b2c3 g3e1 c3e1 d1e1 b7c8 e1b1 f6g8 b1b8 g8e7 e4e5 d6e5 e3c5 e8d8 "
    "c5e7 f8e7 b8c8 d8c8 a7a8 c8d7 a8h8 f7f5 g1f2 d7d6 f2e2 d6d5 e2d3 e5e4 f3e4 f5e4 d3e2 e7g5 "
    "h8a8 g5f6 a8a5 d5d4 g2g3 d4c3 a5a6 e6e5 a6c6 c3d4 c2c3 d4d5 c6c8 e4e3 e2e3 f6g5 e3d3 e5e4 "
    "d3e2 g5f6 c3c4 d5d4 c8c7 d4e5 c7d7 e5e6 d7d5 f6g5 d5g5 h6g5 e2e3 e6f5 c4c5 f5e5 c5c6 e5d6 "
    "e3e4 d6c6 e4f5 g5g4 f5g4 c6d7 h2h4 d7e6 h4h5 e6f6 g4f4 g7g6 h5h6 g6g5 f4g4 f6g6 h6h7 g6h7 "
    "g4g5 h7g7 g3g4 g7h7 g5f6 h7h6 f6f5 h6g7 f5g5 g7h7";

std::string lichess_2Ug5ZCcK_prefix(int plies)
{
    std::string out;
    std::istringstream iss{std::string(lichess_2Ug5ZCcK_moves)};
    std::string move;
    for (int i = 0; i < plies && iss >> move; ++i) {
        if (!out.empty())
            out += ' ';
        out += move;
    }
    return out;
}

std::string bestmove_of(std::string const & out)
{
    const auto at = out.rfind("bestmove ");
    if (at == std::string::npos)
        return {};
    std::istringstream iss{out.substr(at + 9)};
    std::string move;
    iss >> move;
    return move;
}

std::string tablebase_win_bestmove(std::string const & position, std::string const & go)
{
    const int old_threads = cfgmgr.num_threads;
    const bool old_use_syzygy = cfgmgr.use_syzygy;
    cfgmgr.num_threads = 1;
    cfgmgr.use_syzygy = true;

    Board b;
    Uci uci{b};
    uci(position);
    thread::pool.stop = false;
    tt::ttable.clear();
    testing::internal::CaptureStdout();
    uci(go);
    const auto out = testing::internal::GetCapturedStdout();

    cfgmgr.num_threads = old_threads;
    cfgmgr.use_syzygy = old_use_syzygy;
    return bestmove_of(out);
}

// KPvK, Kf6 Kh6 Pg4: g4g5 is the DTZ-1 conversion. An NNUE "keeps material"
// test ranked it below f6f5 (DTZ 6), and the king walk that followed repeated.
TEST(uci_root, tablebase_win_plays_lowest_dtz_over_eval) {
    if (!init_test_syzygy(5))
        GTEST_SKIP() << "5-man Syzygy tablebases not available";
    EXPECT_EQ(tablebase_win_bestmove(
        "position startpos moves " + lichess_2Ug5ZCcK_prefix(132), "go depth 8"), "g4g5");
}

// Kg5 Kh7 Pg4 for the second time. g5h5 was played, which left h5g5, the
// only winning move, completing the threefold. Once the defender has
// repeated, only strictly DTZ-optimal moves are allowed: g5f6.
TEST(uci_root, tablebase_win_after_repetition_plays_strict_dtz) {
    if (!init_test_syzygy(5))
        GTEST_SKIP() << "5-man Syzygy tablebases not available";
    EXPECT_EQ(tablebase_win_bestmove(
        "position startpos moves " + lichess_2Ug5ZCcK_prefix(136), "go depth 8"), "g5f6");
}

// Plays the won endgame out against a defender that resists longest and,
// among equally long defences, steers for repeated positions. Enyo must keep
// the win on every move and mate before any threefold or 50-move draw.
TEST(uci_root, tablebase_win_converts_against_repetition_seeking_defender) {
    if (!init_test_syzygy(5))
        GTEST_SKIP() << "5-man Syzygy tablebases not available";

    const int old_threads = cfgmgr.num_threads;
    const bool old_use_syzygy = cfgmgr.use_syzygy;
    cfgmgr.num_threads = 1;
    cfgmgr.use_syzygy = true;

    const auto apply_for_side = [](Board & board, Move move) {
        if (board.side == white)
            apply_move<white, true, false>(board, move);
        else
            apply_move<black, true, false>(board, move);
    };
    const auto legal_moves = [](Board & board) {
        return board.side == white
            ? generate_legal_moves<white>(board)
            : generate_legal_moves<black>(board);
    };
    const auto occurrences = [](Board const & board) {
        int count = 0;
        const int first = std::max(0, board.histply - board.half_moves - 1);
        for (int i = first; i < board.histply; ++i)
            count += board.history[i].hash == board.hash;
        return count;
    };

    for (const int start : {120, 128, 136}) {
        std::string moves = lichess_2Ug5ZCcK_prefix(start);
        Board b;
        Uci uci{b};
        bool mated = false;
        for (int ply = 0; ply < 200 && !mated; ++ply) {
            uci("position startpos moves " + moves);
            const auto legal = legal_moves(b);
            const bool rule50 = b.half_moves + static_cast<int>(b.gamestate.half_moves) >= 100;
            ASSERT_FALSE(rule50) << "start " << start << ": 50-move draw at " << b.fen();
            ASSERT_LT(occurrences(b), 3) << "start " << start << ": threefold at " << b.fen();
            if (legal.empty()) {
                mated = b.side == white ? is_check<white>(b) : is_check<black>(b);
                ASSERT_TRUE(mated) << "start " << start << ": stalemate at " << b.fen();
                ASSERT_EQ(b.side, black) << "start " << start;
                break;
            }

            std::string reply;
            if (b.side == white) {
                thread::pool.stop = false;
                tt::ttable.clear();
                testing::internal::CaptureStdout();
                uci("go depth 6");
                reply = bestmove_of(testing::internal::GetCapturedStdout());
                const auto played = std::ranges::find_if(legal, [&](Move move) {
                    return std::format("{}", move) == reply;
                });
                ASSERT_NE(played, legal.end()) << "start " << start << ": " << reply;
                Board child = b;
                apply_for_side(child, *played);
                if (!generate_legal_moves<black>(child).empty())
                    ASSERT_EQ(syzygy::WDL_probe(child), syzygy::Status::Loss)
                        << "start " << start << ": " << reply << " leaves the win at " << b.fen();
            } else {
                int best_dtz = -1;
                bool best_repeats = false;
                for (const auto move : legal) {
                    Board child = b;
                    apply_for_side(child, move);
                    syzygy::Status status = syzygy::Status::Error;
                    int dtz = -1;
                    syzygy::DTZ_probe(child, status, &dtz);
                    if (status != syzygy::Status::Win)
                        dtz = 1000;   // an escape: take it
                    const bool repeats = occurrences(child) >= 2;
                    if (reply.empty() || dtz > best_dtz || (dtz == best_dtz && repeats && !best_repeats)) {
                        reply = std::format("{}", move);
                        best_dtz = dtz;
                        best_repeats = repeats;
                    }
                }
            }
            moves += ' ' + reply;
        }
        EXPECT_TRUE(mated) << "start " << start << ": no mate after " << moves;
    }

    cfgmgr.num_threads = old_threads;
    cfgmgr.use_syzygy = old_use_syzygy;
}

TEST(search_root, reports_mate_distance_when_search_finds_mate) {
    const int old_threads = cfgmgr.num_threads;
    const bool old_use_syzygy = cfgmgr.use_syzygy;
    cfgmgr.num_threads = 1;
    cfgmgr.use_syzygy = false;

    Board b{"8/8/8/8/3Q4/k7/8/1K6 w - - 0 1"};
    SearchInfo si{b, 5};
    si.board = b;
    si.nnue.refresh();
    si.starttime = std::chrono::high_resolution_clock::now();
    si.stoptime = si.starttime + std::chrono::hours(1);
    si.soft_stoptime = si.stoptime;

    thread::pool.stop = false;
    tt::ttable.clear();
    testing::internal::CaptureStdout();
    thread::pool.init_threads(si, 1);
    thread::pool.wait();
    const auto out = testing::internal::GetCapturedStdout();

    EXPECT_NE(out.find("score mate 2"), std::string::npos) << out;
    EXPECT_NE(out.find("bestmove "), std::string::npos) << out;
    EXPECT_EQ(out.find("string tbhit"), std::string::npos) << out;

    cfgmgr.num_threads = old_threads;
    cfgmgr.use_syzygy = old_use_syzygy;
}

TEST(syzygy_root, game_tb_positions_filter_to_best_wdl) {
    if (!init_test_syzygy(6))
        GTEST_SKIP() << "6-man Syzygy tablebases not available";

    const std::vector<std::string> fens = {
        "8/8/8/8/1k6/2n1KP2/p7/5R2 b - - 0 77",
        "8/8/8/8/1k6/2n1KP2/8/R7 b - - 0 78",
        "8/8/8/3n4/1k6/5P2/4K3/R7 b - - 2 79",
        "8/8/8/8/1k3n2/5P2/8/R4K2 b - - 4 80",
        "8/8/8/8/5n2/1k3P2/5K2/R7 b - - 6 81",
        "8/8/8/8/1k3n2/5P2/5K2/5R2 b - - 8 82",
        "8/8/8/8/5n2/1k2KP2/8/5R2 b - - 10 83",
        "8/8/8/8/5n2/4KP2/1k6/2R5 b - - 12 84",
        "8/8/8/8/5K2/5P2/8/2k5 b - - 0 85",
        "8/8/8/8/8/4KP2/8/1k6 b - - 2 86",
        "8/8/8/8/5P2/4K3/k7/8 b - - 0 87",
        "8/8/8/5P2/8/k3K3/8/8 b - - 0 88",
        "8/8/5P2/8/1k6/4K3/8/8 b - - 0 89",
        "8/5P2/8/8/8/2k1K3/8/8 b - - 0 90",
        "5Q2/8/8/8/2k5/4K3/8/8 b - - 0 91",
        "3Q4/8/8/3k4/8/4K3/8/8 b - - 2 92",
        "3Q4/8/4k3/8/4K3/8/8/8 b - - 4 93",
        "3Q4/5k2/8/5K2/8/8/8/8 b - - 6 94",
        "8/2Q3k1/8/5K2/8/8/8/8 b - - 8 95",
        "6k1/2Q5/5K2/8/8/8/8/8 b - - 10 96",
    };
    for (const auto & fen : fens)
        if (!tables_cover(Board{fen}))
            GTEST_SKIP() << "the 6-man tables for this position are incomplete";

    const auto root_rank = [](syzygy::Status status) {
        switch (status) {
            case syzygy::Status::Win:  return 2;
            case syzygy::Status::Draw: return 1;
            case syzygy::Status::Loss: return 0;
            default:                   return -1;
        }
    };
    const auto child_to_root_rank = [&](syzygy::Status child_status) {
        return root_rank(
            child_status == syzygy::Status::Win  ? syzygy::Status::Loss
          : child_status == syzygy::Status::Loss ? syzygy::Status::Win
                                                 : syzygy::Status::Draw);
    };
    const auto tablebase_status = [](Board & board) {
        syzygy::Status status = syzygy::Status::Error;
        syzygy::DTZ_probe(board, status);
        if (status == syzygy::Status::Error)
            status = syzygy::WDL_probe(board);
        const int rule50 = board.half_moves + static_cast<int>(board.gamestate.half_moves);
        if (status == syzygy::Status::Error && rule50 <= 20) {
            Board zero_rule50 = board;
            zero_rule50.half_moves = 0;
            zero_rule50.gamestate.half_moves = 0;
            status = syzygy::WDL_probe(zero_rule50);
        }
        return status;
    };
    const auto apply_for_side = [](Board & board, Move move) {
        if (board.side == white)
            apply_move<white, true, false>(board, move);
        else
            apply_move<black, true, false>(board, move);
    };

    for (const auto & fen : fens) {
        Board b{fen};
        const auto original = b.fen();
        const auto legal = b.side == white
            ? generate_legal_moves<white>(b)
            : generate_legal_moves<black>(b);
        const auto filtered = syzygy::root_WDL_filter(b, legal);

        const auto root_status = tablebase_status(b);
        ASSERT_NE(root_status, syzygy::Status::Error) << fen;
        const int root_best_rank = root_rank(root_status);
        ASSERT_FALSE(filtered.empty()) << fen;

        for (auto move : filtered) {
            Board child = b;
            apply_for_side(child, move);
            const auto child_status = tablebase_status(child);
            ASSERT_NE(child_status, syzygy::Status::Error) << fen << " move " << mv2str(move);
            EXPECT_EQ(child_to_root_rank(child_status), root_best_rank)
                << fen << " move " << mv2str(move);
        }
        EXPECT_EQ(b.fen(), original);
    }
}

// The main thread waits for its search, so these hang if stop, quit or the
// end of the input does not reach it.
TEST(uci_input, ends_a_running_search) {
    for (const char * commands : {
            "position startpos\ngo infinite\nstop\nisready\nquit\n",
            "position startpos\ngo infinite\nquit\n",
            "position startpos\ngo infinite\n" }) {
        Board b;
        Uci uci{b};
        std::istringstream in{commands};
        testing::internal::CaptureStdout();
        run_uci(uci, in);
        const auto out = testing::internal::GetCapturedStdout();
        EXPECT_NE(out.find("bestmove "), std::string::npos) << commands << out;
        EXPECT_EQ(out.find("bestmove 0000"), std::string::npos) << commands << out;
    }
}

TEST(uci_input, isready_is_answered_during_a_search) {
    Board b;
    Uci uci{b};
    std::istringstream in{"position startpos\ngo depth 8\nisready\nisready\n"};
    testing::internal::CaptureStdout();
    run_uci(uci, in);
    const auto out = testing::internal::GetCapturedStdout();
    const auto last = out.rfind("readyok");
    ASSERT_NE(last, std::string::npos) << out;
    EXPECT_NE(out.find("readyok"), last) << out;
    EXPECT_LT(last, out.find("bestmove ")) << out;
}

// Scripts pipe a command and close the input: the search still finishes.
TEST(uci_input, bounded_search_outlives_its_input) {
    Board b;
    Uci uci{b};
    std::istringstream in{"position startpos\ngo depth 8\n"};
    testing::internal::CaptureStdout();
    run_uci(uci, in);
    const auto out = testing::internal::GetCapturedStdout();
    EXPECT_NE(out.find("info depth 8 "), std::string::npos) << out;
}

// --- AccumulatorCache pieces_hash regression ---------------------------------
// The old pieces hash cancelled a pawn on N against a knight on N - 1, so
// the refresh cache returned a stale accumulator.
int main(int argc, char **argv) {
    ::testing::InitGoogleTest(&argc, argv);
    // Mirror the engine's embedded-default startup.
    const auto embedded = nnue::load_enyo_network(
        nnue::embedded_network_data(), nnue::embedded_network_size());
    if (embedded.status != nnue::LoadStatus::loaded) {
        std::print("embedded net failed to load: {}\n", embedded.error);
        return 1;
    }
    return RUN_ALL_TESTS();
}
