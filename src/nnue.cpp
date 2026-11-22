#include "nnue.hpp"
#include "movegen.hpp"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <type_traits>
#include <vector>

#define INCBIN_STYLE INCBIN_STYLE_CAMEL
#include "incbin/incbin.h"
INCBIN(EVAL, EVAL_FILE);

namespace NNUE {

Net::Net() {
    // resize() on an empty vector value-initializes, which zero-fills an
    // aggregate like Network::Accumulator, so no explicit clear is needed here.
    // A Worker (and its Net) is built per `go`, per thread, so an extra pass
    // would cost 2 MB of stores on every search.
    static_assert(std::is_trivially_default_constructible_v<Network::Accumulator>,
        "Network::Accumulator must stay an aggregate so resize() zero-fills it");
    network_accumulator_stack.resize(accumulator_stack_size);
    network_eval_cache.resize(network_eval_cache_size);
    // Stamp both generations: resize() already zero-filled the cache, so if
    // either stamp is left stale the first Evaluate2 walks all 16 MB clearing
    // entries that are already clear.
    network_eval_cache_generation = Network::NETWORK_GENERATION;
    stockfish_eval_cache_generation = Stockfish::Generation();
}

namespace {

bool use_network() {
    return Network::enabled && Network::INPUT_WEIGHTS != nullptr;
}

void invalidate_network_eval(Network::Accumulator & accumulator)
{
    accumulator.eval_correct[enyo::white] = 0;
    accumulator.eval_correct[enyo::black] = 0;
}

size_t network_refresh_table_index(enyo::square_t king_square, enyo::Color side)
{
    const int ksq = Network::to_net_sq(king_square)
        ^ (56 * static_cast<int>(side));
    const int file_half = (ksq & 4) ? 1 : 0;
    const auto bucket = static_cast<size_t>(Network::KingBucket(ksq));
    return static_cast<size_t>(side) * 2 * Network::N_KING_BUCKETS
        + static_cast<size_t>(file_half) * Network::N_KING_BUCKETS
        + bucket;
}

void reset_network_refresh_table_if_needed(NNUE::Net & net)
{
    if (net.network_refresh_generation == Network::NETWORK_GENERATION)
        return;

    Network::ResetRefreshTable(net.network_refresh_table.data());
    net.network_refresh_generation = Network::NETWORK_GENERATION;
}

template<typename PrevList, typename CurrList>
void append_feature_difference(
    Network::Delta & delta,
    const PrevList & previous,
    const CurrList & current)
{
    size_t old_index = 0;
    size_t new_index = 0;
    while (old_index < previous.size || new_index < current.size) {
        if (new_index == current.size
            || (old_index < previous.size
                && previous.values[old_index] < current.values[new_index])) {
            delta.rem[delta.r++] = Network::ThreatFeatureIdx(previous.values[old_index++]);
        } else if (old_index == previous.size
            || current.values[new_index] < previous.values[old_index]) {
            delta.add[delta.a++] = Network::ThreatFeatureIdx(current.values[new_index++]);
        } else {
            ++old_index;
            ++new_index;
        }
    }
}

enyo::PieceType packed_network_capture_piece(uint16_t packed);
enyo::square_t  packed_network_capture_square(uint16_t packed);

void append_move_delta_for_side(
    Network::Delta & delta,
    const Network::Accumulator & acc,
    const enyo::Board & board,
    enyo::Color side)
{
    const enyo::Move move{acc.move};
    const enyo::Color mover = move.src_color();
    const bool own_king = (mover == side && move.src_piece() == enyo::king);
    const auto to_piece = (move.flags() == enyo::Move::Flags::promote)
        ? move.promo_piece() : move.src_piece();
    const auto captured_piece = packed_network_capture_piece(acc.captured);
    const auto captured_sq = packed_network_capture_square(acc.captured);

    const auto cur_king_sq = static_cast<enyo::square_t>(
        enyo::lsb(board.pt_bb[side][enyo::king]));
    const auto king_sq_before = own_king ? move.src_sq() : cur_king_sq;
    const auto king_sq_after  = own_king ? move.dst_sq() : cur_king_sq;

    delta.rem[delta.r++] = Network::FeatureIdx(
        move.src_piece(), mover, move.src_sq(), king_sq_before, side);
    delta.add[delta.a++] = Network::FeatureIdx(
        to_piece, mover, move.dst_sq(), king_sq_after, side);

    if (move.flags() == enyo::Move::Flags::castle) {
        const bool kingside = move.dst_sq() < move.src_sq();
        const enyo::square_t rook_from = (mover == enyo::white)
            ? (kingside ? enyo::h1 : enyo::a1)
            : (kingside ? enyo::h8 : enyo::a8);
        const enyo::square_t rook_to = (mover == enyo::white)
            ? (kingside ? enyo::f1 : enyo::d1)
            : (kingside ? enyo::f8 : enyo::d8);
        delta.rem[delta.r++] = Network::FeatureIdx(
            enyo::rook, mover, rook_from, king_sq_before, side);
        delta.add[delta.a++] = Network::FeatureIdx(
            enyo::rook, mover, rook_to, king_sq_after, side);
    }

    if (captured_piece != enyo::no_piece_type) {
        delta.rem[delta.r++] = Network::FeatureIdx(
            captured_piece, ~mover, captured_sq, king_sq_before, side);
    }
}

void refresh_network_from_table(NNUE::Net & net,
                              Network::Accumulator & accumulator,
                              const enyo::Board & board,
                              enyo::Color side)
{
    reset_network_refresh_table_if_needed(net);

    const auto king_square = static_cast<enyo::square_t>(
        lsb(board.pt_bb[side][enyo::king]));
    auto & state = net.network_refresh_table[
        network_refresh_table_index(king_square, side)];

    Network::Delta delta;
    for (int pc = 0; pc < Network::N_PIECE_TYPES; ++pc) {
        const auto pt = static_cast<enyo::PieceType>((pc >> 1) + 1);
        const auto color = static_cast<enyo::Color>(pc & 1);
        const uint64_t curr = board.pt_bb[color][pt];
        const uint64_t prev = state.pcs[pc];

        uint64_t rem = prev & ~curr;
        while (rem) {
            const auto sq = static_cast<enyo::square_t>(pop_lsb(rem));
            delta.rem[delta.r++] = Network::FeatureIdx(
                pt,
                color,
                sq,
                king_square,
                side);
        }

        uint64_t add = curr & ~prev;
        while (add) {
            const auto sq = static_cast<enyo::square_t>(pop_lsb(add));
            delta.add[delta.a++] = Network::FeatureIdx(
                pt,
                color,
                sq,
                king_square,
                side);
        }

        state.pcs[pc] = curr;
    }

    if (Network::FULL_THREATS_ENABLED) {
        const auto threats = NNUE::Stockfish::FullThreats::GetActiveFeatures(board);
        append_feature_difference(delta, state.threats, threats[side]);
        state.threats = threats[side];
        accumulator.threats[side].size = threats[side].size;
        std::memcpy(accumulator.threats[side].values,
                    threats[side].values.data(),
                    threats[side].size * sizeof(NNUE::Stockfish::FeatureIndex));
        accumulator.threats_valid[side] = 1;
    }

    Network::ApplyDelta(state.values, state.values, &delta);
    std::memcpy(
        accumulator.values[side],
        state.values,
        sizeof(Network::acc_t) * Network::N_HIDDEN);
    accumulator.correct[side] = 1;
    invalidate_network_eval(accumulator);
}

uint16_t pack_network_capture(enyo::PieceType pt, enyo::square_t sq)
{
    return static_cast<uint16_t>(
        static_cast<uint16_t>(pt)
      | (static_cast<uint16_t>(sq) << 8));
}

enyo::PieceType packed_network_capture_piece(uint16_t packed)
{
    return static_cast<enyo::PieceType>(packed & 0xff);
}

enyo::square_t packed_network_capture_square(uint16_t packed)
{
    return static_cast<enyo::square_t>(packed >> 8);
}

void build_network_lazy_for_side(Network::Accumulator & accumulator,
                               enyo::Move move,
                               enyo::PieceType to_piece,
                               enyo::PieceType captured_piece,
                               enyo::square_t captured_square,
                               enyo::Color side,
                               enyo::square_t king_square)
{
    const auto mover = move.src_color();
    const bool own_king_move = mover == side && move.src_piece() == enyo::king;
    accumulator.lazy_correct[side] = 1;
    accumulator.lazy_refresh[side] = own_king_move
        && Network::MoveRequiresRefresh(enyo::king, move.src_sq(), move.dst_sq(), side);
    accumulator.lazy_rem_count[side] = 0;
    accumulator.lazy_add_count[side] = 0;

    if (accumulator.lazy_refresh[side])
        return;

    const auto add_king_square = own_king_move ? move.dst_sq() : king_square;

    accumulator.lazy_rem[side][accumulator.lazy_rem_count[side]++] =
        static_cast<uint16_t>(Network::FeatureIdx(
            move.src_piece(), mover, move.src_sq(), king_square, side));
    accumulator.lazy_add[side][accumulator.lazy_add_count[side]++] =
        static_cast<uint16_t>(Network::FeatureIdx(
            to_piece, mover, move.dst_sq(), add_king_square, side));

    if (move.flags() == enyo::Move::Flags::castle) {
        const bool kingside = move.dst_sq() < move.src_sq();
        const enyo::square_t rook_from = mover == enyo::white
            ? (kingside ? enyo::h1 : enyo::a1)
            : (kingside ? enyo::h8 : enyo::a8);
        const enyo::square_t rook_to = mover == enyo::white
            ? (kingside ? enyo::f1 : enyo::d1)
            : (kingside ? enyo::f8 : enyo::d8);
        accumulator.lazy_rem[side][accumulator.lazy_rem_count[side]++] =
            static_cast<uint16_t>(Network::FeatureIdx(
                enyo::rook, mover, rook_from, king_square, side));
        accumulator.lazy_add[side][accumulator.lazy_add_count[side]++] =
            static_cast<uint16_t>(Network::FeatureIdx(
                enyo::rook, mover, rook_to, king_square, side));
        return;
    }

    if (captured_piece != enyo::no_piece_type) {
        accumulator.lazy_rem[side][accumulator.lazy_rem_count[side]++] =
            static_cast<uint16_t>(Network::FeatureIdx(
                captured_piece, ~mover, captured_square, king_square, side));
    }
}

void apply_network_lazy_from_for_side(Network::Accumulator & dest,
                                    const Network::Accumulator & src,
                                    enyo::Color side)
{
    if (dest.lazy_rem_count[side] == 2 && dest.lazy_add_count[side] == 2) {
        Network::ApplySubSubAddAdd(
            dest.values[side],
            src.values[side],
            dest.lazy_rem[side][0],
            dest.lazy_rem[side][1],
            dest.lazy_add[side][0],
            dest.lazy_add[side][1]);
        return;
    }

    if (dest.lazy_rem_count[side] == 2 && dest.lazy_add_count[side] == 1) {
        Network::ApplySubSubAdd(
            dest.values[side],
            src.values[side],
            dest.lazy_rem[side][0],
            dest.lazy_rem[side][1],
            dest.lazy_add[side][0]);
        return;
    }

    Network::ApplySubAdd(
        dest.values[side],
        src.values[side],
        dest.lazy_rem[side][0],
        dest.lazy_add[side][0]);
}

} // namespace

void Net::mark_network_lazy_move(enyo::Move move,
                               enyo::square_t captured_square,
                               enyo::square_t kingSquare_White,
                               enyo::square_t kingSquare_Black)
{
    if (!use_network())
        return;

    assert(currentAccumulator > 0 && "Network lazy move needs a child slot");
    Network::Accumulator & accumulator = network_accumulator_stack[currentAccumulator];
    accumulator.correct[enyo::white] = 0;
    accumulator.correct[enyo::black] = 0;
    invalidate_network_eval(accumulator);
    accumulator.move = move.data;
    accumulator.captured = pack_network_capture(
        move.flags() == enyo::Move::Flags::enpassant
            ? enyo::pawn
            : move.dst_piece(),
        captured_square == enyo::nosquare ? move.dst_sq() : captured_square);
    const auto captured_piece = packed_network_capture_piece(accumulator.captured);
    const auto captured_sq = packed_network_capture_square(accumulator.captured);
    const auto to_piece = move.flags() == enyo::Move::Flags::promote
        ? move.promo_piece()
        : move.src_piece();
    build_network_lazy_for_side(
        accumulator,
        move,
        to_piece,
        captured_piece,
        captured_sq,
        enyo::white,
        kingSquare_White);
    build_network_lazy_for_side(
        accumulator,
        move,
        to_piece,
        captured_piece,
        captured_sq,
        enyo::black,
        kingSquare_Black);
}

void Net::ensure_network(enyo::Board &board)
{
    if (!use_network())
        return;

    if (Network::FULL_THREATS_ENABLED) {
        Network::Accumulator & current = network_accumulator_stack[currentAccumulator];

        if (current.correct[enyo::white] && current.correct[enyo::black])
            return;

        if (currentAccumulator > 0) {
            const Network::Accumulator & parent =
                network_accumulator_stack[currentAccumulator - 1];
            const bool parent_ok =
                parent.correct[enyo::white] && parent.correct[enyo::black]
                && parent.threats_valid[enyo::white]
                && parent.threats_valid[enyo::black];

            const enyo::Move move{current.move};
            if (parent_ok && move) {
                std::array<NNUE::Stockfish::FullThreats::IncrementalDelta, 2>
                    full_threat_deltas;
                for (auto side : {enyo::white, enyo::black}) {
                    current.threats[side].size = parent.threats[side].size;
                    std::memcpy(current.threats[side].values,
                                parent.threats[side].values,
                                parent.threats[side].size
                                    * sizeof(NNUE::Stockfish::FeatureIndex));
                }
                NNUE::Stockfish::FullThreats::UpdateActiveFeaturesIncrementally(
                    board,
                    move,
                    packed_network_capture_piece(current.captured),
                    packed_network_capture_square(current.captured),
                    {current.threats[enyo::white].values,
                     current.threats[enyo::black].values},
                    {&current.threats[enyo::white].size,
                     &current.threats[enyo::black].size},
                    full_threat_deltas);

                for (auto side : {enyo::white, enyo::black}) {
                    if (current.correct[side])
                        continue;

                    if (Network::MoveRequiresRefresh(
                            move.src_piece(), move.src_sq(), move.dst_sq(), side)) {
                        refresh_network(board, side);
                        continue;
                    }

                    Network::Delta delta;
                    append_move_delta_for_side(delta, current, board, side);

                    for (size_t i = 0; i < full_threat_deltas[side].removed_size; ++i)
                        delta.rem[delta.r++] = Network::ThreatFeatureIdx(
                            full_threat_deltas[side].removed[i]);
                    for (size_t i = 0; i < full_threat_deltas[side].added_size; ++i)
                        delta.add[delta.a++] = Network::ThreatFeatureIdx(
                            full_threat_deltas[side].added[i]);
                    current.threats_valid[side] = 1;

                    Network::ApplyDelta(
                        current.values[side], parent.values[side], &delta);
                    current.correct[side] = 1;
                }
                invalidate_network_eval(current);
                return;
            }
        }

        refresh_network(board);
        return;
    }

    Network::Accumulator & current = network_accumulator_stack[currentAccumulator];
    bool need[2] = {
        !current.correct[enyo::white],
        !current.correct[enyo::black],
    };
    if (!need[enyo::white] && !need[enyo::black])
        return;

    size_t base[2] = {currentAccumulator, currentAccumulator};
    for (auto side : {enyo::white, enyo::black}) {
        while (base[side] > 0 && !network_accumulator_stack[base[side]].correct[side])
            --base[side];
        if (!network_accumulator_stack[base[side]].correct[side]) {
            refresh_network(board, side);
            need[side] = false;
        }
    }
    if (!need[enyo::white] && !need[enyo::black])
        return;

    const size_t min_base = need[enyo::white] && need[enyo::black]
        ? std::min(base[enyo::white], base[enyo::black])
        : (need[enyo::white] ? base[enyo::white] : base[enyo::black]);

    for (size_t ply = min_base + 1; ply <= currentAccumulator; ++ply) {
        Network::Accumulator & dest = network_accumulator_stack[ply];
        const enyo::Move move{dest.move};
        if (!move) {
            for (auto side : {enyo::white, enyo::black}) {
                if (need[side]) {
                    refresh_network(board, side);
                    need[side] = false;
                }
            }
            return;
        }

        for (auto side : {enyo::white, enyo::black}) {
            if (!need[side] || ply <= base[side] || dest.correct[side])
                continue;

            if (!dest.lazy_correct[side]) {
                refresh_network(board, side);
                need[side] = false;
                continue;
            }

            if (dest.lazy_refresh[side]) {
                refresh_network(board, side);
                need[side] = false;
                continue;
            }

            apply_network_lazy_from_for_side(
                dest, network_accumulator_stack[ply - 1], side);
            dest.correct[side] = 1;
            invalidate_network_eval(dest);
        }
    }
}

void Net::refresh(enyo::Board &board) {
    if (Stockfish::Enabled()) {
        stockfish_state.Clear();
        return;
    }
    refresh_network(board);
}

void Net::refresh_network(enyo::Board &board) {
    if (Network::INPUT_WEIGHTS == nullptr || Network::INPUT_BIASES == nullptr)
        return;

    Network::Accumulator & accumulator = network_accumulator_stack[currentAccumulator];
    std::memset(&accumulator, 0, sizeof(accumulator));
    refresh_network_from_table(*this, accumulator, board, enyo::white);
    refresh_network_from_table(*this, accumulator, board, enyo::black);
}

void Net::refresh_network(enyo::Board &board, enyo::Color side) {
    if (Network::INPUT_WEIGHTS == nullptr || Network::INPUT_BIASES == nullptr)
        return;

    Network::Accumulator & accumulator = network_accumulator_stack[currentAccumulator];
    refresh_network_from_table(*this, accumulator, board, side);
}

int32_t Net::Evaluate2(enyo::Board &board, enyo::Color side) {
    assert(side == board.side && "Network eval cache is side-to-move keyed");
    Network::Accumulator & accumulator = network_accumulator_stack[currentAccumulator];
    if (accumulator.eval_correct[side])
        return accumulator.eval[side];

    ensure_eval_cache_current();

    auto & entry = network_eval_cache[
        board.hash & (network_eval_cache_size - 1)];
    if (entry.hash == board.hash && entry.valid) {
        accumulator.eval[side] = entry.eval;
        accumulator.eval_correct[side] = 1;
        return accumulator.eval[side];
    }

    ensure_network(board);

    const Network::MaterialSummary summary = Network::SummarizeMaterial(board);
    const int32_t eval = Network::ScaleEval(
        summary,
        Network::Propagate(
            &accumulator,
            static_cast<int>(side),
            Network::OutputBucket(summary.piece_count)));
    accumulator.eval[side] = eval;
    accumulator.eval_correct[side] = 1;
    if (entry.hash != board.hash) {
        entry.hash = board.hash;
        entry.valid = 0;
    }
    entry.eval = eval;
    entry.valid = 1;
    return eval;
}

void Net::ensure_eval_cache_current() {
    const uint64_t native_generation = Network::NETWORK_GENERATION;
    const uint64_t stockfish_generation = Stockfish::Generation();
    if (network_eval_cache_generation == native_generation
        && stockfish_eval_cache_generation == stockfish_generation)
        return;
    for (auto & entry : network_eval_cache) {
        entry.hash = 0;
        entry.valid = 0;
    }
    network_eval_cache_generation = native_generation;
    stockfish_eval_cache_generation = stockfish_generation;
}

int32_t Net::EvaluateStockfish(const enyo::Board & board) {
    ensure_eval_cache_current();

    auto & entry = network_eval_cache[
        board.hash & (network_eval_cache_size - 1)];
    const int opt = optimism[board.side];
    if (entry.hash == board.hash && entry.valid)
        return entry.eval + opt * entry.optimism_gain / 1024;

    int gain = 0;
    const int32_t eval = stockfish_state.Evaluate(board, currentAccumulator, &gain);
    if (entry.hash != board.hash) {
        entry.hash = board.hash;
        entry.valid = 0;
    }
    entry.eval = eval;
    entry.optimism_gain = gain;
    entry.valid = 1;
    return eval + opt * gain / 1024;
}

const unsigned char * EmbeddedNetworkData() {
    return gEVALData;
}

size_t EmbeddedNetworkSize() {
    return gEVALSize;
}

void feature_indices(const enyo::Board & board,
                     enyo::Color view,
                     std::vector<int> & out)
{
    out.clear();
    const auto view_ksq = static_cast<enyo::square_t>(lsb(board.pt_bb[view][enyo::king]));

    // Mirror the refresh enumeration order: both colors' occupied squares
    // via pop_lsb.
    uint64_t pieces = board.color_bb[enyo::white] | board.color_bb[enyo::black];
    while (pieces) {
        const auto sq = static_cast<enyo::square_t>(pop_lsb(pieces));
        const enyo::PieceType pt = board.pt_mb[sq];
        const enyo::Color pc = (board.color_bb[enyo::white] & (1ULL << sq))
            ? enyo::white : enyo::black;
        out.push_back(Network::FeatureIdx(pt, pc, sq, view_ksq, view));
    }
}

} // namespace NNUE
