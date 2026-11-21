#include <type_traits>
#include "nnue.hpp"
#include "nnue/enyo/reckless_nn_loader.hpp"
#include "movelist.hpp"
#include "movegen.hpp"
//#include "bench.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

#include <format>
#include <print>

#define INCBIN_STYLE INCBIN_STYLE_CAMEL
#include "incbin/incbin.h"
INCBIN(EVAL, EVAL_FILE);

#if defined(__AVX__) || defined(__AVX2__)
alignas(ALIGNMENT) std::array<int16_t, INPUT_SIZE * HIDDEN_SIZE> inputWeights;
alignas(ALIGNMENT) std::array<int16_t, HIDDEN_SIZE> inputBias;
alignas(ALIGNMENT) std::array<int16_t, HIDDEN_SIZE * 2> hiddenWeights;
alignas(ALIGNMENT) std::array<int32_t, OUTPUT_SIZE> hiddenBias;
#else
std::array<int16_t, INPUT_SIZE * HIDDEN_SIZE> inputWeights;
std::array<int16_t, HIDDEN_SIZE> inputBias;
std::array<int16_t, HIDDEN_SIZE * 2> hiddenWeights;
std::array<int32_t, OUTPUT_SIZE> hiddenBias;
#endif

// PWA: remove this:
#pragma GCC diagnostic ignored "-Wsign-conversion"

namespace NNUE {

Net::Net() {
    std::fill(accumulator_stack.begin(), accumulator_stack.end(), Accumulator());
    // resize() on an empty vector value-initializes, which zero-fills an
    // aggregate like Network::Accumulator, so no explicit clear is needed here.
    // A Worker (and its Net) is built per `go`, per thread, so an extra pass
    // would cost 2 MB of stores on every search.
    static_assert(std::is_trivially_default_constructible_v<Network::Accumulator>,
        "Network::Accumulator must stay an aggregate so resize() zero-fills it");
    network_accumulator_stack.resize(accumulator_stack.size());
    network_eval_cache.resize(network_eval_cache_size);
    // Stamp both generations: resize() already zero-filled the cache, so if
    // either stamp is left stale the first Evaluate2 walks all 16 MB clearing
    // entries that are already clear.
    network_eval_cache_generation = Network::NETWORK_GENERATION;
    stockfish_eval_cache_generation = Stockfish::Generation();
}

void Net::push(const enyo::Board & board, bool copy_active_network) {
    if (Stockfish::Enabled())
        stockfish_state.Prepare(board, currentAccumulator);
    push(copy_active_network);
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

    if (Network::FULL_THREATS_ENABLED || Network::SLIDER_XRAY_THREATS_ENABLED) {
        const auto threats = Network::SLIDER_XRAY_THREATS_ENABLED
            ? NNUE::Stockfish::FullThreats::GetSliderXrayActiveFeatures(board)
            : NNUE::Stockfish::FullThreats::GetActiveFeatures(board);
        append_feature_difference(delta, state.threats, threats[side]);
        state.threats = threats[side];
        accumulator.threats[side].size = threats[side].size;
        std::memcpy(accumulator.threats[side].values,
                    threats[side].values.data(),
                    threats[side].size * sizeof(NNUE::Stockfish::FeatureIndex));
        accumulator.threats_valid[side] = 1;
    }
    if (Network::PAWN_PAIRS_ENABLED) {
        const auto pairs = Network::PawnPairActiveFeatures(board);
        append_feature_difference(delta, state.pawn_pairs, pairs[side]);
        state.pawn_pairs = pairs[side];
        accumulator.pawn_pairs[side].size = pairs[side].size;
        std::memcpy(accumulator.pawn_pairs[side].values,
                    pairs[side].values.data(),
                    pairs[side].size * sizeof(NNUE::Stockfish::FeatureIndex));
        accumulator.pawn_pairs_valid[side] = 1;
    }

    Network::ApplyDelta(state.values, state.values, &delta);
    Network::ApplyPsqtDelta(state.psqt, state.psqt, &delta);
    std::memcpy(
        accumulator.values[side],
        state.values,
        sizeof(Network::acc_t) * Network::N_HIDDEN);
    std::memcpy(
        accumulator.psqt[side],
        state.psqt,
        sizeof(float) * Network::MAX_OUTPUT_BUCKETS);
    accumulator.correct[side] = 1;
    invalidate_network_eval(accumulator);
}

void update_network_feature(Network::Accumulator & accumulator,
                          enyo::PieceType pieceType,
                          enyo::Color pieceColor,
                          enyo::square_t square,
                          enyo::square_t kingSquare_White,
                          enyo::square_t kingSquare_Black,
                          bool add)
{
    if (Network::INPUT_WEIGHTS == nullptr)
        return;

    invalidate_network_eval(accumulator);
    for (auto side : {enyo::white, enyo::black}) {
        Network::Delta delta;
        const int feature = Network::FeatureIdx(
            pieceType,
            pieceColor,
            square,
            side == enyo::white ? kingSquare_White : kingSquare_Black,
            side);
        if (add)
            delta.add[delta.a++] = feature;
        else
            delta.rem[delta.r++] = feature;
        Network::ApplyDelta(accumulator.values[side], accumulator.values[side], &delta);
        Network::ApplyPsqtDelta(accumulator.psqt[side], accumulator.psqt[side], &delta);
    }
}

void move_network_feature(Network::Accumulator & accumulator,
                        enyo::PieceType pieceType,
                        enyo::Color pieceColor,
                        enyo::square_t from_square,
                        enyo::square_t to_square,
                        enyo::square_t kingSquare_White,
                        enyo::square_t kingSquare_Black)
{
    if (Network::INPUT_WEIGHTS == nullptr)
        return;

    invalidate_network_eval(accumulator);
    for (auto side : {enyo::white, enyo::black}) {
        const auto king_square = side == enyo::white ? kingSquare_White : kingSquare_Black;
        Network::Delta delta;
        delta.rem[delta.r++] = Network::FeatureIdx(
            pieceType, pieceColor, from_square, king_square, side);
        delta.add[delta.a++] = Network::FeatureIdx(
            pieceType, pieceColor, to_square, king_square, side);
        Network::ApplyDelta(accumulator.values[side], accumulator.values[side], &delta);
        Network::ApplyPsqtDelta(accumulator.psqt[side], accumulator.psqt[side], &delta);
    }
}

void move_network_feature_from(Network::Accumulator & dest,
                             const Network::Accumulator & src,
                             enyo::PieceType pieceType,
                             enyo::Color pieceColor,
                             enyo::square_t from_square,
                             enyo::square_t to_square,
                             enyo::PieceType capturedPieceType,
                             enyo::Color capturedPieceColor,
                             enyo::square_t kingSquare_White,
                             enyo::square_t kingSquare_Black)
{
    if (Network::INPUT_WEIGHTS == nullptr)
        return;

    invalidate_network_eval(dest);
    for (auto side : {enyo::white, enyo::black}) {
        const auto king_square = side == enyo::white ? kingSquare_White : kingSquare_Black;
        Network::Delta delta;
        delta.rem[delta.r++] = Network::FeatureIdx(
            pieceType, pieceColor, from_square, king_square, side);
        if (capturedPieceType != enyo::no_piece_type) {
            delta.rem[delta.r++] = Network::FeatureIdx(
                capturedPieceType, capturedPieceColor, to_square, king_square, side);
        }
        delta.add[delta.a++] = Network::FeatureIdx(
            pieceType, pieceColor, to_square, king_square, side);
        Network::ApplyDelta(dest.values[side], src.values[side], &delta);
        Network::ApplyPsqtDelta(dest.psqt[side], src.psqt[side], &delta);
    }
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

void move_network_feature_from_for_side(Network::Accumulator & dest,
                                      const Network::Accumulator & src,
                                      enyo::Move move,
                                      uint16_t captured,
                                      enyo::Color side,
                                      enyo::square_t king_square)
{
    const auto mover = move.src_color();
    const bool own_king_move = mover == side && move.src_piece() == enyo::king;
    const auto add_king_square = own_king_move ? move.dst_sq() : king_square;
    const auto captured_piece = packed_network_capture_piece(captured);
    const auto captured_square = packed_network_capture_square(captured);
    const auto to_piece = move.flags() == enyo::Move::Flags::promote
        ? move.promo_piece()
        : move.src_piece();

    const int from_feature = Network::FeatureIdx(
        move.src_piece(), mover, move.src_sq(), king_square, side);
    const int to_feature = Network::FeatureIdx(
        to_piece, mover, move.dst_sq(), add_king_square, side);

    if (move.flags() == enyo::Move::Flags::castle) {
        const bool kingside = move.dst_sq() < move.src_sq();
        const enyo::square_t rook_from = mover == enyo::white
            ? (kingside ? enyo::h1 : enyo::a1)
            : (kingside ? enyo::h8 : enyo::a8);
        const enyo::square_t rook_to = mover == enyo::white
            ? (kingside ? enyo::f1 : enyo::d1)
            : (kingside ? enyo::f8 : enyo::d8);
        Network::ApplySubSubAddAdd(
            dest.values[side],
            src.values[side],
            from_feature,
            Network::FeatureIdx(enyo::rook, mover, rook_from, king_square, side),
            to_feature,
            Network::FeatureIdx(enyo::rook, mover, rook_to, king_square, side));
        Network::Delta delta;
        delta.rem[delta.r++] = from_feature;
        delta.rem[delta.r++] = Network::FeatureIdx(
            enyo::rook, mover, rook_from, king_square, side);
        delta.add[delta.a++] = to_feature;
        delta.add[delta.a++] = Network::FeatureIdx(
            enyo::rook, mover, rook_to, king_square, side);
        Network::ApplyPsqtDelta(dest.psqt[side], src.psqt[side], &delta);
        return;
    }

    if (captured_piece != enyo::no_piece_type) {
        Network::ApplySubSubAdd(
            dest.values[side],
            src.values[side],
            from_feature,
            Network::FeatureIdx(captured_piece, ~mover, captured_square, king_square, side),
            to_feature);
        Network::Delta delta;
        delta.rem[delta.r++] = from_feature;
        delta.rem[delta.r++] = Network::FeatureIdx(
            captured_piece, ~mover, captured_square, king_square, side);
        delta.add[delta.a++] = to_feature;
        Network::ApplyPsqtDelta(dest.psqt[side], src.psqt[side], &delta);
        return;
    }

    Network::ApplySubAdd(dest.values[side], src.values[side], from_feature, to_feature);
    Network::Delta delta;
    delta.rem[delta.r++] = from_feature;
    delta.add[delta.a++] = to_feature;
    Network::ApplyPsqtDelta(dest.psqt[side], src.psqt[side], &delta);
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
    Network::Delta delta;
    for (uint8_t i = 0; i < dest.lazy_rem_count[side]; ++i)
        delta.rem[delta.r++] = dest.lazy_rem[side][i];
    for (uint8_t i = 0; i < dest.lazy_add_count[side]; ++i)
        delta.add[delta.a++] = dest.lazy_add[side][i];
    Network::ApplyPsqtDelta(dest.psqt[side], src.psqt[side], &delta);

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

template void Net::updateAccumulator<true>(
    enyo::PieceType,
    enyo::Color,
    enyo::square_t,
    enyo::square_t,
    enyo::square_t
);

template void Net::updateAccumulator<false>(
    enyo::PieceType,
    enyo::Color,
    enyo::square_t,
    enyo::square_t,
   enyo::square_t
);

template <bool add>
void Net::updateAccumulator(
    enyo::PieceType pieceType,
    enyo::Color pieceColor,
    enyo::square_t square,
    enyo::square_t kingSquare_White,
    enyo::square_t kingSquare_Black)
{
    if (use_network()) {
        update_network_feature(
            network_accumulator_stack[currentAccumulator],
            pieceType,
            pieceColor,
            square,
            kingSquare_White,
            kingSquare_Black,
            add);
        return;
    }
    if (Network::INPUT_WEIGHTS != nullptr) {
        update_network_feature(
            network_accumulator_stack[currentAccumulator],
            pieceType,
            pieceColor,
            square,
            kingSquare_White,
            kingSquare_Black,
            add);
    }

    Accumulator &accumulator = accumulator_stack[currentAccumulator];
    for (auto side : {enyo::white, enyo::black}) {
        const int inputs =
            index(
                pieceType,
                pieceColor,
                square,
                side,
                side == enyo::white
                ? kingSquare_White
                : kingSquare_Black
            );
        const auto weights = inputWeights.data() + inputs * HIDDEN_SIZE;

        if constexpr (add) {
            for (int i = 0; i < HIDDEN_SIZE / 4; ++i) {
                accumulator[side][i * 4 + 0] += weights[i * 4 + 0];
                accumulator[side][i * 4 + 1] += weights[i * 4 + 1];
                accumulator[side][i * 4 + 2] += weights[i * 4 + 2];
                accumulator[side][i * 4 + 3] += weights[i * 4 + 3];
            }
        } else {
            for (int i = 0; i < HIDDEN_SIZE / 4; ++i) {
                accumulator[side][i * 4 + 0] -= weights[i * 4 + 0];
                accumulator[side][i * 4 + 1] -= weights[i * 4 + 1];
                accumulator[side][i * 4 + 2] -= weights[i * 4 + 2];
                accumulator[side][i * 4 + 3] -= weights[i * 4 + 3];
            }
        }
    }
}

void Net::updateAccumulator(
    enyo::PieceType pieceType,
    enyo::Color pieceColor,
    enyo::square_t from_square,
    enyo::square_t to_square,
    enyo::square_t kingSquare_White,
    enyo::square_t kingSquare_Black)
{
    if (use_network()) {
        move_network_feature(
            network_accumulator_stack[currentAccumulator],
            pieceType,
            pieceColor,
            from_square,
            to_square,
            kingSquare_White,
            kingSquare_Black);
        return;
    }
    if (Network::INPUT_WEIGHTS != nullptr) {
        move_network_feature(
            network_accumulator_stack[currentAccumulator],
            pieceType,
            pieceColor,
            from_square,
            to_square,
            kingSquare_White,
            kingSquare_Black);
    }

    Accumulator &accumulator = accumulator_stack[currentAccumulator];
#if defined(USE_SIMD)
    for (auto side : {white, black}) {
        const int inputClear =
            index(
                pieceType,
                pieceColor,
                from_square,
                side,
                side == enyo::white
                ? kingSquare_White
                : kingSquare_Black
            );
        const int inputAdd =
            index(
                pieceType,
                pieceColor,
                to_square,
                side, side == enyo::white
                ? kingSquare_White
                : kingSquare_Black
            );

        const auto weightSub = reinterpret_cast<register_type16 *>(inputWeights.data() + inputClear * HIDDEN_SIZE);
        const auto weightAdd = reinterpret_cast<register_type16 *>(inputWeights.data() + inputAdd * HIDDEN_SIZE);
        const auto input = reinterpret_cast<register_type16 *>(accumulator[side].data());
        const auto output = reinterpret_cast<register_type16 *>(accumulator[side].data());

        for (int i = 0; i < HIDDEN_SIZE / STRIDE_16_BIT / 4; ++i) {
            output[i * 4 + 0] =
                register_add_epi16(register_sub_epi16(input[i * 4 + 0], weightSub[i * 4 + 0]), weightAdd[i * 4 + 0]);
            output[i * 4 + 1] =
                register_add_epi16(register_sub_epi16(input[i * 4 + 1], weightSub[i * 4 + 1]), weightAdd[i * 4 + 1]);
            output[i * 4 + 2] =
                register_add_epi16(register_sub_epi16(input[i * 4 + 2], weightSub[i * 4 + 2]), weightAdd[i * 4 + 2]);
            output[i * 4 + 3] =
                register_add_epi16(register_sub_epi16(input[i * 4 + 3], weightSub[i * 4 + 3]), weightAdd[i * 4 + 3]);
        }
    }
#else
    for (auto side : {enyo::white, enyo::black}) {
        const int inputClear =
            index(
                pieceType,
                pieceColor,
                from_square,
                side,
                side == enyo::white
                ? kingSquare_White
                : kingSquare_Black
            );
        const int inputAdd =
            index(
                pieceType,
                pieceColor,
                to_square,
                side,
                side == enyo::white
                ? kingSquare_White
                : kingSquare_Black
            );

        const auto weightSub = inputWeights.data() + inputClear * HIDDEN_SIZE;
        const auto weightAdd = inputWeights.data() + inputAdd * HIDDEN_SIZE;

        for (int i = 0; i < HIDDEN_SIZE / 4; ++i) {
            accumulator[side][i * 4 + 0] += static_cast<int16_t>(-weightSub[i * 4 + 0] + weightAdd[i * 4 + 0]);
            accumulator[side][i * 4 + 1] += static_cast<int16_t>(-weightSub[i * 4 + 1] + weightAdd[i * 4 + 1]);
            accumulator[side][i * 4 + 2] += static_cast<int16_t>(-weightSub[i * 4 + 2] + weightAdd[i * 4 + 2]);
            accumulator[side][i * 4 + 3] += static_cast<int16_t>(-weightSub[i * 4 + 3] + weightAdd[i * 4 + 3]);
        }
    }
#endif
}

void Net::applyMoveDelta(
    enyo::PieceType pieceType,
    enyo::Color pieceColor,
    enyo::square_t from_square,
    enyo::square_t to_square,
    enyo::PieceType capturedPieceType,
    enyo::square_t kingSquare_White,
    enyo::square_t kingSquare_Black)
{
    if (capturedPieceType == enyo::no_piece_type) {
        updateAccumulator(
            pieceType, pieceColor, from_square, to_square,
            kingSquare_White, kingSquare_Black);
        return;
    }

    const auto capturedColor = ~pieceColor;
    if (use_network()) {
        move_network_feature(
            network_accumulator_stack[currentAccumulator],
            pieceType, pieceColor, from_square, to_square,
            kingSquare_White, kingSquare_Black);
        update_network_feature(
            network_accumulator_stack[currentAccumulator],
            capturedPieceType, capturedColor, to_square,
            kingSquare_White, kingSquare_Black, false);
        return;
    }
    if (Network::INPUT_WEIGHTS != nullptr) {
        move_network_feature(
            network_accumulator_stack[currentAccumulator],
            pieceType, pieceColor, from_square, to_square,
            kingSquare_White, kingSquare_Black);
        update_network_feature(
            network_accumulator_stack[currentAccumulator],
            capturedPieceType, capturedColor, to_square,
            kingSquare_White, kingSquare_Black, false);
    }

    Accumulator &accumulator = accumulator_stack[currentAccumulator];
    for (auto side : {enyo::white, enyo::black}) {
        const auto king_square = side == enyo::white ? kingSquare_White : kingSquare_Black;
        const int inputClear = index(pieceType, pieceColor, from_square, side, king_square);
        const int inputAdd   = index(pieceType, pieceColor, to_square, side, king_square);
        const int inputCap   = index(capturedPieceType, capturedColor, to_square, side, king_square);

#if defined(USE_SIMD)
        const auto weightSub = reinterpret_cast<register_type16 *>(inputWeights.data() + inputClear * HIDDEN_SIZE);
        const auto weightAdd = reinterpret_cast<register_type16 *>(inputWeights.data() + inputAdd * HIDDEN_SIZE);
        const auto weightCap = reinterpret_cast<register_type16 *>(inputWeights.data() + inputCap * HIDDEN_SIZE);
        const auto values = reinterpret_cast<register_type16 *>(accumulator[side].data());

        for (int i = 0; i < HIDDEN_SIZE / STRIDE_16_BIT; ++i) {
            values[i] = register_sub_epi16(
                register_add_epi16(
                    register_sub_epi16(values[i], weightSub[i]),
                    weightAdd[i]),
                weightCap[i]);
        }
#else
        const auto weightSub = inputWeights.data() + inputClear * HIDDEN_SIZE;
        const auto weightAdd = inputWeights.data() + inputAdd * HIDDEN_SIZE;
        const auto weightCap = inputWeights.data() + inputCap * HIDDEN_SIZE;

        for (int i = 0; i < HIDDEN_SIZE; ++i) {
            accumulator[side][i] = static_cast<int16_t>(
                accumulator[side][i] - weightSub[i] + weightAdd[i] - weightCap[i]);
        }
#endif
    }
}

void Net::updateAccumulatorFromPrevious(
    enyo::PieceType pieceType,
    enyo::Color pieceColor,
    enyo::square_t from_square,
    enyo::square_t to_square,
    enyo::PieceType capturedPieceType,
    enyo::Color capturedPieceColor,
    enyo::square_t kingSquare_White,
    enyo::square_t kingSquare_Black)
{
    assert(currentAccumulator > 0 && "Network previous accumulator missing");
    move_network_feature_from(
        network_accumulator_stack[currentAccumulator],
        network_accumulator_stack[currentAccumulator - 1],
        pieceType,
        pieceColor,
        from_square,
        to_square,
        capturedPieceType,
        capturedPieceColor,
        kingSquare_White,
        kingSquare_Black);
}

bool Net::try_network_eager_move(enyo::Move move,
                               enyo::PieceType capturedPieceType,
                               enyo::square_t capturedSquare,
                               enyo::square_t kingSquare_White,
                               enyo::square_t kingSquare_Black)
{
    if (!use_network() || currentAccumulator == 0)
        return false;
    if (Network::FULL_THREATS_ENABLED || Network::SLIDER_XRAY_THREATS_ENABLED
        || Network::PAWN_PAIRS_ENABLED)
        return false;
    if (move.src_piece() == enyo::king
     && Network::MoveRequiresRefresh(
            enyo::king,
            move.src_sq(),
            move.dst_sq(),
            move.src_color()))
        return false;

    const Network::Accumulator & parent =
        network_accumulator_stack[currentAccumulator - 1];
    if (!parent.correct[enyo::white] || !parent.correct[enyo::black])
        return false;

    Network::Accumulator & child = network_accumulator_stack[currentAccumulator];
    child.captured = pack_network_capture(capturedPieceType, capturedSquare);
    move_network_feature_from_for_side(
        child,
        parent,
        move,
        child.captured,
        enyo::white,
        kingSquare_White);
    move_network_feature_from_for_side(
        child,
        parent,
        move,
        child.captured,
        enyo::black,
        kingSquare_Black);
    child.correct[enyo::white] = 1;
    child.correct[enyo::black] = 1;
    invalidate_network_eval(child);
    child.move = move.data;
    return true;
}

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

    if (Network::FULL_THREATS_ENABLED || Network::SLIDER_XRAY_THREATS_ENABLED
        || Network::PAWN_PAIRS_ENABLED) {
        Network::Accumulator & current = network_accumulator_stack[currentAccumulator];

        if (current.correct[enyo::white] && current.correct[enyo::black])
            return;

        if (currentAccumulator > 0) {
            const Network::Accumulator & parent =
                network_accumulator_stack[currentAccumulator - 1];
            const bool parent_ok =
                parent.correct[enyo::white] && parent.correct[enyo::black]
                && (!( Network::FULL_THREATS_ENABLED
                    || Network::SLIDER_XRAY_THREATS_ENABLED)
                    || (parent.threats_valid[enyo::white]
                     && parent.threats_valid[enyo::black]))
                && (!Network::PAWN_PAIRS_ENABLED
                    || (parent.pawn_pairs_valid[enyo::white]
                     && parent.pawn_pairs_valid[enyo::black]));

            const enyo::Move move{current.move};
            if (parent_ok && move) {
                std::array<NNUE::Stockfish::FullThreats::IncrementalDelta, 2>
                    full_threat_deltas;
                if (Network::FULL_THREATS_ENABLED) {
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
                }
                using AF = NNUE::Stockfish::FullThreats::ActiveFeatures;
                std::array<AF, 2> cur_xray_threats{};
                if (Network::SLIDER_XRAY_THREATS_ENABLED)
                    cur_xray_threats = NNUE::Stockfish::FullThreats::GetSliderXrayActiveFeatures(board);
                std::array<NNUE::Stockfish::FeatureList<64>, 2> cur_pairs{};
                if (Network::PAWN_PAIRS_ENABLED)
                    cur_pairs = Network::PawnPairActiveFeatures(board);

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

                    if (Network::FULL_THREATS_ENABLED) {
                        for (size_t i = 0; i < full_threat_deltas[side].removed_size; ++i)
                            delta.rem[delta.r++] = Network::ThreatFeatureIdx(
                                full_threat_deltas[side].removed[i]);
                        for (size_t i = 0; i < full_threat_deltas[side].added_size; ++i)
                            delta.add[delta.a++] = Network::ThreatFeatureIdx(
                                full_threat_deltas[side].added[i]);
                        current.threats_valid[side] = 1;
                    } else if (Network::SLIDER_XRAY_THREATS_ENABLED) {
                        append_feature_difference(delta, parent.threats[side], cur_xray_threats[side]);
                        current.threats[side].size = cur_xray_threats[side].size;
                        std::memcpy(current.threats[side].values,
                                    cur_xray_threats[side].values.data(),
                                    cur_xray_threats[side].size * sizeof(NNUE::Stockfish::FeatureIndex));
                        current.threats_valid[side] = 1;
                    }
                    if (Network::PAWN_PAIRS_ENABLED) {
                        append_feature_difference(delta, parent.pawn_pairs[side], cur_pairs[side]);
                        current.pawn_pairs[side].size = cur_pairs[side].size;
                        std::memcpy(current.pawn_pairs[side].values,
                                    cur_pairs[side].values.data(),
                                    cur_pairs[side].size * sizeof(NNUE::Stockfish::FeatureIndex));
                        current.pawn_pairs_valid[side] = 1;
                    }

                    Network::ApplyDelta(
                        current.values[side], parent.values[side], &delta);
                    Network::ApplyPsqtDelta(
                        current.psqt[side], parent.psqt[side], &delta);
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

    if (use_network()) {
        refresh_network(board);
        return;
    }

    Accumulator &accumulator = accumulator_stack[currentAccumulator];
    accumulator.clear();

    uint64_t pieces = board.color_bb[enyo::white] | board.color_bb[enyo::black];
    while (pieces) {
        enyo::square_t sq = pop_lsb(pieces);
        enyo::PieceType pt = board.pt_mb[sq];
        auto color = board.color_bb[enyo::white] & (1ULL << sq) ? enyo::white : enyo::black;

        updateAccumulator<true>(
            pt,
            color,
            sq,
            lsb(board.pt_bb[enyo::white][enyo::king]),
            lsb(board.pt_bb[enyo::black][enyo::king])
        );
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

// Compute a collision-resistant hash of piece positions for
// AccumulatorCache validation.
//
// The previous implementation used `pt << (sq + color*6)` which
// XOR-collides on trivial swaps — pawn(=1) at sq=N and knight(=2)
// at sq=N-1 contribute identical values and cancel, so boards
// that differ in those two pieces hash identically. The shift
// also exceeds 63 for black pieces at high squares (UB).
//
// Cache hits on collisions returned a stale accumulator. Fixing
// just this hash (distill_clean vs default.nn) moved SPRT from
// -711 Elo to -336 Elo — a ~375 Elo improvement that was
// silently costing every trained-net SPRT in the project.
//
// This implementation reuses the Board's Zobrist psq randoms (the
// same ones the transposition table trusts). Collision probability
// is ~2^-64.
static uint64_t compute_pieces_hash(const enyo::Board &board) {
    uint64_t hash = 0;
    uint64_t pieces = board.color_bb[enyo::white] | board.color_bb[enyo::black];
    while (pieces) {
        enyo::square_t sq = pop_lsb(pieces);
        enyo::PieceType pt = board.pt_mb[sq];
        auto color = board.color_bb[enyo::white] & (1ULL << sq)
            ? enyo::white : enyo::black;
        hash ^= board.zbrs.psq_[color][pt][sq];
    }
    return hash;
}

void Net::update_cache(enyo::Board &board, enyo::square_t w_ksq, enyo::square_t b_ksq) {
    // Update cache for both king positions
    auto pieces_hash = compute_pieces_hash(board);
    
    cache.entries[enyo::white][w_ksq].acc.copy(accumulator_stack[currentAccumulator]);
    cache.entries[enyo::white][w_ksq].pieces_hash = pieces_hash;
    cache.entries[enyo::white][w_ksq].valid = true;
    
    cache.entries[enyo::black][b_ksq].acc.copy(accumulator_stack[currentAccumulator]);
    cache.entries[enyo::black][b_ksq].pieces_hash = pieces_hash;
    cache.entries[enyo::black][b_ksq].valid = true;
}

void Net::refresh_with_cache(enyo::Board &board) {
    if (use_network()) {
        refresh_network(board);
        return;
    }

    enyo::square_t w_ksq = lsb(board.pt_bb[enyo::white][enyo::king]);
    enyo::square_t b_ksq = lsb(board.pt_bb[enyo::black][enyo::king]);
    auto pieces_hash = compute_pieces_hash(board);
    
    // Check if we have a valid cached accumulator for these king positions
    auto& w_entry = cache.entries[enyo::white][w_ksq];
    auto& b_entry = cache.entries[enyo::black][b_ksq];
    
    if (w_entry.valid && b_entry.valid && 
        w_entry.pieces_hash == pieces_hash && b_entry.pieces_hash == pieces_hash) {
        // Cache hit! Copy from cache
        accumulator_stack[currentAccumulator].copy(w_entry.acc);
        refresh_network(board);
        return;
    }
    
    // Cache miss - do full refresh and update cache
    refresh(board);
    update_cache(board, w_ksq, b_ksq);
}


int32_t Net::Evaluate(enyo::Color side) {
    Accumulator &accumulator = accumulator_stack[currentAccumulator];

#if defined(USE_SIMD)

    register_type16 reluBias{};
    register_type32 res{};

    const auto accumulator_us = reinterpret_cast<register_type16 *>(accumulator[side].data());
    const auto accumulator_them = reinterpret_cast<register_type16 *>(accumulator[!side].data());
    const auto weights = reinterpret_cast<register_type16 *>(hiddenWeights.data());

    for (int i = 0; i < HIDDEN_SIZE / STRIDE_16_BIT; i++) {
        res = register_add_epi32(res, register_madd_epi16(register_max_epi16(accumulator_us[i], reluBias), weights[i]));
    }

    for (int i = 0; i < HIDDEN_SIZE / STRIDE_16_BIT; i++) {
        res = register_add_epi32(res, register_madd_epi16(register_max_epi16(accumulator_them[i], reluBias), weights[i + HIDDEN_SIZE / STRIDE_16_BIT]));
    }

    const auto output = sumRegisterEpi32(res) + hiddenBias[0];
    return output / (INPUT_QUANTIZATION * HIDDEN_QUANTIZATON);

#else
    int32_t output = hiddenBias[0];

    for (int chunks = 0; chunks < HIDDEN_SIZE / 256; chunks++) {
        const int offset = chunks * 256;
        for (int i = 0; i < 256; i++) {
            output += relu(accumulator[side][i + offset]) * hiddenWeights[i + offset];
        }
    }

    for (int chunks = 0; chunks < HIDDEN_SIZE / 256; chunks++) {
        const int offset = chunks * 256;
        for (int i = 0; i < 256; i++) {
            output += relu(accumulator[!side][i + offset]) * hiddenWeights[HIDDEN_SIZE + i + offset];
        }
    }

    return output / INPUT_QUANTIZATION / HIDDEN_QUANTIZATON;

#endif
}

int32_t Net::Evaluate2(enyo::Board &board, enyo::Color side) {
    assert(side == board.side && "Network eval cache is side-to-move keyed");
    if (Network::Reckless::Loaded()) {
        ensure_eval_cache_current();
        auto& entry = network_eval_cache[board.hash & (network_eval_cache_size - 1)];
        if (entry.hash == board.hash && entry.valid)
            return entry.eval;
        const int32_t eval = Network::Reckless::Evaluate(board);
        entry.hash = board.hash;
        entry.eval = eval;
        entry.valid = 1;
        return eval;
    }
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
    const Network::HeadFeatures head_features = Network::MaterialHeadFeatures(summary);
    const int32_t eval = Network::ScaleEval(
        summary,
        Network::Propagate(
            &accumulator,
            static_cast<int>(side),
            Network::MaterialCountBucket(summary),
            &head_features));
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

void Net::print_indexes(
    const enyo::Board &board,
    const enyo::PieceType pt,
    const enyo::square_t sq,
    enyo::square_t kingSquare)
{

    auto color = board.color_bb[enyo::white] & sq ? enyo::white : enyo::black;
    std::cout << "W [" << int(pt) << ", " << int(color) << ", " << int(sq)
              << "  ]: " << index(pt, color, sq, enyo::white, h1a1(kingSquare)) << "\n";
    std::cout << "B [" << int(pt) << ", " << int(color) << ", " << int(sq)
              << "  ]: " << index(pt, color, sq, enyo::black, h1a1(kingSquare)) << "\n";
}

#if 1
void Net::Benchmark()
{
    enyo::Board board{"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"};

    std::cout << "Testing Evaluation speed...\n" << std::endl;

    float eval_time_sum = 0;
    float refresh_time_sum = 0;
    float update_time_sum = 0;

    std::vector<std::string> bench_fens = {
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
    };
    for (auto &pos : bench_fens) {
        board.set(pos);

        long long time_sum = 0;
        int eval = 0;

        for (int i = 0; i < 1e7; i++) {
            auto start = std::chrono::steady_clock::now();
            eval = Evaluate(board.side);
            auto end = std::chrono::steady_clock::now();

            time_sum += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
        }

        float eval_time = static_cast<float>(time_sum) / 1e7f;
        eval_time_sum += eval_time;

        printf("%7.3f ns | eval: %4d | %-90s\n", eval_time, eval, pos.c_str());
    }

    std::cout << "\nTesting Refresh speed...\n" << std::endl;

    for (auto &pos : bench_fens) {
        board.set(pos);

        long long time_sum = 0;

        for (int i = 0; i < 1e6; i++) {
            auto start = std::chrono::steady_clock::now();
            refresh(board);
            auto end = std::chrono::steady_clock::now();

            time_sum += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
        }

        float refresh_time = static_cast<float>(time_sum) / 1e6f;
        refresh_time_sum += refresh_time;

        printf("%10.3f ns | %-90s\n", refresh_time, pos.c_str());
    }

    std::cout << "\nTesting Update speed...\n" << std::endl;

    for (auto &pos : bench_fens) {
        board.set(pos);

        auto const moves = generate_legal_moves<enyo::white>(board);

        long long time_sum = 0;

        // PWA: white only
        for (int iteration = 0; iteration < 1e5; iteration++) {
            for (auto move : moves) {
                auto start = std::chrono::steady_clock::now();

                apply_move<white>(board, move);
                revert_move<white>(board);

                auto end = std::chrono::steady_clock::now();

                time_sum += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
            }
        }

        float update_time = static_cast<float>(time_sum) / static_cast<float>(moves.size()) / 1e5f;
        update_time_sum += update_time;

        printf("%10.3f ns | %-90s\n", update_time, pos.c_str());
    }

    std::cout << "\n";
    std::cout << "Average evaluation time: " << eval_time_sum / static_cast<float>(bench_fens.size()) << " ns" << std::endl;
    std::cout << "Average refresh time: " << refresh_time_sum / static_cast<float>(bench_fens.size()) << " ns" << std::endl;
    std::cout << "Average update time: " << update_time_sum / static_cast<float>(bench_fens.size()) << " ns" << std::endl;
}
#endif

// Unpack a contiguous net blob (int16 input weights + int16 input bias
// + int16 hidden weights + int32 hidden bias) from memory. Shared
// between the embedded-blob and on-disk paths.
static bool ReadBinFromMemory(const unsigned char * data, size_t size)
{
    if (!IsSupportedLegacyNetworkSize(size)) {
        std::print(
            "nnue: unsupported legacy net size {} (expected {} or {} bytes); rejecting load\n",
            size,
            LEGACY_NETWORK_SIZE,
            LEGACY_NETWORK_FILE_SIZE);
        return false;
    }

    if (size == LEGACY_NETWORK_FILE_SIZE
        && std::memcmp(
            data + LEGACY_NETWORK_SIZE,
            LEGACY_NETWORK_TRAILER.data(),
            LEGACY_NETWORK_TRAILER.size()) != 0) {
        std::print("nnue: invalid legacy net trailer; rejecting load\n");
        return false;
    }

    size_t memoryIndex = 0;

    std::memcpy(inputWeights.data(), &data[memoryIndex], INPUT_SIZE * HIDDEN_SIZE * sizeof(int16_t));
    memoryIndex += INPUT_SIZE * HIDDEN_SIZE * sizeof(int16_t);

    std::memcpy(inputBias.data(), &data[memoryIndex], HIDDEN_SIZE * sizeof(int16_t));
    memoryIndex += HIDDEN_SIZE * sizeof(int16_t);

    std::memcpy(hiddenWeights.data(), &data[memoryIndex], HIDDEN_DSIZE * OUTPUT_SIZE * sizeof(int16_t));
    memoryIndex += HIDDEN_DSIZE * OUTPUT_SIZE * sizeof(int16_t);

    std::memcpy(hiddenBias.data(), &data[memoryIndex], OUTPUT_SIZE * sizeof(int32_t));
    memoryIndex += OUTPUT_SIZE * sizeof(int32_t);

#ifdef DEBUG
    std::cout << "Memory index: " << memoryIndex << std::endl;
    std::cout << "Size: " << size << std::endl;
    std::cout << "Bias: " << hiddenBias[0] / INPUT_QUANTIZATION / HIDDEN_QUANTIZATON << std::endl;
    std::cout << std::endl;
#endif
    return true;
}

bool ReadBin() {
    return ReadBinFromMemory(gEVALData, gEVALSize);
}

const unsigned char * EmbeddedNetworkData() {
    return gEVALData;
}

size_t EmbeddedNetworkSize() {
    return gEVALSize;
}

// Load a .net file from disk into the module-level weight arrays.
// Returns true on success, false on any filesystem/size error (caller
// falls back to the embedded blob). Safe to call repeatedly — the
// weight arrays are plain std::array so the old contents are simply
// overwritten.
static bool LoadFromDisk(const std::string & path)
{
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || ec) {
        // Silent: a missing file is the normal case for the sentinel
        // default ("default.nn"), which is expected to fall through
        // to the embedded blob. Real errors surface on open/read.
        return false;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::print("nnue: failed to open '{}' for reading\n", path);
        return false;
    }
    std::vector<unsigned char> buf(
        (std::istreambuf_iterator<char>(in)),
        std::istreambuf_iterator<char>());
    if (buf.empty()) {
        std::print("nnue: empty file '{}'\n", path);
        return false;
    }
    return ReadBinFromMemory(buf.data(), buf.size());
}

bool Init(const std::string & file_name)
{
    // Empty path or failed file load uses the embedded default network
    // (produced by INCBIN at build time from net/default.nn). This
    // returns false for an explicit file failure so callers can reject it.
    if (!file_name.empty() && LoadFromDisk(file_name)) {
        std::print("nnue: loaded network from '{}'\n", file_name);
        return true;
    }
    return ReadBin() && file_name.empty();
}

void feature_indices(const enyo::Board & board,
                     enyo::Color view,
                     std::vector<int> & out)
{
    out.clear();
    const enyo::square_t view_ksq =
        view == enyo::white
            ? lsb(board.pt_bb[enyo::white][enyo::king])
            : lsb(board.pt_bb[enyo::black][enyo::king]);

    // Mirror refresh()'s enumeration exactly: iterate both colors'
    // occupied squares via pop_lsb so order matches what the
    // accumulator saw when it was built.
    uint64_t pieces = board.color_bb[enyo::white] | board.color_bb[enyo::black];
    while (pieces) {
        enyo::square_t sq = pop_lsb(pieces);
        enyo::PieceType pt = board.pt_mb[sq];
        enyo::Color pc = (board.color_bb[enyo::white] & (1ULL << sq))
            ? enyo::white : enyo::black;
        out.push_back(index(pt, pc, sq, view, view_ksq));
    }
}

} // namespace NNUE
