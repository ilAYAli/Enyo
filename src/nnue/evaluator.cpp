#include "evaluator.hpp"

#include "board.hpp"
#include "config.hpp"
#include "full_threats.hpp"
#include "halfka_v2_hm.hpp"
#include "hugepages.hpp"
#include "nnue/enyo/enyo_halfka.hpp"
#include "model.hpp"

#include <algorithm>
#include <cassert>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace nnue {
namespace {

std::unique_ptr<Model> active_model;
uint64_t model_generation = 0;

static_assert(std::is_same_v<halfka_v2_hm::ActiveFeatures, enyo_halfka::ActiveFeatures>);

// The HalfKA feature set, fixed per net: chosen once per prepare so the
// update paths are compiled for each set without a per-feature branch.
template <KingInputs Inputs>
FeatureIndex king_feature(
    enyo::Color perspective,
    enyo::square_t square,
    enyo::PieceType piece,
    enyo::Color piece_color,
    enyo::square_t king_square)
{
    if constexpr (Inputs == KingInputs::halfkav2_hm)
        return halfka_v2_hm::make_index(perspective, square, piece, piece_color, king_square);
    else
        return enyo_halfka::make_index(perspective, square, piece, piece_color, king_square);
}

template <KingInputs Inputs>
halfka_v2_hm::ActiveFeatures king_features(const enyo::Board & board, enyo::Color perspective) {
    if constexpr (Inputs == KingInputs::halfkav2_hm)
        return halfka_v2_hm::get_active_features(board, perspective);
    else
        return enyo_halfka::get_active_features(board, perspective);
}

struct PerspectiveFeatures {
    halfka_v2_hm::ActiveFeatures halfka;
    ThreatFeatures threats;
};

// How a ply's accumulator follows from its parent's, kept until an
// evaluation needs it: most positions searched are never evaluated
// themselves nor have an evaluated descendant.
struct PendingUpdate {
    DeltaList<halfka_v2_hm::max_active_features> halfka;
    full_threats::IncrementalDelta threats;
    // rebuild from this ply's own feature lists instead.
    bool refresh = false;
    // This perspective's king moved: its HalfKA rows come from the refresh
    // cache instead of `halfka`, which is left empty.
    bool king = false;
};

using PieceBoards = std::array<std::array<enyo::bitboard_t, enyo::piece_type_nb>, enyo::color_nb>;

template <size_t Hidden>
struct PlyState {
    std::array<Accumulator<Hidden>, 2> accumulators;
    std::array<PerspectiveFeatures, 2> features;
    std::array<PendingUpdate, 2> pending;
    std::array<enyo::square_t, 2> kings{};
    // The refresh cache diffs against these: a king move then needs neither
    // HalfKA list.
    PieceBoards pieces{};
    uint64_t hash = 0;
    uint64_t generation = 0;
    NetworkOutput output;
    bool valid = false;
    bool eval_valid = false;
    // accumulators hold this position; otherwise they are the parent's plus
    // `pending`.
    bool computed = false;
    // features[].threats hold this position's lists. The move-driven update
    // only needs the changes, so it leaves them stale.
    bool threats_listed = false;
    // features[c].halfka holds this position's list. Only refreshes read the
    // lists, so moves leave them to ensure_halfka.
    std::array<bool, 2> halfka_listed{};
};

// The refresh cache: per perspective and king square, the HalfKA rows of the
// pieces last seen with the king there, so a king move or refresh applies only
// the rows that differ. Threat rows see the king only through its board half
// and are not cached.
template <size_t Hidden>
struct CacheEntry {
    Accumulator<Hidden> accumulator;
    PieceBoards pieces;
};

template <size_t Hidden>
struct Stack {
    std::vector<PlyState<Hidden>, enyo::HugePageAllocator<PlyState<Hidden>>> plies;
    // [perspective * 64 + king square]; empty until first used.
    std::vector<CacheEntry<Hidden>, enyo::HugePageAllocator<CacheEntry<Hidden>>> cache;
    uint64_t cache_generation = 0;

    CacheEntry<Hidden> & entry(enyo::Color perspective, enyo::square_t king) {
        if (cache_generation != model_generation) {
            cache.resize(2 * square_count);
            for (CacheEntry<Hidden> & entry : cache) {
                active_model->reset(entry.accumulator);
                entry.pieces = {};
            }
            cache_generation = model_generation;
        }
        return cache[static_cast<size_t>(perspective) * square_count + static_cast<size_t>(king)];
    }
};

template <size_t Capacity, typename Update>
void apply_feature_difference(
    const FeatureList<Capacity> & previous,
    const FeatureList<Capacity> & current,
    Update update)
{
    size_t old_index = 0;
    size_t new_index = 0;
    while (old_index < previous.size || new_index < current.size) {
        if (new_index == current.size
            || (old_index < previous.size
                && previous.values[old_index] < current.values[new_index])) {
            update(previous.values[old_index++], -1);
        } else if (old_index == previous.size
            || current.values[new_index] < previous.values[old_index]) {
            update(current.values[new_index++], 1);
        } else {
            ++old_index;
            ++new_index;
        }
    }
}

template <KingInputs Inputs>
void get_features(
    const enyo::Board & board, std::array<PerspectiveFeatures, 2> & features)
{
    std::array<ThreatFeatures, 2> threats;
    active_model->get_threat_features(board, threats);
    for (int perspective = enyo::white; perspective <= enyo::black; ++perspective) {
        const auto color = static_cast<enyo::Color>(perspective);
        features[color].halfka = king_features<Inputs>(board, color);
        features[color].threats = threats[color];
    }
}

template <size_t Capacity>
void copy_features(FeatureList<Capacity> & dest, const FeatureList<Capacity> & src) {
    dest.size = src.size;
    std::copy_n(src.values.begin(), src.size, dest.values.begin());
}

template <KingInputs Inputs>
void piece_difference(
    DeltaList<halfka_v2_hm::max_active_features> & delta,
    const PieceBoards & cached,
    const PieceBoards & pieces,
    enyo::Color perspective,
    enyo::square_t king)
{
    for (int c = enyo::white; c <= enyo::black; ++c) {
        const auto color = static_cast<enyo::Color>(c);
        for (int p = enyo::pawn; p <= static_cast<int>(enyo::king); ++p) {
            const auto piece = static_cast<enyo::PieceType>(p);
            enyo::bitboard_t added = pieces[c][p] & ~cached[c][p];
            enyo::bitboard_t removed = cached[c][p] & ~pieces[c][p];
            while (added)
                delta.add(king_feature<Inputs>(
                    perspective, static_cast<enyo::square_t>(enyo::pop_lsb(added)), piece, color, king));
            while (removed)
                delta.remove(king_feature<Inputs>(
                    perspective, static_cast<enyo::square_t>(enyo::pop_lsb(removed)), piece, color, king));
        }
    }
}

// The rows that take a cache entry to `pieces` with this perspective's king
// on `king`, which it then holds.
template <size_t Hidden>
DeltaList<halfka_v2_hm::max_active_features> cache_difference(
    CacheEntry<Hidden> & entry, const PieceBoards & pieces, enyo::Color perspective, enyo::square_t king)
{
    DeltaList<halfka_v2_hm::max_active_features> delta;
    if (active_model->king_inputs() == KingInputs::halfkav2_hm)
        piece_difference<KingInputs::halfkav2_hm>(delta, entry.pieces, pieces, perspective, king);
    else
        piece_difference<KingInputs::enyo_halfka>(delta, entry.pieces, pieces, perspective, king);
    entry.pieces = pieces;
    return delta;
}

// Rebuilds one perspective of `state`: the HalfKA rows from the refresh
// cache, every threat row from its threat list.
template <size_t Hidden>
void refresh_perspective(Stack<Hidden> & stack, PlyState<Hidden> & state, enyo::Color perspective) {
    const PerspectiveFeatures & features = state.features[perspective];
    CacheEntry<Hidden> & entry = stack.entry(perspective, state.kings[perspective]);
    const auto halfka = cache_difference(entry, state.pieces, perspective, state.kings[perspective]);
    active_model->apply_cached_king<Hidden>(
        nullptr, state.accumulators[perspective], nullptr, DeltaView{{}, {}},
        entry.accumulator, halfka,
        DeltaView{{features.threats.values.data(), features.threats.size}, {}});
}

// `state` = `parent` with this perspective's king moved: the HalfKA rows
// swap through the cache entries of both king squares.
template <size_t Hidden>
void update_king_perspective(
    Stack<Hidden> & stack,
    PlyState<Hidden> & state,
    const PlyState<Hidden> & parent,
    enyo::Color perspective,
    DeltaView threats)
{
    CacheEntry<Hidden> & from = stack.entry(perspective, parent.kings[perspective]);
    CacheEntry<Hidden> & to = stack.entry(perspective, state.kings[perspective]);
    const auto from_halfka = cache_difference(from, parent.pieces, perspective, parent.kings[perspective]);
    const auto to_halfka = cache_difference(to, state.pieces, perspective, state.kings[perspective]);
    active_model->apply_cached_king<Hidden>(
        &parent.accumulators[perspective], state.accumulators[perspective],
        &from.accumulator, from_halfka, to.accumulator, to_halfka, threats);
}

template <size_t Hidden>
void refresh(Stack<Hidden> & stack, PlyState<Hidden> & state) {
    for (int perspective = enyo::white; perspective <= enyo::black; ++perspective)
        refresh_perspective(stack, state, static_cast<enyo::Color>(perspective));
}

template <size_t Hidden>
void update_from_parent(
    Stack<Hidden> & stack,
    PlyState<Hidden> & state,
    const PlyState<Hidden> & parent)
{
    const auto & features = state.features;
    for (int perspective = enyo::white; perspective <= enyo::black; ++perspective) {
        FeatureDeltaList threats;
        apply_feature_difference(
            parent.features[perspective].threats,
            features[perspective].threats,
            [&](FeatureIndex index, int sign) {
                sign > 0 ? threats.add(index) : threats.remove(index);
            });
        if (state.kings[perspective] != parent.kings[perspective]) {
            update_king_perspective(
                stack, state, parent, static_cast<enyo::Color>(perspective), threats);
            continue;
        }
        FeatureDeltaList halfka;
        apply_feature_difference(
            parent.features[perspective].halfka,
            features[perspective].halfka,
            [&](FeatureIndex index, int sign) {
                sign > 0 ? halfka.add(index) : halfka.remove(index);
            });
        active_model->apply_deltas(
            &parent.accumulators[perspective],
            state.accumulators[perspective],
            halfka, threats);
    }
}

// dest = (src - removed) + added, all sorted; removed must all be in src.
template <size_t Capacity>
void patch_features(
    FeatureList<Capacity> & dest,
    const FeatureList<Capacity> & src,
    const FeatureIndex * removed, size_t removed_size,
    const FeatureIndex * added, size_t added_size)
{
    size_t read = 0;
    size_t r = 0;
    size_t a = 0;
    size_t write = 0;
    while (read < src.size || a < added_size) {
        if (read < src.size && r < removed_size && src.values[read] == removed[r]) {
            ++read;
            ++r;
        } else if (a < added_size && (read == src.size || added[a] < src.values[read])) {
            dest.values[write++] = added[a++];
        } else {
            dest.values[write++] = src.values[read++];
        }
    }
    assert(r == removed_size);
    dest.size = write;
}

// The changes of the move that led here, derived from the parent's features
// instead of regenerating and diffing every feature; applied when an
// evaluation needs them. A king move that flips its perspective's orientation
// is refreshed instead. Returns false, leaving `state` alone, for a feature set
// without a move-driven threat update.
template <KingInputs Inputs, size_t Hidden>
bool update_from_move(
    const enyo::Board & board, PlyState<Hidden> & state, const PlyState<Hidden> & parent)
{
    if (board.histply < 1)
        return false;
    const enyo::Move move = board.history[board.histply - 1].move;
    if (!move) {
        // Null move: no piece moved, so features and accumulators carry over.
        for (int perspective = enyo::white; perspective <= enyo::black; ++perspective) {
            state.halfka_listed[perspective] = false;
            if (parent.threats_listed)
                copy_features(state.features[perspective].threats, parent.features[perspective].threats);
            auto & pending = state.pending[perspective];
            pending.halfka.added_size = pending.halfka.removed_size = 0;
            pending.threats.added_size = pending.threats.removed_size = 0;
            pending.refresh = false;
            pending.king = false;
        }
        state.threats_listed = parent.threats_listed;
        return true;
    }
    const enyo::Color mover = move.src_color();
    const bool king_move = move.src_piece() == enyo::king;
    // Threat indices depend on a king only through which half of the board
    // (files a-d or e-h) it stands on.
    const bool reoriented = king_move
        && (to_nnue_square(move.src_sq()) % 8 < 4) != (to_nnue_square(move.dst_sq()) % 8 < 4);

    const bool en_passant = move.flags() == enyo::Move::Flags::enpassant;
    const enyo::PieceType captured_piece = en_passant ? enyo::pawn : move.dst_piece();
    const enyo::square_t captured_square = !en_passant
        ? move.dst_sq()
        : static_cast<enyo::square_t>(
            move.src_color() == enyo::white ? move.dst_sq() - 8 : move.dst_sq() + 8);

    if (!active_model->update_threat_features(
            board, move, captured_piece, captured_square,
            {&state.pending[enyo::white].threats, &state.pending[enyo::black].threats}))
        return false;
    state.threats_listed = false;

    const enyo::PieceType arrived = move.flags() == enyo::Move::Flags::promote
        ? move.promo_piece()
        : move.src_piece();
    enyo::square_t rook_from = enyo::nosquare;
    enyo::square_t rook_to = enyo::nosquare;
    if (move.flags() == enyo::Move::Flags::castle) {
        const bool kingside = move.dst_sq() < move.src_sq();
        rook_from = mover == enyo::white
            ? (kingside ? enyo::h1 : enyo::a1)
            : (kingside ? enyo::h8 : enyo::a8);
        rook_to = mover == enyo::white
            ? (kingside ? enyo::f1 : enyo::d1)
            : (kingside ? enyo::f8 : enyo::d8);
    }
    const auto order = [](std::array<FeatureIndex, halfka_v2_hm::max_active_features> & values, size_t size) {
        if (size == 2 && values[1] < values[0])
            std::swap(values[0], values[1]);
    };
    for (int perspective = enyo::white; perspective <= enyo::black; ++perspective) {
        const auto color = static_cast<enyo::Color>(perspective);
        auto & pending = state.pending[color];
        auto & halfka = pending.halfka;
        halfka.added_size = halfka.removed_size = 0;
        pending.refresh = reoriented && color == mover;
        pending.king = king_move && color == mover && !reoriented;
        if (pending.refresh) {
            std::array<ThreatFeatures, 2> threats;
            active_model->get_threat_features(board, threats);
            state.features[color].halfka = king_features<Inputs>(board, color);
            state.features[color].threats = threats[color];
            state.halfka_listed[color] = true;
        } else if (pending.king) {
            // This perspective's king bucket changed: every piece-square
            // feature does, and the refresh cache diffs the pieces instead.
            state.halfka_listed[color] = false;
        } else {
            // This perspective's king did not move: at most two pieces leave
            // a square and two arrive.
            const auto king_square = static_cast<enyo::square_t>(
                enyo::lsb(board.pt_bb[color][enyo::king]));
            halfka.remove(king_feature<Inputs>(
                color, move.src_sq(), move.src_piece(), mover, king_square));
            if (captured_piece != enyo::no_piece_type)
                halfka.remove(king_feature<Inputs>(
                    color, captured_square, captured_piece, ~mover, king_square));
            if (rook_from != enyo::nosquare)
                halfka.remove(king_feature<Inputs>(color, rook_from, enyo::rook, mover, king_square));
            halfka.add(king_feature<Inputs>(color, move.dst_sq(), arrived, mover, king_square));
            if (rook_to != enyo::nosquare)
                halfka.add(king_feature<Inputs>(color, rook_to, enyo::rook, mover, king_square));
            order(halfka.removed, halfka.removed_size);
            order(halfka.added, halfka.added_size);
            state.halfka_listed[color] = false;
        }
    }
    return true;
}

// `state`'s HalfKA list for `color`, built from its pieces.
template <size_t Hidden>
void list_halfka(PlyState<Hidden> & state, enyo::Color color) {
    DeltaList<halfka_v2_hm::max_active_features> delta;
    if (active_model->king_inputs() == KingInputs::halfkav2_hm)
        piece_difference<KingInputs::halfkav2_hm>(delta, PieceBoards{}, state.pieces, color, state.kings[color]);
    else
        piece_difference<KingInputs::enyo_halfka>(delta, PieceBoards{}, state.pieces, color, state.kings[color]);
    auto & list = state.features[color].halfka;
    list.size = delta.added_size;
    std::copy_n(delta.added.begin(), delta.added_size, list.values.begin());
    std::sort(list.values.begin(), list.values.begin() + list.size);
}

// Brings plies[ply]'s HalfKA list for `color` up to date from the nearest
// listed ancestor and the pending changes of the plies after it.
template <size_t Hidden>
void ensure_halfka(Stack<Hidden> & stack, size_t ply, enyo::Color color) {
    auto & plies = stack.plies;
    size_t first = ply;
    while (!plies[first].halfka_listed[color] && !plies[first].pending[color].king) {
        assert(first > 0);
        --first;
    }
    if (!plies[first].halfka_listed[color]) {
        list_halfka(plies[first], color);
        plies[first].halfka_listed[color] = true;
    }
    for (size_t p = first + 1; p <= ply; ++p) {
        const auto & delta = plies[p].pending[color].halfka;
        patch_features(
            plies[p].features[color].halfka, plies[p - 1].features[color].halfka,
            delta.removed.data(), delta.removed_size, delta.added.data(), delta.added_size);
        plies[p].halfka_listed[color] = true;
    }
}

// Brings plies[ply]'s accumulators up to date, applying the pending updates
// of it and of every ancestor not yet computed. Every ply up to `ply` holds
// the current line.
template <size_t Hidden>
void materialize(Stack<Hidden> & stack, size_t ply) {
    auto & plies = stack.plies;
    size_t first = ply;
    while (!plies[first].computed) {
        assert(first > 0);
        --first;
    }
    for (size_t p = first + 1; p <= ply; ++p) {
        PlyState<Hidden> & state = plies[p];
        for (int perspective = enyo::white; perspective <= enyo::black; ++perspective) {
            const auto color = static_cast<enyo::Color>(perspective);
            const PendingUpdate & pending = state.pending[color];
            if (pending.refresh)
                refresh_perspective(stack, state, color);
            else if (pending.king)
                update_king_perspective(stack, state, plies[p - 1], color, pending.threats);
            else
                active_model->apply_deltas(
                    &plies[p - 1].accumulators[perspective], state.accumulators[perspective],
                    pending.halfka, pending.threats);
        }
        state.computed = true;
    }
}

template <size_t Hidden>
uint64_t expected_parent_hash(const enyo::Board & board, const PlyState<Hidden> & root) {
    if (board.histply >= 2)
        return board.history[board.histply - 2].hash;
    return root.hash;
}

constexpr double net_pawn_value = 208.0;

// raw net output to search score: weight the two terms, damp positions where
// they disagree and scale with material. Optimism, the search's bias toward
// its root score, grows with the disagreement. The knobs are UCI options for
// SPSA.
int scale_net_output(NetworkOutput output, const enyo::Board & board, int optimism) {
    using enyo::white, enyo::black;
    const auto & cfg = enyo::cfgmgr;
    const int64_t weighted =
        (int64_t{cfg.eval_psqt_weight} * output.psqt
         + int64_t{cfg.eval_positional_weight} * output.positional) / 128;
    const int64_t disagreement = std::abs(output.psqt - output.positional);
    const int64_t damped = weighted - weighted * disagreement / cfg.eval_complexity_div;
    int64_t bias = std::llround(optimism * net_pawn_value / 100.0);
    bias += bias * disagreement / cfg.optimism_complexity_div;
    const auto count = [&](enyo::PieceType p) {
        return enyo::count_bits(board.pt_bb[white][p] | board.pt_bb[black][p]);
    };
    const int64_t material = int64_t{cfg.eval_material_pawn} * count(enyo::pawn)
        + 781 * count(enyo::knight) + 825 * count(enyo::bishop)
        + 1276 * count(enyo::rook) + 2538 * count(enyo::queen);
    const int64_t v = (damped * (cfg.eval_material_base + material)
                       + bias * (cfg.optimism_material_base + material))
        / cfg.eval_material_base;
    return static_cast<int>(std::lround(static_cast<double>(v) * 100.0 / net_pawn_value));
}

// Brings plies[ply] up to date with `board`: from its parent when that holds
// the previous position, from scratch otherwise.
// Out of line, so that prepare_in's check of an already prepared ply, the
// common case, inlines into the move without rebuild's large frame.
template <KingInputs Inputs, size_t Hidden>
[[gnu::noinline]] void rebuild(Stack<Hidden> & stack, const enyo::Board & board, size_t ply) {
    auto & plies = stack.plies;
    PlyState<Hidden> & state = plies[ply];
    // A child still pending, or with neither its own HalfKA lists nor a king
    // move to rebuild them from its pieces, holds changes relative to the
    // position this ply held; it must not be reused under the new one.
    const auto self_contained = [](const PlyState<Hidden> & child, enyo::Color color) {
        return child.halfka_listed[color] || child.pending[color].king;
    };
    if (ply + 1 < plies.size()
        && (!plies[ply + 1].computed || !self_contained(plies[ply + 1], enyo::white)
            || !self_contained(plies[ply + 1], enyo::black)))
        plies[ply + 1].valid = false;
    state.computed = false;
    for (int perspective = enyo::white; perspective <= enyo::black; ++perspective) {
        state.kings[perspective] = static_cast<enyo::square_t>(
            enyo::lsb(board.pt_bb[perspective][enyo::king]));
        std::copy_n(board.pt_bb[perspective], enyo::piece_type_nb, state.pieces[perspective].begin());
    }
    bool updated = false;
    if (ply > 0) {
        const PlyState<Hidden> & parent = plies[ply - 1];
        const PlyState<Hidden> & root = plies[0];
        if (parent.valid
            && parent.generation == model_generation
            && parent.hash == expected_parent_hash(board, root)) {
            updated = update_from_move<Inputs>(board, state, parent);
            if (!updated && parent.threats_listed) {
                materialize(stack, ply - 1);
                ensure_halfka(stack, ply - 1, enyo::white);
                ensure_halfka(stack, ply - 1, enyo::black);
                get_features<Inputs>(board, state.features);
                state.halfka_listed = {true, true};
                update_from_parent(stack, state, parent);
                state.computed = true;
                state.threats_listed = true;
                updated = true;
            }
        }
    }
    if (!updated) {
        get_features<Inputs>(board, state.features);
        state.halfka_listed = {true, true};
        refresh(stack, state);
        state.computed = true;
        state.threats_listed = true;
    }

    state.hash = board.hash;
    state.generation = model_generation;
    state.valid = true;
    state.eval_valid = false;
}

constexpr size_t initial_plies = 512;

// The stack of the active net's accumulator width; a net of the other width
// releases the stack it does not use.
template <size_t Hidden, size_t Other>
Stack<Hidden> & stack_for(Stack<Hidden> & stack, Stack<Other> & other, size_t ply) {
    if (ply >= stack.plies.size()) [[unlikely]] {
        [&] [[gnu::noinline, gnu::cold]] {
            stack.plies.resize(std::max(ply + 1, initial_plies));
            other = {};
        }();
    }
    return stack;
}

template <size_t Hidden>
void prepare_in(Stack<Hidden> & stack, const enyo::Board & board, size_t ply) {
    const PlyState<Hidden> & state = stack.plies[ply];
    if (state.valid && state.generation == model_generation && state.hash == board.hash)
        return;

    if (active_model->king_inputs() == KingInputs::halfkav2_hm)
        rebuild<KingInputs::halfkav2_hm>(stack, board, ply);
    else
        rebuild<KingInputs::enyo_halfka>(stack, board, ply);
}

// The terms are cached rather than the score: the score also depends on the
// search's optimism, which changes between iterations.
template <size_t Hidden>
NetworkOutput evaluate_terms_in(Stack<Hidden> & stack, const enyo::Board & board, size_t ply) {
    prepare_in(stack, board, ply);
    PlyState<Hidden> & state = stack.plies[ply];
    if (!state.eval_valid) {
        materialize(stack, ply);
        state.output = active_model->evaluate(state.accumulators, board);
        state.eval_valid = true;
    }
    return state.output;
}

} // namespace

// Only the stack of the active net's width is allocated.
struct State::Impl {
    Stack<hidden_size> stack;
    Stack<hidden_size_1280> stack_1280;

    Stack<hidden_size> & plies(size_t ply) {
        return stack_for(stack, stack_1280, ply);
    }
    Stack<hidden_size_1280> & plies1280(size_t ply) {
        return stack_for(stack_1280, stack, ply);
    }
};

LoadResult load_network(const char * path) {
    auto candidate = std::make_unique<Model>();
    const LoadResult result = candidate->load(path);
    if (result.status != LoadStatus::loaded)
        return result;

    activate(std::move(candidate));
    return result;
}

void activate(std::unique_ptr<Model> model) {
    model->share_weights();
    active_model = std::move(model);
    ++model_generation;
}

bool enabled() {
    return active_model != nullptr;
}

bool uses_pawn_pairs() {
    return active_model && active_model->uses_pawn_pairs();
}

uint64_t generation() {
    return model_generation;
}

int scale(std::array<int, 2> terms, const enyo::Board & board, int optimism) {
    if (!active_model)
        return 0;
    return scale_net_output({terms[0], terms[1]}, board, optimism);
}

State::State() = default;
State::~State() = default;

State::State(const State & other)
    : impl_(other.impl_ ? std::make_unique<Impl>(*other.impl_) : nullptr)
{}

State & State::operator=(const State & other) {
    if (this != &other)
        impl_ = other.impl_ ? std::make_unique<Impl>(*other.impl_) : nullptr;
    return *this;
}

State::State(State && other) noexcept = default;
State & State::operator=(State && other) noexcept = default;

void State::prepare(const enyo::Board & board, size_t ply) {
    if (!active_model)
        return;
    if (!impl_)
        impl_ = std::make_unique<Impl>();
    if (active_model->hidden() == hidden_size)
        prepare_in(impl_->plies(ply), board, ply);
    else
        prepare_in(impl_->plies1280(ply), board, ply);
}

int State::evaluate(const enyo::Board & board, size_t ply, int optimism) {
    return scale(evaluate_terms(board, ply), board, optimism);
}

std::array<int, 2> State::evaluate_terms(const enyo::Board & board, size_t ply) {
    if (!active_model)
        return {};
    if (!impl_)
        impl_ = std::make_unique<Impl>();
    const NetworkOutput output = active_model->hidden() == hidden_size
        ? evaluate_terms_in(impl_->plies(ply), board, ply)
        : evaluate_terms_in(impl_->plies1280(ply), board, ply);
    return {output.psqt, output.positional};
}

void State::clear() {
    impl_.reset();
}

} // namespace nnue
