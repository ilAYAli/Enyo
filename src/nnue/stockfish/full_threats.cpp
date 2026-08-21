// Adapted from Stockfish FullThreats at e4a63548 (GPLv3).

#include "full_threats.hpp"

#include "board.hpp"
#include "magic/magic.hpp"
#include "precalc/knight_attacks.hpp"
#include "util.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <utility>

namespace NNUE::Stockfish::FullThreats {
namespace {

constexpr std::array<int, piece_count> valid_targets = {
    0, 6, 10, 8, 8, 10, 0, 0,
    0, 6, 10, 8, 8, 10, 0, 0,
};

constexpr int target_map[6][6] = {
    { 0,  1, -1,  2, -1, -1},
    { 0,  1,  2,  3,  4, -1},
    { 0,  1,  2,  3, -1, -1},
    { 0,  1,  2,  3, -1, -1},
    { 0,  1,  2,  3,  4, -1},
    {-1, -1, -1, -1, -1, -1},
};

constexpr std::array<uint8_t, 12> all_pieces = {
    1, 2, 3, 4, 5, 6,
    9, 10, 11, 12, 13, 14,
};

constexpr bool on_board(int file, int rank) {
    return file >= 0 && file < 8 && rank >= 0 && rank < 8;
}

uint64_t LeaperAttacks(int piece_type, int square) {
    static constexpr int knight_deltas[8][2] = {
        {1, 2}, {2, 1}, {2, -1}, {1, -2},
        {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2},
    };
    static constexpr int king_deltas[8][2] = {
        {1, 1}, {1, 0}, {1, -1}, {0, -1},
        {-1, -1}, {-1, 0}, {-1, 1}, {0, 1},
    };

    const auto & deltas = piece_type == enyo::knight ? knight_deltas : king_deltas;
    uint64_t attacks = 0;
    const int from_file = square % 8;
    const int from_rank = square / 8;
    for (const auto & delta : deltas) {
        const int file = from_file + delta[0];
        const int rank = from_rank + delta[1];
        if (on_board(file, rank))
            attacks |= uint64_t{1} << (rank * 8 + file);
    }
    return attacks;
}

uint64_t SliderAttacks(int piece_type, int square, uint64_t occupied) {
    static constexpr int bishop_deltas[4][2] = {
        {1, 1}, {1, -1}, {-1, -1}, {-1, 1},
    };
    static constexpr int rook_deltas[4][2] = {
        {1, 0}, {0, -1}, {-1, 0}, {0, 1},
    };

    uint64_t attacks = 0;
    const int from_file = square % 8;
    const int from_rank = square / 8;
    const auto add_rays = [&](const auto & deltas) {
        for (const auto & delta : deltas) {
            int file = from_file + delta[0];
            int rank = from_rank + delta[1];
            while (on_board(file, rank)) {
                const int target = rank * 8 + file;
                const uint64_t target_bit = uint64_t{1} << target;
                attacks |= target_bit;
                if (occupied & target_bit)
                    break;
                file += delta[0];
                rank += delta[1];
            }
        }
    };

    if (piece_type == enyo::bishop || piece_type == enyo::queen)
        add_rays(bishop_deltas);
    if (piece_type == enyo::rook || piece_type == enyo::queen)
        add_rays(rook_deltas);
    return attacks;
}

uint64_t PawnPushOrAttacks(int color, int square) {
    const int file = square % 8;
    const int rank = square / 8;
    const int rank_delta = color == enyo::white ? 1 : -1;
    uint64_t attacks = 0;
    for (const int file_delta : {-1, 0, 1}) {
        const int target_file = file + file_delta;
        const int target_rank = rank + rank_delta;
        if (on_board(target_file, target_rank))
            attacks |= uint64_t{1} << (target_rank * 8 + target_file);
    }
    return attacks;
}

uint64_t PseudoAttacks(uint8_t piece, int square) {
    const int piece_type = PieceType(piece);
    if (piece_type == enyo::pawn)
        return PawnPushOrAttacks(PieceColor(piece), square);
    if (piece_type == enyo::knight || piece_type == enyo::king)
        return LeaperAttacks(piece_type, square);
    return SliderAttacks(piece_type, square, 0);
}

struct HelperOffset {
    int piece_span = 0;
    int global = 0;
};

struct IndexTables {
    std::array<HelperOffset, piece_count> helper{};
    std::array<std::array<int, square_count>, piece_count> offsets{};
    std::array<
        std::array<std::array<FeatureIndex, 2>, piece_count>,
        piece_count> target_offsets{};
    std::array<
        std::array<std::array<uint8_t, square_count>, square_count>,
        piece_count> attack_offsets{};

    IndexTables() {
        int global = 0;
        for (const uint8_t piece : all_pieces) {
            int piece_span = 0;
            for (int square = 0; square < square_count; ++square) {
                offsets[piece][square] = piece_span;
                if (PieceType(piece) != enyo::pawn || (square >= 8 && square < 56))
                    piece_span += std::popcount(PseudoAttacks(piece, square));
            }
            helper[piece] = {piece_span, global};
            global += valid_targets[piece] * piece_span;

            for (int from = 0; from < square_count; ++from) {
                const uint64_t attacks = PseudoAttacks(piece, from);
                for (int to = 0; to < square_count; ++to) {
                    const uint64_t below = to == 0 ? 0 : (uint64_t{1} << to) - 1;
                    attack_offsets[piece][from][to] = static_cast<uint8_t>(
                        std::popcount(attacks & below));
                }
            }
        }

        for (const uint8_t attacker : all_pieces) {
            for (const uint8_t attacked : all_pieces) {
                const int attacker_type = PieceType(attacker);
                const int attacked_type = PieceType(attacked);
                const int mapped_target = target_map[attacker_type - 1][attacked_type - 1];
                const bool excluded = mapped_target < 0;
                const bool enemy = (attacker ^ attacked) == 8;
                const bool same_type_excluded = attacker_type == attacked_type
                    && (enemy || attacker_type != enyo::pawn);
                const FeatureIndex base = excluded
                    ? dimensions
                    : static_cast<FeatureIndex>(
                        helper[attacker].global
                        + (PieceColor(attacked) * (valid_targets[attacker] / 2) + mapped_target)
                            * helper[attacker].piece_span);
                target_offsets[attacker][attacked][0] = base;
                target_offsets[attacker][attacked][1] = excluded || same_type_excluded
                    ? dimensions
                    : base;
            }
        }
    }
};

const IndexTables & Tables() {
    static const IndexTables tables;
    return tables;
}

struct PieceOnSquare {
    enyo::Color color = enyo::white;
    enyo::PieceType type = enyo::no_piece_type;

    explicit operator bool() const { return type != enyo::no_piece_type; }
};

// Unlike FeatureList, local deltas do not need their backing arrays cleared.
// Keeping this trivial avoids zeroing 2 KB on every accumulator update.
struct IncrementalFeatures {
    FeatureIndex values[max_active_features];
    size_t size;

    void push(FeatureIndex index) {
        assert(size < max_active_features);
        values[size++] = index;
    }

    void sort() {
        std::sort(values, values + size);
    }
};

bool IsThreatTarget(enyo::PieceType attacker, enyo::PieceType attacked,
                    bool pawn_push) {
    if (attacked == enyo::king || attacked == enyo::no_piece_type)
        return false;
    if (attacker == enyo::pawn)
        return pawn_push ? attacked == enyo::pawn
                         : (attacked == enyo::pawn || attacked == enyo::knight
                            || attacked == enyo::rook);
    if (attacker == enyo::bishop || attacker == enyo::rook)
        return attacked != enyo::queen;
    return true; // knight and queen attack every non-king target.
}

} // namespace

FeatureIndex MakeIndex(
    enyo::Color perspective,
    uint8_t attacker,
    int from,
    int to,
    uint8_t attacked,
    int king_square)
{
    const int orientation = (king_square % 8 < 4 ? 0 : 7)
        ^ (56 * static_cast<int>(perspective));
    const int oriented_from = from ^ orientation;
    const int oriented_to = to ^ orientation;
    const int color_swap = 8 * static_cast<int>(perspective);
    const uint8_t oriented_attacker = static_cast<uint8_t>(attacker ^ color_swap);
    const uint8_t oriented_attacked = static_cast<uint8_t>(attacked ^ color_swap);
    const auto & tables = Tables();
    const FeatureIndex target_offset =
        tables.target_offsets[oriented_attacker][oriented_attacked][oriented_from < oriented_to];
    if (target_offset >= dimensions)
        return dimensions;
    return static_cast<FeatureIndex>(
        target_offset
        + tables.offsets[oriented_attacker][oriented_from]
        + tables.attack_offsets[oriented_attacker][oriented_from][oriented_to]);
}

std::array<ActiveFeatures, 2> GetActiveFeatures(const enyo::Board & board) {
    // Enumerates in enyo square space (engine attack tables) and flips to
    // the Stockfish orientation only at MakeIndex; one pass feeds both
    // perspectives since attacks are perspective-independent.
    const uint64_t occupied =
        board.color_bb[enyo::white] | board.color_bb[enyo::black];
    const auto both = [&](enyo::PieceType piece) {
        return board.pt_bb[enyo::white][piece] | board.pt_bb[enyo::black][piece];
    };
    const uint64_t pawn_targets =
        both(enyo::pawn) | both(enyo::knight) | both(enyo::rook);
    const uint64_t minor_slider_targets = pawn_targets | both(enyo::bishop);
    const uint64_t queen_targets = minor_slider_targets | both(enyo::queen);

    const int king_square[2] = {
        ToStockfishSquare(static_cast<enyo::square_t>(
            enyo::lsb(board.pt_bb[enyo::white][enyo::king]))),
        ToStockfishSquare(static_cast<enyo::square_t>(
            enyo::lsb(board.pt_bb[enyo::black][enyo::king]))),
    };

    std::array<ActiveFeatures, 2> features;
    const auto emit = [&](uint8_t attacker, int from, int to) {
        const auto attacked_color =
            (board.color_bb[enyo::black] >> to) & 1 ? enyo::black : enyo::white;
        const uint8_t attacked = ToStockfishPiece(attacked_color, board.pt_mb[to]);
        const int from_sf = from ^ 7;
        const int to_sf = to ^ 7;
        for (int perspective = enyo::white; perspective <= enyo::black; ++perspective) {
            const FeatureIndex index = MakeIndex(
                static_cast<enyo::Color>(perspective),
                attacker, from_sf, to_sf, attacked, king_square[perspective]);
            if (index < dimensions)
                features[perspective].push(index);
        }
    };

    for (int color = enyo::white; color <= enyo::black; ++color) {
        const int rank_delta = color == enyo::white ? 1 : -1;
        const uint8_t pawn = ToStockfishPiece(
            static_cast<enyo::Color>(color), enyo::pawn);
        uint64_t pawns = board.pt_bb[color][enyo::pawn];
        while (pawns) {
            const int from = enyo::pop_lsb(pawns);
            const int file = from % 8;
            const int target_rank = from / 8 + rank_delta;

            for (const int file_delta : {-1, 1}) {
                const int target_file = file + file_delta;
                if (!on_board(target_file, target_rank))
                    continue;
                const int to = target_rank * 8 + target_file;
                if (pawn_targets & (uint64_t{1} << to))
                    emit(pawn, from, to);
            }

            if (on_board(file, target_rank)) {
                const int to = target_rank * 8 + file;
                if (board.pt_mb[to] == enyo::pawn)
                    emit(pawn, from, to);
            }
        }

        for (int piece_type = enyo::knight;
             piece_type < static_cast<int>(enyo::king);
             ++piece_type) {
            const uint8_t attacker = ToStockfishPiece(
                static_cast<enyo::Color>(color), static_cast<enyo::PieceType>(piece_type));
            const uint64_t targets = piece_type == enyo::knight || piece_type == enyo::queen
                ? queen_targets
                : minor_slider_targets;
            uint64_t attackers = board.pt_bb[color][piece_type];
            while (attackers) {
                const int from = enyo::pop_lsb(attackers);
                uint64_t attacks = 0;
                switch (piece_type) {
                case enyo::knight:
                    attacks = enyo::knight_attack_table[from];
                    break;
                case enyo::bishop:
                    attacks = enyo::get_bishop_attacks(from, occupied);
                    break;
                case enyo::rook:
                    attacks = enyo::get_rook_attacks(from, occupied);
                    break;
                default:
                    attacks = enyo::get_bishop_attacks(from, occupied)
                            | enyo::get_rook_attacks(from, occupied);
                    break;
                }
                attacks &= targets;
                while (attacks)
                    emit(attacker, from, enyo::pop_lsb(attacks));
            }
        }
    }

    features[enyo::white].sort();
    features[enyo::black].sort();
    return features;
}

void UpdateActiveFeaturesIncrementally(
    const enyo::Board & board,
    enyo::Move move,
    enyo::PieceType captured_piece,
    enyo::square_t captured_square,
    const std::array<FeatureIndex *, 2> current_values,
    const std::array<size_t *, 2> current_sizes,
    std::array<IncrementalDelta, 2> & deltas)
{
    for (auto & delta : deltas) {
        delta.removed_size = 0;
        delta.added_size = 0;
    }
    const enyo::Color mover = move.src_color();
    const enyo::square_t src = move.src_sq();
    const enyo::square_t dst = move.dst_sq();
    const bool capture = captured_piece != enyo::no_piece_type;
    const auto src_bb = uint64_t{1} << src;
    const auto dst_bb = uint64_t{1} << dst;
    const uint64_t occ_after = board.color_bb[enyo::white] | board.color_bb[enyo::black];
    uint64_t occ_before = (occ_after | src_bb) & ~dst_bb;
    if (capture)
        occ_before |= uint64_t{1} << captured_square;

    enyo::square_t rook_from = enyo::nosquare;
    enyo::square_t rook_to = enyo::nosquare;
    if (move.flags() == enyo::Move::Flags::castle) {
        const bool kingside = dst < src;
        rook_from = mover == enyo::white
            ? (kingside ? enyo::h1 : enyo::a1)
            : (kingside ? enyo::h8 : enyo::a8);
        rook_to = mover == enyo::white
            ? (kingside ? enyo::f1 : enyo::d1)
            : (kingside ? enyo::f8 : enyo::d8);
        occ_before = (occ_before | (uint64_t{1} << rook_from))
            & ~(uint64_t{1} << rook_to);
    }

    const auto after_piece_at = [&](enyo::square_t sq) {
        if ((board.color_bb[enyo::white] >> sq) & 1)
            return PieceOnSquare{enyo::white, board.pt_mb[sq]};
        if ((board.color_bb[enyo::black] >> sq) & 1)
            return PieceOnSquare{enyo::black, board.pt_mb[sq]};
        return PieceOnSquare{};
    };
    const auto before_piece_at = [&](enyo::square_t sq) {
        if (sq == src)
            return PieceOnSquare{mover, move.src_piece()};
        if (capture && sq == captured_square)
            return PieceOnSquare{~mover, captured_piece};
        if (rook_from != enyo::nosquare && sq == rook_from)
            return PieceOnSquare{mover, enyo::rook};
        if (sq == dst || (rook_to != enyo::nosquare && sq == rook_to))
            return PieceOnSquare{};
        return after_piece_at(sq);
    };

    const auto king_square = [&](enyo::Color side, bool before) {
        if (before && mover == side && move.src_piece() == enyo::king)
            return ToStockfishSquare(src);
        return ToStockfishSquare(static_cast<enyo::square_t>(
            enyo::lsb(board.pt_bb[side][enyo::king])));
    };
    const std::array<int, 2> king_before = {
        king_square(enyo::white, true), king_square(enyo::black, true)};
    const std::array<int, 2> king_after = {
        king_square(enyo::white, false), king_square(enyo::black, false)};

    // Only attackers that are on a changed target square or can attack one of
    // those squares can have a different feature contribution.
    uint64_t candidates = src_bb | dst_bb;
    if (capture)
        candidates |= uint64_t{1} << captured_square;
    if (rook_from != enyo::nosquare)
        candidates |= (uint64_t{1} << rook_from) | (uint64_t{1} << rook_to);

    const uint64_t knights = board.pt_bb[enyo::white][enyo::knight]
        | board.pt_bb[enyo::black][enyo::knight];
    const uint64_t bishops_queens = (board.pt_bb[enyo::white][enyo::bishop]
        | board.pt_bb[enyo::black][enyo::bishop]
        | board.pt_bb[enyo::white][enyo::queen]
        | board.pt_bb[enyo::black][enyo::queen]);
    const uint64_t rooks_queens = (board.pt_bb[enyo::white][enyo::rook]
        | board.pt_bb[enyo::black][enyo::rook]
        | board.pt_bb[enyo::white][enyo::queen]
        | board.pt_bb[enyo::black][enyo::queen]);

    std::array<enyo::square_t, 5> changed = {src, dst, captured_square, rook_from, rook_to};
    const size_t changed_count = rook_from == enyo::nosquare ? (capture ? 3u : 2u) : 5u;
    for (size_t i = 0; i < changed_count; ++i) {
        const auto square = changed[i];
        const int file = square % 8;
        const int rank = square / 8;
        candidates |= enyo::knight_attack_table[square] & knights;
        for (const auto color : {enyo::white, enyo::black}) {
            const int from_rank = rank - (color == enyo::white ? 1 : -1);
            if (from_rank < 0 || from_rank >= 8)
                continue;
            for (const int file_delta : {-1, 0, 1}) {
                const int from_file = file + file_delta;
                if (from_file >= 0 && from_file < 8) {
                    const auto from = static_cast<enyo::square_t>(from_rank * 8 + from_file);
                    if ((board.pt_bb[color][enyo::pawn] >> from) & 1)
                        candidates |= uint64_t{1} << from;
                }
            }
        }
        candidates |= enyo::get_bishop_attacks(square, 0) & bishops_queens;
        candidates |= enyo::get_rook_attacks(square, 0) & rooks_queens;
    }

    const auto slider_can_change = [&](enyo::square_t from, enyo::PieceType type) {
        if (type != enyo::bishop && type != enyo::rook && type != enyo::queen)
            return true;
        for (size_t i = 0; i < changed_count; ++i) {
            const auto through = changed[i];
            if (from == through)
                return true;
            const uint64_t line = board.line_bb[from][through];
            if (!line)
                continue;
            const uint64_t between = board.between_bb[from][through];
            const bool diagonal = (enyo::get_bishop_attacks(from, 0) >> through) & 1;
            if ((diagonal && type == enyo::rook) || (!diagonal && type == enyo::bishop))
                continue;
            if (!(between & occ_before) || !(between & occ_after))
                return true;
        }
        return false;
    };

    std::array<IncrementalFeatures, 2> previous;
    std::array<IncrementalFeatures, 2> next;
    for (int side = enyo::white; side <= enyo::black; ++side) {
        previous[side].size = 0;
        next[side].size = 0;
    }
    const auto add_contribution = [&](PieceOnSquare attacker,
                                      enyo::square_t from,
                                      uint64_t occupied,
                                      bool before,
                                      std::array<IncrementalFeatures, 2> & features) {
        if (!attacker || attacker.type == enyo::king)
            return;
        if (!slider_can_change(from, attacker.type))
            return;
        const auto emit = [&](enyo::square_t to, bool pawn_push = false) {
            const PieceOnSquare attacked = before ? before_piece_at(to) : after_piece_at(to);
            if (!attacked || !IsThreatTarget(attacker.type, attacked.type, pawn_push))
                return;
            const uint8_t attacker_sf = ToStockfishPiece(attacker.color, attacker.type);
            const uint8_t attacked_sf = ToStockfishPiece(attacked.color, attacked.type);
            for (int side = enyo::white; side <= enyo::black; ++side) {
                const FeatureIndex index = MakeIndex(
                    static_cast<enyo::Color>(side), attacker_sf, from ^ 7, to ^ 7,
                    attacked_sf, before ? king_before[side] : king_after[side]);
                if (index < dimensions)
                    features[side].push(index);
            }
        };

        if (attacker.type == enyo::pawn) {
            const int file = from % 8;
            const int rank = from / 8 + (attacker.color == enyo::white ? 1 : -1);
            if (rank < 0 || rank >= 8)
                return;
            for (const int file_delta : {-1, 1}) {
                const int target_file = file + file_delta;
                if (target_file >= 0 && target_file < 8)
                    emit(static_cast<enyo::square_t>(rank * 8 + target_file));
            }
            emit(static_cast<enyo::square_t>(rank * 8 + file), true);
            return;
        }

        uint64_t attacks = 0;
        if (attacker.type == enyo::knight)
            attacks = enyo::knight_attack_table[from];
        else if (attacker.type == enyo::bishop)
            attacks = enyo::get_bishop_attacks(from, occupied);
        else if (attacker.type == enyo::rook)
            attacks = enyo::get_rook_attacks(from, occupied);
        else
            attacks = enyo::get_bishop_attacks(from, occupied)
                | enyo::get_rook_attacks(from, occupied);
        while (attacks)
            emit(static_cast<enyo::square_t>(enyo::pop_lsb(attacks)));
    };

    uint64_t pending = candidates;
    while (pending) {
        const auto from = static_cast<enyo::square_t>(enyo::pop_lsb(pending));
        add_contribution(before_piece_at(from), from, occ_before, true, previous);
        add_contribution(after_piece_at(from), from, occ_after, false, next);
    }

    for (int side = enyo::white; side <= enyo::black; ++side) {
        previous[side].sort();
        next[side].sort();
        auto * values = current_values[side];
        size_t & size = *current_sizes[side];
        size_t old_index = 0;
        size_t new_index = 0;
        while (old_index < previous[side].size || new_index < next[side].size) {
            if (new_index == next[side].size
                || (old_index < previous[side].size
                    && previous[side].values[old_index] < next[side].values[new_index])) {
                const FeatureIndex index = previous[side].values[old_index++];
                const auto it = std::lower_bound(values, values + size, index);
                assert(it != values + size && *it == index);
                std::memmove(it, it + 1, (values + size - it - 1) * sizeof(*values));
                --size;
                deltas[side].removed[deltas[side].removed_size++] = index;
            } else if (old_index == previous[side].size
                       || next[side].values[new_index] < previous[side].values[old_index]) {
                const FeatureIndex index = next[side].values[new_index++];
                const auto it = std::lower_bound(values, values + size, index);
                assert(size < max_active_features);
                std::memmove(it + 1, it, (values + size - it) * sizeof(*values));
                *it = index;
                ++size;
                deltas[side].added[deltas[side].added_size++] = index;
            } else {
                ++old_index;
                ++new_index;
            }
        }
    }
}

std::array<ActiveFeatures, 2> GetSliderXrayActiveFeatures(const enyo::Board & board) {
    const uint64_t occupied =
        board.color_bb[enyo::white] | board.color_bb[enyo::black];
    const int king_square[2] = {
        ToStockfishSquare(static_cast<enyo::square_t>(
            enyo::lsb(board.pt_bb[enyo::white][enyo::king]))),
        ToStockfishSquare(static_cast<enyo::square_t>(
            enyo::lsb(board.pt_bb[enyo::black][enyo::king]))),
    };
    std::array<ActiveFeatures, 2> features;

    for (int color = enyo::white; color <= enyo::black; ++color) {
        for (int piece_type = static_cast<int>(enyo::bishop);
             piece_type <= static_cast<int>(enyo::queen);
             ++piece_type) {
            const uint8_t attacker = ToStockfishPiece(
                static_cast<enyo::Color>(color), static_cast<enyo::PieceType>(piece_type));
            uint64_t attackers = board.pt_bb[color][piece_type];
            while (attackers) {
                const int from = enyo::pop_lsb(attackers);
                const auto attacks_for = [&](uint64_t occupancy) {
                    if (piece_type == enyo::bishop)
                        return enyo::get_bishop_attacks(from, occupancy);
                    if (piece_type == enyo::rook)
                        return enyo::get_rook_attacks(from, occupancy);
                    return enyo::get_bishop_attacks(from, occupancy)
                         | enyo::get_rook_attacks(from, occupancy);
                };
                const uint64_t direct_attacks = attacks_for(occupied);
                uint64_t blockers = direct_attacks & occupied;
                while (blockers) {
                    const int blocker = enyo::pop_lsb(blockers);
                    const uint64_t occupied_without = occupied & ~(uint64_t{1} << blocker);
                    uint64_t revealed =
                        attacks_for(occupied_without) & ~direct_attacks & occupied_without;
                    while (revealed) {
                        const int to = enyo::pop_lsb(revealed);
                        const auto attacked_color =
                            (board.color_bb[enyo::black] >> to) & 1
                                ? enyo::black : enyo::white;
                        const uint8_t attacked =
                            ToStockfishPiece(attacked_color, board.pt_mb[to]);
                        for (int perspective = enyo::white;
                             perspective <= enyo::black;
                             ++perspective) {
                            const FeatureIndex index = MakeIndex(
                                static_cast<enyo::Color>(perspective), attacker,
                                from ^ 7, to ^ 7, attacked, king_square[perspective]);
                            if (index < dimensions)
                                features[perspective].push(index);
                        }
                    }
                }
            }
        }
    }
    features[enyo::white].sort();
    features[enyo::black].sort();
    return features;
}

} // namespace NNUE::Stockfish::FullThreats
