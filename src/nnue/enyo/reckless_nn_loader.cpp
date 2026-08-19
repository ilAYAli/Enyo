#include "reckless_nn_loader.hpp"

#include "board.hpp"
#include "magic/magic.hpp"
#include "precalc/king_attacks.hpp"
#include "precalc/knight_attacks.hpp"
#include "precalc/pawn_attacks.hpp"
#include "util.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace Network::Reckless {
namespace {

constexpr int input_buckets = 10;
constexpr int piece_features = input_buckets * 12 * 64;
constexpr int threat_features = 66'864;
constexpr int hidden = 768;
constexpr int l2_size = 16;
constexpr int l3_size = 32;
constexpr int output_buckets = 8;
constexpr int ft_quant = 255;
constexpr int l1_quant = 64;
constexpr float dequant_multiplier =
    static_cast<float>(1 << 9) / static_cast<float>(ft_quant * ft_quant * l1_quant);
constexpr int network_scale = 380;

constexpr std::array<int, 33> output_bucket_layout = {
    0, 0, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 1, 1,
    2, 2, 2, 2,
    3, 3, 3,
    4, 4, 4,
    5, 5, 5,
    6, 6, 6,
    7, 7, 7, 7,
};

struct Model {
    std::vector<int16_t> piece_weights;
    std::vector<int8_t> threat_weights;
    std::array<int16_t, hidden> biases{};
    std::array<int8_t, output_buckets * l2_size * hidden> l1_weights{};
    std::array<float, output_buckets * l2_size> l1_biases{};
    std::array<float, output_buckets * l2_size * l3_size> l2_weights{};
    std::array<float, output_buckets * l3_size> l2_biases{};
    std::array<float, output_buckets * l3_size> l3_weights{};
    std::array<float, output_buckets> l3_biases{};
};

std::unique_ptr<Model> model;

constexpr size_t raw_payload_size =
    sizeof(int8_t) * static_cast<size_t>(threat_features) * hidden
    + sizeof(int16_t) * static_cast<size_t>(piece_features) * hidden
    + sizeof(int16_t) * hidden
    + sizeof(int8_t) * output_buckets * l2_size * hidden
    + sizeof(float) * output_buckets * l2_size
    + sizeof(float) * output_buckets * l2_size * l3_size
    + sizeof(float) * output_buckets * l3_size
    + sizeof(float) * output_buckets * l3_size
    + sizeof(float) * output_buckets;
// Rust's `#[repr(C)] Parameters` has 64-byte alignment from its aligned
// fields, so the raw v60 file includes final structure padding.
constexpr size_t raw_network_size = (raw_payload_size + 63) & ~size_t{63};

int rust_square(enyo::square_t square) {
    // Enyo is h1-indexed; Reckless uses the standard a1-indexed LERF map.
    return static_cast<int>(square) ^ 7;
}

int piece_code(enyo::Color color, enyo::PieceType type) {
    return ((static_cast<int>(type) - 1) << 1) | static_cast<int>(color);
}

uint64_t attacks_for(enyo::Color color, enyo::PieceType type,
                     enyo::square_t square, uint64_t occupied) {
    switch (type) {
    case enyo::pawn:
        // Enyo's pawn table is target-indexed: table[side][target] yields
        // pawns of `side` attacking target.  Reverse the colour to obtain
        // the forward attacks of a pawn on `square`.
        return enyo::pawn_attack_table[~color][square];
    case enyo::knight:
        return enyo::knight_attack_table[square];
    case enyo::bishop:
        return enyo::get_bishop_attacks(square, occupied);
    case enyo::rook:
        return enyo::get_rook_attacks(square, occupied);
    case enyo::queen:
        return enyo::get_bishop_attacks(square, occupied)
            | enyo::get_rook_attacks(square, occupied);
    case enyo::king:
        return king_attack_table[square];
    default:
        return 0;
    }
}

struct ThreatTables {
    struct Pair {
        int base = 0;
        bool excluded = true;
        bool semi_excluded = false;
    } pairs[12][12]{};
    int piece_offsets[12][64]{};
    int attack_offsets[12][64][64]{};

    ThreatTables() {
        constexpr int target_map[6][6] = {
            {0, 1, -1, 2, -1, -1},
            {0, 1, 2, 3, 4, -1},
            {0, 1, 2, 3, -1, -1},
            {0, 1, 2, 3, -1, -1},
            {0, 1, 2, 3, 4, -1},
            {0, 1, 2, 3, -1, -1},
        };
        constexpr int target_count[6] = {6, 10, 8, 8, 10, 8};
        int offset = 0;
        int spans[12]{};
        int base[12]{};

        // The raw parameter table is laid out colour-major (all white piece
        // types, then all black piece types), while Piece itself is encoded
        // type-major.  Preserve that distinction when building offsets.
        for (int color = 0; color < 2; ++color) {
            for (int type = 0; type < 6; ++type) {
                const int piece = (type << 1) | color;
            int span = 0;
            for (int from = 0; from < 64; ++from) {
                piece_offsets[piece][from] = span;
                if (type != 0 || (from >= 8 && from < 56)) {
                    const int file = from & 7;
                    const int rank = from >> 3;
                    uint64_t pseudo = 0;
                    const auto add = [&](int f, int r) {
                        if (f >= 0 && f < 8 && r >= 0 && r < 8)
                            pseudo |= uint64_t{1} << (r * 8 + f);
                    };
                    if (type == 0) {
                        const int dr = (piece & 1) == 0 ? 1 : -1;
                        add(file - 1, rank + dr);
                        add(file + 1, rank + dr);
                    } else if (type == 1) {
                        constexpr int ds[8][2] = {{1,2},{2,1},{2,-1},{1,-2},{-1,-2},{-2,-1},{-2,1},{-1,2}};
                        for (const auto& d : ds) add(file + d[0], rank + d[1]);
                    } else if (type == 2 || type == 3 || type == 4) {
                        constexpr int bishop[4][2] = {{1,1},{1,-1},{-1,-1},{-1,1}};
                        constexpr int rook[4][2] = {{1,0},{0,-1},{-1,0},{0,1}};
                        const auto add_rays = [&](const auto& dirs) {
                            for (const auto& d : dirs) {
                                for (int f = file + d[0], r = rank + d[1];
                                     f >= 0 && f < 8 && r >= 0 && r < 8;
                                     f += d[0], r += d[1])
                                    pseudo |= uint64_t{1} << (r * 8 + f);
                            }
                        };
                        if (type == 2 || type == 4) add_rays(bishop);
                        if (type == 3 || type == 4) add_rays(rook);
                    } else {
                        for (int df = -1; df <= 1; ++df)
                            for (int dr = -1; dr <= 1; ++dr)
                                if (df != 0 || dr != 0) add(file + df, rank + dr);
                    }
                    span += std::popcount(pseudo);
                    for (int to = 0; to < 64; ++to)
                        attack_offsets[piece][from][to] = std::popcount(
                            pseudo & (to == 0 ? 0 : ((uint64_t{1} << to) - 1)));
                }
            }
                spans[piece] = span;
                base[piece] = offset;
                offset += target_count[type] * span;
            }
        }

        for (int attacker = 0; attacker < 12; ++attacker) {
            for (int attacked = 0; attacked < 12; ++attacked) {
                const int attacker_type = attacker >> 1;
                const int attacked_type = attacked >> 1;
                const int mapped = target_map[attacker_type][attacked_type];
                const bool excluded = mapped < 0;
                const bool enemy = (attacker & 1) != (attacked & 1);
                const bool semi = attacker_type == attacked_type
                    && (enemy || attacker_type != 0);
                pairs[attacker][attacked] = {
                    excluded ? 0 : base[attacker]
                        + ((attacked & 1) * (target_count[attacker_type] / 2) + mapped) * spans[attacker],
                    excluded,
                    semi,
                };
            }
        }
    }
};

const ThreatTables& threat_tables() {
    static const ThreatTables tables;
    return tables;
}

int threat_index(int attacker, int from, int attacked, int to, int king, int view) {
    const int orientation = ((king & 7) >= 4 ? 7 : 0) ^ (56 * view);
    from ^= orientation;
    to ^= orientation;
    attacker ^= view;
    attacked ^= view;
    const auto& table = threat_tables();
    const auto pair = table.pairs[attacker][attacked];
    if (pair.excluded || (pair.semi_excluded && from < to))
        return -1;
    const int index = pair.base + table.piece_offsets[attacker][from]
        + table.attack_offsets[attacker][from][to];
    return index;
}

void add_row(std::array<int16_t, hidden>& accumulator,
             const int16_t* row, int sign = 1) {
    for (int i = 0; i < hidden; ++i)
        accumulator[i] = static_cast<int16_t>(accumulator[i] + sign * row[i]);
}

void add_threat_row(std::array<int16_t, hidden>& accumulator,
                    const int8_t* row) {
    for (int i = 0; i < hidden; ++i)
        accumulator[i] = static_cast<int16_t>(accumulator[i] + row[i]);
}

} // namespace

NNUE::LoadResult LoadNetwork(const char* path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream)
        return {NNUE::LoadStatus::not_recognized, {}};
    const auto size = stream.tellg();
    if (size < 0 || static_cast<size_t>(size) != raw_network_size)
        return {NNUE::LoadStatus::not_recognized, {}};
    stream.seekg(0);

    auto loaded = std::make_unique<Model>();
    loaded->piece_weights.resize(static_cast<size_t>(piece_features) * hidden);
    loaded->threat_weights.resize(static_cast<size_t>(threat_features) * hidden);
    const auto read = [&](auto& data) {
        stream.read(reinterpret_cast<char*>(data.data()),
                    static_cast<std::streamsize>(data.size() * sizeof(data[0])));
        return static_cast<bool>(stream);
    };
    if (!read(loaded->threat_weights) || !read(loaded->piece_weights)
        || !read(loaded->biases) || !read(loaded->l1_weights)
        || !read(loaded->l1_biases) || !read(loaded->l2_weights)
        || !read(loaded->l2_biases) || !read(loaded->l3_weights)
        || !read(loaded->l3_biases))
        return {NNUE::LoadStatus::invalid, "truncated Reckless v60 network"};

    model = std::move(loaded);
    return {NNUE::LoadStatus::loaded, {}};
}

void Clear() {
    model.reset();
}

bool Loaded() {
    return static_cast<bool>(model);
}

int Evaluate(const enyo::Board& board) {
    if (!model)
        return 0;

    std::array<std::array<int16_t, hidden>, 2> piece_acc;
    std::array<std::array<int16_t, hidden>, 2> threat_acc{};
    piece_acc[0] = model->biases;
    piece_acc[1] = model->biases;

    const uint64_t occupied = board.color_bb[enyo::white] | board.color_bb[enyo::black];
    std::array<int, 2> kings{};
    for (int view = 0; view < 2; ++view)
        kings[view] = rust_square(static_cast<enyo::square_t>(
            enyo::lsb(board.pt_bb[view][enyo::king])));

    for (int color = enyo::white; color <= enyo::black; ++color) {
        for (int type = static_cast<int>(enyo::pawn);
             type <= static_cast<int>(enyo::king); ++type) {
            uint64_t pieces = board.pt_bb[color][type];
            while (pieces) {
                const auto square = static_cast<enyo::square_t>(enyo::pop_lsb(pieces));
                const int code = piece_code(static_cast<enyo::Color>(color), static_cast<enyo::PieceType>(type));
                const int sq = rust_square(square);
                for (int view = 0; view < 2; ++view) {
                    const int flip = (((kings[view] & 7) >= 4) ? 7 : 0) ^ (56 * view);
                    const int bucket = [&] {
                        constexpr std::array<int, 64> layout = {
                            0,1,2,3,3,2,1,0, 4,5,6,7,7,6,5,4,
                            8,8,8,8,8,8,8,8, 9,9,9,9,9,9,9,9,
                            9,9,9,9,9,9,9,9, 9,9,9,9,9,9,9,9,
                            9,9,9,9,9,9,9,9, 9,9,9,9,9,9,9,9,
                        };
                        return layout[kings[view] ^ flip];
                    }();
                    const int feature = bucket * 768 + 384 * (color != view)
                        + 64 * (type - enyo::pawn) + (sq ^ flip);
                    add_row(piece_acc[view], &model->piece_weights[static_cast<size_t>(feature) * hidden]);
                }

                uint64_t targets = attacks_for(
                    static_cast<enyo::Color>(color), static_cast<enyo::PieceType>(type), square, occupied) & occupied;
                while (targets) {
                    const auto target = static_cast<enyo::square_t>(enyo::pop_lsb(targets));
                    const int target_color = (board.color_bb[enyo::black] & (uint64_t{1} << target))
                        ? enyo::black : enyo::white;
                    const int attacked = piece_code(static_cast<enyo::Color>(target_color), board.pt_mb[target]);
                    for (int view = 0; view < 2; ++view) {
                        const int index = threat_index(code, sq, attacked, rust_square(target), kings[view], view);
                        if (index >= 0)
                            add_threat_row(threat_acc[view], &model->threat_weights[static_cast<size_t>(index) * hidden]);
                    }
                }
            }
        }
    }

    const int stm = static_cast<int>(board.side);
    std::array<uint8_t, hidden> ft{};
    for (int flip = 0; flip < 2; ++flip) {
        const auto& pst = piece_acc[stm ^ flip];
        const auto& threats = threat_acc[stm ^ flip];
        for (int i = 0; i < hidden / 2; ++i) {
            const int left = std::clamp(static_cast<int>(pst[i]) + threats[i], 0, ft_quant);
            const int right = std::clamp(static_cast<int>(pst[i + hidden / 2]) + threats[i + hidden / 2], 0, ft_quant);
            ft[i + flip * hidden / 2] = static_cast<uint8_t>((left * right) >> 9);
        }
    }

    const int bucket = output_bucket_layout[std::popcount(occupied)];
    std::array<float, l2_size> l1{};
    for (int out = 0; out < l2_size; ++out) {
        int sum = 0;
        const auto base = static_cast<size_t>(bucket) * l2_size * hidden;
        for (int i = 0; i < hidden; ++i) {
            // Reckless stores this layer in four-byte input chunks so its
            // vector path can consume one packed FT word at a time.
            const size_t weight = base + static_cast<size_t>(i / 4) * l2_size * 4
                + static_cast<size_t>(out) * 4 + static_cast<size_t>(i % 4);
            sum += static_cast<int>(ft[i]) * static_cast<int>(model->l1_weights[weight]);
        }
        l1[out] = std::clamp(std::fma(static_cast<float>(sum), dequant_multiplier,
                                      model->l1_biases[bucket * l2_size + out]), 0.0f, 1.0f);
    }

    std::array<float, l3_size> l2{};
    for (int out = 0; out < l3_size; ++out) {
        float sum = model->l2_biases[bucket * l3_size + out];
        for (int in = 0; in < l2_size; ++in)
            sum = std::fma(model->l2_weights[(bucket * l2_size + in) * l3_size + out], l1[in], sum);
        l2[out] = std::clamp(sum, 0.0f, 1.0f);
    }
    float result = model->l3_biases[bucket];
    for (int i = 0; i < l3_size; ++i)
        result = std::fma(model->l3_weights[bucket * l3_size + i], l2[i], result);
    return static_cast<int>(result * static_cast<float>(network_scale));
}

} // namespace Network::Reckless
