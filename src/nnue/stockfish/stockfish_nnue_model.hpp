#pragma once

#include "full_threats.hpp"
#include "halfka_v2_hm.hpp"
#include "legacy_full_threats.hpp"
#include "nnue/load_result.hpp"
#include "pawn_pairs.hpp"
#include "stockfish_types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace NNUE::Stockfish {

using ThreatFeatures = FeatureList<FullThreats::max_active_features>;

struct PerspectiveAccumulator {
    alignas(64) std::array<int16_t, hidden_size> values{};
    std::array<int32_t, output_buckets> psqt{};
};

struct NetworkOutput {
    int psqt = 0;
    int positional = 0;
};

struct LayerStack {
    std::array<int32_t, 32> fc0_biases{};
    alignas(64) std::array<int8_t, 32 * 1024> fc0_weights_sparse{};
    std::array<int32_t, 32> fc1_biases{};
    std::array<int8_t, 32 * 64> fc1_weights{};
    int32_t fc2_bias = 0;
    std::array<int8_t, 128> fc2_weights{};
};

// Stores fc0 weights given as [output][input] rows in the order AffineFc0
// reads them.
void SetFc0Weights(LayerStack & layer, std::span<const int8_t, 32 * 1024> rows);

// One node's accumulator changes for one feature family.
// Only [0, *_size) is ever read, so the arrays are left uninitialised: zeroing
// them cost 2 KB of stores per list on every evaluated node.
struct FeatureDeltaList {
    std::array<FeatureIndex, FullThreats::max_active_features> added;
    std::array<FeatureIndex, FullThreats::max_active_features> removed;
    size_t added_size = 0;
    size_t removed_size = 0;

    void add(FeatureIndex index) { added[added_size++] = index; }
    void remove(FeatureIndex index) { removed[removed_size++] = index; }
};

// The piece-square features of the HalfKA rows.
enum class KingInputs : uint8_t {
    halfkav2_hm,   // Stockfish HalfKAv2_hm: every .nnue, architecture-26 input_set 0
    enyo_halfka,   // Enyo HalfKA 32 king buckets x 12 planes: input_set 1
};

class Model {
public:
    LoadResult Load(const char * path);
    // The weights of a native architecture-26 net, after its layout block.
    // Defined with the rest of the format in nnue/enyo/enyo_nn_loader.cpp.
    LoadResult LoadArchitecture26(KingInputs king_inputs, std::span<const unsigned char> weights);

    KingInputs king_inputs() const { return king_inputs_; }

    void GetThreatFeatures(
        const enyo::Board & board,
        std::array<ThreatFeatures, 2> & features) const;

    // Updates sorted threat lists for one non-king move (`board` is after the
    // move) and reports the changes; false when the feature set has no
    // move-driven update (pawn pairs), in which case nothing is touched.
    bool UpdateThreatFeatures(
        const enyo::Board & board,
        enyo::Move move,
        enyo::PieceType captured_piece,
        enyo::square_t captured_square,
        const std::array<ThreatFeatures *, 2> features,
        std::array<FullThreats::IncrementalDelta, 2> & deltas) const;

    bool uses_pawn_pairs() const;

    void Reset(PerspectiveAccumulator & accumulator) const;
    void UpdateHalfKa(
        PerspectiveAccumulator & accumulator, FeatureIndex index, int sign) const;
    void UpdateThreat(
        PerspectiveAccumulator & accumulator, FeatureIndex index, int sign) const;
    // Applies all of a node's row updates in one pass over the accumulator
    // (parent == nullptr starts from the bias row, i.e. a full refresh).
    void ApplyDeltas(
        const PerspectiveAccumulator * parent,
        PerspectiveAccumulator & result,
        const FeatureDeltaList & halfka,
        const FeatureDeltaList & threats) const;
    NetworkOutput Evaluate(
        const std::array<PerspectiveAccumulator, 2> & accumulators,
        enyo::Color side,
        int pieces) const;

    const std::string & description() const { return description_; }

private:
    // current: FullThreats (nnue-pytorch Full_Threats+HalfKAv2_hm^ nets);
    // legacy: LegacyFullThreats (nn-0ee0657fb25e); current_with_pairs:
    // FullThreats + PawnPairs (nn-1a298aa575a0).
    enum class FeatureVariant {
        current,
        legacy,
        current_with_pairs,
    };

    std::array<int16_t, hidden_size> biases_{};
    std::vector<int16_t> halfka_weights_;
    std::vector<int8_t> threat_weights_;
    std::vector<int32_t> halfka_psqt_weights_;
    std::vector<int32_t> threat_psqt_weights_;
    std::array<LayerStack, output_buckets> layers_{};
    FeatureVariant feature_variant_ = FeatureVariant::legacy;
    KingInputs king_inputs_ = KingInputs::halfkav2_hm;
    std::string description_;
};

inline constexpr uint32_t format_version = 0x6A448AFAu;
uint32_t FeatureTransformerHash();
uint32_t LegacyFeatureTransformerHash();
uint32_t ArchitectureHash();
uint32_t NetworkHash();
uint32_t LegacyNetworkHash();
uint32_t PawnPairFeatureTransformerHash();
uint32_t PawnPairNetworkHash();

} // namespace NNUE::Stockfish
