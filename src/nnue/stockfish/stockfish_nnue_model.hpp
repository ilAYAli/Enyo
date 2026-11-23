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

template<size_t Hidden>
struct Accumulator {
    alignas(64) std::array<int16_t, Hidden> values{};
    std::array<int32_t, output_buckets> psqt{};
};

using PerspectiveAccumulator = Accumulator<hidden_size>;

struct NetworkOutput {
    int psqt = 0;
    int positional = 0;
};

// fc0 reads the Hidden transformed values and has Fc0Out outputs, the last
// two also feeding the output directly (fc0[Fc0Out - 2] - fc0[Fc0Out - 1]);
// fc1 reads [sqr(fc0), crelu(fc0)] and fc2 reads fc1's input followed by
// [sqr(fc1), crelu(fc1)].
template<size_t Fc0Out, size_t Hidden = hidden_size>
struct BasicLayerStack {
    static constexpr size_t hidden = Hidden;
    static constexpr size_t fc0_out = Fc0Out;
    static constexpr size_t fc1_in = 2 * Fc0Out;
    static constexpr size_t fc1_out = 32;
    static constexpr size_t fc2_in = fc1_in + 2 * fc1_out;

    std::array<int32_t, fc0_out> fc0_biases{};
    alignas(64) std::array<int8_t, fc0_out * Hidden> fc0_weights_sparse{};
    std::array<int32_t, fc1_out> fc1_biases{};
    std::array<int8_t, fc1_out * fc1_in> fc1_weights{};
    int32_t fc2_bias = 0;
    std::array<int8_t, fc2_in> fc2_weights{};
};

// Every Stockfish net and the default architecture-26 layout.
using LayerStack = BasicLayerStack<32>;
// Architecture-26 fc0_out 64.
using WideLayerStack = BasicLayerStack<64>;
// Architecture-26 hidden 1280, fc0_out 32 and 64.
using LayerStack1280 = BasicLayerStack<32, hidden_size_1280>;
using WideLayerStack1280 = BasicLayerStack<64, hidden_size_1280>;

// Stores fc0 weights given as [output][input] rows in the order AffineFc0
// reads them. Instantiated for the four layer stacks above.
template<size_t Fc0Out, size_t Hidden>
void SetFc0Weights(
    BasicLayerStack<Fc0Out, Hidden> & layer, std::span<const int8_t, Fc0Out * Hidden> rows);

// What picks the layer stack and the PSQT bucket of a position.
enum class BucketScheme : uint8_t {
    // (pieces - 1) / 4, kings and pawns counted: every Stockfish net,
    // architecture-26 bucket_scheme 0.
    piece_count,
    // Non-pawn material: phase = N + B + 2 R + 4 Q over both sides (24 at the
    // start, clamped to 24 after promotions), bucket = phase * 8 / 25, so
    // phases 0-3 are bucket 0 and every further three phase points one
    // bucket up. Architecture-26 bucket_scheme 1.
    phase,
};

size_t LayerStackBucket(BucketScheme scheme, const enyo::Board & board);

// One node's accumulator changes for one feature family.
using FeatureDeltaList = FullThreats::IncrementalDelta;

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
    // hidden is 1024 or 1280, fc0_out 32 or 64.
    LoadResult LoadArchitecture26(
        KingInputs king_inputs,
        size_t hidden,
        size_t fc0_out,
        BucketScheme bucket_scheme,
        std::span<const unsigned char> weights);

    KingInputs king_inputs() const { return king_inputs_; }
    // Accumulator width: hidden_size, or hidden_size_1280 for such an
    // architecture-26 net. The methods templated on Hidden must be called
    // with this width.
    size_t hidden() const { return hidden_; }

    void GetThreatFeatures(
        const enyo::Board & board,
        std::array<ThreatFeatures, 2> & features) const;

    // The threat-feature changes of one move (`board` is after the move);
    // false when the feature set has no move-driven update (pawn pairs).
    // A perspective whose king changed orientation gets meaningless changes.
    bool UpdateThreatFeatures(
        const enyo::Board & board,
        enyo::Move move,
        enyo::PieceType captured_piece,
        enyo::square_t captured_square,
        const std::array<FeatureDeltaList *, 2> deltas) const;

    bool uses_pawn_pairs() const;

    // Instantiated for hidden_size and hidden_size_1280.
    template<size_t Hidden>
    void Reset(Accumulator<Hidden> & accumulator) const;
    template<size_t Hidden>
    void UpdateHalfKa(
        Accumulator<Hidden> & accumulator, FeatureIndex index, int sign) const;
    template<size_t Hidden>
    void UpdateThreat(
        Accumulator<Hidden> & accumulator, FeatureIndex index, int sign) const;
    // Applies all of a node's row updates in one pass over the accumulator
    // (parent == nullptr starts from the bias row, i.e. a full refresh).
    template<size_t Hidden>
    void ApplyDeltas(
        const Accumulator<Hidden> * parent,
        Accumulator<Hidden> & result,
        DeltaView halfka,
        DeltaView threats) const;
    // The refresh-cache update of a perspective whose king moved. Each cache
    // entry holds the biases plus a set of HalfKA rows; first `to` gets
    // `to_halfka` and, if given, `from` gets `from_halfka`, both stored back.
    // Then result = (*parent - *from) + *to + threats with a parent, or
    // *to + threats without one (a refresh: `threats` lists them all).
    template<size_t Hidden>
    void ApplyCachedKing(
        const Accumulator<Hidden> * parent,
        Accumulator<Hidden> & result,
        Accumulator<Hidden> * from,
        DeltaView from_halfka,
        Accumulator<Hidden> & to,
        DeltaView to_halfka,
        DeltaView threats) const;
    template<size_t Hidden>
    NetworkOutput Evaluate(
        const std::array<Accumulator<Hidden>, 2> & accumulators,
        const enyo::Board & board) const;


private:
    // current: FullThreats (nnue-pytorch Full_Threats+HalfKAv2_hm^ nets);
    // legacy: LegacyFullThreats (nn-0ee0657fb25e); current_with_pairs:
    // FullThreats + PawnPairs (nn-1a298aa575a0).
    enum class FeatureVariant {
        current,
        legacy,
        current_with_pairs,
    };

    // [0, hidden_) used.
    std::array<int16_t, hidden_size_1280> biases_{};
    std::vector<int16_t> halfka_weights_;
    std::vector<int8_t> threat_weights_;
    std::vector<int32_t> halfka_psqt_weights_;
    std::vector<int32_t> threat_psqt_weights_;
    std::array<LayerStack, output_buckets> layers_{};
    // Empty unless the net's fc0 is 64 wide or its hidden 1280; then the
    // one in use replaces layers_.
    std::vector<WideLayerStack> wide_layers_;
    std::vector<LayerStack1280> layers_1280_;
    std::vector<WideLayerStack1280> wide_layers_1280_;
    size_t hidden_ = hidden_size;
    BucketScheme bucket_scheme_ = BucketScheme::piece_count;
    FeatureVariant feature_variant_ = FeatureVariant::legacy;
    KingInputs king_inputs_ = KingInputs::halfkav2_hm;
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
