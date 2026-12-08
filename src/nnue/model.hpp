#pragma once

#include "full_threats.hpp"
#include "halfka_v2_hm.hpp"
#include "hugepages.hpp"
#include "legacy_full_threats.hpp"
#include "nnue/load_result.hpp"
#include "pawn_pairs.hpp"
#include "feature_types.hpp"
#include "shared_weights.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace nnue {

struct NetLayout;

using ThreatFeatures = FeatureList<full_threats::max_active_features>;

template <size_t Hidden>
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
template <size_t Fc0Out, size_t Hidden = hidden_size>
struct BasicLayerStack {
    static constexpr size_t hidden = Hidden;
    static constexpr size_t fc0_out = Fc0Out;
    static constexpr size_t fc1_in = 2 * Fc0Out;
    static constexpr size_t fc1_out = 32;
    static constexpr size_t fc2_in = fc1_in + 2 * fc1_out;

    std::array<int32_t, fc0_out> fc0_biases{};
    alignas(64) std::array<int8_t, fc0_out * Hidden> fc0_weights_sparse{};
    // Bit c % 64 of word c / 64: fc0 input chunk c may share an int16 sum
    // with another such chunk (see Model::prepare_fc0_weights).
    std::array<uint64_t, Hidden / 256> fc0_pairable{};
    std::array<int32_t, fc1_out> fc1_biases{};
    std::array<int8_t, fc1_out * fc1_in> fc1_weights{};
    int32_t fc2_bias = 0;
    std::array<int8_t, fc2_in> fc2_weights{};
};

// Every .nnue net, and Enyo nets with fc0_out 32.
using LayerStack = BasicLayerStack<32>;
// Enyo nets with fc0_out 64.
using WideLayerStack = BasicLayerStack<64>;
// Enyo nets with hidden 1280, fc0_out 32 and 64.
using LayerStack1280 = BasicLayerStack<32, hidden_size_1280>;
using WideLayerStack1280 = BasicLayerStack<64, hidden_size_1280>;

// Stores fc0 weights given as [output][input] rows in the order affine_fc0
// reads them. Instantiated for the four layer stacks above.
template <size_t Fc0Out, size_t Hidden>
void set_fc0_weights(
    BasicLayerStack<Fc0Out, Hidden> & layer, std::span<const int8_t, Fc0Out * Hidden> rows);

// What picks the layer stack and the PSQT bucket of a position.
enum class BucketScheme : uint8_t {
    // (pieces - 1) / 4, kings and pawns counted: every .nnue net,
    // Enyo bucket_scheme 0.
    piece_count,
    // Non-pawn material: phase = N + B + 2 R + 4 Q over both sides (24 at the
    // start, clamped to 24 after promotions), bucket = phase * 8 / 25, so
    // phases 0-3 are bucket 0 and every further three phase points one
    // bucket up. Enyo bucket_scheme 1.
    phase,
};

size_t layer_stack_bucket(BucketScheme scheme, const enyo::Board & board);

// One node's accumulator changes for one feature family.
using FeatureDeltaList = full_threats::IncrementalDelta;

// The piece-square features of the HalfKA rows.
enum class KingInputs : uint8_t {
    halfkav2_hm,   // HalfKAv2_hm: every .nnue, Enyo input_set 0
    enyo_halfka,   // Enyo HalfKA 32 king buckets x 12 planes: input_set 1
};

class Model {
public:
    // The layer stacks are held inline and read at every evaluation.
    static void * operator new(size_t bytes)
    {
        return enyo::HugePageAllocator<std::byte>{}.allocate(bytes);
    }
    static void operator delete(void * p, size_t bytes)
    {
        enyo::HugePageAllocator<std::byte>{}.deallocate(static_cast<std::byte *>(p), bytes);
    }

    LoadResult load(const char * path);
    // The weights of an Enyo net, laid out as `layout` says; defined with the
    // rest of the format in nnue/enyo/enyo_nn_loader.cpp.
    LoadResult load_enyo_payload(const NetLayout & layout, std::span<const unsigned char> weights);

    KingInputs king_inputs() const { return king_inputs_; }
    // Accumulator width: hidden_size, or hidden_size_1280 for such an
    // Enyo net. The methods templated on Hidden must be called
    // with this width.
    size_t hidden() const { return hidden_; }

    void get_threat_features(
        const enyo::Board & board,
        std::array<ThreatFeatures, 2> & features) const;

    // The threat-feature changes of one move (`board` is after the move);
    // false when the feature set has no move-driven update (pawn pairs).
    // A perspective whose king changed orientation gets meaningless changes.
    bool update_threat_features(
        const enyo::Board & board,
        enyo::Move move,
        enyo::PieceType captured_piece,
        enyo::square_t captured_square,
        const std::array<FeatureDeltaList *, 2> deltas) const;

    bool uses_pawn_pairs() const;

    // Points the feature-transformer weights at the copy other engine
    // processes on this host with the same net use, creating it if there is
    // none; keeps the private copy if that fails.
    void share_weights();
    bool weights_shared() const { return shared_; }

    template <size_t Hidden>
    void reset(Accumulator<Hidden> & accumulator) const;
    template <size_t Hidden>
    void update_half_ka(
        Accumulator<Hidden> & accumulator, FeatureIndex index, int sign) const;
    template <size_t Hidden>
    void update_threat(
        Accumulator<Hidden> & accumulator, FeatureIndex index, int sign) const;
    // Applies all of a node's row updates in one pass over the accumulator
    // (parent == nullptr starts from the bias row, i.e. a full refresh).
    template <size_t Hidden>
    void apply_deltas(
        const Accumulator<Hidden> * parent,
        Accumulator<Hidden> & result,
        const DeltaView & halfka,
        const DeltaView & threats) const;
    // The refresh-cache update of a perspective whose king moved. Each cache
    // entry holds the biases plus a set of HalfKA rows; first `to` gets
    // `to_halfka` and, if given, `from` gets `from_halfka`, both stored back.
    // Then result = (*parent - *from) + *to + threats with a parent, or
    // *to + threats without one (a refresh: `threats` lists them all).
    template <size_t Hidden>
    void apply_cached_king(
        const Accumulator<Hidden> * parent,
        Accumulator<Hidden> & result,
        Accumulator<Hidden> * from,
        DeltaView from_halfka,
        Accumulator<Hidden> & to,
        DeltaView to_halfka,
        DeltaView threats) const;
    template <size_t Hidden>
    NetworkOutput evaluate(
        const std::array<Accumulator<Hidden>, 2> & accumulators,
        const enyo::Board & board) const;


private:
    void reorder_neurons();
    void prepare_threat_weights();
    void prepare_fc0_weights();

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
    WeightArray<int16_t> halfka_weights_;
    WeightArray<int8_t> threat_weights_;
    WeightArray<int32_t> halfka_psqt_weights_;
    WeightArray<int32_t> threat_psqt_weights_;
    SharedWeights shared_weights_;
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
    bool shared_ = false;
};

inline constexpr uint32_t format_version = 0x6A448AFAu;
uint32_t feature_transformer_hash();
uint32_t legacy_feature_transformer_hash();
uint32_t architecture_hash();
uint32_t network_hash();
uint32_t legacy_network_hash();
uint32_t pawn_pair_feature_transformer_hash();
uint32_t pawn_pair_network_hash();

} // namespace nnue
