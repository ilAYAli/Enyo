// Format-1 net container, architecture 26 (all little-endian):
//
//   0   char[8] "ENYONNUE"
//   8   u32 format_version = 1
//   12  u32 architecture   = 26
//   16  u32 metadata_size
//   20  u32 payload_size
//   24  u64 FNV-1a-64 of the payload over 8-byte little-endian words, then
//           any tail bytes one at a time
//   32  u8[8] reserved, zero
//   40  metadata: "key=value\n" lines (name, trained; unknown keys ignored)
//   ..  payload, nothing after it:
//         layout block, u32 each: input_set, threats, hidden, psqt_buckets,
//           stacks, fc0_out, fc1_out, bucket_scheme (NetLayout)
//         feature transformer, F = 22528 HalfKAv2_hm features (input_set 0)
//         or 24576 Enyo HalfKA features (input_set 1, see enyo_halfka.hpp),
//         T = 59808 FullThreats features, H = hidden (1024 or 1280),
//         P = psqt_buckets:
//           biases          i16[H]
//           HalfKA weights  leb i16[F][H]
//           HalfKA PSQT     leb i32[F][P]
//           threat weights  i8[T][H]
//           threat PSQT     leb i32[T][P]
//         `stacks` layer stacks, bucket 0 first:
//           fc0 biases i32[fc0_out]  fc0 weights i8[fc0_out][H]
//           fc1 biases i32[fc1_out]  fc1 weights i8[fc1_out][2 * fc0_out]
//           fc2 bias   i32           fc2 weights i8[2 * fc0_out + 2 * fc1_out]
//       "leb" is a u32 byte count, then one signed LEB128 varint per value (at
//       most 3 bytes for i16, 5 for i32).
//
// Values, feature indexing and quantisation are those of the layer-stacks
// .nnue format (HalfKAv2_hm + FullThreats, sfnnv15 layout), so an
// input_set-0, fc0_out-32, bucket_scheme-0 net converts losslessly in both
// directions. fc0_out 64 is the same network with a wider fc0 (passthrough
// fc0[62] - fc0[63]); hidden 1280 a wider accumulator (the pairwise product
// of its two 640 halves gives fc0 640 inputs per perspective); bucket_scheme
// 1 picks the layer stack and the PSQT bucket by game phase instead of piece
// count. Every variant evaluates through the same model.

#include "enyo_nn_loader.hpp"

#include "enyo_halfka.hpp"
#include "nnue/full_threats.hpp"
#include "nnue/halfka_v2_hm.hpp"
#include "nnue/evaluator.hpp"
#include "nnue/model.hpp"

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace nnue {
namespace {

static_assert(std::endian::native == std::endian::little,
    "the net payload is copied as little-endian");

NetMetadata loaded_metadata;

template <typename T>
T read_le(const unsigned char * p) {
    T value;
    std::memcpy(&value, p, sizeof(value));
    return value;
}

bool has_magic(const unsigned char * data, size_t size) {
    return size >= sizeof(NET_MAGIC)
        && std::memcmp(data, NET_MAGIC, sizeof(NET_MAGIC)) == 0;
}

nnue::LoadResult not_recognized(const unsigned char * data, size_t size) {
    // Pre-format-1 Enyo containers start with "ENYONN" followed by a version.
    constexpr std::string_view legacy = "ENYONN";
    if (size >= legacy.size() && std::memcmp(data, legacy.data(), legacy.size()) == 0)
        return {nnue::LoadStatus::not_recognized,
                "old Enyo net container; convert it to format 1"};
    return {nnue::LoadStatus::not_recognized, {}};
}

NetMetadata parse_metadata(std::string_view text) {
    NetMetadata metadata;
    while (!text.empty()) {
        const auto end = text.find('\n');
        auto line = text.substr(0, end);
        text = end == std::string_view::npos ? std::string_view{} : text.substr(end + 1);
        if (line.ends_with('\r'))
            line.remove_suffix(1);
        const auto eq = line.find('=');
        if (eq == std::string_view::npos)
            continue;
        const auto key = line.substr(0, eq);
        const auto value = line.substr(eq + 1);
        if (key == "name")
            metadata.name = value;
        else if (key == "trained")
            metadata.trained = value;
    }
    return metadata;
}

NetLayout read_layout(const unsigned char * p) {
    NetLayout layout;
    uint32_t * fields[] = {&layout.input_set, &layout.threats, &layout.hidden,
        &layout.psqt_buckets, &layout.stacks, &layout.fc0_out, &layout.fc1_out,
        &layout.bucket_scheme};
    for (uint32_t * field : fields) {
        *field = read_le<uint32_t>(p);
        p += sizeof(uint32_t);
    }
    return layout;
}

std::string format_layout(
    const NetLayout & l, std::string_view input_set, std::string_view hidden,
    std::string_view fc0_out, std::string_view bucket_scheme)
{
    return std::format(
        "input_set={} threats={} hidden={} psqt_buckets={} stacks={} fc0_out={} fc1_out={} bucket_scheme={}",
        input_set, l.threats, hidden, l.psqt_buckets, l.stacks, fc0_out, l.fc1_out,
        bucket_scheme);
}

std::string format_layout(const NetLayout & l) {
    return format_layout(l, std::to_string(l.input_set), std::to_string(l.hidden),
                        std::to_string(l.fc0_out), std::to_string(l.bucket_scheme));
}

std::string format_supported_layouts() {
    return format_layout(DEFAULT_LAYOUT,
        std::format("{}|{}", INPUT_SET_HALFKAV2_HM, INPUT_SET_ENYO_HALFKA),
        std::format("{}|{}", HIDDEN_1024, HIDDEN_1280),
        std::format("{}|{}", FC0_OUT_32, FC0_OUT_64),
        std::format("{}|{}", BUCKET_SCHEME_PIECE_COUNT, BUCKET_SCHEME_PHASE));
}

bool is_supported(const NetLayout & layout) {
    NetLayout rest = layout;
    rest.input_set = DEFAULT_LAYOUT.input_set;
    rest.hidden = DEFAULT_LAYOUT.hidden;
    rest.fc0_out = DEFAULT_LAYOUT.fc0_out;
    rest.bucket_scheme = DEFAULT_LAYOUT.bucket_scheme;
    return rest == DEFAULT_LAYOUT
        && (layout.input_set == INPUT_SET_HALFKAV2_HM || layout.input_set == INPUT_SET_ENYO_HALFKA)
        && (layout.hidden == HIDDEN_1024 || layout.hidden == HIDDEN_1280)
        && (layout.fc0_out == FC0_OUT_32 || layout.fc0_out == FC0_OUT_64)
        && (layout.bucket_scheme == BUCKET_SCHEME_PIECE_COUNT
            || layout.bucket_scheme == BUCKET_SCHEME_PHASE);
}

// Strict signed LEB128: no value longer than its type needs, every value in
// range and the stream used up exactly.
template <typename T>
bool decode_leb128(std::span<const unsigned char> in, std::span<T> out) {
    constexpr int max_shift = 7 * static_cast<int>((8 * sizeof(T) + 6) / 7);
    size_t p = 0;
    for (T & value : out) {
        int64_t decoded = 0;
        int shift = 0;
        unsigned byte = 0;
        do {
            if (p == in.size() || shift == max_shift)
                return false;
            byte = in[p++];
            decoded |= static_cast<int64_t>(byte & 0x7f) << shift;
            shift += 7;
        } while (byte & 0x80);
        if (byte & 0x40)
            decoded -= int64_t{1} << shift;
        if (decoded < std::numeric_limits<T>::min() || decoded > std::numeric_limits<T>::max())
            return false;
        value = static_cast<T>(decoded);
    }
    return p == in.size();
}

class PayloadReader {
public:
    explicit PayloadReader(std::span<const unsigned char> bytes) : bytes_(bytes) {}

    size_t remaining() const { return bytes_.size() - offset_; }
    const std::string & error() const { return error_; }

    template <typename T, size_t N>
    bool raw(std::span<T, N> out, std::string_view section) {
        if (out.size_bytes() > remaining())
            return fail(std::format("net payload is truncated in {}", section));
        std::memcpy(out.data(), bytes_.data() + offset_, out.size_bytes());
        offset_ += out.size_bytes();
        return true;
    }

    template <typename T>
    bool value(T & value, std::string_view section) {
        return raw(std::span<T, 1>(&value, 1), section);
    }

    template <typename T>
    bool leb128(std::span<T> out, std::string_view section) {
        uint32_t size = 0;
        if (!value(size, section))
            return false;
        if (size > remaining())
            return fail(std::format("net payload is truncated in {}", section));
        if (!decode_leb128(bytes_.subspan(offset_, size), out))
            return fail(std::format("invalid LEB128 in {}", section));
        offset_ += size;
        return true;
    }

private:
    bool fail(std::string message) {
        error_ = std::move(message);
        return false;
    }

    std::span<const unsigned char> bytes_;
    size_t offset_ = 0;
    std::string error_;
};

} // namespace

uint64_t net_checksum(const unsigned char * data, size_t size) {
    constexpr uint64_t prime = 0x100000001b3ULL;
    uint64_t h = 0xcbf29ce484222325ULL;
    size_t i = 0;
    for (; i + 8 <= size; i += 8)
        h = (h ^ read_le<uint64_t>(data + i)) * prime;
    for (; i < size; ++i)
        h = (h ^ data[i]) * prime;
    return h;
}

nnue::LoadResult load_enyo_network(const unsigned char * data, size_t size) {
    using nnue::LoadStatus;
    if (data == nullptr || !has_magic(data, size))
        return not_recognized(data, data ? size : 0);
    if (size < NET_HEADER_SIZE)
        return {LoadStatus::invalid, std::format(
            "net is truncated: {} bytes, the header alone is {}", size, NET_HEADER_SIZE)};

    const auto version = read_le<uint32_t>(data + 8);
    const auto architecture = read_le<uint32_t>(data + 12);
    const auto metadata_size = read_le<uint32_t>(data + 16);
    const auto payload_size = read_le<uint32_t>(data + 20);
    const auto checksum = read_le<uint64_t>(data + 24);

    if (version != NET_FORMAT_VERSION)
        return {LoadStatus::invalid, std::format("unsupported net format version {}", version)};
    if (architecture < OLDEST_ARCHITECTURE)
        return {LoadStatus::invalid, std::format(
            "net architecture {} is too old (this build supports {}-{})", architecture,
            OLDEST_ARCHITECTURE, ARCHITECTURE)};
    if (architecture > ARCHITECTURE)
        return {LoadStatus::invalid, std::format(
            "net architecture {} is newer than this build (supports {}-{})", architecture,
            OLDEST_ARCHITECTURE, ARCHITECTURE)};
    const uint64_t expected_size = uint64_t{NET_HEADER_SIZE} + metadata_size + payload_size;
    if (expected_size != size)
        return {LoadStatus::invalid, std::format(
            "net size mismatch: header declares {} bytes, file has {}", expected_size, size)};

    const unsigned char * payload = data + NET_HEADER_SIZE + metadata_size;
    if (net_checksum(payload, payload_size) != checksum)
        return {LoadStatus::invalid, "net checksum mismatch"};
    for (size_t i = 32; i < NET_HEADER_SIZE; ++i)
        if (data[i] != 0)
            return {LoadStatus::invalid, "net header reserved bytes are not zero"};
    if (payload_size < NET_LAYOUT_SIZE)
        return {LoadStatus::invalid, std::format(
            "net payload is {} bytes, too small for the layout block", payload_size)};
    const NetLayout layout = read_layout(payload);
    if (!is_supported(layout))
        return {LoadStatus::invalid, std::format(
            "unsupported layout {} (this build supports {})",
            format_layout(layout), format_supported_layouts())};

    const auto king_inputs = layout.input_set == INPUT_SET_ENYO_HALFKA
        ? nnue::KingInputs::enyo_halfka
        : nnue::KingInputs::halfkav2_hm;
    const auto bucket_scheme = layout.bucket_scheme == BUCKET_SCHEME_PHASE
        ? nnue::BucketScheme::phase
        : nnue::BucketScheme::piece_count;
    auto model = std::make_unique<nnue::Model>();
    const auto loaded = model->load_architecture26(
        king_inputs, layout.hidden, layout.fc0_out, bucket_scheme,
        {payload + NET_LAYOUT_SIZE, payload_size - NET_LAYOUT_SIZE});
    if (loaded.status != LoadStatus::loaded)
        return loaded;

    loaded_metadata = parse_metadata({reinterpret_cast<const char *>(data + NET_HEADER_SIZE),
                                     metadata_size});
    loaded_metadata.architecture = architecture;
    nnue::activate(std::move(model));
    return loaded;
}

nnue::LoadResult load_enyo_network(const char * path) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        return {nnue::LoadStatus::invalid, "cannot open file"};

    std::array<unsigned char, sizeof(NET_MAGIC)> magic{};
    in.read(reinterpret_cast<char *>(magic.data()), magic.size());
    const auto got = static_cast<size_t>(in.gcount());
    if (!has_magic(magic.data(), got))
        return not_recognized(magic.data(), got);

    in.clear();
    in.seekg(0, std::ios::end);
    const auto end = in.tellg();
    if (end < 0)
        return {nnue::LoadStatus::invalid, "cannot determine file size"};
    std::vector<unsigned char> bytes(static_cast<size_t>(end));
    in.seekg(0, std::ios::beg);
    in.read(reinterpret_cast<char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (in.gcount() != static_cast<std::streamsize>(bytes.size()))
        return {nnue::LoadStatus::invalid, "short read"};
    return load_enyo_network(bytes.data(), bytes.size());
}

std::optional<NetMetadata> peek_net_metadata(const unsigned char * data, size_t size) {
    if (data == nullptr || size < NET_HEADER_SIZE || !has_magic(data, size))
        return std::nullopt;
    // Only a net this build can load is worth naming (the banner uses this).
    const auto architecture = read_le<uint32_t>(data + 12);
    if (read_le<uint32_t>(data + 8) != NET_FORMAT_VERSION
        || architecture < OLDEST_ARCHITECTURE || architecture > ARCHITECTURE)
        return std::nullopt;
    const auto metadata_size = read_le<uint32_t>(data + 16);
    if (metadata_size > size - NET_HEADER_SIZE)
        return std::nullopt;
    auto metadata = parse_metadata({reinterpret_cast<const char *>(data + NET_HEADER_SIZE), metadata_size});
    metadata.architecture = architecture;
    return metadata;
}

std::optional<NetMetadata> peek_net_metadata(const char * path) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        return std::nullopt;
    std::array<unsigned char, 4096> head{};
    in.read(reinterpret_cast<char *>(head.data()), head.size());
    return peek_net_metadata(head.data(), static_cast<size_t>(in.gcount()));
}

const NetMetadata & loaded_net_metadata() {
    return loaded_metadata;
}

} // namespace nnue

namespace nnue {

namespace {

template <typename Layers>
bool read_layer_stacks(nnue::PayloadReader & in, Layers & layers) {
    using Layer = Layers::value_type;
    constexpr size_t rows_size = Layer::fc0_out * Layer::hidden;
    std::vector<int8_t> fc0_rows(rows_size);
    const std::span<const int8_t, rows_size> rows(fc0_rows.data(), rows_size);
    for (auto & layer : layers) {
        if (!in.raw(std::span{layer.fc0_biases}, "fc0 biases")
            || !in.raw(std::span{fc0_rows}, "fc0 weights")
            || !in.raw(std::span{layer.fc1_biases}, "fc1 biases")
            || !in.raw(std::span{layer.fc1_weights}, "fc1 weights")
            || !in.value(layer.fc2_bias, "fc2 bias")
            || !in.raw(std::span{layer.fc2_weights}, "fc2 weights"))
            return false;
        set_fc0_weights(layer, rows);
    }
    return true;
}

} // namespace

LoadResult Model::load_architecture26(
    KingInputs king_inputs,
    size_t hidden,
    size_t fc0_out,
    BucketScheme bucket_scheme,
    std::span<const unsigned char> weights)
{
    const size_t halfka_rows = king_inputs == KingInputs::enyo_halfka
        ? enyo_halfka::dimensions
        : halfka_v2_hm::dimensions;
    constexpr size_t threat_rows = full_threats::dimensions;
    static_assert(nnue::HIDDEN_1024 == hidden_size
        && nnue::HIDDEN_1280 == hidden_size_1280
        && nnue::DEFAULT_LAYOUT.hidden == hidden_size
        && nnue::DEFAULT_LAYOUT.psqt_buckets == output_buckets
        && nnue::DEFAULT_LAYOUT.stacks == output_buckets
        && nnue::DEFAULT_LAYOUT.fc1_out == LayerStack::fc1_out
        && nnue::FC0_OUT_32 == LayerStack::fc0_out
        && nnue::FC0_OUT_64 == WideLayerStack::fc0_out);

    feature_variant_ = FeatureVariant::current;
    king_inputs_ = king_inputs;
    bucket_scheme_ = bucket_scheme;
    hidden_ = hidden;
    halfka_weights_.resize(halfka_rows * hidden);
    halfka_psqt_weights_.resize(halfka_rows * output_buckets);
    threat_weights_.resize(threat_rows * hidden);
    threat_psqt_weights_.resize(threat_rows * output_buckets);

    nnue::PayloadReader in(weights);
    const auto invalid = [&in] { return LoadResult{LoadStatus::invalid, in.error()}; };
    if (!in.raw(std::span{biases_}.first(hidden), "feature biases")
        || !in.leb128(std::span{halfka_weights_}, "HalfKA weights")
        || !in.leb128(std::span{halfka_psqt_weights_}, "HalfKA PSQT weights")
        || !in.raw(std::span{threat_weights_}, "threat weights")
        || !in.leb128(std::span{threat_psqt_weights_}, "threat PSQT weights"))
        return invalid();

    const bool wide = fc0_out == WideLayerStack::fc0_out;
    bool stacks_read;
    if (hidden == hidden_size_1280) {
        if (wide) {
            wide_layers_1280_.resize(output_buckets);
            stacks_read = read_layer_stacks(in, wide_layers_1280_);
        } else {
            layers_1280_.resize(output_buckets);
            stacks_read = read_layer_stacks(in, layers_1280_);
        }
    } else if (wide) {
        wide_layers_.resize(output_buckets);
        stacks_read = read_layer_stacks(in, wide_layers_);
    } else {
        stacks_read = read_layer_stacks(in, layers_);
    }
    if (!stacks_read)
        return invalid();
    if (in.remaining() != 0)
        return {LoadStatus::invalid, std::format(
            "net payload has {} bytes after the last layer stack", in.remaining())};
    return {LoadStatus::loaded, {}};
}

} // namespace nnue
