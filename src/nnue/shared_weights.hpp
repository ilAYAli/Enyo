#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace nnue {

// A weight array that is filled in this process's own memory while a net
// loads, and may then be pointed at a read-only copy shared with other
// engine processes (Model::share_weights).
template <typename T>
class WeightArray {
public:
    void reserve(size_t count) {
        owned_.reserve(count);
        data_ = owned_.data();
    }
    void resize(size_t count) {
        owned_.resize(count);
        data_ = owned_.data();
        size_ = count;
    }
    T * data() { return data_; }
    const T * data() const { return data_; }
    size_t size() const { return size_; }
    T & operator[](size_t i) { return data_[i]; }
    const T & operator[](size_t i) const { return data_[i]; }
    T * begin() { return data_; }
    T * end() { return data_ + size_; }
    const T * begin() const { return data_; }
    const T * end() const { return data_ + size_; }
    operator std::span<T>() { return {data_, size_}; }

    // Reads from `shared` from now on and frees the private copy. The shared
    // copy is mapped read-only: nothing writes weights after loading.
    void attach(const T * shared) {
        data_ = const_cast<T *>(shared);
        owned_ = {};
    }

private:
    std::vector<T> owned_;
    T * data_ = nullptr;
    size_t size_ = 0;
};

// One read-only mapping of weights that every engine process on the host
// with the same net maps. Processes that each hold a private copy make the
// cores that share an L3 cache hold one copy per process of the same hot
// rows; with 16 searches on a Ryzen 5950X that sent 18x as many loads to
// DRAM.
class SharedWeights {
public:
    SharedWeights() = default;
    SharedWeights(const SharedWeights &) = delete;
    SharedWeights & operator=(const SharedWeights &) = delete;
    ~SharedWeights();

    // The `bytes` of the region named by `key`: an existing one if its
    // contents equal `expected`, else a new one that `fill` writes. Null if
    // the platform or the system refuses; the caller then keeps its own copy.
    const std::byte * attach(
        uint64_t key,
        size_t bytes,
        const std::function<void(std::byte *)> & fill,
        const std::function<bool(const std::byte *)> & expected);

private:
    const std::byte * attach_locked(
        const std::string & path,
        size_t length,
        const std::function<void(std::byte *)> & fill,
        const std::function<bool(const std::byte *)> & expected);
    void release();

    void * map_ = nullptr;
    size_t map_bytes_ = 0;
    int fd_ = -1;
    std::string path_;
};

} // namespace nnue
