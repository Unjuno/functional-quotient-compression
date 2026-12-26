// Direct normalized membership and rank. Caller owns typed contiguous tables.
// No allocation or use of training data during lookup.
#include <cstdint>
#include <cstddef>

namespace {
template <class T> inline std::int64_t find_offset(
    const T* offsets, std::int64_t size, std::uint32_t address) {
    std::int64_t a = 0, b = size;
    while (a < b) {
        const auto j = a + (b - a) / 2;
        if (offsets[j] < address) a = j + 1;
        else b = j;
    }
    return a < size && offsets[a] == address ? a : -1;
}

template <class T> inline std::int64_t bit_rank(
    const std::uint64_t* bits, const T* prefix, std::uint32_t address) {
    const auto word = address >> 6;
    const auto mask = std::uint64_t(1) << (address & 63);
    if (!(bits[word] & mask)) return -1;
    return std::int64_t(prefix[word]) + __builtin_popcountll(bits[word] & (mask - 1));
}
}

extern "C" void lookup(
    const std::int32_t* ids, std::int64_t stride, std::int64_t count,
    std::int64_t first, std::int64_t step, std::uint32_t maximum, std::int64_t size,
    const void* index, const void* prefix, int width,
    std::int64_t* positions, std::uint8_t* valid) {
    for (std::int64_t j = 0; j < count; ++j) {
        const auto delta = std::int64_t(ids[j * stride]) - first;
        std::int64_t rank = -1;
        if (delta >= 0 && delta % step == 0 && delta / step <= maximum) {
            const auto code = static_cast<std::uint32_t>(delta / step);
            if (prefix) {
                const auto table = static_cast<const std::uint64_t*>(index);
                rank = width == 2
                    ? bit_rank(table, static_cast<const std::uint16_t*>(prefix), code)
                    : bit_rank(table, static_cast<const std::uint32_t*>(prefix), code);
            } else {
                rank = width == 2
                    ? find_offset(static_cast<const std::uint16_t*>(index), size, code)
                    : find_offset(static_cast<const std::uint32_t*>(index), size, code);
            }
        }
        valid[j] = rank >= 0;
        positions[j] = rank >= 0 ? rank : 0;
    }
}
