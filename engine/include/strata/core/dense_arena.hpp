#pragma once
#include <cstdint>

namespace strata::core {

/// Alignment for sub-allocations inside a NativeDense contiguous slab (CUDA 256 B alignment for
/// vectorized loads, Tensor Core / cp.async, and packed Q8_0 matrices).
constexpr uint64_t kDenseArenaAlign = 256;

/// Gate for STRATA_NATIVE_DENSE_ARENA: on by default on CUDA (reclaims ~500+ MiB of 2 MiB driver
/// granule fragmentation across ~496 matrices, 0-ULP); set STRATA_NATIVE_DENSE_ARENA=0 to restore
/// per-matrix cudaMalloc.
inline bool dense_arena_enabled(const char* env) {
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL)
    return env != nullptr && env[0] != '\0' && !(env[0] == '0' && env[1] == '\0');
#else
    if (env == nullptr || env[0] == '\0') return true;
    return !(env[0] == '0' && env[1] == '\0');
#endif
}

/// Round `bytes` up to a multiple of `align` (power of two). Returns 0 on overflow.
inline uint64_t dense_arena_align_up(uint64_t bytes, uint64_t align = kDenseArenaAlign) {
    if (bytes == 0 || align <= 1) return bytes;
    const uint64_t mask = align - 1;
    if (bytes > UINT64_MAX - mask) return 0;
    return (bytes + mask) & ~mask;
}

/// Device footprint of a single contiguous slab under a `granule`-byte driver allocation unit.
inline uint64_t dense_arena_granule_bytes(uint64_t bytes, uint64_t granule = 2ull << 20) {
    if (bytes == 0 || granule <= 1) return bytes;
    if (bytes > UINT64_MAX - (granule - 1)) return 0;
    return ((bytes + granule - 1) / granule) * granule;
}

/// Pure-math planner and linear carver for one contiguous NativeDense device buffer.
/// Eliminates per-matrix 2 MiB CUDA driver slab fragmentation across hundreds of dense projections.
struct DenseArena {
    uint8_t* base = nullptr;
    uint64_t cap = 0;
    uint64_t used = 0;
    uint64_t count = 0;

    bool plan_add(uint64_t bytes) {
        if (bytes == 0) return true;
        const uint64_t a = dense_arena_align_up(bytes);
        if (a == 0 || cap > UINT64_MAX - a) return false;
        cap += a;
        ++count;
        return true;
    }

    void bind(void* ptr) {
        base = static_cast<uint8_t*>(ptr);
        used = 0;
    }

    void* carve(uint64_t bytes) {
        if (base == nullptr || bytes == 0) return nullptr;
        const uint64_t a = dense_arena_align_up(bytes);
        if (a == 0 || a > cap - used) return nullptr;
        void* p = base + used;
        used += a;
        return p;
    }
};

}  // namespace strata::core
