#pragma once

#include "platform.hpp"

#if defined(FQ_PLATFORM_CUDA)
#    include "ptx.cuh"
#endif

// One FP64 matrix-multiply step d += a * b per wave: PTX DMMA m8n8k4 on a 32-lane
// warp (NVIDIA), MFMA 16x16x4 on a 64-lane wavefront (AMD). Each lane holds one
// element of A and B and kAcc elements of D, at the positions the helpers return.
// AMD archs without FP64 MFMA leave D unchanged, so the probe's exact check fails.
#if defined(FQ_PLATFORM_HIP) && defined(FQ_DEVICE_PASS) &&                                   \
    (defined(__gfx90a__) || defined(__gfx942__) || defined(__gfx950__))
#    define FQ_DEVICE_FP64_MFMA 1
#endif

namespace fq::device::mma
{

#if defined(FQ_PLATFORM_HIP)
inline constexpr int kM = 16;
inline constexpr int kN = 16;
inline constexpr int kK = 4;
inline constexpr int kLanes = 64;
inline constexpr int kAcc = 4;
#else
inline constexpr int kM = 8;
inline constexpr int kN = 8;
inline constexpr int kK = 4;
inline constexpr int kLanes = 32;
inline constexpr int kAcc = 2;
#endif

#if defined(FQ_DEVICE_COMPILER)

#    if defined(FQ_PLATFORM_HIP)
__device__ __forceinline__ int a_row(const int lane)
{
    return lane & 15;
}

__device__ __forceinline__ int a_k(const int lane)
{
    return lane >> 4;
}

__device__ __forceinline__ int b_k(const int lane)
{
    return lane >> 4;
}

__device__ __forceinline__ int b_col(const int lane)
{
    return lane & 15;
}

// Measured on gfx950: D[i][j] is in lane 16 * (i % 4) + j, accumulator i / 4.
__device__ __forceinline__ int c_row(const int lane, const int r)
{
    return 4 * r + (lane >> 4);
}

__device__ __forceinline__ int c_col(const int lane, const int)
{
    return lane & 15;
}

__device__ __forceinline__ void step(double (&d)[kAcc], const double a, const double b)
{
#        if defined(FQ_DEVICE_FP64_MFMA)
    typedef double fp64x4 __attribute__((ext_vector_type(4)));
    fp64x4 c = {d[0], d[1], d[2], d[3]};
    c = __builtin_amdgcn_mfma_f64_16x16x4f64(a, b, c, 0, 0, 0);
    d[0] = c[0];
    d[1] = c[1];
    d[2] = c[2];
    d[3] = c[3];
#        else
    (void)d;
    (void)a;
    (void)b;
#        endif
}
#    else
__device__ __forceinline__ int a_row(const int lane)
{
    return lane >> 2;
}

__device__ __forceinline__ int a_k(const int lane)
{
    return lane & 3;
}

__device__ __forceinline__ int b_k(const int lane)
{
    return lane & 3;
}

__device__ __forceinline__ int b_col(const int lane)
{
    return lane >> 2;
}

__device__ __forceinline__ int c_row(const int lane, const int)
{
    return lane >> 2;
}

__device__ __forceinline__ int c_col(const int lane, const int r)
{
    return 2 * (lane & 3) + r;
}

__device__ __forceinline__ void step(double (&d)[kAcc], const double a, const double b)
{
    fq::device::dmma_m8n8k4(d[0], d[1], a, b);
}
#    endif

// Wave-wide helpers over all kLanes lanes of the wave that issues the matrix multiply.
__device__ __forceinline__ bool wave_any(const bool predicate)
{
#    if defined(FQ_PLATFORM_HIP)
    return __ballot(predicate) != 0;
#    else
    return __any_sync(0xffffffffu, predicate);
#    endif
}

template <typename T>
__device__ __forceinline__ T wave_shfl(const T value, const int lane)
{
#    if defined(FQ_PLATFORM_HIP)
    return __shfl(value, lane, kLanes);
#    else
    return __shfl_sync(0xffffffffu, value, lane);
#    endif
}

// Orders this wave's shared-memory writes before its later reads.
__device__ __forceinline__ void wave_sync()
{
#    if defined(FQ_PLATFORM_HIP)
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "wavefront");
    __builtin_amdgcn_wave_barrier();
#    else
    __syncwarp();
#    endif
}

#endif // FQ_DEVICE_COMPILER

} // namespace fq::device::mma
