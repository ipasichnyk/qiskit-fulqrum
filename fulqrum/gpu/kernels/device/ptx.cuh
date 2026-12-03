#pragma once

#include "platform.hpp"

#if defined(FQ_HAS_PTX_MMA)

namespace fq::device
{

// FP64 tensor-core step d += a * b on one 8x8x4 tile (NVIDIA PTX).
__device__ __forceinline__ void dmma_m8n8k4(double& d0, double& d1, const double a, const double b)
{
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1}, {%2}, {%3}, {%0,%1};"
                 : "+d"(d0), "+d"(d1)
                 : "d"(a), "d"(b));
}

__device__ __forceinline__ void copy_async_16(void* shared, const void* global)
{
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(shared));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(global));
}

__device__ __forceinline__ void copy_async_8(void* shared, const void* global, const bool valid)
{
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(shared));
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(s), "l"(global), "r"(valid ? 8 : 0));
}

__device__ __forceinline__ void copy_async_commit()
{
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void copy_async_wait()
{
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

} // namespace fq::device

#endif // FQ_HAS_PTX_MMA
