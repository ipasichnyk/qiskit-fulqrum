#pragma once

#include "platform.hpp"

// Asynchronous global->LDS staging for gfx950. NVIDIA stages with cp.async directly
// (device/ptx.cuh).
#if defined(FQ_DEVICE_COMPILER)

namespace fq::device
{

// --- Asynchronous global->LDS DMA (gfx950) ------------------------------------------
// The wave issues the copies and keeps running, then waits with vmcnt(N). This is the
// cp.async equivalent; elsewhere the primitives are synchronous copies and
// stage_dma_wait is a no-op.
//
// vmcnt(N) counts in-flight vector-memory instructions, not groups: pass the number
// that may stay pending, and issue no other vector load between a DMA and its wait.
#    if defined(FQ_PLATFORM_HIP) && defined(FQ_DEVICE_PASS) && defined(__gfx950__)
#        define FQ_HAS_LDS_DMA 1
#    endif

// LDS destination: lane L writes to M0 + L * size. M0 is scalar, so `shared` is taken from
// the first active lane and must be wave-uniform or exactly lane-contiguous.

// 16 B per lane, 16-byte aligned, no bounds check. Pass `base + 2 * lane` doubles as
// `shared`.
__device__ __forceinline__ void stage_dma_16(void* shared, const void* global)
{
#    if defined(FQ_HAS_LDS_DMA)
    __builtin_amdgcn_global_load_lds(
        const_cast<void*>(global), shared, /*size*/ 16, /*offset*/ 0, /*aux*/ 0);
#    else
    *static_cast<double2*>(shared) = *static_cast<const double2*>(global);
#    endif
}

// Bounds-checked 16 B per lane, the analogue of cp.async's src-size = 0. `shared` is the
// wave-uniform LDS base (lane L lands at shared + 16 * L). Lane L reads 16 bytes at
// `base + voffset` inside a window of `num_record_bytes` (32-bit, so under 4 GiB).
// Words at or past the window end are zero-filled; voffset = 0x7fffffff forces a lane
// fully out of range. Lanes skipped by divergence leave their LDS slot untouched.
// The fallback is synchronous and 8-byte granular.
__device__ __forceinline__ void stage_dma_16_masked(void* shared,
                                                    const void* base,
                                                    const int num_record_bytes,
                                                    const int voffset)
{
#    if defined(FQ_HAS_LDS_DMA)
    const auto rsrc = __builtin_amdgcn_make_buffer_rsrc(
        const_cast<void*>(base), /*stride*/ 0, num_record_bytes, /*word3 gfx9*/ 0x00020000);
    __builtin_amdgcn_raw_ptr_buffer_load_lds(rsrc, shared, /*size*/ 16, voffset, 0, 0, 0);
#    else
    const int lane = threadIdx.x & (warpSize - 1);
    double* dst = static_cast<double*>(shared) + 2 * lane;
    const char* src = static_cast<const char*>(base);
    for(int i = 0; i < 2; ++i)
    {
        const long long off = static_cast<long long>(voffset) + 8 * i;
        dst[i] = (voffset >= 0 && off + 8 <= num_record_bytes)
                     ? *reinterpret_cast<const double*>(src + off)
                     : 0.0;
    }
#    endif
}

// Wait until at most N stage_dma issues remain outstanding. No-op where DMA is a
// synchronous fallback (the copies already completed).
template <int N>
__device__ __forceinline__ void stage_dma_wait()
{
#    if defined(FQ_HAS_LDS_DMA)
    static_assert(N >= 0 && N <= 63, "vmcnt field is 6 bits on gfx9");
    // Let the assembler encode the vmcnt field (split across bits on gfx9); a hand-built
    // immediate would truncate N > 15. Verified to emit `s_waitcnt vmcnt(N)` with no
    // extra vmcnt(0) between batched DMA issues (bench/lds_dma_probe).
    asm volatile("s_waitcnt vmcnt(%0)" ::"n"(N) : "memory");
#    endif
}

// Block barrier for DMA pipelines: waits for LDS only, so later DMA stay in flight.
// __syncthreads() would also drain vmcnt. Without LDS DMA it is __syncthreads().
__device__ __forceinline__ void block_sync_lds()
{
#    if defined(FQ_HAS_LDS_DMA)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#    else
    __syncthreads();
#    endif
}

} // namespace fq::device

#endif // FQ_DEVICE_COMPILER
