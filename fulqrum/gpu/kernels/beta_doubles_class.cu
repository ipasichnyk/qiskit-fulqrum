/**
 * This code is a part of Fulqrum.
 *
 * (C) Copyright IBM 2026.
 *
 * This code is licensed under the Apache License, Version 2.0. You may
 * obtain a copy of this license in the LICENSE.txt file in the root directory
 * of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
 *
 * Any modifications or derivative works of this code must retain this
 * copyright notice, and modified files need to carry a notice indicating
 * that they have been altered from the originals.
 */
#include <cstdint>

#include "device/mma.hpp"
#include "device/platform.hpp"
#include "device/ptx.cuh"
#include "device/stage.hpp"
#include "device/warp.cuh"
#include "launch.hpp"
#include "launch_grid.hpp"

namespace
{

constexpr int kAlphas = 64;
// The HIP kernel double-buffers (global->LDS DMA pipeline, see below); a 3-stage HIP
// variant was measured slower (LDS 50.7 KB drops occupancy from 4 to 3 blocks/CU). The
// CUDA path keeps its 3-stage cp.async pipeline. kStages sizes the shared-memory arena.
#if defined(FQ_PLATFORM_HIP)
constexpr int kStages = 2;
#else
constexpr int kStages = 3;
#endif
constexpr int kChunk = 16;
constexpr int kPitch = kAlphas + 4;
constexpr int kBlockDoubles = kChunk / 4 * 8 * 32;
constexpr int kStageDoubles = kBlockDoubles + kChunk * kPitch;
constexpr int kSharedBytes = kStages * kStageDoubles * 8;

#if defined(FQ_HAS_PTX_MMA) || defined(FQ_PLATFORM_HIP)
#    define FQ_CLASS_KERNELS 1
#endif

#if defined(FQ_HAS_PTX_MMA)
template <bool FALLBACK>
__global__ void __launch_bounds__(256, 4)
    beta_doubles_class_kernel(const FqTileGeometry geometry,
                              const FqVectors vectors,
                              const FqBetaDoubleClassTables tables)
{
    if((__ldg(tables.nonfinite) != 0) != FALLBACK)
    {
        return;
    }
    extern __shared__ __align__(128) double stage_memory[];
    const int n_a = geometry.a_stop - geometry.a_start;
    const std::int64_t id =
        (std::int64_t(blockIdx.z) * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    const std::int64_t per_super = std::int64_t(tables.num_tiles) * tables.alpha_group;
    const std::int64_t super = id / per_super;
    const int tile = int((id - super * per_super) / tables.alpha_group);
    const int column0 = int((super * tables.alpha_group + id % tables.alpha_group) * kAlphas);
    if(column0 >= n_a)
    {
        return;
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wm = warp & 3, wn = warp >> 2;
    const int g = lane >> 2, tl = lane & 3;
    const int4 info = __ldg(reinterpret_cast<const int4*>(tables.tile_info) + tile);
    const int first_row = info.x, rows = info.y, first_column = info.z, columns = info.w;
    const std::int64_t block_offset = __ldg(tables.block_offsets + tile);
    const int chunks = (columns + kChunk - 1) / kChunk;
    const bool active = wm * 16 < rows;
    constexpr int kSub = kAlphas / 2 / 8;
    double acc[2][kSub][2];
#pragma unroll
    for(int i = 0; i < 2; ++i)
#pragma unroll
        for(int j = 0; j < kSub; ++j)
            acc[i][j][0] = acc[i][j][1] = 0.0;

    const int kk = threadIdx.x >> 4, c16 = threadIdx.x & 15;
    const auto stage = [&](const int chunk, const int buffer) {
        double* sa = stage_memory + buffer * kStageDoubles;
        double* sx = sa + kBlockDoubles;
        const double* ga = tables.blocks + block_offset + std::int64_t(chunk) * kBlockDoubles;
        for(int i = threadIdx.x; i < kBlockDoubles / 2; i += 256)
        {
            fq::device::copy_async_16(sa + 2 * i, ga + 2 * i);
        }
        const int k = chunk * kChunk + kk;
        const int slot =
            k < columns
                ? __ldg(vectors.beta_src_slot + __ldg(tables.col_members + first_column + k))
                : -1;
        const double* row = vectors.src_in +
                            (slot >= 0 ? std::int64_t(slot) * geometry.n_alpha_src_compact : 0) +
                            geometry.a_start + column0;
#pragma unroll
        for(int j = 0; j < kAlphas / 16; ++j)
        {
            const int c = c16 + 16 * j;
            const bool valid = slot >= 0 && column0 + c < n_a;
            fq::device::copy_async_8(sx + kk * kPitch + c, valid ? row + c : vectors.src_in, valid);
        }
        fq::device::copy_async_commit();
    };
#pragma unroll
    for(int s = 0; s < kStages - 1; ++s)
    {
        if(s < chunks)
        {
            stage(s, s);
        }
        else
        {
            fq::device::copy_async_commit();
        }
    }
    for(int chunk = 0; chunk < chunks; ++chunk)
    {
        fq::device::copy_async_wait<kStages - 2>();

        bool not_finite = false;
        if(FALLBACK)
        {
            const double* sx = stage_memory + (chunk % kStages) * kStageDoubles + kBlockDoubles;
#pragma unroll
            for(int j = 0; j < kAlphas / 16; ++j)
            {
                not_finite = not_finite || !isfinite(sx[kk * kPitch + c16 + 16 * j]);
            }
            not_finite = __syncthreads_or(not_finite) != 0;
        }
        else
        {
            __syncthreads();
        }
        const int next = chunk + kStages - 1;
        if(next < chunks)
        {
            stage(next, next % kStages);
        }
        else
        {
            fq::device::copy_async_commit();
        }
        if(!active)
        {
            continue;
        }
        const double* sa = stage_memory + (chunk % kStages) * kStageDoubles;
        const double* sx = sa + kBlockDoubles;
        if(!FALLBACK || !not_finite)
        {
#pragma unroll
            for(int ks = 0; ks < kChunk / 4; ++ks)
            {
                const double a0 = sa[(ks * 8 + 2 * wm) * 32 + lane];
                const double a1 = sa[(ks * 8 + 2 * wm + 1) * 32 + lane];
                const double* bx = sx + (ks * 4 + tl) * kPitch + wn * (kAlphas / 2) + g;
#pragma unroll
                for(int j = 0; j < kSub; ++j)
                {
                    const double b = bx[8 * j];
                    fq::device::dmma_m8n8k4(acc[0][j][0], acc[0][j][1], a0, b);
                    fq::device::dmma_m8n8k4(acc[1][j][0], acc[1][j][1], a1, b);
                }
            }
            continue;
        }

#pragma unroll
        for(int i = 0; i < 2; ++i)
        {
            const int sub = 2 * wm + i;
            for(int k = 0; k < kChunk; ++k)
            {
                const double a = sa[((k >> 2) * 8 + sub) * 32 + 4 * g + (k & 3)];
                if(a == 0.0)
                {
                    continue;
                }
#pragma unroll
                for(int j = 0; j < kSub; ++j)
                {
                    const int c = wn * (kAlphas / 2) + 8 * j + 2 * tl;
                    acc[i][j][0] = fma(a, sx[k * kPitch + c], acc[i][j][0]);
                    acc[i][j][1] = fma(a, sx[k * kPitch + c + 1], acc[i][j][1]);
                }
            }
        }
    }
    if(!active)
    {
        return;
    }
#pragma unroll
    for(int i = 0; i < 2; ++i)
    {
        const int r = wm * 16 + i * 8 + g;
        if(r >= rows)
        {
            continue;
        }
        const int b = __ldg(tables.row_members + first_row + r);
        if(b < geometry.b_start || b >= geometry.b_stop)
        {
            continue;
        }
        double* out_row = vectors.out_local + std::int64_t(b - geometry.b_start) * n_a;
#pragma unroll
        for(int j = 0; j < kSub; ++j)
        {
            const int c = column0 + wn * (kAlphas / 2) + 8 * j + 2 * tl;
            if(c < n_a)
            {
                atomicAdd(out_row + c, acc[i][j][0]);
            }
            if(c + 1 < n_a)
            {
                atomicAdd(out_row + c + 1, acc[i][j][1]);
            }
        }
    }
}
#endif

#if defined(FQ_PLATFORM_HIP)
// 256 threads are four wavefronts; wave w owns output rows 16 * w ... 16 * w + 15 and all 64 alphas.
template <bool FALLBACK>
__global__ void __launch_bounds__(256, 4)
    beta_doubles_class_kernel(const FqTileGeometry geometry,
                              const FqVectors vectors,
                              const FqBetaDoubleClassTables tables)
{
    namespace mma = fq::device::mma;
    if((__ldg(tables.nonfinite) != 0) != FALLBACK)
    {
        return;
    }
    extern __shared__ __align__(128) double stage_memory[];
    const int n_a = geometry.a_stop - geometry.a_start;
    const std::int64_t id =
        (std::int64_t(blockIdx.z) * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
    const std::int64_t per_super = std::int64_t(tables.num_tiles) * tables.alpha_group;
    const std::int64_t super = id / per_super;
    const int tile = int((id - super * per_super) / tables.alpha_group);
    const int column0 = int((super * tables.alpha_group + id % tables.alpha_group) * kAlphas);
    if(column0 >= n_a)
    {
        return;
    }
    const int wave = threadIdx.x / mma::kLanes, lane = threadIdx.x % mma::kLanes;
    const int4 info = __ldg(reinterpret_cast<const int4*>(tables.tile_info) + tile);
    const int first_row = info.x, rows = info.y, first_column = info.z, columns = info.w;
    const std::int64_t block_offset = __ldg(tables.block_offsets + tile);
    const int chunks = (columns + kChunk - 1) / kChunk;
    const bool active = wave * mma::kM < rows;
    constexpr int kTiles = kAlphas / mma::kN;
    double acc[kTiles][mma::kAcc];
#pragma unroll
    for(int t = 0; t < kTiles; ++t)
#pragma unroll
        for(int r = 0; r < mma::kAcc; ++r)
            acc[t][r] = 0.0;

    const int kk = threadIdx.x >> 4, c16 = threadIdx.x & 15;

    // Asynchronous global->LDS DMA pipeline for MI355X (gfx950): each chunk goes straight
    // into LDS with no register round trip. The A block is two stage_dma_16 per wave
    // (already lane-contiguous 16 B). Each sx row is one bounds-checked
    // stage_dma_16_masked, whose buffer-descriptor range check zero-fills like cp.async's
    // src-size = 0. The LDS base of a DMA is a wave-uniform scalar (M0) and the lane
    // stride is implicit, so each wave owns four whole sx rows: 32 active lanes x 16 B =
    // one 64-double row, descriptor base = that row's pointer (so no 4 GiB window problem,
    // kPitch stays 68). Per wave per chunk that is exactly 6 vmcnt-tracked instructions,
    // and no other vector load may sit between a DMA issue and its wait.
    constexpr int kaRegs = kBlockDoubles / 2 / 256; // 16 B A copies per thread
    constexpr int kRowsPerWave = kChunk / 4;        // 4 waves
    static_assert(kRowsPerWave * 4 == kChunk, "four waves own the sx rows of a chunk");
    const int wave_u = __builtin_amdgcn_readfirstlane(wave);
    const std::int64_t src_stride = geometry.n_alpha_src_compact;
    const int span = n_a - column0 < kAlphas ? n_a - column0 : kAlphas; // column0 < n_a
    // Slot lookups are dependent global loads (col_members -> beta_src_slot), i.e. vector
    // memory ops that share vmcnt with the DMA. ISA inspection showed the compiler does
    // not make them scalar and drains vmcnt(0) after each one, so they are issued as a
    // separate step while the previous chunk's DMA is already being drained anyway, and
    // never between a DMA issue and its wait.
    struct Slots
    {
        int v[kRowsPerWave];
    };
    const auto lookup = [&](const int chunk) {
        // Lanes 0..3 fetch the wave's four rows in one pair of dependent loads (two
        // latencies per chunk instead of eight); the slots are then broadcast.
        const int k = chunk * kChunk + wave_u * kRowsPerWave + (lane & (kRowsPerWave - 1));
        const int slot_lane =
            k < columns
                ? __ldg(vectors.beta_src_slot + __ldg(tables.col_members + first_column + k))
                : -1;
        Slots sl;
#pragma unroll
        for(int r = 0; r < kRowsPerWave; ++r)
        {
            sl.v[r] = __builtin_amdgcn_readlane(slot_lane, r);
        }
        return sl;
    };
    const auto stage_issue = [&](const int chunk, const int buffer, const Slots& sl) {
        double* sa = stage_memory + buffer * kStageDoubles;
        double* sx = sa + kBlockDoubles;
        const double* ga = tables.blocks + block_offset + std::int64_t(chunk) * kBlockDoubles;
#pragma unroll
        for(int t = 0; t < kaRegs; ++t)
        {
            const int i = 2 * (threadIdx.x + t * 256);
            fq::device::stage_dma_16(sa + i, ga + i);
        }
#pragma unroll
        for(int r = 0; r < kRowsPerWave; ++r)
        {
            const int krow = wave_u * kRowsPerWave + r;
            const int slot = sl.v[r];
            const double* row = vectors.src_in + (slot >= 0 ? std::int64_t(slot) * src_stride : 0) +
                                geometry.a_start + column0;
            if(lane < 32)
            {
                fq::device::stage_dma_16_masked(
                    sx + krow * kPitch, row, slot >= 0 ? 8 * span : 0, lane * 16);
            }
        }
    };
    // The tile blocks hold A in a lane-contiguous layout: within a 256-double CHUNK/4
    // block, A[r][k] is at (r / 16) * 64 + (k % 4) * 16 + r % 16, so the 16 lanes of an
    // MFMA A operand (fixed a_k, a_row = lane & 15) read 16 contiguous doubles with no
    // LDS bank conflicts. doubles_classes.py packs the blocks to match.
    const auto a_at = [](const double* sa, const int r, const int k) {
        return sa[(k >> 2) * 256 + (r >> 4) * 64 + (k & 3) * 16 + (r & 15)];
    };
    if(0 < chunks)
    {
        stage_issue(0, 0, lookup(0));
    }
    for(int chunk = 0; chunk < chunks; ++chunk)
    {
        // Look up the next chunk's slots while this chunk's DMA is still landing, drain
        // the DMA, then the barrier makes every wave's rows visible and proves the other
        // buffer is free to refill. The DMA issues are the last vector-memory ops before
        // the compute, which has none.
        Slots next_slots{};
        if(chunk + 1 < chunks)
        {
            next_slots = lookup(chunk + 1);
        }
        fq::device::stage_dma_wait<0>();
        __syncthreads();
        if(chunk + 1 < chunks)
        {
            stage_issue(chunk + 1, (chunk + 1) % kStages, next_slots);
        }
        const double* sa = stage_memory + (chunk % kStages) * kStageDoubles;
        const double* sx = sa + kBlockDoubles;
        bool not_finite = false;
        if(FALLBACK)
        {
#pragma unroll
            for(int j = 0; j < kAlphas / 16; ++j)
            {
                not_finite = not_finite || !isfinite(sx[kk * kPitch + c16 + 16 * j]);
            }
            not_finite = __syncthreads_or(not_finite) != 0;
        }
        if(!active)
        {
            continue;
        }
        if(!FALLBACK || !not_finite)
        {
#pragma unroll
            for(int ks = 0; ks < kChunk / mma::kK; ++ks)
            {
                const double a = a_at(sa, wave * mma::kM + mma::a_row(lane), ks * mma::kK + mma::a_k(lane));
                const double* bx = sx + (ks * mma::kK + mma::b_k(lane)) * kPitch + mma::b_col(lane);
#pragma unroll
                for(int t = 0; t < kTiles; ++t)
                {
                    mma::step(acc[t], a, bx[t * mma::kN]);
                }
            }
            continue;
        }

        // A non-finite source value: skip zero entries of A so that they cannot turn it into NaN.
#pragma unroll
        for(int t = 0; t < kTiles; ++t)
        {
#pragma unroll
            for(int r = 0; r < mma::kAcc; ++r)
            {
                const int row = wave * mma::kM + mma::c_row(lane, r);
                const int col = t * mma::kN + mma::c_col(lane, r);
                for(int k = 0; k < kChunk; ++k)
                {
                    const double a = a_at(sa, row, k);
                    if(a != 0.0)
                    {
                        acc[t][r] = fma(a, sx[k * kPitch + col], acc[t][r]);
                    }
                }
            }
        }
    }
    if(!active)
    {
        return;
    }
#pragma unroll
    for(int t = 0; t < kTiles; ++t)
    {
#pragma unroll
        for(int r = 0; r < mma::kAcc; ++r)
        {
            const int row = wave * mma::kM + mma::c_row(lane, r);
            const int c = column0 + t * mma::kN + mma::c_col(lane, r);
            if(row >= rows || c >= n_a)
            {
                continue;
            }
            const int b = __ldg(tables.row_members + first_row + row);
            if(b < geometry.b_start || b >= geometry.b_stop)
            {
                continue;
            }
            atomicAdd(vectors.out_local + std::int64_t(b - geometry.b_start) * n_a + c, acc[t][r]);
        }
    }
}
#endif

__global__ void __launch_bounds__(256)
    nonfinite_kernel(const FqTileGeometry geometry, const double* src_in, int* flag)
{
    const std::int64_t n_a = geometry.a_stop - geometry.a_start;
    const std::int64_t total = n_a * geometry.n_b_src;
    const std::int64_t step = std::int64_t(gridDim.x) * blockDim.x;
    bool found = false;
    for(std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total && !found;
        i += step)
    {
        const std::int64_t row = i / n_a;
        found = !isfinite(
            src_in[row * geometry.n_alpha_src_compact + geometry.a_start + (i - row * n_a)]);
    }
    if(fq::device::warp_any(found) && (threadIdx.x & 31) == 0)
    {
        *flag = 1;
    }
}

template <bool ADD>
__global__ void __launch_bounds__(256) transpose_kernel(const double* __restrict__ src,
                                                        double* __restrict__ dst,
                                                        const int rows,
                                                        const int cols,
                                                        const std::int64_t ld_src,
                                                        const std::int64_t ld_dst)
{
    __shared__ double tile[32][33];
    const int c0 = blockIdx.x * 32, r0 = blockIdx.y * 32;
#pragma unroll
    for(int i = 0; i < 32; i += 8)
    {
        const int r = r0 + threadIdx.y + i, c = c0 + threadIdx.x;
        tile[threadIdx.y + i][threadIdx.x] = (r < rows && c < cols) ? src[r * ld_src + c] : 0.0;
    }
    __syncthreads();
#pragma unroll
    for(int i = 0; i < 32; i += 8)
    {
        const int c = c0 + threadIdx.y + i, r = r0 + threadIdx.x;
        if(r < rows && c < cols)
        {
            double* d = dst + c * ld_dst + r;
            const double v = tile[threadIdx.x][threadIdx.y + i];
            *d = ADD ? *d + v : v;
        }
    }
}

template <bool ADD>
cudaError_t transpose(const double* src,
                      double* dst,
                      const int rows,
                      const int cols,
                      const std::int64_t ld_src,
                      const std::int64_t ld_dst,
                      const cudaStream_t stream)
{
    if(rows <= 0 || cols <= 0)
    {
        return cudaSuccess;
    }
    if((cols + 31) / 32 > 2147483647LL || (rows + 31) / 32 > 65535)
    {
        return cudaErrorInvalidValue;
    }
    transpose_kernel<ADD><<<dim3((cols + 31) / 32, (rows + 31) / 32), dim3(32, 8), 0, stream>>>(
        src, dst, rows, cols, ld_src, ld_dst);
    return cudaGetLastError();
}

#if defined(FQ_CLASS_KERNELS)
int launch_class(const FqTileGeometry& geometry,
                 const FqVectors& vectors,
                 const FqBetaDoubleClassTables& tables,
                 const cudaStream_t s)
{
    if(fq::launch::empty_tile(geometry) || tables.num_tiles <= 0)
    {
        return int(cudaSuccess);
    }
    if(tables.alpha_group < 1 || tables.nonfinite == nullptr)
    {
        return int(cudaErrorInvalidValue);
    }
    for(const auto kernel : {beta_doubles_class_kernel<false>, beta_doubles_class_kernel<true>})
    {
        const cudaError_t attribute =
            cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes);
        if(attribute != cudaSuccess)
        {
            return int(attribute);
        }
    }
    const cudaError_t zeroed = cudaMemsetAsync(tables.nonfinite, 0, sizeof(int), s);
    if(zeroed != cudaSuccess)
    {
        return int(zeroed);
    }
    nonfinite_kernel<<<1024, 256, 0, s>>>(geometry, vectors.src_in, tables.nonfinite);
    const long long n_a = geometry.a_stop - geometry.a_start;
    const long long per_super = static_cast<long long>(tables.alpha_group) * kAlphas;
    const long long supers = (n_a + per_super - 1) / per_super;
    const dim3 grid = fq::launch::linear_grid(supers * tables.num_tiles * tables.alpha_group);
    beta_doubles_class_kernel<false><<<grid, 256, kSharedBytes, s>>>(geometry, vectors, tables);
    beta_doubles_class_kernel<true><<<grid, 256, kSharedBytes, s>>>(geometry, vectors, tables);
    return int(cudaGetLastError());
}
#endif

} // namespace

extern "C"
{

    int fq_launch_beta_doubles_class(const FqTileGeometry* geometry,
                                     const FqVectors* vectors,
                                     const FqBetaDoubleClassTables* tables,
                                     void* stream)
    {
#if defined(FQ_CLASS_KERNELS)
        return launch_class(*geometry, *vectors, *tables, static_cast<cudaStream_t>(stream));
#else
        (void)geometry;
        (void)vectors;
        (void)tables;
        (void)stream;
        return int(cudaErrorInvalidValue);
#endif
    }

    int fq_launch_alpha_doubles_class(const FqTileGeometry* geometry,
                                      const FqVectors* vectors,
                                      const FqAlphaDoubleClassTables* tables,
                                      void* stream)
    {
#if !defined(FQ_CLASS_KERNELS)
        (void)geometry;
        (void)vectors;
        (void)tables;
        (void)stream;
        return int(cudaErrorInvalidValue);
#else
        if(fq::launch::empty_tile(*geometry) || tables->classes.num_tiles <= 0)
        {
            return int(cudaSuccess);
        }

        if(tables->slab < 1 || tables->xt == nullptr || tables->yt == nullptr ||
           (tables->leftover.row_offsets != nullptr && tables->slab_identity == nullptr) ||
           geometry->a_start != 0 || geometry->a_stop != geometry->n_a_bra ||
           geometry->n_b_src != geometry->n_b_bra)
        {
            return int(cudaErrorInvalidValue);
        }
        const cudaStream_t s = static_cast<cudaStream_t>(stream);
        const int n_a = geometry->a_stop - geometry->a_start;
        const int n_src_alpha = tables->n_alpha_src;
        const std::int64_t stride = geometry->n_alpha_src_compact;
        for(int b0 = geometry->b_start; b0 < geometry->b_stop; b0 += tables->slab)
        {
            const int rows =
                geometry->b_stop - b0 < tables->slab ? geometry->b_stop - b0 : tables->slab;

            cudaError_t status = transpose<false>(vectors->src_in + std::int64_t(b0) * stride,
                                                  tables->xt,
                                                  rows,
                                                  n_src_alpha,
                                                  stride,
                                                  rows,
                                                  s);
            if(status == cudaSuccess)
            {
                status =
                    cudaMemsetAsync(tables->yt, 0, sizeof(double) * std::size_t(n_a) * rows, s);
            }
            if(status != cudaSuccess)
            {
                return int(status);
            }
            FqTileGeometry slab = *geometry;
            slab.a_start = 0;
            slab.a_stop = rows;
            slab.b_start = 0;
            slab.b_stop = n_a;
            slab.n_b_src = n_src_alpha;
            slab.n_alpha_src_compact = rows;
            FqVectors transposed = *vectors;
            transposed.src_in = tables->xt;
            transposed.out_local = tables->yt;
            transposed.beta_src_slot = vectors->alpha_src_slot;
            const int launched = launch_class(slab, transposed, tables->classes, s);
            if(launched != int(cudaSuccess))
            {
                return launched;
            }
            if(tables->leftover.row_offsets != nullptr)
            {

                FqVectors left = transposed;
                left.alpha_src_slot = tables->slab_identity;
                const int applied = fq_launch_beta_doubles(&slab, &left, &tables->leftover, stream);
                if(applied != int(cudaSuccess))
                {
                    return applied;
                }
            }
            status =
                transpose<true>(tables->yt,
                                vectors->out_local + std::int64_t(b0 - geometry->b_start) * n_a,
                                n_a,
                                rows,
                                rows,
                                n_a,
                                s);
            if(status != cudaSuccess)
            {
                return int(status);
            }
        }
        return int(cudaSuccess);
#endif
    }
}
