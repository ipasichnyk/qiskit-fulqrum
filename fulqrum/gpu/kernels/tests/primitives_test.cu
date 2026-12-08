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

#include "../arms/elements.hpp"
#include "../device/edge_stream.cuh"
#include "../device/mma.hpp"
#include "../device/platform.hpp"
#include "../device/row_block.cuh"
#include "../device/stage.hpp"
#include "../device/tile_index.cuh"
#include "../device/warp.cuh"
#include "../formats/edge_word.hpp"
#include "../formats/key_words.cuh"
#include "../formats/params.hpp"

namespace
{

constexpr int kThreads = 128;

unsigned int blocks_for(const std::int64_t n)
{
    return static_cast<unsigned int>((n + kThreads - 1) / kThreads);
}

__global__ void __launch_bounds__(kThreads) sell_stream_kernel(const std::int64_t* offsets,
                                                               const int* lengths,
                                                               const std::uint64_t* words,
                                                               const int n_rows,
                                                               const int max_length,
                                                               std::uint64_t* out)
{
    const std::int64_t row = fq::device::thread_column();
    if(row >= n_rows)
    {
        return;
    }
    fq::device::EdgeStream<unsigned long long> edges(
        reinterpret_cast<const unsigned long long*>(words),
        fq::device::SellRow::at(offsets, lengths, int(row)));
    for(; edges.valid(); edges.advance())
    {
        out[fq::device::tile_index(row, max_length, edges.k)] = edges.current;
    }
}

__global__ void __launch_bounds__(kThreads) decode_cross_kernel(
    const std::uint64_t* words, const std::int64_t n, int* columns, int* pairs, double* signs)
{
    const std::int64_t i = fq::device::thread_column();
    if(i >= n)
    {
        return;
    }
    columns[i] = fq::edge_word::cross_column(words[i]);
    pairs[i] = fq::edge_word::cross_pair(words[i]);
    signs[i] = fq::edge_word::cross_sign(words[i]);
}

__global__ void __launch_bounds__(kThreads) pair_element_kernel(const double* c0,
                                                                const double* sign,
                                                                const double* factor,
                                                                const std::int64_t n,
                                                                double* element,
                                                                double* fused)
{
    const std::int64_t i = fq::device::thread_column();
    if(i >= n)
    {
        return;
    }
    element[i] = fq::arms::pair_element(c0[i], sign[i], factor[i]);
    fused[i] = fma(sign[i], factor[i], c0[i]);
}

template <int K>
__global__ void __launch_bounds__(kThreads) row_accumulator_kernel(
    const double* elements, const double* x, const int n_edges, const int n_rows, double* out)
{
    const std::int64_t first = fq::device::thread_column() * K;
    fq::device::RowAccumulator<K> rows;
    for(int e = 0; e < n_edges; e++)
    {
#pragma unroll
        for(int k = 0; k < K; k++)
        {
            if(first + k < n_rows)
            {
                rows.add(k, elements[e], x[fq::device::tile_index(first + k, n_edges, e)]);
            }
        }
    }
#pragma unroll
    for(int k = 0; k < K; k++)
    {
        if(first + k < n_rows)
        {
            rows.flush(k, out + first + k);
        }
    }
}

__global__ void __launch_bounds__(kThreads)
    warp_kernel(const int* flags, const int n, int* any, int* lane0)
{
    const std::int64_t i = fq::device::thread_column();
    const int flag = i < n ? flags[i] : 0;
    const bool found = fq::device::warp_any(flag != 0);
    const int first = fq::device::warp_broadcast(flag, 0);
    if(i < n)
    {
        any[i] = found ? 1 : 0;
        lane0[i] = first;
    }
}

__global__ void __launch_bounds__(kThreads) warp_shuffle_kernel(
    const int* values, const int n, int* from_lane, int* down, int* exchanged)
{
    const std::int64_t i = fq::device::thread_column();
    const int value = i < n ? values[i] : 0;
    const int a = fq::device::warp_shfl(value, 5);
    const int b = fq::device::warp_shfl_down(value, 3u);
    const int c = fq::device::warp_shfl_xor(value, 5);
    fq::device::warp_sync();
    if(i < n)
    {
        from_lane[i] = a;
        down[i] = b;
        exchanged[i] = c;
    }
}

template <int W>
__global__ void __launch_bounds__(kThreads) key_words_kernel(const std::uint64_t* words,
                                                             const int* low,
                                                             const int* high,
                                                             const std::int64_t n,
                                                             std::uint64_t* hashes,
                                                             int* counts,
                                                             int* parities,
                                                             int* bits)
{
    const std::int64_t i = fq::device::thread_column();
    if(i >= n)
    {
        return;
    }
    const fq::key_words::Key<W> key = fq::key_words::load_w<W>(words, i);
    hashes[i] = fq::key_words::hash_w<W>(key);
    counts[i] = fq::key_words::popcount_w<W>(key);
    parities[i] = fq::key_words::between_parity_w<W>(key, low[i], high[i]);
    bits[i] = fq::key_words::bit_w<W>(key, low[i]) | (fq::key_words::is_empty_w<W>(key) ? 2 : 0);
}

} // namespace

extern "C"
{

    int fq_test_key_words(const std::uint64_t* words,
                          int num_words,
                          const int* low,
                          const int* high,
                          std::int64_t n,
                          std::uint64_t* hashes,
                          int* counts,
                          int* parities,
                          int* bits)
    {
        if(num_words == 1)
        {
            key_words_kernel<1>
                <<<blocks_for(n), kThreads>>>(words, low, high, n, hashes, counts, parities, bits);
        }
        else if(num_words == 2)
        {
            key_words_kernel<2>
                <<<blocks_for(n), kThreads>>>(words, low, high, n, hashes, counts, parities, bits);
        }
        else
        {
            return int(cudaErrorInvalidValue);
        }
        return int(cudaGetLastError());
    }

    int fq_test_sell_stream(const std::int64_t* offsets,
                            const int* lengths,
                            const std::uint64_t* words,
                            int n_rows,
                            int max_length,
                            std::uint64_t* out)
    {
        sell_stream_kernel<<<blocks_for(n_rows), kThreads>>>(
            offsets, lengths, words, n_rows, max_length, out);
        return int(cudaGetLastError());
    }

    int fq_test_decode_cross(
        const std::uint64_t* words, std::int64_t n, int* columns, int* pairs, double* signs)
    {
        decode_cross_kernel<<<blocks_for(n), kThreads>>>(words, n, columns, pairs, signs);
        return int(cudaGetLastError());
    }

    int fq_test_pair_element(const double* c0,
                             const double* sign,
                             const double* factor,
                             std::int64_t n,
                             double* element,
                             double* fused)
    {
        pair_element_kernel<<<blocks_for(n), kThreads>>>(c0, sign, factor, n, element, fused);
        return int(cudaGetLastError());
    }

    int fq_test_row_accumulator(
        const double* elements, const double* x, int n_edges, int n_rows, double* out)
    {
        row_accumulator_kernel<4>
            <<<blocks_for((n_rows + 3) / 4), kThreads>>>(elements, x, n_edges, n_rows, out);
        return int(cudaGetLastError());
    }

    int fq_test_warp(const int* flags, int n, int* any, int* lane0)
    {
        warp_kernel<<<blocks_for(n), kThreads>>>(flags, n, any, lane0);
        return int(cudaGetLastError());
    }

    int fq_test_warp_shuffle(const int* values, int n, int* from_lane, int* down, int* exchanged)
    {
        warp_shuffle_kernel<<<blocks_for(n), kThreads>>>(values, n, from_lane, down, exchanged);
        return int(cudaGetLastError());
    }

    std::size_t fq_test_tile_geometry_size()
    {
        return sizeof(FqTileGeometry);
    }
}

namespace
{

template <int W>
__global__ void __launch_bounds__(kThreads) key_bits_kernel(const std::uint64_t* words,
                                                            const int* orbital,
                                                            const std::int64_t n,
                                                            int* below,
                                                            int* lowest,
                                                            int* counts,
                                                            int* sums)
{
    const std::int64_t i = fq::device::thread_column();
    if(i >= n)
    {
        return;
    }
    const fq::key_words::Key<W> key = fq::key_words::load_w<W>(words, i);
    below[i] = fq::key_words::below_parity_w<W>(key, orbital[i]);
    int positions[4] = {-1, -1, -1, -1};
    counts[i] = fq::key_words::lowest_bits_w<W>(key, positions, 4);
    for(int k = 0; k < 4; k++)
    {
        lowest[4 * i + k] = positions[k];
    }
    int sum = 0;
    fq::key_words::for_each_bit_w<W>(key, [&](const int bit) { sum += bit + 1; });
    sums[i] = sum;
}

} // namespace

extern "C"
{

    int fq_test_key_bits(const std::uint64_t* words,
                         int num_words,
                         const int* orbital,
                         std::int64_t n,
                         int* below,
                         int* lowest,
                         int* counts,
                         int* sums)
    {
        if(num_words == 1)
        {
            key_bits_kernel<1>
                <<<blocks_for(n), kThreads>>>(words, orbital, n, below, lowest, counts, sums);
        }
        else if(num_words == 2)
        {
            key_bits_kernel<2>
                <<<blocks_for(n), kThreads>>>(words, orbital, n, below, lowest, counts, sums);
        }
        else
        {
            return int(cudaErrorInvalidValue);
        }
        return int(cudaGetLastError());
    }
}

namespace
{

// One wave: d = c + steps * (a @ b) on one kM x kN x kK tile, all row-major.
__global__ void mma_tile_kernel(
    const double* a, const double* b, const double* c, const int steps, double* d)
{
    namespace mma = fq::device::mma;
    const int lane = threadIdx.x;
    const double av = a[mma::a_row(lane) * mma::kK + mma::a_k(lane)];
    const double bv = b[mma::b_k(lane) * mma::kN + mma::b_col(lane)];
    double acc[mma::kAcc];
    for(int r = 0; r < mma::kAcc; ++r)
    {
        acc[r] = c[mma::c_row(lane, r) * mma::kN + mma::c_col(lane, r)];
    }
    for(int s = 0; s < steps; ++s)
    {
        mma::step(acc, av, bv);
    }
    for(int r = 0; r < mma::kAcc; ++r)
    {
        d[mma::c_row(lane, r) * mma::kN + mma::c_col(lane, r)] = acc[r];
    }
}

constexpr int kBlockTile = 64;
constexpr int kBlockDepth = 16;
constexpr int kBlockThreads = 256;

// One block: c (64 x 64) = a (64 x depth) @ b (depth x 64), all row-major, staged
// through shared memory kBlockDepth columns of a and rows of b at a time (plain loads;
// the DMA staging has its own tests).
__global__ void __launch_bounds__(kBlockThreads)
    mma_block_kernel(const double* a, const double* b, const int depth, double* c)
{
    namespace mma = fq::device::mma;
    constexpr int tiles_m = kBlockTile / mma::kM;
    constexpr int per_wave = tiles_m * (kBlockTile / mma::kN) / (kBlockThreads / mma::kLanes);
    __shared__ alignas(16) double sa[kBlockTile * kBlockDepth];
    __shared__ alignas(16) double sb[kBlockDepth * kBlockTile];
    const int wave = threadIdx.x / mma::kLanes;
    const int lane = threadIdx.x % mma::kLanes;
    double acc[per_wave][mma::kAcc] = {};
    for(int k0 = 0; k0 < depth; k0 += kBlockDepth)
    {
        for(int i = threadIdx.x; i < kBlockTile * kBlockDepth; i += kBlockThreads)
        {
            const int k = k0 + i % kBlockDepth;
            sa[i] = k < depth ? a[std::int64_t(i / kBlockDepth) * depth + k] : 0.0;
        }
        for(int i = threadIdx.x; i < kBlockDepth * kBlockTile; i += kBlockThreads)
        {
            const int k = k0 + i / kBlockTile;
            sb[i] = k < depth ? b[std::int64_t(k) * kBlockTile + i % kBlockTile] : 0.0;
        }
        __syncthreads();
#pragma unroll
        for(int t = 0; t < per_wave; ++t)
        {
            const int tile = wave * per_wave + t;
            const int row = (tile % tiles_m) * mma::kM;
            const int col = (tile / tiles_m) * mma::kN;
#pragma unroll
            for(int ks = 0; ks < kBlockDepth; ks += mma::kK)
            {
                mma::step(acc[t],
                          sa[(row + mma::a_row(lane)) * kBlockDepth + ks + mma::a_k(lane)],
                          sb[(ks + mma::b_k(lane)) * kBlockTile + col + mma::b_col(lane)]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for(int t = 0; t < per_wave; ++t)
    {
        const int tile = wave * per_wave + t;
        const int row = (tile % tiles_m) * mma::kM;
        const int col = (tile / tiles_m) * mma::kN;
        for(int r = 0; r < mma::kAcc; ++r)
        {
            c[(row + mma::c_row(lane, r)) * kBlockTile + col + mma::c_col(lane, r)] = acc[t][r];
        }
    }
}

// Exercise the asynchronous global->LDS DMA staging primitives: stage several chunks
// into a double-buffered LDS arena, keeping the next chunk's loads in flight across the
// barrier (stage_dma_wait<1>) so they overlap. On gfx950 this lowers to global_load_lds;
// elsewhere the primitives fall back to synchronous copies, so this kernel is a correct
// copy on every platform (it checks the fallback too). One block, 256 threads; copies
// `chunks` chunks of 256 double2s (512 doubles) each.
__global__ void __launch_bounds__(256)
    stage_dma_kernel(const double* g, int chunks, double* out)
{
    namespace dev = fq::device;
    constexpr int kDoubles = 512; // per chunk (256 double2s)
    __shared__ alignas(16) double s[2][kDoubles];
    const int t = threadIdx.x;
    const auto issue = [&](const int chunk, const int buf) {
        // The LDS pointer is readfirstlane'd into M0; it is right only because
        // s[buf] + 2 * t is exactly lane-contiguous 16 B (see stage.hpp).
        dev::stage_dma_16(s[buf] + 2 * t, g + std::int64_t(chunk) * kDoubles + 2 * t);
    };
    if(chunks > 0)
        issue(0, 0);
    if(chunks > 1)
        issue(1, 1);
    for(int chunk = 0; chunk < chunks; ++chunk)
    {
        // Leave the next chunk's loads (one per lane) outstanding, drain this one.
        if(chunk + 1 < chunks)
            dev::stage_dma_wait<1>();
        else
            dev::stage_dma_wait<0>();
        __syncthreads();
        const double* src = s[chunk % 2];
        double* dst = out + std::int64_t(chunk) * kDoubles;
        dst[2 * t] = src[2 * t];
        dst[2 * t + 1] = src[2 * t + 1];
        __syncthreads();
        const int next = chunk + 2;
        if(next < chunks)
            issue(next, next % 2);
    }
}

// One wave DMA-stages 16 B per lane through stage_dma_16_masked, with every lane
// whose id % 7 == 3 forced fully out of range (voffset 0x7fffffff) and the window cut at
// `valid_bytes`. Lanes in range copy, the rest must zero-fill. The LDS is pre-filled with
// -7.0 so an unwritten slot cannot pass as a zero-fill. `shared` is the wave-uniform base.
__global__ void __launch_bounds__(64)
    stage_dma_masked_kernel(const double* g, int valid_bytes, double* out)
{
    namespace dev = fq::device;
    constexpr int kLanes = fq::device::mma::kLanes;
    __shared__ alignas(16) double s[2 * kLanes];
    const int t = threadIdx.x;
    s[2 * t] = -7.0;
    s[2 * t + 1] = -7.0;
    __syncthreads();
    const int voffset = (t % 7 == 3) ? 0x7fffffff : t * 16;
    dev::stage_dma_16_masked(s, g, valid_bytes, voffset);
    dev::stage_dma_wait<0>();
    __syncthreads();
    out[2 * t] = s[2 * t];
    out[2 * t + 1] = s[2 * t + 1];
}

} // namespace

extern "C"
{

    // M, N, K and lanes of one matrix-multiply step on this platform.
    void fq_test_fp64_mma_shape(int* shape)
    {
        shape[0] = fq::device::mma::kM;
        shape[1] = fq::device::mma::kN;
        shape[2] = fq::device::mma::kK;
        shape[3] = fq::device::mma::kLanes;
    }

    int fq_test_fp64_mma_tile(const double* a, const double* b, const double* c, int steps, double* d)
    {
        mma_tile_kernel<<<1, fq::device::mma::kLanes>>>(a, b, c, steps, d);
        return int(cudaGetLastError());
    }

    int fq_test_fp64_mma_block(const double* a, const double* b, int depth, double* c)
    {
        mma_block_kernel<<<1, kBlockThreads>>>(a, b, depth, c);
        return int(cudaGetLastError());
    }

    int fq_test_stage_dma_masked(const double* g, int valid_bytes, double* out)
    {
        stage_dma_masked_kernel<<<1, fq::device::mma::kLanes>>>(g, valid_bytes, out);
        return int(cudaGetLastError());
    }

    int fq_test_stage_dma(const double* g, int chunks, double* out)
    {
        stage_dma_kernel<<<1, 256>>>(g, chunks, out);
        return int(cudaGetLastError());
    }
}
