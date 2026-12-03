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
#pragma once

#include "platform.hpp"

namespace fq::device
{

__device__ __forceinline__ cooperative_groups::thread_block_tile<32> this_warp()
{
    return fq::platform::warp32();
}

__device__ __forceinline__ bool warp_any(const bool predicate)
{
    return this_warp().any(predicate);
}

template <typename T>
__device__ __forceinline__ T warp_broadcast(const T value, const int lane)
{
    return this_warp().shfl(value, lane);
}

template <typename T>
__device__ __forceinline__ T warp_shfl(const T value, const int lane)
{
    return fq::platform::shfl(value, lane);
}

template <typename T>
__device__ __forceinline__ T warp_shfl_down(const T value, const unsigned int delta)
{
    return fq::platform::shfl_down(value, delta);
}

template <typename T>
__device__ __forceinline__ T warp_shfl_xor(const T value, const int mask)
{
    return fq::platform::shfl_xor(value, mask);
}

__device__ __forceinline__ void warp_sync()
{
    fq::platform::sync_warp();
}

} // namespace fq::device
