#pragma once

#include <cstddef>

// FQ_DEVICE_COMPILER: a CUDA or HIP compiler. FQ_DEVICE_PASS: its device pass.
// FQ_GPU_HIP selects HIP for host-compiled files (set by the build).
#if defined(__HIPCC__) || defined(FQ_GPU_HIP)
#    define FQ_PLATFORM_HIP 1
#    if defined(__HIPCC__)
#        define FQ_DEVICE_COMPILER 1
#        include <hip/hip_runtime.h>
#        if defined(__HIP_DEVICE_COMPILE__)
#            define FQ_DEVICE_PASS 1
#        endif
#    else
#        if !defined(__HIP_PLATFORM_AMD__)
#            define __HIP_PLATFORM_AMD__ 1
#        endif
#        include <hip/hip_runtime_api.h>
#    endif
#elif defined(__CUDACC__)
#    define FQ_PLATFORM_CUDA 1
#    define FQ_DEVICE_COMPILER 1
#    include <cuda_runtime.h>
#    if defined(__CUDA_ARCH__)
#        define FQ_DEVICE_PASS 1
#    endif
#endif

#if defined(FQ_PLATFORM_HIP)
// hipFuncSetAttribute takes const void*, not a typed kernel pointer.
template <typename Kernel>
inline hipError_t fq_hip_func_set_attribute(Kernel kernel, hipFuncAttribute attribute, int value)
{
    return hipFuncSetAttribute(reinterpret_cast<const void*>(kernel), attribute, value);
}

// CUDA runtime names used by the launchers, mapped to HIP.
#    define cudaStream_t hipStream_t
#    define cudaEvent_t hipEvent_t
#    define cudaError_t hipError_t
#    define cudaSuccess hipSuccess
#    define cudaErrorInvalidValue hipErrorInvalidValue
#    define cudaGetLastError hipGetLastError
#    define cudaGetErrorName hipGetErrorName
#    define cudaGetDevice hipGetDevice
#    define cudaMalloc hipMalloc
#    define cudaFree hipFree
#    define cudaMemcpy hipMemcpy
#    define cudaMemcpyAsync hipMemcpyAsync
#    define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#    define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#    define cudaMemset hipMemset
#    define cudaMemsetAsync hipMemsetAsync
#    define cudaEventCreate hipEventCreate
#    define cudaEventDestroy hipEventDestroy
#    define cudaEventRecord hipEventRecord
#    define cudaEventSynchronize hipEventSynchronize
#    define cudaEventElapsedTime hipEventElapsedTime
#    define cudaFuncSetAttribute fq_hip_func_set_attribute
#    define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#    define cudaDeviceGetAttribute hipDeviceGetAttribute
#    define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#    define cudaDevAttrL2CacheSize hipDeviceAttributeL2CacheSize
#    define cudaDevAttrPageableMemoryAccess hipDeviceAttributePageableMemoryAccess
#    define cudaDeviceSynchronize hipDeviceSynchronize
#    define cudaGetErrorString hipGetErrorString
#    define cudaMemcpy2D hipMemcpy2D
#    define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#    define cudaHostRegister hipHostRegister
#    define cudaHostUnregister hipHostUnregister
#    define cudaHostRegisterDefault hipHostRegisterDefault
// HIP has no __grid_constant__.
#    define __grid_constant__
#endif

// PTX matrix-multiply and cp.async paths exist only for NVIDIA.
#if !defined(FQ_PLATFORM_HIP)
#    define FQ_HAS_PTX_MMA 1
#endif

#if defined(FQ_DEVICE_COMPILER)
#    if defined(FQ_PLATFORM_HIP)
#        include <hip/hip_cooperative_groups.h>
#    else
#        include <cooperative_groups.h>
#    endif
#endif

namespace fq::platform
{

// Largest dynamic shared memory per block: 160 KiB on gfx950, 227 KiB on NVIDIA.
#if defined(FQ_PLATFORM_HIP)
inline constexpr std::size_t kMaxSharedBytes = 160 * 1024;
#else
inline constexpr std::size_t kMaxSharedBytes = 227 * 1024;
#endif


#if defined(FQ_DEVICE_COMPILER)

// A logical warp is 32 lanes, also inside a 64-lane AMD wavefront.
__device__ __forceinline__ cooperative_groups::thread_block_tile<32> warp32()
{
    return cooperative_groups::tiled_partition<32>(cooperative_groups::this_thread_block());
}

// HIP rejects the 32-bit masks of the raw intrinsics, so it uses the tile; CUDA keeps them.
template <typename T>
__device__ __forceinline__ T shfl(const T value, const int lane)
{
#    if defined(FQ_PLATFORM_HIP)
    return warp32().shfl(value, lane);
#    else
    return __shfl_sync(0xffffffffu, value, lane);
#    endif
}

template <typename T>
__device__ __forceinline__ T shfl_down(const T value, const unsigned int delta)
{
#    if defined(FQ_PLATFORM_HIP)
    return warp32().shfl_down(value, delta);
#    else
    return __shfl_down_sync(0xffffffffu, value, delta);
#    endif
}

template <typename T>
__device__ __forceinline__ T shfl_xor(const T value, const int mask)
{
#    if defined(FQ_PLATFORM_HIP)
    return warp32().shfl_xor(value, mask);
#    else
    return __shfl_xor_sync(0xffffffffu, value, mask);
#    endif
}

__device__ __forceinline__ void sync_warp()
{
#    if defined(FQ_PLATFORM_HIP)
    warp32().sync();
#    else
    __syncwarp();
#    endif
}

#endif // FQ_DEVICE_COMPILER

} // namespace fq::platform
