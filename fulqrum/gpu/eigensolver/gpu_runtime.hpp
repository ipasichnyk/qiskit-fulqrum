#pragma once

// GPU runtime for the host-compiled eigensolver files: CUDA runtime, or HIP via platform.hpp.
#if defined(FQ_GPU_HIP)
#    include "../kernels/device/platform.hpp"
#else
#    include <cuda_runtime.h>
#endif
