#pragma once

#include "gpu_runtime.hpp"

#if defined(FQ_GPU_HIP)
#    include <hipblas/hipblas.h>

// cuBLAS names used by dense_gpu_offload.cpp, mapped to hipBLAS.
#    define cublasHandle_t hipblasHandle_t
#    define cublasStatus_t hipblasStatus_t
#    define CUBLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS
#    define cublasGetStatusName hipblasStatusToString
#    define cublasGetStatusString hipblasStatusToString
#    define cublasCreate hipblasCreate
#    define cublasDestroy hipblasDestroy
#    define cublasSetPointerMode hipblasSetPointerMode
#    define CUBLAS_POINTER_MODE_HOST HIPBLAS_POINTER_MODE_HOST
#    define cublasDgemm hipblasDgemm
#    define cublasDdot hipblasDdot
#    define cublasDcopy hipblasDcopy
#    define cublasDaxpy hipblasDaxpy
#    define cublasDtrsm hipblasDtrsm
#    define CUBLAS_OP_N HIPBLAS_OP_N
#    define CUBLAS_OP_T HIPBLAS_OP_T
#    define CUBLAS_SIDE_RIGHT HIPBLAS_SIDE_RIGHT
#    define CUBLAS_FILL_MODE_UPPER HIPBLAS_FILL_MODE_UPPER
#    define CUBLAS_DIAG_NON_UNIT HIPBLAS_DIAG_NON_UNIT
#else
#    include <cublas_v2.h>
#endif
