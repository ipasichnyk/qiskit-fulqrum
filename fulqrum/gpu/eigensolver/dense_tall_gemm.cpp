// Replaces hipblasGemmEx's Tensile kernel for PRIMME's Num_gemm_dhd_Sprimme calls
// (patches/primme/fq_tall_gemm.patch) with a one-pass streaming kernel for the shape those
// calls actually have: C(m x n) = alpha*A(m x k)*B(k x n) + beta*C, A/C on device with m up
// to 2^24 or nLocal, B a small host matrix (n,k <= 8). 
//
// B travels as a plain kernel argument instead of a device temporary, which also removes
// the per-call device alloc/H2D-copy/free that Num_gemm_dhd_Sprimme otherwise does.
//
// Built into libdense_gemm.so (gpu_build.py, HIP-only).
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <algorithm>
#include <cstdio>
#include <cstring>

namespace
{

constexpr int kMaxNK = 8;

thread_local char g_last_error[512] = "";

void record_error(const char* call, const char* file, int line, const char* name,
                   const char* text)
{
    if(g_last_error[0] != '\0')
        return;
    snprintf(g_last_error, sizeof(g_last_error), "%s:%d: %s failed: %s (%s)", file, line, call,
              name, text);
}

bool failed(hipError_t status, const char* call, const char* file, int line)
{
    if(status == hipSuccess)
        return false;
    record_error(call, file, line, hipGetErrorName(status), hipGetErrorString(status));
    return true;
}

bool failed(hipblasStatus_t status, const char* call, const char* file, int line)
{
    if(status == HIPBLAS_STATUS_SUCCESS)
        return false;
    record_error(call, file, line, hipblasStatusToString(status), hipblasStatusToString(status));
    return true;
}

// B held by value: HIP kernel arguments go through constant memory, read uniformly by every
// thread, so no shared-memory staging is needed.
struct TallGemmB
{
    double v[kMaxNK * kMaxNK];
};

typedef double dvec2 __attribute__((ext_vector_type(2)));

template <int N, int K, bool kVec2>
__global__ __launch_bounds__(256) void tall_gemm_dhd_kernel(long long m, double alpha,
                                                              const double* __restrict__ A,
                                                              long long lda, TallGemmB B,
                                                              int ldb, double beta,
                                                              double* __restrict__ C,
                                                              long long ldc)
{
    const long long stride = (long long)gridDim.x * blockDim.x;
    if constexpr(kVec2)
    {
        const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        for(long long r2 = tid; 2 * r2 < m; r2 += stride)
        {
            dvec2 acc[N];
#pragma unroll
            for(int j = 0; j < N; j++)
                acc[j] = dvec2{0.0, 0.0};
            long long row = 2 * r2;
#pragma unroll
            for(int kk = 0; kk < K; kk++)
            {
                dvec2 a = __builtin_nontemporal_load(
                    reinterpret_cast<const dvec2*>(A + kk * lda + row));
#pragma unroll
                for(int j = 0; j < N; j++)
                    acc[j] += a * B.v[kk + ldb * j];
            }
#pragma unroll
            for(int j = 0; j < N; j++)
            {
                dvec2* dst = reinterpret_cast<dvec2*>(C + j * ldc + row);
                if(beta == 0.0)
                    __builtin_nontemporal_store(alpha * acc[j], dst);
                else
                {
                    dvec2 old = __builtin_nontemporal_load(dst);
                    __builtin_nontemporal_store(alpha * acc[j] + beta * old, dst);
                }
            }
        }
    }
    else
    {
        const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        for(long long row = tid; row < m; row += stride)
        {
            double acc[N];
#pragma unroll
            for(int j = 0; j < N; j++)
                acc[j] = 0.0;
#pragma unroll
            for(int kk = 0; kk < K; kk++)
            {
                double a = __builtin_nontemporal_load(A + kk * lda + row);
#pragma unroll
                for(int j = 0; j < N; j++)
                    acc[j] += a * B.v[kk + ldb * j];
            }
#pragma unroll
            for(int j = 0; j < N; j++)
            {
                double* dst = C + j * ldc + row;
                double c = alpha * acc[j] + (beta == 0.0 ? 0.0 : beta * *dst);
                __builtin_nontemporal_store(c, dst);
            }
        }
    }
}

// Generic (non-templated-on-N/K) fallback for n,k combinations outside the tried set.
__global__ __launch_bounds__(256) void tall_gemm_dhd_kernel_generic(
    long long m, int n, int k, double alpha, const double* __restrict__ A, long long lda,
    TallGemmB B, int ldb, double beta, double* __restrict__ C, long long ldc)
{
    double acc[kMaxNK];
    const long long stride = (long long)gridDim.x * blockDim.x;
    for(long long row = (long long)blockIdx.x * blockDim.x + threadIdx.x; row < m; row += stride)
    {
        for(int j = 0; j < n; j++)
            acc[j] = 0.0;
        for(int kk = 0; kk < k; kk++)
        {
            double a = A[(long long)kk * lda + row];
            for(int j = 0; j < n; j++)
                acc[j] += a * B.v[kk + ldb * j];
        }
        for(int j = 0; j < n; j++)
        {
            double* dst = C + (long long)j * ldc + row;
            *dst = alpha * acc[j] + (beta == 0.0 ? 0.0 : beta * (*dst));
        }
    }
}

bool aligned16(const void* p)
{
    return (reinterpret_cast<uintptr_t>(p) & 0xF) == 0;
}

template <int N, int K>
bool launch_nk(int n, int k, int grid, int block, long long m, double alpha, const double* A,
               long long lda, const TallGemmB& B, int ldb, double beta, double* C, long long ldc,
               hipStream_t stream)
{
    if(n != N || k != K)
        return false;
    bool vec2 = (m % 2 == 0) && (lda % 2 == 0) && (ldc % 2 == 0) && aligned16(A) && aligned16(C);
    if(vec2)
        tall_gemm_dhd_kernel<N, K, true>
            <<<grid, block, 0, stream>>>(m, alpha, A, lda, B, ldb, beta, C, ldc);
    else
        tall_gemm_dhd_kernel<N, K, false>
            <<<grid, block, 0, stream>>>(m, alpha, A, lda, B, ldb, beta, C, ldc);
    return true;
}

void dispatch(int n, int k, int grid, int block, long long m, double alpha, const double* A,
              long long lda, const TallGemmB& B, int ldb, double beta, double* C, long long ldc,
              hipStream_t stream)
{
#define TRY(nn, kk)                                                                               \
    if(launch_nk<nn, kk>(n, k, grid, block, m, alpha, A, lda, B, ldb, beta, C, ldc, stream))      \
        return;
    TRY(1, 1) TRY(1, 2) TRY(1, 4) TRY(1, 8)
    TRY(2, 2) TRY(2, 4) TRY(2, 8)
    TRY(4, 2) TRY(4, 4) TRY(4, 8)
    TRY(8, 2) TRY(8, 4) TRY(8, 8)
#undef TRY
    tall_gemm_dhd_kernel_generic<<<grid, block, 0, stream>>>(m, n, k, alpha, A, lda, B, ldb, beta,
                                                               C, ldc);
}

int cus_for_device(int device)
{
    static int cache[64];
    static bool have[64] = {};
    if(device < 0 || device >= 64)
    {
        hipDeviceProp_t prop;
        if(hipGetDeviceProperties(&prop, device) != hipSuccess)
            return 256;
        return prop.multiProcessorCount;
    }
    if(!have[device])
    {
        hipDeviceProp_t prop;
        cache[device] = (hipGetDeviceProperties(&prop, device) == hipSuccess)
                            ? prop.multiProcessorCount
                            : 256;
        have[device] = true;
    }
    return cache[device];
}

} // namespace

extern "C" const char* fq_primme_tall_gemm_last_error()
{
    return g_last_error;
}

// Called from Num_gemm_dhd_Sprimme (patches/primme/fq_tall_gemm.patch). Returns 0 on
// success, > 0 if this shape/op isn't handled (caller falls through), < 0 on a HIP/hipBLAS
// error (caller aborts via CHKERR; message in fq_primme_tall_gemm_last_error()).
extern "C" int fq_primme_gemm_dhd_tall_f64(void* gpu_handle, const char* transa,
                                            const char* transb, int m, int n, int k,
                                            double alpha, const double* a, int lda,
                                            const double* b, int ldb, double beta, double* c,
                                            int ldc)
{
    if(!transa || !transb || (transa[0] != 'N' && transa[0] != 'n') ||
       (transb[0] != 'N' && transb[0] != 'n'))
        return 1; // only the "N","N" shape (X = V*h) is implemented
    if(m <= 0 || n <= 0 || k <= 0)
        return 1;
    if(n > kMaxNK || k > kMaxNK)
        return 1; // beyond the tuned/validated set; let Tensile handle it
    if((long long)lda < (long long)m)
        return 1; // A must have at least m rows per column

    TallGemmB Bval;
    memset(&Bval, 0, sizeof(Bval));
    // Store with leading dimension k (dense, no gaps): matches how the kernel indexes
    // B.v[kk + ldb_internal * j] with ldb_internal == k below.
    for(int j = 0; j < n; j++)
        for(int kk = 0; kk < k; kk++)
            Bval.v[kk + k * j] = b[kk + (long long)ldb * j];

    hipblasHandle_t handle = reinterpret_cast<hipblasHandle_t>(gpu_handle);
    hipStream_t stream = 0;
    if(failed(hipblasGetStream(handle, &stream), "hipblasGetStream", __FILE__, __LINE__))
        return -1;

    int device = 0;
    (void)hipGetDevice(&device);
    int cus = cus_for_device(device);
    int block = 256;
    long long rows_per_group = ((long long)m + block - 1) / block;
    int grid = (int)std::min<long long>(4LL * cus, std::max<long long>(1, rows_per_group));

    dispatch(n, k, grid, block, (long long)m, alpha, a, (long long)lda, Bval, k, beta, c,
              (long long)ldc, stream);

    hipError_t launch_err = hipGetLastError();
    if(failed(launch_err, "tall_gemm_dhd_kernel launch", __FILE__, __LINE__))
        return -1;

    return 0;
}

namespace
{

__host__ __device__ inline unsigned long long splitmix64(unsigned long long z)
{
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Counter-based generator: element i depends only on (seed, i), so the fill is
// independent of grid shape. Uniform on (-1, 1), like LAPACK larnv idist=2.
__global__ __launch_bounds__(256) void larnv_uniform_kernel(double* x, long long n,
                                                             unsigned long long seed)
{
    long long stride = (long long)gridDim.x * blockDim.x;
    for(long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
    {
        unsigned long long h = splitmix64(seed ^ splitmix64((unsigned long long)i));
        x[i] = 2.0 * (double)(h >> 11) * (1.0 / 9007199254740992.0) - 1.0;
    }
}

} // namespace

// Called from Num_larnv_Sprimme (patches/primme/fq_gpu_larnv.patch). x is a device
// pointer; iseed is the 4-element host LAPACK seed, advanced in place so a later call
// (or the host fallback) gets a different, valid seed. Returns 0 on success, > 0 if not
// handled (caller falls through to the host path), < 0 on a HIP error.
extern "C" int fq_primme_larnv_f64(void* gpu_handle, double* x, long long n, long long* iseed)
{
    if(!x || !iseed || n <= 0)
        return 1;

    unsigned long long seed = 0x1234567ULL;
    for(int i = 0; i < 4; i++)
        seed = splitmix64(seed ^ (unsigned long long)iseed[i]);

    unsigned long long next = splitmix64(seed);
    for(int i = 0; i < 3; i++)
        iseed[i] = (long long)((next >> (12 * i)) & 4095ULL);
    iseed[3] = (long long)(((next >> 36) & 4095ULL) | 1ULL); // LAPACK needs odd iseed[3]

    hipStream_t stream = 0;
    if(gpu_handle)
    {
        hipblasHandle_t handle = reinterpret_cast<hipblasHandle_t>(gpu_handle);
        if(failed(hipblasGetStream(handle, &stream), "hipblasGetStream", __FILE__, __LINE__))
            return -1;
    }

    int device = 0;
    (void)hipGetDevice(&device);
    int cus = cus_for_device(device);
    int block = 256;
    long long groups = (n + block - 1) / block;
    int grid = (int)std::min<long long>(8LL * cus, std::max<long long>(1, groups));
    larnv_uniform_kernel<<<grid, block, 0, stream>>>(x, n, seed);
    if(failed(hipGetLastError(), "larnv_uniform_kernel launch", __FILE__, __LINE__))
        return -1;
    return 0;
}
