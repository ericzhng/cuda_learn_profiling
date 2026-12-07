/*
 * Copyright 1993-2010 NVIDIA Corporation.  All rights reserved.
 *
 * NVIDIA Corporation and its licensors retain all intellectual property and
 * proprietary rights in and to this software and related documentation.
 * Any use, reproduction, disclosure, or distribution of this software
 * and related documentation without an express license agreement from
 * NVIDIA Corporation is strictly prohibited.
 *
 * Please refer to the applicable NVIDIA end user license agreement (EULA)
 * associated with this source code for terms and conditions that govern
 * your use of this NVIDIA software.
 *
 */


#include "../common/book.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <nvtx3/nvtx3.hpp>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

constexpr int N = 1 << 22;  // ~4.19M elements (~16.78 MB per array)
constexpr int BENCH_ITERS = 100;
constexpr int MAX_BLOCKS = 512;

__global__ void dot( const float *a, const float *b, float *c, int n ) {
    extern __shared__ float cache[];
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    int cacheIndex = threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    float temp = 0.0f;
    while (tid < n) {
        temp += a[tid] * b[tid];
        tid += stride;
    }

    // Store per-thread partial sum in shared memory
    cache[cacheIndex] = temp;

    // Synchronize threads in this block before reduction
    __syncthreads();

    // Parallel reduction in shared memory (blockDim.x must be a power of 2)
    for (int i = blockDim.x / 2; i > 0; i >>= 1) {
        if (cacheIndex < i) {
            cache[cacheIndex] += cache[cacheIndex + i];
        }
        __syncthreads();
    }

    if (cacheIndex == 0) {
        c[blockIdx.x] = cache[0];
    }
}

static size_t dot_shared_mem_bytes( int blockSize ) {
    return static_cast<size_t>(blockSize) * sizeof(float);
}

static void warmup_cuda( void ) {
    nvtx3::scoped_range r("CUDA Warmup");
    // Initialize the CUDA primary context so cold-start overhead is excluded from benchmarks
    HANDLE_ERROR( cudaFree( 0 ) );

    // Warm up the kernel module (cuLibraryLoadData) with a minimal 1-thread launch
    float *d_tmp = nullptr;
    HANDLE_ERROR( cudaMalloc( (void**)&d_tmp, sizeof(float) ) );
    dot<<<1, 1, sizeof(float)>>>( d_tmp, d_tmp, d_tmp, 0 );
    HANDLE_ERROR( cudaGetLastError() );
    HANDLE_ERROR( cudaDeviceSynchronize() );
    HANDLE_ERROR( cudaFree( d_tmp ) );
}

static void cpu_verify_and_print( const char *mode, const float *h_a, const float *h_b,
                                  const std::vector<float> &partial_c, int n, int blocks ) {
    nvtx3::scoped_range r(std::string("CPU Verify & Print (") + mode + ")");
    double gpu_sum = 0.0;
    for (int i = 0; i < blocks; i++) {
        gpu_sum += static_cast<double>(partial_c[i]);
    }

    double cpu_ref = 0.0;
    for (int i = 0; i < n; i++) {
        cpu_ref += static_cast<double>(h_a[i]) * static_cast<double>(h_b[i]);
    }

    double rel_err = std::abs(gpu_sum - cpu_ref) / std::max(1.0, std::abs(cpu_ref));
    printf( "[%s] GPU=%.6f | CPU ref=%.6f | rel_err=%.3e (%s)\n",
            mode, gpu_sum, cpu_ref, rel_err, (rel_err < 1e-4) ? "PASS" : "FAIL" );
}

static void run_dot_product( const char *mode, float *h_a, float *h_b, int n, int blockSize ) {
    nvtx3::scoped_range mode_range(mode);
    const size_t bytes = static_cast<size_t>(n) * sizeof(float);
    const int blocks = std::min( MAX_BLOCKS, (n + blockSize - 1) / blockSize );
    const size_t partialBytes = static_cast<size_t>(blocks) * sizeof(float);

    std::vector<float> partial_c(blocks);
    float *dev_a = nullptr, *dev_b = nullptr, *dev_partial_c = nullptr;

    {
        nvtx3::scoped_range r(std::string("Host Init (") + mode + ")");
        for (int i = 0; i < n; i++) {
            h_a[i] = static_cast<float>(i % 13) * 0.25f;
            h_b[i] = static_cast<float>((i % 7) + 1) * 0.5f;
        }
    }

    {
        nvtx3::scoped_range r(std::string("Device Alloc (") + mode + ")");
        HANDLE_ERROR( cudaMalloc( (void**)&dev_a, bytes ) );
        HANDLE_ERROR( cudaMalloc( (void**)&dev_b, bytes ) );
        HANDLE_ERROR( cudaMalloc( (void**)&dev_partial_c, partialBytes ) );
    }

    {
        nvtx3::scoped_range r(std::string("H2D Transfer (") + mode + ")");
        HANDLE_ERROR( cudaMemcpy( dev_a, h_a, bytes, cudaMemcpyHostToDevice ) );
        HANDLE_ERROR( cudaMemcpy( dev_b, h_b, bytes, cudaMemcpyHostToDevice ) );
    }

    {
        nvtx3::scoped_range r(std::string("Kernel: dot (") + mode + ")");
        dot<<<blocks, blockSize, dot_shared_mem_bytes(blockSize)>>>( dev_a, dev_b, dev_partial_c, n );
        HANDLE_ERROR( cudaGetLastError() );
        HANDLE_ERROR( cudaDeviceSynchronize() );
    }

    {
        nvtx3::scoped_range r(std::string("D2H Transfer (") + mode + ")");
        HANDLE_ERROR( cudaMemcpy( partial_c.data(), dev_partial_c, partialBytes, cudaMemcpyDeviceToHost ) );
    }

    cpu_verify_and_print( mode, h_a, h_b, partial_c, n, blocks );

    {
        nvtx3::scoped_range r(std::string("Device Free (") + mode + ")");
        HANDLE_ERROR( cudaFree( dev_a ) );
        HANDLE_ERROR( cudaFree( dev_b ) );
        HANDLE_ERROR( cudaFree( dev_partial_c ) );
    }
}

static float benchmark_block_sizes( int n, int iters, bool perBlockWarmup ) {
    nvtx3::scoped_range bench_range("Block Size Benchmark");
    const size_t bytes = static_cast<size_t>(n) * sizeof(float);
    const double total_gb = (2.0 * static_cast<double>(bytes)) / 1e9;  // 2 array reads (a, b)
    const int candidates[] = { 64, 128, 256, 512, 1024 };

    float *dev_a = nullptr, *dev_b = nullptr, *dev_partial_c = nullptr;
    HANDLE_ERROR( cudaMalloc( (void**)&dev_a, bytes ) );
    HANDLE_ERROR( cudaMalloc( (void**)&dev_b, bytes ) );
    HANDLE_ERROR( cudaMalloc( (void**)&dev_partial_c, static_cast<size_t>(MAX_BLOCKS) * sizeof(float) ) );
    HANDLE_ERROR( cudaMemset( dev_a, 0, bytes ) );
    HANDLE_ERROR( cudaMemset( dev_b, 0, bytes ) );

    cudaEvent_t start, stop;
    HANDLE_ERROR( cudaEventCreate( &start ) );
    HANDLE_ERROR( cudaEventCreate( &stop ) );

    printf( "\n--- CUDA Event Benchmark (%d iterations, N=%d) ---\n", iters, n );
    int bestBlockSize = 0;
    float bestMs = 1e9f;

    for (int bs : candidates) {
        const int blocks = std::min( MAX_BLOCKS, (n + bs - 1) / bs );
        const size_t smemBytes = dot_shared_mem_bytes(bs);

        if (perBlockWarmup) {
            dot<<<blocks, bs, smemBytes>>>( dev_a, dev_b, dev_partial_c, n );
            HANDLE_ERROR( cudaGetLastError() );
            HANDLE_ERROR( cudaDeviceSynchronize() );
        }

        HANDLE_ERROR( cudaEventRecord( start ) );
        for (int iter = 0; iter < iters; iter++) {
            dot<<<blocks, bs, smemBytes>>>( dev_a, dev_b, dev_partial_c, n );
        }
        HANDLE_ERROR( cudaEventRecord( stop ) );
        HANDLE_ERROR( cudaEventSynchronize( stop ) );

        float totalMs = 0.0f;
        HANDLE_ERROR( cudaEventElapsedTime( &totalMs, start, stop ) );
        float avgMs = totalMs / iters;
        double bwGBs = total_gb / (avgMs / 1000.0);

        printf( "  blockSize=%4d | blocks=%4d | smem=%4zu B | avg=%.4f ms | bw=%.1f GB/s\n",
                bs, blocks, smemBytes, avgMs, bwGBs );

        if (avgMs < bestMs) {
            bestMs = avgMs;
            bestBlockSize = bs;
        }
    }
    printf( "Best blockSize: %d (%.4f ms)\n", bestBlockSize, bestMs );

    HANDLE_ERROR( cudaEventDestroy( start ) );
    HANDLE_ERROR( cudaEventDestroy( stop ) );
    HANDLE_ERROR( cudaFree( dev_a ) );
    HANDLE_ERROR( cudaFree( dev_b ) );
    HANDLE_ERROR( cudaFree( dev_partial_c ) );
    return bestMs;
}

template <typename Func>
static double time_cpu_dot( const char *label, int n, int iters, float gpuBestMs, Func &&dot_fn ) {
    nvtx3::scoped_range cpu_range(label);
    std::vector<float> a(n), b(n);
    for (int i = 0; i < n; i++) {
        a[i] = static_cast<float>(i % 13) * 0.25f;
        b[i] = static_cast<float>((i % 7) + 1) * 0.5f;
    }

    // Warm-up pass
    volatile float sink = dot_fn( a.data(), b.data(), n );

    auto t0 = std::chrono::steady_clock::now();
    for (int iter = 0; iter < iters; iter++) {
        sink = dot_fn( a.data(), b.data(), n );
    }
    auto t1 = std::chrono::steady_clock::now();
    (void)sink;

    double totalMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double avgMs = totalMs / iters;
    double total_gb = (2.0 * static_cast<double>(n) * sizeof(float)) / 1e9;
    double bwGBs = total_gb / (avgMs / 1000.0);

    printf( "  %-24s | avg=%.4f ms | bw=%.1f GB/s | gpu_speedup=%.1fx\n",
            label, avgMs, bwGBs, avgMs / gpuBestMs );
    return avgMs;
}

static void benchmark_cpu( int n, int iters, float gpuBestMs ) {
    time_cpu_dot( "CPU (single-thread)", n, iters, gpuBestMs,
        []( const float *a, const float *b, int count ) {
            float sum = 0.0f;
            for (int i = 0; i < count; i++) {
                sum += a[i] * b[i];
            }
            return sum;
        } );
}

static void benchmark_cpu_openmp( int n, int iters, float gpuBestMs ) {
#ifdef _OPENMP
    char label[48];
    snprintf( label, sizeof(label), "CPU (OpenMP %d threads)", omp_get_max_threads() );
    time_cpu_dot( label, n, iters, gpuBestMs,
        []( const float *a, const float *b, int count ) {
            float sum = 0.0f;
            #pragma omp parallel for reduction(+:sum) schedule(static)
            for (int i = 0; i < count; i++) {
                sum += a[i] * b[i];
            }
            return sum;
        } );
#else
    (void)n; (void)iters; (void)gpuBestMs;
    printf( "  CPU (OpenMP)             | skipped (_OPENMP not enabled)\n" );
#endif
}

int main( int argc, char **argv ) {
    const bool ncuMode = (argc > 1 && std::string(argv[1]) == "--ncu");
    warmup_cuda();

    int minGridSize = 0, blockSize = 0, activeBlocksPerSM = 0;
    HANDLE_ERROR( cudaOccupancyMaxPotentialBlockSizeVariableSMem(
        &minGridSize, &blockSize, dot, dot_shared_mem_bytes, 256 ) );
    HANDLE_ERROR( cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &activeBlocksPerSM, dot, blockSize, dot_shared_mem_bytes(blockSize) ) );
    printf( "Occupancy API selected blockSize=%d, minGridSize=%d, activeBlocksPerSM=%d\n",
            blockSize, minGridSize, activeBlocksPerSM );

    // 1. Pageable host memory (std::vector)
    {
        std::vector<float> a(N), b(N);
        run_dot_product( "Pageable", a.data(), b.data(), N, blockSize );
    }

    // 2. Pinned (page-locked) host memory (cudaMallocHost)
    {
        nvtx3::scoped_range r("Pinned Host Alloc/Free");
        const size_t bytes = static_cast<size_t>(N) * sizeof(float);
        float *a = nullptr, *b = nullptr;
        HANDLE_ERROR( cudaMallocHost( (void**)&a, bytes ) );
        HANDLE_ERROR( cudaMallocHost( (void**)&b, bytes ) );

        run_dot_product( "Pinned", a, b, N, blockSize );

        HANDLE_ERROR( cudaFreeHost( a ) );
        HANDLE_ERROR( cudaFreeHost( b ) );
    }

    // 3. Sweep block sizes using CUDA Events (100 iterations by default, or 1 launch each with --ncu)
    const int iters = ncuMode ? 1 : BENCH_ITERS;
    float gpuBestMs = benchmark_block_sizes( N, iters, !ncuMode );

    // 3. CPU single-thread & OpenMP parallel benchmarks vs. best GPU kernel
    printf( "\n--- CPU vs GPU Comparison (%d iterations, N=%d) ---\n", iters, N );
    printf( "  %-24s | avg=%.4f ms | bw=%.1f GB/s | gpu_speedup=1.0x\n",
            "GPU (best kernel)", gpuBestMs,
            (2.0 * static_cast<double>(N) * sizeof(float) / 1e9) / (gpuBestMs / 1000.0) );
    benchmark_cpu( N, iters, gpuBestMs );
    benchmark_cpu_openmp( N, iters, gpuBestMs );

    return 0;
}
