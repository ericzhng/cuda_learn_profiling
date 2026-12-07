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
#include <chrono>
#include <nvtx3/nvtx3.hpp>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

constexpr int N = 1 << 22;  // ~4.19M elements (~16.78 MB per array)
constexpr int BENCH_ITERS = 100;

__global__ void add( const int *a, const int *b, int *c, int n ) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < n; i += stride) {
        c[i] = a[i] + b[i];
    }
}

static void warmup_cuda( void ) {
    nvtx3::scoped_range r("CUDA Warmup");
    // Initialize the CUDA primary context so cold-start overhead is excluded from benchmarks
    HANDLE_ERROR( cudaFree( 0 ) );

    // Warm up the kernel module (cuLibraryLoadData) with a minimal 1-element launch
    int *d_tmp = nullptr;
    HANDLE_ERROR( cudaMalloc( (void**)&d_tmp, sizeof(int) ) );
    add<<<1, 1>>>( d_tmp, d_tmp, d_tmp, 0 );
    HANDLE_ERROR( cudaGetLastError() );
    HANDLE_ERROR( cudaDeviceSynchronize() );
    HANDLE_ERROR( cudaFree( d_tmp ) );
}

static void cpu_verify_and_print( const char *mode, const int *h_a, const int *h_b, const int *h_c, int n ) {
    nvtx3::scoped_range r(std::string("CPU Verify & Print (") + mode + ")");
    int errors = 0;
    for (int i = 0; i < n; i++) {
        if (h_c[i] != h_a[i] + h_b[i]) {
            errors++;
        }
    }
    printf( "[%s] Verified %d elements (%d errors)\n", mode, n, errors );
    for (int i = 0; i < 5; i++) {
        printf( "  %d + %d = %d\n", h_a[i], h_b[i], h_c[i] );
    }
}

static void run_vector_add( const char *mode, int *h_a, int *h_b, int *h_c, int n, int blockSize ) {
    nvtx3::scoped_range mode_range(mode);
    const size_t bytes = static_cast<size_t>(n) * sizeof(int);
    int *dev_a = nullptr, *dev_b = nullptr, *dev_c = nullptr;

    {
        nvtx3::scoped_range r(std::string("Host Init (") + mode + ")");
        for (int i = 0; i < n; i++) {
            h_a[i] = -i;
            h_b[i] = i * i;
        }
    }

    {
        nvtx3::scoped_range r(std::string("Device Alloc (") + mode + ")");
        HANDLE_ERROR( cudaMalloc( (void**)&dev_a, bytes ) );
        HANDLE_ERROR( cudaMalloc( (void**)&dev_b, bytes ) );
        HANDLE_ERROR( cudaMalloc( (void**)&dev_c, bytes ) );
    }

    {
        nvtx3::scoped_range r(std::string("H2D Transfer (") + mode + ")");
        HANDLE_ERROR( cudaMemcpy( dev_a, h_a, bytes, cudaMemcpyHostToDevice ) );
        HANDLE_ERROR( cudaMemcpy( dev_b, h_b, bytes, cudaMemcpyHostToDevice ) );
    }

    {
        nvtx3::scoped_range r(std::string("Kernel: add (") + mode + ")");
        const int blocks = (n + blockSize - 1) / blockSize;
        add<<<blocks, blockSize>>>( dev_a, dev_b, dev_c, n );
        HANDLE_ERROR( cudaGetLastError() );
        HANDLE_ERROR( cudaDeviceSynchronize() );
    }

    {
        nvtx3::scoped_range r(std::string("D2H Transfer (") + mode + ")");
        HANDLE_ERROR( cudaMemcpy( h_c, dev_c, bytes, cudaMemcpyDeviceToHost ) );
    }

    cpu_verify_and_print( mode, h_a, h_b, h_c, n );

    {
        nvtx3::scoped_range r(std::string("Device Free (") + mode + ")");
        HANDLE_ERROR( cudaFree( dev_a ) );
        HANDLE_ERROR( cudaFree( dev_b ) );
        HANDLE_ERROR( cudaFree( dev_c ) );
    }
}

static float benchmark_block_sizes( int n, int iters, bool perBlockWarmup ) {
    nvtx3::scoped_range bench_range("Block Size Benchmark");
    const size_t bytes = static_cast<size_t>(n) * sizeof(int);
    const double total_gb = (3.0 * static_cast<double>(bytes)) / 1e9;  // 2 reads + 1 write
    const int candidates[] = { 64, 128, 256, 512, 1024 };

    int *dev_a = nullptr, *dev_b = nullptr, *dev_c = nullptr;
    HANDLE_ERROR( cudaMalloc( (void**)&dev_a, bytes ) );
    HANDLE_ERROR( cudaMalloc( (void**)&dev_b, bytes ) );
    HANDLE_ERROR( cudaMalloc( (void**)&dev_c, bytes ) );
    HANDLE_ERROR( cudaMemset( dev_a, 1, bytes ) );
    HANDLE_ERROR( cudaMemset( dev_b, 2, bytes ) );

    cudaEvent_t start, stop;
    HANDLE_ERROR( cudaEventCreate( &start ) );
    HANDLE_ERROR( cudaEventCreate( &stop ) );

    printf( "\n--- CUDA Event Benchmark (%d iterations, N=%d) ---\n", iters, n );
    int bestBlockSize = 0;
    float bestMs = 1e9f;

    for (int bs : candidates) {
        const int blocks = (n + bs - 1) / bs;

        if (perBlockWarmup) {
            add<<<blocks, bs>>>( dev_a, dev_b, dev_c, n );
            HANDLE_ERROR( cudaGetLastError() );
            HANDLE_ERROR( cudaDeviceSynchronize() );
        }

        HANDLE_ERROR( cudaEventRecord( start ) );
        for (int iter = 0; iter < iters; iter++) {
            add<<<blocks, bs>>>( dev_a, dev_b, dev_c, n );
        }
        HANDLE_ERROR( cudaEventRecord( stop ) );
        HANDLE_ERROR( cudaEventSynchronize( stop ) );

        float totalMs = 0.0f;
        HANDLE_ERROR( cudaEventElapsedTime( &totalMs, start, stop ) );
        float avgMs = totalMs / iters;
        double bwGBs = total_gb / (avgMs / 1000.0);

        printf( "  blockSize=%4d | blocks=%6d | avg=%.4f ms | bw=%.1f GB/s\n",
                bs, blocks, avgMs, bwGBs );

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
    HANDLE_ERROR( cudaFree( dev_c ) );
    return bestMs;
}

template <typename Func>
static double time_cpu_add( const char *label, int n, int iters, float gpuBestMs, Func &&add_fn ) {
    nvtx3::scoped_range cpu_range(label);
    std::vector<int> a(n), b(n), c(n);
    for (int i = 0; i < n; i++) {
        a[i] = -i;
        b[i] = i * i;
    }

    // Warm-up pass
    add_fn( a.data(), b.data(), c.data(), n );

    volatile int sink = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int iter = 0; iter < iters; iter++) {
        add_fn( a.data(), b.data(), c.data(), n );
        sink = c[n - 1];
    }
    auto t1 = std::chrono::steady_clock::now();
    (void)sink;

    double totalMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double avgMs = totalMs / iters;
    double total_gb = (3.0 * static_cast<double>(n) * sizeof(int)) / 1e9;
    double bwGBs = total_gb / (avgMs / 1000.0);

    printf( "  %-24s | avg=%.4f ms | bw=%.1f GB/s | gpu_speedup=%.1fx\n",
            label, avgMs, bwGBs, avgMs / gpuBestMs );
    return avgMs;
}

static void benchmark_cpu( int n, int iters, float gpuBestMs ) {
    time_cpu_add( "CPU (single-thread)", n, iters, gpuBestMs,
        []( const int *a, const int *b, int *c, int count ) {
            for (int i = 0; i < count; i++) {
                c[i] = a[i] + b[i];
            }
        } );
}

static void benchmark_cpu_openmp( int n, int iters, float gpuBestMs ) {
#ifdef _OPENMP
    char label[48];
    snprintf( label, sizeof(label), "CPU (OpenMP %d threads)", omp_get_max_threads() );
    time_cpu_add( label, n, iters, gpuBestMs,
        []( const int *a, const int *b, int *c, int count ) {
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < count; i++) {
                c[i] = a[i] + b[i];
            }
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
    HANDLE_ERROR( cudaOccupancyMaxPotentialBlockSize( &minGridSize, &blockSize, add, 0, 256 ) );
    HANDLE_ERROR( cudaOccupancyMaxActiveBlocksPerMultiprocessor( &activeBlocksPerSM, add, blockSize, 0 ) );
    printf( "Occupancy API selected blockSize=%d, minGridSize=%d, activeBlocksPerSM=%d\n",
            blockSize, minGridSize, activeBlocksPerSM );

    // 1. Pageable host memory (std::vector)
    {
        std::vector<int> a(N), b(N), c(N);
        run_vector_add( "Pageable", a.data(), b.data(), c.data(), N, blockSize );
    }

    // 2. Pinned (page-locked) host memory (cudaMallocHost)
    {
        nvtx3::scoped_range r("Pinned Host Alloc/Free");
        const size_t bytes = static_cast<size_t>(N) * sizeof(int);
        int *a = nullptr, *b = nullptr, *c = nullptr;
        HANDLE_ERROR( cudaMallocHost( (void**)&a, bytes ) );
        HANDLE_ERROR( cudaMallocHost( (void**)&b, bytes ) );
        HANDLE_ERROR( cudaMallocHost( (void**)&c, bytes ) );

        run_vector_add( "Pinned", a, b, c, N, blockSize );

        HANDLE_ERROR( cudaFreeHost( a ) );
        HANDLE_ERROR( cudaFreeHost( b ) );
        HANDLE_ERROR( cudaFreeHost( c ) );
    }

    // 3. Sweep block sizes using CUDA Events (100 iterations by default, or 1 launch each with --ncu)
    const int iters = ncuMode ? 1 : BENCH_ITERS;
    float gpuBestMs = benchmark_block_sizes( N, iters, !ncuMode );

    // 4. CPU single-thread & OpenMP parallel benchmarks vs. best GPU kernel
    printf( "\n--- CPU vs GPU Comparison (%d iterations, N=%d) ---\n", iters, N );
    printf( "  %-24s | avg=%.4f ms | bw=%.1f GB/s | gpu_speedup=1.0x\n",
            "GPU (best kernel)", gpuBestMs,
            (3.0 * static_cast<double>(N) * sizeof(int) / 1e9) / (gpuBestMs / 1000.0) );
    benchmark_cpu( N, iters, gpuBestMs );
    benchmark_cpu_openmp( N, iters, gpuBestMs );

    return 0;
}
