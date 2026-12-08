/**
 * @file ripple.cu
 * @brief Animated ripple bitmap with block-size sweep and CPU/GPU comparison.
 *
 * Adapted from the "CUDA by Example" ripple sample,
 * Copyright 1993-2010 NVIDIA Corporation. All rights reserved. Use of the
 * original code is subject to the NVIDIA end user license agreement.
 *
 * @author Hui Zhang
 * @contact buaa.zhanghui@gmail.com
 * @copyright Copyright (c) 2026 Hui Zhang. All rights reserved.
 * @date 2026-12-07
 */
#include "../common/book.h"
#include "../common/cpu_anim.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <nvtx3/nvtx3.hpp>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

constexpr int DIM = 1024;
constexpr int BENCH_ITERS = 100;
constexpr int BENCH_TICKS = 1;

/** @brief Grey level of pixel (x, y) in a (dim, dim) ripple frame at animation step `ticks`. */
__host__ __device__ inline unsigned char ripple_grey(int x, int y, int dim, int ticks)
{
    const float fx = static_cast<float>(x - dim / 2);
    const float fy = static_cast<float>(y - dim / 2);
    const float d = sqrtf(fx * fx + fy * fy);
    return static_cast<unsigned char>(128.0f + 127.0f * cosf(d / 10.0f - ticks / 7.0f) / (d / 10.0f + 1.0f));
}

__global__ void kernel(unsigned char *ptr, int dim, int ticks)
{
    // Map from threadIdx/blockIdx to pixel position
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;

    if (x < dim && y < dim)
    {
        int offset = x + y * dim;
        unsigned char grey = ripple_grey(x, y, dim, ticks);

        ptr[offset * 4 + 0] = grey;
        ptr[offset * 4 + 1] = grey;
        ptr[offset * 4 + 2] = grey;
        ptr[offset * 4 + 3] = 255;
    }
}

static dim3 make_2d_block(int blockSize)
{
    switch (blockSize)
    {
    case 64:
        return dim3(8, 8);
    case 128:
        return dim3(16, 8);
    case 256:
        return dim3(16, 16);
    case 512:
        return dim3(32, 16);
    case 1024:
        return dim3(32, 32);
    default:
        return dim3(16, std::max(1, blockSize / 16));
    }
}

static void warmup_cuda(void)
{
    nvtx3::scoped_range r("CUDA Warmup");
    // Initialize the CUDA primary context so cold-start overhead is excluded from benchmarks
    HANDLE_ERROR(cudaFree(0));

    // Warm up the kernel module (cuLibraryLoadData) with a minimal 1-thread launch
    unsigned char *d_tmp = nullptr;
    HANDLE_ERROR(cudaMalloc((void **)&d_tmp, 4 * sizeof(unsigned char)));
    kernel<<<1, 1>>>(d_tmp, 0, 0);
    HANDLE_ERROR(cudaGetLastError());
    HANDLE_ERROR(cudaDeviceSynchronize());
    HANDLE_ERROR(cudaFree(d_tmp));
}

static void cpu_verify_and_print(const char *mode, const unsigned char *h_bitmap, int dim, int ticks)
{
    nvtx3::scoped_range r(std::string("CPU Verify & Print (") + mode + ")");
    const int totalPixels = dim * dim;
    int errors = 0;
    for (int y = 0; y < dim; y++)
    {
        for (int x = 0; x < dim; x++)
        {
            int offset = x + y * dim;
            const int expected = ripple_grey(x, y, dim, ticks);
            // CPU and GPU math libraries may differ by one grey level after truncation
            bool ok = h_bitmap[offset * 4 + 3] == 255;
            for (int c = 0; c < 3; c++)
            {
                ok = ok && std::abs(static_cast<int>(h_bitmap[offset * 4 + c]) - expected) <= 1;
            }
            if (!ok)
            {
                errors++;
            }
        }
    }
    printf("[%s] Verified %d pixels (errors=%d) (%s)\n",
           mode, totalPixels, errors, (errors == 0) ? "PASS" : "FAIL");
}

static void run_ripple(const char *mode, unsigned char *h_bitmap, int dim, int ticks, dim3 threads)
{
    nvtx3::scoped_range mode_range(mode);
    const int totalPixels = dim * dim;
    const size_t bytes = static_cast<size_t>(totalPixels) * 4 * sizeof(unsigned char);
    const dim3 grids((dim + threads.x - 1) / threads.x, (dim + threads.y - 1) / threads.y);
    unsigned char *dev_bitmap = nullptr;

    {
        nvtx3::scoped_range r(std::string("Device Alloc (") + mode + ")");
        HANDLE_ERROR(cudaMalloc((void **)&dev_bitmap, bytes));
    }

    {
        nvtx3::scoped_range r(std::string("Kernel: ripple (") + mode + ")");
        kernel<<<grids, threads>>>(dev_bitmap, dim, ticks);
        HANDLE_ERROR(cudaGetLastError());
        HANDLE_ERROR(cudaDeviceSynchronize());
    }

    {
        nvtx3::scoped_range r(std::string("D2H Transfer (") + mode + ")");
        HANDLE_ERROR(cudaMemcpy(h_bitmap, dev_bitmap, bytes, cudaMemcpyDeviceToHost));
    }

    cpu_verify_and_print(mode, h_bitmap, dim, ticks);

    {
        nvtx3::scoped_range r(std::string("Device Free (") + mode + ")");
        HANDLE_ERROR(cudaFree(dev_bitmap));
    }
}

static float benchmark_block_sizes(int dim, int iters, bool perBlockWarmup)
{
    nvtx3::scoped_range bench_range("Block Size Benchmark");
    const int totalPixels = dim * dim;
    const size_t bytes = static_cast<size_t>(totalPixels) * 4 * sizeof(unsigned char);
    const double total_gb = static_cast<double>(bytes) / 1e9; // 4-byte RGBA write per pixel
    const dim3 candidates[] = {
        dim3(8, 8),
        dim3(16, 8),
        dim3(16, 16),
        dim3(32, 16),
        dim3(32, 32)};

    unsigned char *dev_bitmap = nullptr;
    HANDLE_ERROR(cudaMalloc((void **)&dev_bitmap, bytes));

    cudaEvent_t start, stop;
    HANDLE_ERROR(cudaEventCreate(&start));
    HANDLE_ERROR(cudaEventCreate(&stop));

    printf("\n--- CUDA Event Benchmark (%d iterations, DIM=%dx%d) ---\n", iters, dim, dim);
    dim3 bestBlock(0, 0);
    float bestMs = 1e9f;

    for (dim3 threads : candidates)
    {
        const int bs = static_cast<int>(threads.x * threads.y);
        const dim3 grids((dim + threads.x - 1) / threads.x, (dim + threads.y - 1) / threads.y);

        if (perBlockWarmup)
        {
            kernel<<<grids, threads>>>(dev_bitmap, dim, BENCH_TICKS);
            HANDLE_ERROR(cudaGetLastError());
            HANDLE_ERROR(cudaDeviceSynchronize());
        }

        HANDLE_ERROR(cudaEventRecord(start));
        for (int iter = 0; iter < iters; iter++)
        {
            kernel<<<grids, threads>>>(dev_bitmap, dim, BENCH_TICKS);
        }
        HANDLE_ERROR(cudaEventRecord(stop));
        HANDLE_ERROR(cudaEventSynchronize(stop));
        HANDLE_ERROR(cudaGetLastError());

        float totalMs = 0.0f;
        HANDLE_ERROR(cudaEventElapsedTime(&totalMs, start, stop));
        float avgMs = totalMs / iters;
        double bwGBs = total_gb / (avgMs / 1000.0);

        printf("  block=(%2u,%2u) | blockSize=%4d | grid=(%3u,%3u) | avg=%.4f ms | bw=%.1f GB/s\n",
               threads.x, threads.y, bs, grids.x, grids.y, avgMs, bwGBs);

        if (avgMs < bestMs)
        {
            bestMs = avgMs;
            bestBlock = threads;
        }
    }
    printf("Best block: (%u,%u) (blockSize=%u, %.4f ms)\n",
           bestBlock.x, bestBlock.y, bestBlock.x * bestBlock.y, bestMs);

    HANDLE_ERROR(cudaEventDestroy(start));
    HANDLE_ERROR(cudaEventDestroy(stop));
    HANDLE_ERROR(cudaFree(dev_bitmap));
    return bestMs;
}

template <typename Func>
static double time_cpu_ripple(const char *label, int dim, int iters, float gpuBestMs, Func &&ripple_fn)
{
    nvtx3::scoped_range cpu_range(label);
    const int totalPixels = dim * dim;
    const size_t bytes = static_cast<size_t>(totalPixels) * 4 * sizeof(unsigned char);
    std::vector<unsigned char> h_bitmap(bytes);

    // Warm-up pass
    ripple_fn(h_bitmap.data(), dim);

    volatile unsigned char sink = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int iter = 0; iter < iters; iter++)
    {
        ripple_fn(h_bitmap.data(), dim);
        sink = h_bitmap[1];
    }
    auto t1 = std::chrono::steady_clock::now();
    (void)sink;

    double totalMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double avgMs = totalMs / iters;
    double total_gb = static_cast<double>(bytes) / 1e9;
    double bwGBs = total_gb / (avgMs / 1000.0);

    printf("  %-24s | avg=%.4f ms | bw=%.1f GB/s | gpu_speedup=%.1fx\n",
           label, avgMs, bwGBs, avgMs / gpuBestMs);
    return avgMs;
}

static void cpu_ripple_row(unsigned char *ptr, int y, int dim)
{
    for (int x = 0; x < dim; x++)
    {
        int offset = x + y * dim;
        unsigned char grey = ripple_grey(x, y, dim, BENCH_TICKS);
        ptr[offset * 4 + 0] = grey;
        ptr[offset * 4 + 1] = grey;
        ptr[offset * 4 + 2] = grey;
        ptr[offset * 4 + 3] = 255;
    }
}

static void benchmark_cpu(int dim, int iters, float gpuBestMs)
{
    time_cpu_ripple("CPU (single-thread)", dim, iters, gpuBestMs,
        [](unsigned char *ptr, int d) {
            for (int y = 0; y < d; y++)
            {
                cpu_ripple_row(ptr, y, d);
            }
        });
}

static void benchmark_cpu_openmp(int dim, int iters, float gpuBestMs)
{
#ifdef _OPENMP
    char label[48];
    snprintf(label, sizeof(label), "CPU (OpenMP %d threads)", omp_get_max_threads());
    time_cpu_ripple(label, dim, iters, gpuBestMs,
        [](unsigned char *ptr, int d) {
            #pragma omp parallel for schedule(static)
            for (int y = 0; y < d; y++)
            {
                cpu_ripple_row(ptr, y, d);
            }
        });
#else
    (void)dim; (void)iters; (void)gpuBestMs;
    printf("  CPU (OpenMP)             | skipped (_OPENMP not enabled)\n");
#endif
}

/** @brief State shared with the GLUT animation callbacks. */
struct DataBlock
{
    unsigned char *dev_bitmap; ///< Device RGBA buffer, shape (DIM, DIM, 4).
    CPUAnimBitmap *bitmap;     ///< Host RGBA bitmap, shape (DIM, DIM, 4).
    dim3 threads;              ///< 2D thread block used for each frame.
};

static void generate_frame(void *dataBlock, int ticks)
{
    DataBlock *d = static_cast<DataBlock *>(dataBlock);
    const dim3 grids((DIM + d->threads.x - 1) / d->threads.x, (DIM + d->threads.y - 1) / d->threads.y);

    kernel<<<grids, d->threads>>>(d->dev_bitmap, DIM, ticks);
    HANDLE_ERROR(cudaGetLastError());
    HANDLE_ERROR(cudaMemcpy(d->bitmap->get_ptr(), d->dev_bitmap,
                            d->bitmap->image_size(), cudaMemcpyDeviceToHost));
}

static void cleanup(void *dataBlock)
{
    DataBlock *d = static_cast<DataBlock *>(dataBlock);
    HANDLE_ERROR(cudaFree(d->dev_bitmap));
}

int main(int argc, char **argv)
{
    bool ncuMode = false;
    bool showGui = false;
    for (int i = 1; i < argc; i++)
    {
        std::string arg(argv[i]);
        if (arg == "--ncu")
        {
            ncuMode = true;
        }
        else if (arg == "--gui")
        {
            showGui = true;
        }
    }

    warmup_cuda();

    int minGridSize = 0, blockSize = 0, activeBlocksPerSM = 0;
    HANDLE_ERROR(cudaOccupancyMaxPotentialBlockSize(&minGridSize, &blockSize, kernel, 0, 0));
    HANDLE_ERROR(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&activeBlocksPerSM, kernel, blockSize, 0));

    const dim3 threads = make_2d_block(blockSize);
    printf("Occupancy API selected blockSize=%d (%ux%u), minGridSize=%d, activeBlocksPerSM=%d\n",
           blockSize, threads.x, threads.y, minGridSize, activeBlocksPerSM);

    // 1. Pageable host memory (CPUAnimBitmap allocates with new[])
    DataBlock data{nullptr, nullptr, threads};
    CPUAnimBitmap bitmap(DIM, DIM, &data);
    data.bitmap = &bitmap;
    run_ripple("Pageable", bitmap.get_ptr(), DIM, BENCH_TICKS, threads);

    // 2. Sweep block sizes using CUDA Events (100 iterations by default, or 1 launch each with --ncu)
    const int iters = ncuMode ? 1 : BENCH_ITERS;
    float gpuBestMs = benchmark_block_sizes(DIM, iters, !ncuMode);

    // 3. CPU single-thread & OpenMP parallel benchmarks vs. best GPU kernel
    const size_t bytes = static_cast<size_t>(DIM) * DIM * 4 * sizeof(unsigned char);
    printf("\n--- CPU vs GPU Comparison (%d iterations, DIM=%dx%d) ---\n", iters, DIM, DIM);
    printf("  %-24s | avg=%.4f ms | bw=%.1f GB/s | gpu_speedup=1.0x\n",
           "GPU (best kernel)", gpuBestMs,
           (static_cast<double>(bytes) / 1e9) / (gpuBestMs / 1000.0));
    benchmark_cpu(DIM, iters, gpuBestMs);
    benchmark_cpu_openmp(DIM, iters, gpuBestMs);

    // 4. Animate until Esc is pressed
    if (showGui)
    {
        HANDLE_ERROR(cudaMalloc((void **)&data.dev_bitmap, bytes));
        bitmap.anim_and_exit(generate_frame, cleanup);
    }

    return 0;
}
