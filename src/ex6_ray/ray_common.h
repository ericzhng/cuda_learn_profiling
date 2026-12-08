/**
 * @file ray_common.h
 * @brief Scene, shading, verification and benchmarks shared by the two ray tracers.
 *
 * `ray.cu` keeps the spheres in constant memory and `ray_noconst.cu` keeps them
 * in global memory; everything that does not depend on that choice lives here.
 * Lengths are in pixels.
 *
 * Adapted from the "CUDA by Example" ray tracing sample,
 * Copyright 1993-2010 NVIDIA Corporation. All rights reserved. Use of the
 * original code is subject to the NVIDIA end user license agreement.
 *
 * @author Hui Zhang
 * @contact buaa.zhanghui@gmail.com
 * @copyright Copyright (c) 2026 Hui Zhang. All rights reserved.
 * @date 2026-12-07
 */
#pragma once

#include "../common/book.h"
#include "../common/cpu_bitmap.h"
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
constexpr int SPHERES = 20;
constexpr float INF = 2e10f;
constexpr int BENCH_ITERS = 100;
constexpr unsigned int SCENE_SEED = 1;

/** @brief Sphere with an RGB color in [0, 1], viewed along the z axis. */
struct Sphere
{
    float r, g, b;
    float radius;
    float x, y, z;

    /**
     * @brief Intersect the ray through (ox, oy) with this sphere.
     *
     * @param ox Ray x coordinate.
     * @param oy Ray y coordinate.
     * @param n  Output shading factor in (0, 1]; written only on a hit.
     * @return Depth of the hit point, or -INF on a miss.
     */
    __host__ __device__ float hit(float ox, float oy, float *n) const
    {
        const float dx = ox - x;
        const float dy = oy - y;
        if (dx * dx + dy * dy < radius * radius)
        {
            const float dz = sqrtf(radius * radius - dx * dx - dy * dy);
            *n = dz / sqrtf(radius * radius);
            return dz + z;
        }
        return -INF;
    }
};

/**
 * @brief Trace one pixel and write its RGBA value.
 *
 * @param spheres Spheres, shape (SPHERES,), in the caller's memory space.
 * @param ptr     RGBA bitmap, shape (dim, dim, 4).
 * @param x       Pixel column.
 * @param y       Pixel row.
 * @param dim     Bitmap width and height.
 */
__host__ __device__ __forceinline__ void shade_pixel(const Sphere *spheres, unsigned char *ptr,
                                                     int x, int y, int dim)
{
    const float ox = static_cast<float>(x - dim / 2);
    const float oy = static_cast<float>(y - dim / 2);

    float r = 0.0f, g = 0.0f, b = 0.0f;
    float maxz = -INF;
    for (int i = 0; i < SPHERES; i++)
    {
        float n;
        const float t = spheres[i].hit(ox, oy, &n);
        if (t > maxz)
        {
            r = spheres[i].r * n;
            g = spheres[i].g * n;
            b = spheres[i].b * n;
            maxz = t;
        }
    }

    const int offset = x + y * dim;
    ptr[offset * 4 + 0] = static_cast<unsigned char>(r * 255);
    ptr[offset * 4 + 1] = static_cast<unsigned char>(g * 255);
    ptr[offset * 4 + 2] = static_cast<unsigned char>(b * 255);
    ptr[offset * 4 + 3] = 255;
}

/** @brief Uniform pseudo-random value in [0, scale]. */
static float rnd(float scale)
{
    return scale * rand() / RAND_MAX;
}

/** @brief Build the same random scene, shape (SPHERES,), on every run. */
static std::vector<Sphere> make_spheres(void)
{
    srand(SCENE_SEED);
    std::vector<Sphere> spheres(SPHERES);
    for (Sphere &s : spheres)
    {
        s.r = rnd(1.0f);
        s.g = rnd(1.0f);
        s.b = rnd(1.0f);
        s.x = rnd(1000.0f) - 500;
        s.y = rnd(1000.0f) - 500;
        s.z = rnd(1000.0f) - 500;
        s.radius = rnd(100.0f) + 20;
    }
    return spheres;
}

/** @brief 2D thread block shape for a total of `blockSize` threads. */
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

/** @brief Compare a GPU bitmap, shape (dim, dim, 4), against a CPU render. */
static void cpu_verify_and_print(const char *mode, const unsigned char *h_bitmap, int dim,
                                 const std::vector<Sphere> &spheres)
{
    nvtx3::scoped_range r(std::string("CPU Verify & Print (") + mode + ")");
    const int totalPixels = dim * dim;
    std::vector<unsigned char> expected(static_cast<size_t>(totalPixels) * 4);
    int errors = 0;
    for (int y = 0; y < dim; y++)
    {
        for (int x = 0; x < dim; x++)
        {
            shade_pixel(spheres.data(), expected.data(), x, y, dim);

            const int offset = x + y * dim;
            bool ok = true;
            for (int c = 0; c < 4; c++)
            {
                // CPU and GPU rounding may differ by one color level after truncation
                ok = ok && std::abs(static_cast<int>(h_bitmap[offset * 4 + c]) -
                                    static_cast<int>(expected[offset * 4 + c])) <= 1;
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

/**
 * @brief Time the kernel for five 2D block shapes with CUDA Events.
 *
 * @param dim            Bitmap width and height.
 * @param iters          Launches timed per block shape.
 * @param perBlockWarmup Whether to launch once, untimed, before each shape.
 * @param launch         Callable `(grids, threads, dev_bitmap)` that launches the kernel.
 * @return Best average kernel time in milliseconds.
 */
template <typename Launch>
static float benchmark_block_sizes(int dim, int iters, bool perBlockWarmup, Launch &&launch)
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
            launch(grids, threads, dev_bitmap);
            HANDLE_ERROR(cudaGetLastError());
            HANDLE_ERROR(cudaDeviceSynchronize());
        }

        HANDLE_ERROR(cudaEventRecord(start));
        for (int iter = 0; iter < iters; iter++)
        {
            launch(grids, threads, dev_bitmap);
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
static double time_cpu_ray(const char *label, int dim, int iters, float gpuBestMs, Func &&ray_fn)
{
    nvtx3::scoped_range cpu_range(label);
    const int totalPixels = dim * dim;
    const size_t bytes = static_cast<size_t>(totalPixels) * 4 * sizeof(unsigned char);
    std::vector<unsigned char> h_bitmap(bytes);

    // Warm-up pass
    ray_fn(h_bitmap.data(), dim);

    volatile unsigned char sink = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int iter = 0; iter < iters; iter++)
    {
        ray_fn(h_bitmap.data(), dim);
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

static void benchmark_cpu(int dim, int iters, float gpuBestMs, const std::vector<Sphere> &spheres)
{
    time_cpu_ray("CPU (single-thread)", dim, iters, gpuBestMs,
        [&spheres](unsigned char *ptr, int d) {
            for (int y = 0; y < d; y++)
            {
                for (int x = 0; x < d; x++)
                {
                    shade_pixel(spheres.data(), ptr, x, y, d);
                }
            }
        });
}

static void benchmark_cpu_openmp(int dim, int iters, float gpuBestMs, const std::vector<Sphere> &spheres)
{
#ifdef _OPENMP
    char label[48];
    snprintf(label, sizeof(label), "CPU (OpenMP %d threads)", omp_get_max_threads());
    time_cpu_ray(label, dim, iters, gpuBestMs,
        [&spheres](unsigned char *ptr, int d) {
            // Rows differ in cost with the number of spheres they cross
            #pragma omp parallel for schedule(dynamic, 8)
            for (int y = 0; y < d; y++)
            {
                for (int x = 0; x < d; x++)
                {
                    shade_pixel(spheres.data(), ptr, x, y, d);
                }
            }
        });
#else
    (void)dim; (void)iters; (void)gpuBestMs; (void)spheres;
    printf("  CPU (OpenMP)             | skipped (_OPENMP not enabled)\n");
#endif
}

/** @brief Print the best GPU time next to the single-thread and OpenMP CPU times. */
static void compare_cpu_gpu(int dim, int iters, float gpuBestMs, const std::vector<Sphere> &spheres)
{
    const size_t bytes = static_cast<size_t>(dim) * dim * 4 * sizeof(unsigned char);
    printf("\n--- CPU vs GPU Comparison (%d iterations, DIM=%dx%d) ---\n", iters, dim, dim);
    printf("  %-24s | avg=%.4f ms | bw=%.1f GB/s | gpu_speedup=1.0x\n",
           "GPU (best kernel)", gpuBestMs,
           (static_cast<double>(bytes) / 1e9) / (gpuBestMs / 1000.0));
    benchmark_cpu(dim, iters, gpuBestMs, spheres);
    benchmark_cpu_openmp(dim, iters, gpuBestMs, spheres);
}
