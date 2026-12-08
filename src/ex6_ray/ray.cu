/**
 * @file ray.cu
 * @brief Sphere ray tracer with the scene in constant memory.
 *
 * Compare with `ray_noconst.cu`, which keeps the scene in global memory.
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
#include "ray_common.h"

__constant__ Sphere c_spheres[SPHERES];

__global__ void kernel(unsigned char *ptr, int dim)
{
    // Map from threadIdx/blockIdx to pixel position
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;

    if (x < dim && y < dim)
    {
        shade_pixel(c_spheres, ptr, x, y, dim);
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
    kernel<<<1, 1>>>(d_tmp, 0);
    HANDLE_ERROR(cudaGetLastError());
    HANDLE_ERROR(cudaDeviceSynchronize());
    HANDLE_ERROR(cudaFree(d_tmp));
}

static void run_ray(const char *mode, unsigned char *h_bitmap, int dim, dim3 threads,
                    const std::vector<Sphere> &spheres)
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
        nvtx3::scoped_range r(std::string("H2D Transfer (") + mode + ")");
        HANDLE_ERROR(cudaMemcpyToSymbol(c_spheres, spheres.data(), spheres.size() * sizeof(Sphere)));
    }

    {
        nvtx3::scoped_range r(std::string("Kernel: ray (") + mode + ")");
        kernel<<<grids, threads>>>(dev_bitmap, dim);
        HANDLE_ERROR(cudaGetLastError());
        HANDLE_ERROR(cudaDeviceSynchronize());
    }

    {
        nvtx3::scoped_range r(std::string("D2H Transfer (") + mode + ")");
        HANDLE_ERROR(cudaMemcpy(h_bitmap, dev_bitmap, bytes, cudaMemcpyDeviceToHost));
    }

    cpu_verify_and_print(mode, h_bitmap, dim, spheres);

    {
        nvtx3::scoped_range r(std::string("Device Free (") + mode + ")");
        HANDLE_ERROR(cudaFree(dev_bitmap));
    }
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
    printf("Scene in constant memory (%d spheres, %zu B)\n", SPHERES, SPHERES * sizeof(Sphere));
    printf("Occupancy API selected blockSize=%d (%ux%u), minGridSize=%d, activeBlocksPerSM=%d\n",
           blockSize, threads.x, threads.y, minGridSize, activeBlocksPerSM);

    const std::vector<Sphere> spheres = make_spheres();

    // 1. Pageable host memory (CPUBitmap allocates with new[])
    CPUBitmap bitmap(DIM, DIM);
    run_ray("Pageable", bitmap.get_ptr(), DIM, threads, spheres);

    // 2. Sweep block sizes using CUDA Events (100 iterations by default, or 1 launch each with --ncu).
    //    c_spheres still holds the scene uploaded in step 1.
    const int iters = ncuMode ? 1 : BENCH_ITERS;
    float gpuBestMs = benchmark_block_sizes(DIM, iters, !ncuMode,
        [](dim3 grids, dim3 blk, unsigned char *dev_bitmap) {
            kernel<<<grids, blk>>>(dev_bitmap, DIM);
        });

    // 3. CPU single-thread & OpenMP parallel benchmarks vs. best GPU kernel
    compare_cpu_gpu(DIM, iters, gpuBestMs, spheres);

    if (showGui)
    {
        bitmap.display_and_exit();
    }

    return 0;
}
