
#include "../common/book.h"
#include "../common/cpu_bitmap.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <nvtx3/nvtx3.hpp>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

constexpr int DIM = 1024;
constexpr float PI = 3.1415926535897932f;
constexpr int BENCH_ITERS = 100;

__global__ void kernel(unsigned char *ptr, int dim)
{
    extern __shared__ float shared[];

    // Map from threadIdx/blockIdx to pixel position
    int x = threadIdx.x + blockIdx.x * blockDim.x;
    int y = threadIdx.y + blockIdx.y * blockDim.y;

    // Now calculate the value at that position
    const float period = 128.0f;
    if (x < dim && y < dim)
    {
        shared[threadIdx.y * blockDim.x + threadIdx.x] =
            255.0f * (sinf(x * 2.0f * PI / period) + 1.0f) *
            (sinf(y * 2.0f * PI / period) + 1.0f) / 4.0f;
    }

    // Removing this syncthreads shows graphically what happens
    // when it doesn't exist.  This is an example of why we need it.
    __syncthreads();

    if (x < dim && y < dim)
    {
        int offset = x + y * dim;
        int revX = blockDim.x - 1 - threadIdx.x;
        int revY = blockDim.y - 1 - threadIdx.y;

        ptr[offset * 4 + 0] = 0;
        ptr[offset * 4 + 1] = static_cast<unsigned char>(shared[revY * blockDim.x + revX]);
        ptr[offset * 4 + 2] = 0;
        ptr[offset * 4 + 3] = 255;
    }
}

static size_t shared_bitmap_mem_bytes(int blockSize)
{
    return static_cast<size_t>(blockSize) * sizeof(float);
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
    kernel<<<1, 1, sizeof(float)>>>(d_tmp, 0);
    HANDLE_ERROR(cudaGetLastError());
    HANDLE_ERROR(cudaDeviceSynchronize());
    HANDLE_ERROR(cudaFree(d_tmp));
}

static void cpu_verify_and_print(const char *mode, const unsigned char *h_bitmap, int dim, dim3 threads)
{
    nvtx3::scoped_range r(std::string("CPU Verify & Print (") + mode + ")");
    const int totalPixels = dim * dim;
    const float period = 128.0f;
    int errors = 0;
    for (int y = 0; y < dim; y++)
    {
        for (int x = 0; x < dim; x++)
        {
            int offset = x + y * dim;
            unsigned char rVal = h_bitmap[offset * 4 + 0];
            unsigned char gVal = h_bitmap[offset * 4 + 1];
            unsigned char bVal = h_bitmap[offset * 4 + 2];
            unsigned char aVal = h_bitmap[offset * 4 + 3];

            int srcX = (x / static_cast<int>(threads.x)) * static_cast<int>(threads.x) +
                       (static_cast<int>(threads.x) - 1 - (x % static_cast<int>(threads.x)));
            int srcY = (y / static_cast<int>(threads.y)) * static_cast<int>(threads.y) +
                       (static_cast<int>(threads.y) - 1 - (y % static_cast<int>(threads.y)));
            float expectedF = 255.0f * (std::sin(srcX * 2.0f * PI / period) + 1.0f) *
                              (std::sin(srcY * 2.0f * PI / period) + 1.0f) / 4.0f;
            unsigned char expectedG = static_cast<unsigned char>(expectedF);

            if (rVal != 0 || bVal != 0 || aVal != 255 ||
                std::abs(static_cast<int>(gVal) - static_cast<int>(expectedG)) > 1)
            {
                errors++;
            }
        }
    }
    printf("[%s] Verified %d pixels (errors=%d) (%s)\n",
           mode, totalPixels, errors, (errors == 0) ? "PASS" : "FAIL");
}

static void run_shared_bitmap(const char *mode, unsigned char *h_bitmap, int dim, dim3 threads)
{
    nvtx3::scoped_range mode_range(mode);
    const int totalPixels = dim * dim;
    const size_t bytes = static_cast<size_t>(totalPixels) * 4 * sizeof(unsigned char);
    const dim3 grids((dim + threads.x - 1) / threads.x, (dim + threads.y - 1) / threads.y);
    const size_t smemBytes = shared_bitmap_mem_bytes(static_cast<int>(threads.x * threads.y));
    unsigned char *dev_bitmap = nullptr;

    {
        nvtx3::scoped_range r(std::string("Device Alloc (") + mode + ")");
        HANDLE_ERROR(cudaMalloc((void **)&dev_bitmap, bytes));
    }

    {
        nvtx3::scoped_range r(std::string("Kernel: shared_bitmap (") + mode + ")");
        kernel<<<grids, threads, smemBytes>>>(dev_bitmap, dim);
        HANDLE_ERROR(cudaGetLastError());
        HANDLE_ERROR(cudaDeviceSynchronize());
    }

    {
        nvtx3::scoped_range r(std::string("D2H Transfer (") + mode + ")");
        HANDLE_ERROR(cudaMemcpy(h_bitmap, dev_bitmap, bytes, cudaMemcpyDeviceToHost));
    }

    cpu_verify_and_print(mode, h_bitmap, dim, threads);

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
        const size_t smemBytes = shared_bitmap_mem_bytes(bs);

        if (perBlockWarmup)
        {
            kernel<<<grids, threads, smemBytes>>>(dev_bitmap, dim);
            HANDLE_ERROR(cudaGetLastError());
            HANDLE_ERROR(cudaDeviceSynchronize());
        }

        HANDLE_ERROR(cudaEventRecord(start));
        for (int iter = 0; iter < iters; iter++)
        {
            kernel<<<grids, threads, smemBytes>>>(dev_bitmap, dim);
        }
        HANDLE_ERROR(cudaEventRecord(stop));
        HANDLE_ERROR(cudaEventSynchronize(stop));

        float totalMs = 0.0f;
        HANDLE_ERROR(cudaEventElapsedTime(&totalMs, start, stop));
        float avgMs = totalMs / iters;
        double bwGBs = total_gb / (avgMs / 1000.0);

        printf("  block=(%2u,%2u) | blockSize=%4d | grid=(%3u,%3u) | smem=%4zu B | avg=%.4f ms | bw=%.1f GB/s\n",
               threads.x, threads.y, bs, grids.x, grids.y, smemBytes, avgMs, bwGBs);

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
static double time_cpu_shared_bitmap(const char *label, int dim, dim3 threads, int iters, float gpuBestMs, Func &&bitmap_fn)
{
    nvtx3::scoped_range cpu_range(label);
    const int totalPixels = dim * dim;
    const size_t bytes = static_cast<size_t>(totalPixels) * 4 * sizeof(unsigned char);
    std::vector<unsigned char> h_bitmap(bytes);

    // Warm-up pass
    bitmap_fn(h_bitmap.data(), dim, threads);

    volatile unsigned char sink = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int iter = 0; iter < iters; iter++)
    {
        bitmap_fn(h_bitmap.data(), dim, threads);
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

static void benchmark_cpu(int dim, dim3 threads, int iters, float gpuBestMs)
{
    time_cpu_shared_bitmap("CPU (single-thread)", dim, threads, iters, gpuBestMs,
        [](unsigned char *ptr, int d, dim3 blk) {
            const float period = 128.0f;
            const int bx = static_cast<int>(blk.x);
            const int by = static_cast<int>(blk.y);
            for (int y = 0; y < d; y++)
            {
                int srcY = (y / by) * by + (by - 1 - (y % by));
                float sy = std::sin(srcY * 2.0f * PI / period) + 1.0f;
                for (int x = 0; x < d; x++)
                {
                    int srcX = (x / bx) * bx + (bx - 1 - (x % bx));
                    float sx = std::sin(srcX * 2.0f * PI / period) + 1.0f;
                    int offset = x + y * d;
                    ptr[offset * 4 + 0] = 0;
                    ptr[offset * 4 + 1] = static_cast<unsigned char>(255.0f * sx * sy / 4.0f);
                    ptr[offset * 4 + 2] = 0;
                    ptr[offset * 4 + 3] = 255;
                }
            }
        });
}

static void benchmark_cpu_openmp(int dim, dim3 threads, int iters, float gpuBestMs)
{
#ifdef _OPENMP
    char label[48];
    snprintf(label, sizeof(label), "CPU (OpenMP %d threads)", omp_get_max_threads());
    time_cpu_shared_bitmap(label, dim, threads, iters, gpuBestMs,
        [](unsigned char *ptr, int d, dim3 blk) {
            const float period = 128.0f;
            const int bx = static_cast<int>(blk.x);
            const int by = static_cast<int>(blk.y);
            #pragma omp parallel for schedule(static)
            for (int y = 0; y < d; y++)
            {
                int srcY = (y / by) * by + (by - 1 - (y % by));
                float sy = std::sin(srcY * 2.0f * PI / period) + 1.0f;
                for (int x = 0; x < d; x++)
                {
                    int srcX = (x / bx) * bx + (bx - 1 - (x % bx));
                    float sx = std::sin(srcX * 2.0f * PI / period) + 1.0f;
                    int offset = x + y * d;
                    ptr[offset * 4 + 0] = 0;
                    ptr[offset * 4 + 1] = static_cast<unsigned char>(255.0f * sx * sy / 4.0f);
                    ptr[offset * 4 + 2] = 0;
                    ptr[offset * 4 + 3] = 255;
                }
            }
        });
#else
    (void)dim; (void)threads; (void)iters; (void)gpuBestMs;
    printf("  CPU (OpenMP)             | skipped (_OPENMP not enabled)\n");
#endif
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
    HANDLE_ERROR(cudaOccupancyMaxPotentialBlockSizeVariableSMem(
        &minGridSize, &blockSize, kernel, shared_bitmap_mem_bytes, 256));
    HANDLE_ERROR(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &activeBlocksPerSM, kernel, blockSize, shared_bitmap_mem_bytes(blockSize)));

    const dim3 threads = make_2d_block(blockSize);
    printf("Occupancy API selected blockSize=%d (%ux%u), minGridSize=%d, activeBlocksPerSM=%d\n",
           blockSize, threads.x, threads.y, minGridSize, activeBlocksPerSM);

    // 1. Pageable host memory (CPUBitmap allocates with new[])
    CPUBitmap bitmap(DIM, DIM);
    run_shared_bitmap("Pageable", bitmap.get_ptr(), DIM, threads);

    // 2. Pinned (page-locked) host memory (cudaMallocHost)
    {
        nvtx3::scoped_range r("Pinned Host Alloc/Free");
        const size_t bytes = static_cast<size_t>(DIM) * DIM * 4 * sizeof(unsigned char);
        unsigned char *h_pinned = nullptr;
        HANDLE_ERROR(cudaMallocHost((void **)&h_pinned, bytes));

        run_shared_bitmap("Pinned", h_pinned, DIM, threads);

        HANDLE_ERROR(cudaFreeHost(h_pinned));
    }

    // 3. Sweep block sizes using CUDA Events (100 iterations by default, or 1 launch each with --ncu)
    const int iters = ncuMode ? 1 : BENCH_ITERS;
    float gpuBestMs = benchmark_block_sizes(DIM, iters, !ncuMode);

    // 4. CPU single-thread & OpenMP parallel benchmarks vs. best GPU kernel
    const size_t bytes = static_cast<size_t>(DIM) * DIM * 4 * sizeof(unsigned char);
    printf("\n--- CPU vs GPU Comparison (%d iterations, DIM=%dx%d) ---\n", iters, DIM, DIM);
    printf("  %-24s | avg=%.4f ms | bw=%.1f GB/s | gpu_speedup=1.0x\n",
           "GPU (best kernel)", gpuBestMs,
           (static_cast<double>(bytes) / 1e9) / (gpuBestMs / 1000.0));
    benchmark_cpu(DIM, threads, iters, gpuBestMs);
    benchmark_cpu_openmp(DIM, threads, iters, gpuBestMs);

    if (showGui)
    {
        bitmap.display_and_exit();
    }

    return 0;
}
