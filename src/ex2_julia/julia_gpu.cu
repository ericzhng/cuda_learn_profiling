
#include "../common/book.h"
#include "../common/cpu_bitmap.h"
#include <nvtx3/nvtx3.hpp>
#include <string>

constexpr int DIM = 1000;
constexpr int BENCH_ITERS = 100;

struct cuComplex
{
    float r;
    float i;
    __device__ cuComplex(float a, float b) : r(a), i(b) {}
    __device__ float magnitude2(void)
    {
        return r * r + i * i;
    }
    __device__ cuComplex operator*(const cuComplex &a)
    {
        return cuComplex(r * a.r - i * a.i, i * a.r + r * a.i);
    }
    __device__ cuComplex operator+(const cuComplex &a)
    {
        return cuComplex(r + a.r, i + a.i);
    }
};

__device__ int julia(int x, int y)
{
    const float scale = 1.5f;
    float jx = scale * (float)(DIM / 2 - x) / (DIM / 2);
    float jy = scale * (float)(DIM / 2 - y) / (DIM / 2);

    cuComplex c(-0.8f, 0.156f);
    cuComplex a(jx, jy);

    for (int i = 0; i < 200; i++)
    {
        a = a * a + c;
        if (a.magnitude2() > 1000.0f)
            return 0;
    }

    return 1;
}

__global__ void kernel(unsigned char *ptr, int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    int total = dim * dim;

    for (int offset = idx; offset < total; offset += stride)
    {
        int x = offset % dim;
        int y = offset / dim;

        int juliaValue = julia(x, y);
        ptr[offset * 4 + 0] = 255 * juliaValue;
        ptr[offset * 4 + 1] = 0;
        ptr[offset * 4 + 2] = 0;
        ptr[offset * 4 + 3] = 255;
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

static void run_julia(const char *mode, unsigned char *h_bitmap, int dim, int blockSize)
{
    nvtx3::scoped_range mode_range(mode);
    const int totalPixels = dim * dim;
    const size_t bytes = static_cast<size_t>(totalPixels) * 4 * sizeof(unsigned char);
    unsigned char *dev_bitmap = nullptr;

    {
        nvtx3::scoped_range r(std::string("Device Alloc (") + mode + ")");
        HANDLE_ERROR(cudaMalloc((void **)&dev_bitmap, bytes));
    }

    {
        nvtx3::scoped_range r(std::string("Kernel: julia (") + mode + ")");
        const int blocks = (totalPixels + blockSize - 1) / blockSize;
        kernel<<<blocks, blockSize>>>(dev_bitmap, dim);
        HANDLE_ERROR(cudaGetLastError());
        HANDLE_ERROR(cudaDeviceSynchronize());
    }

    {
        nvtx3::scoped_range r(std::string("D2H Transfer (") + mode + ")");
        HANDLE_ERROR(cudaMemcpy(h_bitmap, dev_bitmap, bytes, cudaMemcpyDeviceToHost));
    }

    {
        nvtx3::scoped_range r(std::string("Verify & Print (") + mode + ")");
        int inSetCount = 0;
        int errors = 0;
        for (int i = 0; i < totalPixels; i++)
        {
            unsigned char rVal = h_bitmap[i * 4 + 0];
            unsigned char gVal = h_bitmap[i * 4 + 1];
            unsigned char bVal = h_bitmap[i * 4 + 2];
            unsigned char aVal = h_bitmap[i * 4 + 3];
            if ((rVal != 0 && rVal != 255) || gVal != 0 || bVal != 0 || aVal != 255)
            {
                errors++;
            }
            if (rVal == 255)
            {
                inSetCount++;
            }
        }
        printf("[%s] Verified %d pixels (in_set=%d, errors=%d)\n",
               mode, totalPixels, inSetCount, errors);
    }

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
    const int candidates[] = {64, 128, 256, 512, 1024};

    unsigned char *dev_bitmap = nullptr;
    HANDLE_ERROR(cudaMalloc((void **)&dev_bitmap, bytes));

    cudaEvent_t start, stop;
    HANDLE_ERROR(cudaEventCreate(&start));
    HANDLE_ERROR(cudaEventCreate(&stop));

    printf("\n--- CUDA Event Benchmark (%d iterations, DIM=%dx%d) ---\n", iters, dim, dim);
    int bestBlockSize = 0;
    float bestMs = 1e9f;

    for (int bs : candidates)
    {
        const int blocks = (totalPixels + bs - 1) / bs;

        if (perBlockWarmup)
        {
            kernel<<<blocks, bs>>>(dev_bitmap, dim);
            HANDLE_ERROR(cudaGetLastError());
            HANDLE_ERROR(cudaDeviceSynchronize());
        }

        HANDLE_ERROR(cudaEventRecord(start));
        for (int iter = 0; iter < iters; iter++)
        {
            kernel<<<blocks, bs>>>(dev_bitmap, dim);
        }
        HANDLE_ERROR(cudaEventRecord(stop));
        HANDLE_ERROR(cudaEventSynchronize(stop));

        float totalMs = 0.0f;
        HANDLE_ERROR(cudaEventElapsedTime(&totalMs, start, stop));
        float avgMs = totalMs / iters;
        double bwGBs = total_gb / (avgMs / 1000.0);

        printf("  blockSize=%4d | blocks=%6d | avg=%.4f ms | bw=%.1f GB/s\n",
               bs, blocks, avgMs, bwGBs);

        if (avgMs < bestMs)
        {
            bestMs = avgMs;
            bestBlockSize = bs;
        }
    }
    printf("Best blockSize: %d (%.4f ms)\n", bestBlockSize, bestMs);

    HANDLE_ERROR(cudaEventDestroy(start));
    HANDLE_ERROR(cudaEventDestroy(stop));
    HANDLE_ERROR(cudaFree(dev_bitmap));
    return bestMs;
}

int main(int argc, char **argv)
{
    const bool ncuMode = (argc > 1 && std::string(argv[1]) == "--ncu");
    const bool showGui = (argc > 1 && std::string(argv[1]) == "--gui");

    warmup_cuda();

    int minGridSize = 0, blockSize = 0, activeBlocksPerSM = 0;
    HANDLE_ERROR(cudaOccupancyMaxPotentialBlockSize(&minGridSize, &blockSize, kernel, 0, 256));
    HANDLE_ERROR(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&activeBlocksPerSM, kernel, blockSize, 0));
    printf("Occupancy API selected blockSize=%d, minGridSize=%d, activeBlocksPerSM=%d\n",
           blockSize, minGridSize, activeBlocksPerSM);

    // 1. Pageable host memory (CPUBitmap allocates with new[])
    CPUBitmap bitmap(DIM, DIM);
    run_julia("Pageable", bitmap.get_ptr(), DIM, blockSize);

    // 2. Pinned (page-locked) host memory (cudaMallocHost)
    {
        nvtx3::scoped_range r("Pinned Host Alloc/Free");
        const size_t bytes = static_cast<size_t>(DIM) * DIM * 4 * sizeof(unsigned char);
        unsigned char *h_pinned = nullptr;
        HANDLE_ERROR(cudaMallocHost((void **)&h_pinned, bytes));

        run_julia("Pinned", h_pinned, DIM, blockSize);

        HANDLE_ERROR(cudaFreeHost(h_pinned));
    }

    // 3. Sweep block sizes using CUDA Events (100 iterations by default, or 1 launch each with --ncu)
    const int iters = ncuMode ? 1 : BENCH_ITERS;
    benchmark_block_sizes(DIM, iters, !ncuMode);

    if (showGui)
    {
        bitmap.display_and_exit();
    }

    return 0;
}
