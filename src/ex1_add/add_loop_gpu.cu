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
#include <nvtx3/nvtx3.hpp>
#include <string>
#include <vector>

constexpr int N = 1 << 22;  // ~4.19M elements (~16.78 MB per array)

__global__ void add( const int *a, const int *b, int *c, int n ) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        c[tid] = a[tid] + b[tid];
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

    {
        nvtx3::scoped_range r(std::string("Verify & Print (") + mode + ")");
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

    {
        nvtx3::scoped_range r(std::string("Device Free (") + mode + ")");
        HANDLE_ERROR( cudaFree( dev_a ) );
        HANDLE_ERROR( cudaFree( dev_b ) );
        HANDLE_ERROR( cudaFree( dev_c ) );
    }
}

int main( void ) {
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

    return 0;
}
