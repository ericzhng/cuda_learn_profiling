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
#include <vector>

constexpr int N = 1 << 22;  // ~4.19M elements (~16 MB per array) for measurable profiling
constexpr int THREADS_PER_BLOCK = 256;

__global__ void add( const int *a, const int *b, int *c, int n ) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        c[tid] = a[tid] + b[tid];
    }
}

int main( void ) {
    nvtx3::scoped_range app_range("add_loop_gpu");

    const size_t bytes = static_cast<size_t>(N) * sizeof(int);
    std::vector<int> a(N), b(N), c(N);
    int *dev_a = nullptr, *dev_b = nullptr, *dev_c = nullptr;

    {
        nvtx3::scoped_range r("Host Init");
        for (int i = 0; i < N; i++) {
            a[i] = -i;
            b[i] = i * i;
        }
    }

    {
        nvtx3::scoped_range r("Device Alloc");
        HANDLE_ERROR( cudaMalloc( (void**)&dev_a, bytes ) );
        HANDLE_ERROR( cudaMalloc( (void**)&dev_b, bytes ) );
        HANDLE_ERROR( cudaMalloc( (void**)&dev_c, bytes ) );
    }

    {
        nvtx3::scoped_range r("H2D Transfer");
        HANDLE_ERROR( cudaMemcpy( dev_a, a.data(), bytes, cudaMemcpyHostToDevice ) );
        HANDLE_ERROR( cudaMemcpy( dev_b, b.data(), bytes, cudaMemcpyHostToDevice ) );
    }

    {
        nvtx3::scoped_range r("Kernel: add");
        const int blocks = (N + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
        add<<<blocks, THREADS_PER_BLOCK>>>( dev_a, dev_b, dev_c, N );
        HANDLE_ERROR( cudaGetLastError() );
        HANDLE_ERROR( cudaDeviceSynchronize() );
    }

    {
        nvtx3::scoped_range r("D2H Transfer");
        HANDLE_ERROR( cudaMemcpy( c.data(), dev_c, bytes, cudaMemcpyDeviceToHost ) );
    }

    {
        nvtx3::scoped_range r("Verify & Print");
        int errors = 0;
        for (int i = 0; i < N; i++) {
            if (c[i] != a[i] + b[i]) {
                errors++;
            }
        }
        for (int i = 0; i < 10; i++) {
            printf( "%d + %d = %d\n", a[i], b[i], c[i] );
        }
        printf( "Verified %d elements (%d errors)\n", N, errors );
    }

    {
        nvtx3::scoped_range r("Device Free");
        HANDLE_ERROR( cudaFree( dev_a ) );
        HANDLE_ERROR( cudaFree( dev_b ) );
        HANDLE_ERROR( cudaFree( dev_c ) );
    }

    return 0;
}
