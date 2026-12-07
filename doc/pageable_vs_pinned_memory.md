# Pageable vs. Pinned Host Memory in CUDA

## Summary

**Pinned (page-locked) memory (`cudaMallocHost`) is faster only in Host-to-Device (`H2D`) and Device-to-Host (`D2H`) transfers** — not during GPU kernel execution.

| Execution Phase | Faster Option | Why |
| --- | --- | --- |
| `H2D Transfer` / `D2H Transfer` | **Pinned** (~1.5x–3x faster) | Direct PCIe DMA without a temporary CPU staging copy |
| `Kernel` execution | **Identical** | Kernels operate on device VRAM (`cudaMalloc`), not host RAM |
| `Host Alloc` / `Host Free` | **Pageable** (much faster) | `cudaMallocHost` must lock physical pages and map them for DMA |
| `Host Init` / `CPU Verify & Print` | **Roughly the same** | Both reside in normal CPU-cached RAM |

---

## Step-by-Step Breakdown

1. **`H2D Transfer` & `D2H Transfer` (`cudaMemcpy` / `cudaMemcpyAsync`)**
   - **Pageable (`std::vector`, `new[]`, `malloc`):** The OS virtual memory manager can page out or relocate these pages at any time, so the GPU DMA engine cannot safely read or write them directly. The CUDA driver must allocate a temporary internal pinned staging buffer, copy data on the CPU between your pageable buffer and the staging buffer, and then DMA over PCIe.
   - **Pinned (`cudaMallocHost`):** Physical pages are locked in RAM and registered with the GPU's DMA engine. Transfers run directly over PCIe without the extra CPU staging copy, and true asynchronous overlap (`cudaMemcpyAsync` + kernels on separate CUDA streams) is only possible with pinned host memory.

2. **`Kernel` Execution**
   - Standard CUDA kernels read from and write to **device memory** (`cudaMalloc`). Once data is on the GPU, kernel execution speed is identical whether the host buffer was pageable or pinned.
   - *(Note: Zero-copy / mapped pinned memory accessed directly by a kernel over PCIe is much slower than device VRAM and is only useful in specialized cases.)*

3. **Host Allocation & Deallocation (`cudaMallocHost` / `cudaFreeHost`)**
   - Allocating and freeing pinned memory is significantly slower than `new[]` or `std::vector` because the OS kernel must lock physical pages and update GPU page tables.
   - Pinning excessive amounts of host memory reduces the physical RAM available for OS paging and can degrade overall system performance.

4. **CPU Processing (`Host Init`, `CPU Verify & Print`)**
   - Both pageable and pinned buffers are cached in CPU L1/L2/L3, so CPU read/write throughput is similar. (`cudaMallocHost` can avoid first-touch page faults during initialization because physical pages are already committed at allocation time.)

---

## Practical Rule of Thumb

- **Use Pageable memory** for one-off transfers or when host allocation/deallocation happens frequently.
- **Use Pinned memory** when you **allocate once and reuse** the host buffer across many H2D/D2H transfers (e.g., streaming batches, training loops, or overlapping `cudaMemcpyAsync` with kernels on multiple streams).
- **When the kernel dominates runtime (compute-bound):** Speeding up a short transfer has minimal impact on total runtime — **unless** you pipeline batches across CUDA streams, where pinned memory enables `cudaMemcpyAsync` to overlap H2D/D2H transfers with kernel execution and hide transfer latency.

## Observing in Nsight Systems (`nsys`)

When comparing `Pageable` vs. `Pinned` in an `nsys` timeline:
- Compare `H2D Transfer` / `D2H Transfer` durations and `cuda_gpu_mem_time_sum` (pinned shows higher PCIe bandwidth).
- Check `Kernel` duration (identical between both modes).
- Check `Pinned Host Alloc/Free` (`cudaMallocHost` / `cudaFreeHost`) to see the host-side allocation cost.
