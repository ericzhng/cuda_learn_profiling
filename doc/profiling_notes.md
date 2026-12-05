# CUDA Profiling Notes: Context Warm-Up, Allocation & Host Memory Transfers

Observations from profiling [add_loop_gpu.cu](../src/ex1_add/add_loop_gpu.cu) (`N = 1 << 22`, ~16.78 MB per `int` array) on an NVIDIA GeForce RTX 3080 with Nsight Systems (`nsys`).

## 1. Why `Device Alloc` and `H2D Transfer` Dominate Initial Runs

In an un-warmed run using standard pageable host memory (`std::vector<int>`):

| Phase (NVTX Range) | Observed Time | Why |
| --- | --- | --- |
| `Device Alloc` | ~206.6 ms | First `cudaMalloc` triggers **lazy CUDA context initialization** (72.5 ms in `cudaMalloc` alone + WDDM/profiler setup). Subsequent `cudaMalloc` calls take only ~63–148 µs. |
| `Kernel: add` (CPU range) | ~50.4 ms | `cuLibraryLoadData` spends ~49.9 ms loading the kernel module on first launch; actual GPU kernel execution is only **73.4 µs**. |
| `H2D Transfer` | ~10.5 ms (9.06 ms GPU) | Moves **33.55 MB** over PCIe (~3.7 GB/s) using pageable host memory, which requires staging through internal pinned buffers. |
| `D2H Transfer` | ~3.9 ms (3.52 ms GPU) | Moves **16.78 MB** back over PCIe (~4.8 GB/s). |

### Key Takeaways
- **Cold-start vs. steady-state**: Never include the very first CUDA API call in allocation or kernel timing. Call `cudaFree(0)` (and optionally a warm-up kernel) before timed/profiled regions.
- **PCIe vs. VRAM bandwidth**: Kernel compute runs inside GPU VRAM (~685 GB/s observed here, 73.4 µs), whereas H2D/D2H transfers cross the PCIe bus (~120× slower for low-arithmetic-intensity kernels like vector add).
- **Pageable vs. Pinned Host Memory**:
  - **Pageable** (`new` / `std::vector`): OS can swap pages; CUDA driver must copy into an internal pinned staging buffer before DMA.
  - **Pinned** (`cudaMallocHost` / `cudaHostAlloc`): Page-locked host memory allows direct GPU DMA, significantly increasing H2D/D2H bandwidth (and enabling asynchronous `cudaMemcpyAsync` overlap with streams).

## 2. Measured Comparison: Warm-Up & Pageable vs. Pinned (`nsys` Results)

After adding `warmup_cuda()` (`cudaFree(0)` + 1-thread dummy kernel launch) and running both `Pageable` (`std::vector<int>`) and `Pinned` (`cudaMallocHost`) in [add_loop_gpu.cu](../src/ex1_add/add_loop_gpu.cu):

| NVTX Range | Before Warm-Up (ms) | Pageable After Warm-Up (ms) | Pinned After Warm-Up (ms) |
| --- | --- | --- | --- |
| `CUDA Warmup` | — | 221.69 | — |
| `Device Alloc` | 206.57 | **0.35** | **0.20** |
| `Kernel: add` (CPU range) | 50.36 | **0.42** | **0.22** |
| `H2D Transfer` (33.55 MB) | 10.49 | 7.01 | **6.62** |
| `D2H Transfer` (16.78 MB) | 3.87 | 2.96 | **2.56** |
| `Device Free` | 0.62 | 0.46 | 0.65 |

### Takeaways from the Comparison
1. **Warm-up eliminates cold-start skew**: `Device Alloc` dropped from `206.57 ms` to `0.20–0.35 ms`, and the `Kernel: add` CPU range dropped from `50.36 ms` to `0.22–0.42 ms`.
2. **Pinned transfers are faster, but `cudaMallocHost`/`cudaFreeHost` has its own cost**:
   - Pinned H2D (`6.62 ms` vs `7.01 ms`) and D2H (`2.56 ms` vs `2.96 ms`) saved ~`0.79 ms` total on this WDDM system.
   - However, `cudaMallocHost` (5.18 ms) + `cudaFreeHost` (2.90 ms) cost ~`8.07 ms`.
   - **Rule of thumb**: Allocate pinned buffers once and **reuse** them across many iterations (or use `cudaMemcpyAsync` with CUDA streams), rather than allocating/freeing pinned memory for a single one-shot transfer.
