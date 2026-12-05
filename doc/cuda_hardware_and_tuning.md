# CUDA Hardware Hierarchy, Occupancy & Block Size Tuning (RTX 3080)

A practical guide to how CUDA threads, warps, blocks, and Streaming Multiprocessors (SMs) map onto hardware, using the **NVIDIA GeForce RTX 3080 10 GB** (Ampere, `sm_86`) and [add_loop_gpu.cu](../src/ex1_add/add_loop_gpu.cu) as a concrete example.

![CUDA RTX 3080 Execution Hierarchy](cuda_rtx3080_hierarchy.jpg)

---

## 1. Execution Hierarchy: Thread → Warp → Block → SM

| Level | Scope | Key Properties |
| --- | --- | --- |
| **Thread** | Single execution lane (`tid`) | Has private registers and executes the kernel body. |
| **Warp** | **32 threads** | The **hardware scheduling unit**. Consecutive threads execute in lockstep (SIMT). Non-multiples of 32 leave lanes idle. |
| **Block** | Up to **1,024 threads** | Assigned **together to one SM**. Threads in a block can share `__shared__` memory and call `__syncthreads()`. Blocks run independently and cannot synchronize with each other. |
| **SM** | Physical processor cluster | Holds multiple resident blocks/warps and switches between ready warps in zero cycles to hide VRAM latency. |

---

## 2. RTX 3080 10 GB Hardware Limits (Ampere `sm_86`)

| Resource | RTX 3080 (`sm_86`) Limit |
| --- | --- |
| **SMs on GPU** | **68 SMs** (128 CUDA cores/SM = 8,704 FP32 cores) |
| **Max resident threads / SM** | **1,536 threads** (48 warps) |
| **Max resident blocks / SM** | **16 blocks** |
| **Max threads / block** | **1,024 threads** (32 warps) |
| **Registers / SM** | **65,536** 32-bit registers (max 255 / thread) |
| **Shared memory / SM** | Up to **100 KB** (48 KB default; up to 99 KB/block opt-in) |
| **Max concurrent threads (GPU)** | `68 × 1,536 =` **104,448 threads** (3,264 warps) |

### Resident Threads vs. CUDA Cores
`104,448` is how many threads can be **resident and scheduled** across the 68 SMs at once—not how many execute in a single clock cycle (`8,704` CUDA cores). Keeping ~12× more resident threads than cores allows each SM to immediately switch to another ready warp whenever one warp stalls waiting on global memory.

---

## 3. How Waves Work (`add_loop_gpu.cu` Example)

In [add_loop_gpu.cu](../src/ex1_add/add_loop_gpu.cu) with `N = 4,194,304` and `THREADS_PER_BLOCK = 256`:

1. **Blocks launched**: `4,194,304 / 256 = 16,384` blocks (`8` warps per block).
2. **Blocks per SM**: `1,536 / 256 = 6` blocks fit on each SM (`6 ≤ 16` block limit).
3. **1 Wave across 68 SMs**: `68 × 6 = 408` blocks (`104,448` threads) active concurrently.
4. **Total Waves**: `16,384 / 408 ≈ 40.16` waves.

*(Note: Hardware does not wait for an entire wave to finish; as soon as any block completes on an SM, the next waiting block is scheduled immediately.)*

---

## 4. Computing Occupancy

**Occupancy** is the ratio of **active warps per SM** to the **maximum warps per SM** (`48` on `sm_86`):

$$\text{Occupancy} = \frac{\text{Active Blocks/SM} \times \text{Warps/Block}}{48}$$

**Active Blocks/SM** is bounded by the **minimum** of four SM limits:
1. **Thread limit**: $\lfloor 1{,}536 / \text{threads\_per\_block} \rfloor$
2. **Block limit**: $16$ blocks/SM
3. **Register limit**: $\lfloor 65{,}536 / (\text{regs\_per\_thread} \times \text{threads\_per\_block}) \rfloor$
4. **Shared memory limit**: $\lfloor \text{SM\_shared\_mem} / \text{shared\_mem\_per\_block} \rfloor$

### Concrete Examples on RTX 3080 (`sm_86`)

| Block Size | Limiting Factor | Active Blocks / SM | Active Warps / SM | Occupancy |
| --- | --- | --- | --- | --- |
| `1` thread (e.g. `<<<N, 1>>>`) | 16-block/SM cap | 16 | 16 (1 thread each) | **1.0%** (`16 / 1536`) |
| `128` threads | 1,536-thread cap | 12 | 48 | **100%** |
| `256` threads (~16 regs) | 1,536-thread cap | 6 | 48 | **100%** |
| `512` threads | 1,536-thread cap | 3 | 48 | **100%** |
| `1024` threads | 1,536-thread cap | 1 | 32 | **66.7%** |
| `256` threads (`64` regs/thread) | 65,536-register cap | 4 | 32 | **66.7%** |

---

## 5. Tuning `THREADS_PER_BLOCK`

1. **Start with `128` or `256`**: Always use a multiple of `32`. On Ampere (`sm_86`), `128`, `256`, and `512` can all reach 100% occupancy; avoid `1024` unless required by a block-wide reduction.
2. **Use the CUDA Occupancy API** to pick a block size automatically for a kernel's register/shared-memory footprint:
   ```cpp
   int minGridSize = 0, blockSize = 0;
   HANDLE_ERROR( cudaOccupancyMaxPotentialBlockSize( &minGridSize, &blockSize, add, 0, 0 ) );
   int gridSize = (N + blockSize - 1) / blockSize;
   add<<<gridSize, blockSize>>>( dev_a, dev_b, dev_c, N );
   ```
   You can also query `cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocks, add, blockSize, 0)` directly.
3. **Benchmark candidates (`64`, `128`, `256`, `512`, `1024`) with CUDA Events**:
   - Warm up first, then average 50–100 iterations using `cudaEventRecord` + `cudaEventElapsedTime` (avoiding CPU-side launch/sync noise).
4. **Inspect bottlenecks in Nsight Compute (`ncu`)**:
   - Check **Achieved Occupancy**, **Memory Throughput (%)**, and **Register / Shared Memory per Thread**. If register pressure limits occupancy, try `128` threads/block or `__launch_bounds__(256)`.

---

## 6. Registers per Thread (`regs/thread`)

- **Register width**: Every GPU general-purpose register is **32 bits (4 bytes)**.
  - `int` / `float` = **1 register**
  - `double` / `int64_t` / 64-bit pointers (`const int *a`) = **2 registers**
- **Compiler allocation, not 1-to-1 with variables**: `ptxas` allocates registers for *simultaneously live values*, reusing registers once a variable goes out of scope, while also using registers for hidden address math (`a + tid`), inlined `__device__` calls, and unrolled loops.
- **Debug (`-G`) vs. Release**: `-G` disables optimizations and uses many more registers than `Release` / `RelWithDebInfo`.
- **Spilling**: Exceeding `255` registers/thread (or a `__launch_bounds__` cap) spills excess values to slow local memory.
- **Inspecting with `-Xptxas=-v`** (enabled in [CMakeLists.txt](../CMakeLists.txt)):
  ```text
  ptxas info    : Function properties for _Z3addPKiS0_Pii
      0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
  ptxas info    : Used 12 registers, used 0 barriers, 380 bytes cmem[0]
  ```

---

## 7. Why `1 << 22` and `128` vs. `256` Threads/Block

- **`1 << 22` ($2^{22} = 4{,}194{,}304$)**: Bitwise left shift by 22 gives $4{,}194{,}304$ elements ($\times 4\text{ bytes} = 16\text{ MiB}$), which divides evenly by `256` ($2^8$) into `16,384` blocks with no tail block.
- **Does `128` threads/block halve the waves?** **No.**
  - At `128` threads/block, `12` blocks/SM × `68` SMs = `816` concurrent blocks/wave, **but** total blocks launched also doubles (`4,194,304 / 128 = 32,768` blocks).
  - `32,768 / 816 ≈ 40.16` waves — identical to `256` threads/block (`16,384 / 408 ≈ 40.16`), because both keep `1,536` threads/SM (`104,448` total) resident.
  - `128` and `256` perform nearly identically for `add_loop_gpu`; `128` helps mainly when register/shared-memory pressure limits larger blocks, while `256` can reduce overhead in `__shared__` reductions.

---

## 8. CUDA Cores vs. Memory Bandwidth & More SMs vs. More Cores

### When Do CUDA Cores Limit Performance?
On the RTX 3080 (**29.8 TFLOPS** FP32 across 8,704 cores, **760 GB/s** VRAM):
$$\text{Balance Point} = \frac{29{,}800\text{ GFLOP/s}}{760\text{ GB/s}} \approx \mathbf{39\text{ ops / byte}}$$

- **Memory-bound ($< 39\text{ ops/byte}$)** — e.g., `add_loop_gpu` (`1` op / `12` bytes = `0.083` ops/byte): CUDA cores wait on VRAM; more CUDA cores will not speed it up—only higher memory bandwidth or better data reuse helps.
- **Compute-bound ($\ge 39\text{ ops/byte}$)** — e.g., dense GEMM, N-body physics, ray tracing: total CUDA cores (and Tensor Cores) directly determine throughput.

### More SMs vs. More CUDA Cores per SM
Within a generation (e.g., Ampere `sm_86` with 128 cores/SM), more CUDA cores come from **more SMs**. Scaling via **more SMs** is generally stronger because each SM adds warp schedulers, `+65,536` registers, `+100 KB` shared memory/L1, and `+1,536` resident threads to hide memory latency.
