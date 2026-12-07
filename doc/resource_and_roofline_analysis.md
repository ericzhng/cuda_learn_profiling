# GPU Resource Computation & Roofline Analysis (RTX 3080)

A guide to computing per-SM occupancy, wave counts, FLOPs/Bytes, and **OPs/byte (arithmetic intensity)** on an **NVIDIA GeForce RTX 3080 10 GB (`sm_86`)**, comparing an unbounded grid against a fixed-block grid-stride loop (`MAX_BLOCKS = 512`, as in [dot.cu](../src/ex3_dot/dot.cu)).

---

## 1. Hardware Baselines (`sm_86` vs. `sm_120` vs. `sm_103`)

| Hardware Parameter | RTX 3080 10 GB (`sm_86`, Ampere) | RTX 5090 32 GB (`sm_120`, Blackwell) | NVIDIA B300 288 GB (`sm_103`, Blackwell Ultra) |
| --- | --- | --- | --- |
| **SMs on GPU** | 68 | 170 | Up to 160 |
| **CUDA Cores** | 8,704 (128 / SM) | 21,760 (128 / SM) | Up to 20,480 (128 / SM) |
| **Max resident threads / SM** | 1,536 (48 warps, 32 threads/warp) | 1,536 (48 warps, 32 threads/warp) | 2,048 (64 warps, 32 threads/warp) |
| **Max resident blocks / SM** | 16 | 32 | 32 |
| **Max concurrent threads (1 full wave)** | $68 \times 1{,}536 = 104{,}448$ | $170 \times 1{,}536 = 261{,}120$ | $160 \times 2{,}048 = 327{,}680$ |
| **Peak FP32 Throughput (non-Tensor)** | ~29.77 TFLOPS | ~104.8 TFLOPS | ~37 TFLOPS |
| **Peak Tensor Core FP16 / BF16 (Dense)** | ~119 TFLOPS | ~419 TFLOPS | ~2,250 TFLOPS (2.25 PF) |
| **Peak Tensor Core FP8 (Dense)** | — *(unsupported)* | ~838 TFLOPS | ~4,500 TFLOPS (4.5 PF) |
| **Peak Tensor Core FP4 (Dense)** | — *(unsupported)* | ~1,676 TOPS | ~13,500–15,000 TFLOPS |
| **Peak Memory Bandwidth** | ~760 GB/s (320-bit GDDR6X) | 1,792 GB/s (512-bit GDDR7) | ~8,000 GB/s (8 TB/s HBM3e) |
| **Ridge Point (FP32 non-Tensor)** | $29{,}770 / 760 \approx \mathbf{39.2\text{ FLOP/byte}}$ | $104{,}800 / 1{,}792 \approx \mathbf{58.5\text{ FLOP/byte}}$ | $37{,}000 / 8{,}000 \approx \mathbf{4.6\text{ FLOP/byte}}$ |
| **Ridge Point (FP16 Dense Tensor)** | $119{,}000 / 760 \approx \mathbf{156.6\text{ FLOP/byte}}$ | $419{,}000 / 1{,}792 \approx \mathbf{233.8\text{ FLOP/byte}}$ | $2{,}250{,}000 / 8{,}000 \approx \mathbf{281.3\text{ FLOP/byte}}$ |

*(Notes: On `sm_120` and `sm_103`, the 32-block/SM limit allows `B = 64` to reach **100% occupancy** — 24 blocks/SM on `sm_120` and 32 blocks/SM on `sm_103` — whereas `sm_86` caps `B = 64` at 16 blocks/SM = 66.7%. Sparse Tensor Core peaks are 2x the dense figures above on all three architectures.)*

---

## 2. Resource Formulas (for Block Size $B \in \{64, 128, 256, 512, 1024\}$)

1. **Warps / block:** $W = B / 32$
2. **Active blocks / SM:** $\min(16,\; \lfloor 1{,}536 / B \rfloor)$ *(assuming registers and shared memory do not cap lower; [dot.cu](../src/ex3_dot/dot.cu) uses 26 regs/thread and $\le 4\text{ KB}$ smem/block, so thread/block limits govern)*
3. **Active threads / SM:** $\text{Active blocks/SM} \times B$
4. **Theoretical Occupancy:** $\text{Active threads/SM} / 1{,}536$
5. **1-Wave capacity (GPU-wide):** $\text{Blocks/wave} = 68 \times \text{Active blocks/SM}$, $\text{Threads/wave} = 68 \times \text{Active threads/SM}$
6. **Total blocks launched:** $\lceil N / B \rceil$ (Case 1) or $\min(512, \lceil N / B \rceil)$ (Case 2)
7. **Waves:** $\text{Total blocks launched} / \text{Blocks/wave}$
8. **Work / thread:** $\text{Elements/thread} = N / (\text{Total blocks launched} \times B)$

---

## 3. Per-SM Occupancy Table

| Block Size ($B$) | Warps / Block | Limiting Factor | Active Blocks / SM | Active Threads / SM | Occupancy | Blocks / Wave | Threads / Wave |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **64** | 2 | 16-block/SM cap | 16 | 1,024 | **66.7%** | 1,088 | 69,632 |
| **128** | 4 | 1,536-thread/SM cap | 12 | 1,536 | **100.0%** | 816 | 104,448 |
| **256** | 8 | 1,536-thread/SM cap | 6 | 1,536 | **100.0%** | 408 | 104,448 |
| **512** | 16 | 1,536-thread/SM cap | 3 | 1,536 | **100.0%** | 204 | 104,448 |
| **1024** | 32 | 1,536-thread/SM cap | 1 | 1,024 | **66.7%** | 68 | 69,632 |

---

## 4. Grid Configurations ($N = 2^{22} = 4{,}194{,}304$)

### Case 1: No Limit on Number of Blocks ($\text{Grid} = N / B$)

| Block Size ($B$) | Blocks Launched | Total Threads | Elements / Thread | Waves |
| --- | --- | --- | --- | --- |
| **64** | 65,536 | 4,194,304 | 1 | **60.24** |
| **128** | 32,768 | 4,194,304 | 1 | **40.16** |
| **256** | 16,384 | 4,194,304 | 1 | **40.16** |
| **512** | 8,192 | 4,194,304 | 1 | **40.16** |
| **1024** | 4,096 | 4,194,304 | 1 | **60.24** |

### Case 2: `MAX_BLOCKS = 512` (Grid-Stride Loop, [dot.cu](../src/ex3_dot/dot.cu))

| Block Size ($B$) | Blocks Launched | Total Threads | Elements / Thread | Waves | Effective GPU Utilization Note |
| --- | --- | --- | --- | --- | --- |
| **64** | 512 | 32,768 | 128 | **0.47** | Underfills wave (512 < 1,088 blocks/wave → ~7.5 blocks/SM) |
| **128** | 512 | 65,536 | 64 | **0.63** | Underfills wave (512 < 816 blocks/wave → ~7.5 blocks/SM) |
| **256** | 512 | 131,072 | 32 | **1.25** | 1 full wave (408) + 104-block tail |
| **512** | 512 | 262,144 | 16 | **2.51** | 2 full waves + 104-block tail |
| **1024** | 512 | 524,288 | 8 | **7.53** | 7 full waves + 36-block tail |

---

## 5. FLOPs, Bytes, and OPs/Byte (Compute-Bound vs. Memory-Bound)

**Arithmetic Intensity ($\text{OPs/byte}$)** measures how many arithmetic operations a kernel performs per byte of global memory traffic:

$$\text{OPs/byte} = \frac{\text{Total Arithmetic Operations}}{\text{Total Global Memory Bytes (Read + Written)}}$$

Compare $\text{OPs/byte}$ against the GPU's **Roofline Ridge Point** ($\text{Peak TFLOP/s} \div \text{Peak GB/s} \approx \mathbf{39.2\text{ FLOP/byte}}$ on RTX 3080):
- **$\text{OPs/byte} < 39.2$ → Memory-bandwidth bound** (limited by VRAM bandwidth; optimize coalescing, shared-memory reuse, and reducing global traffic).
- **$\text{OPs/byte} > 39.2$ → Compute bound** (limited by SM execution units; optimize FMA throughput, reduce branch divergence, and keep occupancy high).

### Example 1: Dot Product ([dot.cu](../src/ex3_dot/dot.cu)) — Memory-Bound
For $N = 4{,}194{,}304$ `float` elements:
- **Global memory bytes:** $2 \times N \times 4\text{ B} = 33{,}554{,}432\text{ B}$ (**33.55 MB**) read ($a$ and $b$), plus $512 \times 4\text{ B} = 2\text{ KB}$ partial sums written (negligible).
- **FLOPs:** $2N = 8{,}388{,}608\text{ FLOPs}$ (`1 mul + 1 add` per element, plus $512 \times (B - 1)$ reduction adds in shared memory).
- **OPs/byte:**
  $$\frac{2N\text{ FLOPs}}{8N\text{ Bytes}} = \mathbf{0.25\text{ FLOP/byte}} \ll 39.2\text{ FLOP/byte} \implies \textbf{Memory-Bound}$$

### Example 2: Julia Set Fractal ([julia_gpu.cu](../src/ex2_julia/julia_gpu.cu)) — Compute-Bound
For $\text{DIM} = 1000$ ($1{,}000{,}000$ pixels):
- **Global memory bytes:** $0\text{ B}$ read, $4\text{ B}$ written per pixel (`RGBA` `unsigned char`), totaling $4{,}000{,}000\text{ B}$ (**4.00 MB**).
- **FLOPs:**
  - Coordinate setup: ~6 FLOPs/pixel.
  - Complex iteration (`a = a * a + c` and `magnitude2()`): ~11 FLOPs per iteration.
  - Pixels inside the Julia set (`47,616` pixels) run all $200$ iterations ($\approx 2{,}206\text{ FLOPs/pixel}$); escaping pixels run fewer iterations (e.g., ~20–50 on average, $\approx 220\text{–}550\text{ FLOPs/pixel}$).
- **OPs/byte:**
  $$\frac{220\text{–}2{,}206\text{ FLOPs}}{4\text{ Bytes}} \approx \mathbf{55\text{–}551\text{ FLOP/byte}} > 39.2\text{ FLOP/byte} \implies \textbf{Compute-Bound}$$

### Summary Comparison Across Examples

| Example | Ops / Element | Bytes / Element | OPs / Byte | Bottleneck |
| --- | --- | --- | --- | --- |
| [add_loop_gpu.cu](../src/ex1_add/add_loop_gpu.cu) | 1 int add | 12 B (2 reads + 1 write) | **0.083 OP/byte** | Memory-bound |
| [dot.cu](../src/ex3_dot/dot.cu) | 2 FLOPs | 8 B (2 reads) | **0.25 FLOP/byte** | Memory-bound |
| [julia_gpu.cu](../src/ex2_julia/julia_gpu.cu) | ~220–2,206 FLOPs | 4 B (1 write) | **55–551 FLOP/byte** | Compute-bound |

---

## 6. Understanding Waves, `MAX_BLOCKS = 512`, and Occupancy

### What is a Wave?
**1 wave** is the maximum number of blocks that can reside on all 68 SMs simultaneously:
$$\text{Blocks / Wave} = 68 \times \text{Active Blocks / SM}$$

### Why `MAX_BLOCKS = 512` Underfills or Leaves a Tail
Because `512` is a fixed power-of-2 cap (not a multiple of 68 SMs), it creates two regimes depending on block size $B$:

1. **`< 1` Wave (`B = 64` and `B = 128`) — Underfilling the GPU:**
   - At `B = 64`, 1 full wave is $68 \times 16 = 1{,}088$ blocks, but only `512` are launched (`0.47` waves). Each SM receives only $\sim 7.5$ blocks instead of `16`, leaving over half of each SM's capacity empty.
   - At `B = 128`, 1 full wave is $68 \times 12 = 816$ blocks (`0.63` waves, $\sim 7.5$ blocks/SM instead of `12`, $\sim 63\%$ of peak residency).
2. **`> 1` Wave (`B = 256, 512, 1024`) — Tail Effect:**
   - At `B = 256` (`1.25` waves, `408` blocks/wave): Wave 1 fills all 68 SMs (`408` blocks), leaving `104` blocks for a partial Wave 2 tail.
   - At `B = 512` (`2.51` waves, `204` blocks/wave): 2 full waves (`408` blocks) + `104`-block tail.
   - At `B = 1024` (`7.53` waves, `68` blocks/wave): 7 full waves (`476` blocks) + `36`-block tail (36 SMs run 1 block while 32 SMs sit idle).

### Full Waves vs. 100% Occupancy (Separate Concepts)
You need **both** to achieve 100% **achieved** occupancy across the GPU:
- **Theoretical Occupancy** is the **per-SM ceiling** ($\text{Active Threads / SM} \div 1{,}536$), determined by block size, registers/thread, and shared memory/block.
  - Filling a full wave does *not* guarantee 100% occupancy: at `B = 64` (`1,088` blocks/wave) or `B = 1024` (`68` blocks/wave), a full wave still only reaches **66.7%** occupancy (`1,024 / 1,536` threads/SM).
- **Full Waves** measure whether the grid supplies **enough blocks** to reach that ceiling across all 68 SMs.
  - 100% theoretical occupancy does *not* guarantee full utilization: at `B = 256` (100% theoretical occupancy, `408` blocks/wave), launching only `68` blocks (`1` block/SM) yields only **16.7%** achieved occupancy.

### How Total Wave Count Affects Efficiency
1. **Tail-effect amortization:** At `1.25` waves (`MAX_BLOCKS = 512`, `B = 256`), the `0.25`-wave tail can account for a large fraction of total runtime. At `40.16` waves (Case 1, `B = 256`), the `0.16`-wave tail is only $0.16 / 40.16 \approx 0.4\%$ of runtime.
2. **Too few waves (`< 1`):** Never fills the GPU even once, leaving SM slots idle.
3. **Too many tiny blocks:** Tens of thousands of small blocks add scheduling/teardown and per-block reduction overhead.
4. **Practical Rule of Thumb:** Avoid `< 1` wave and `1.x` waves. Aim for either many waves ($\ge 10\text{–}20+$ waves) or a small exact multiple of `Blocks / Wave` (e.g., $k \times 408$ blocks on RTX 3080 for `B = 256`, matching `cudaOccupancyMaxPotentialBlockSize`'s `minGridSize`) with a grid-stride loop.

---

## 7. Architectural Trade-Offs: RTX 5090 vs. NVIDIA B300

Even though both are Blackwell-generation GPUs, they are optimized for very different workloads:

### Non-Tensor FP32 Kernels
- **Memory-bound (`< 4.6 FLOP/byte`, e.g., [dot.cu](../src/ex3_dot/dot.cu) at `0.25 FLOP/byte`):** Both GPUs are limited by memory bandwidth, so **B300 is ~4.5x faster** (`8,000 GB/s` HBM3e vs. `1,792 GB/s` GDDR7).
- **Mid-intensity (`4.6 – 20.6 FLOP/byte`):** B300 hits its `37 TFLOPS` scalar FP32 ceiling while RTX 5090 is still scaling with bandwidth (`1,792 GB/s × AI`), overtaking B300 at `37,000 / 1,792 ≈ 20.6 FLOP/byte`.
- **Compute-bound (`> 20.6 FLOP/byte`, e.g., [julia_gpu.cu](../src/ex2_julia/julia_gpu.cu) at `55–551 FLOP/byte`):** **RTX 5090 is ~2.8x faster** (`~104.8 TFLOPS` vs. `~37 TFLOPS`).

### Tensor Core & Data-Center Workloads (Where B300 Dominates)
- **Tensor Core Throughput:** B300 delivers **~5.4x** higher dense FP16/BF16/FP8 performance than RTX 5090 (`2.25 PF` vs. `419 TF` at FP16; `4.5 PF` vs. `838 TF` at FP8) and **~8–9x** at dense FP4 (`13.5–15 PF` vs. `1.68 PF`).
- **Balanced Tensor Core Ridge Points:** Because B300 scales both Tensor Core compute (~5.4x) and HBM3e bandwidth (~4.5x) together, its FP16 Dense ridge point (`~281 FLOP/byte`) stays closely aligned with RTX 5090 (`~234 FLOP/byte`) — keeping large matrix multiplications compute-bound at much higher throughput while accelerating memory-bound LLM decode by ~4.5x.
- **Capacity & Scale:** **288 GB HBM3e** (9x RTX 5090's 32 GB) fits large models and KV caches on a single GPU, and high-speed **NVLink** connects 8-GPU to 72-GPU (`NVL72`) clusters into a unified pool (whereas RTX 5090 is limited to PCIe).
