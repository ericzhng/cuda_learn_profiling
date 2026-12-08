# CUDA Learning

CUDA exercises and examples built with CMake, linking the bundled OpenGL/GLUT dependencies in `extern/GL` when needed.

## Project Structure

- `CMakeLists.txt` — Root CMake configuration (`CXX` + `CUDA`, C++17 / CUDA 17, `extern_gl` and `cuda_common` targets)
- `src/CMakeLists.txt` — Automatically discovers `*.cu` files under `src/` and creates an executable for each
- `src/common/` — Shared helper headers (`book.h`, `cpu_anim.h`, `cpu_bitmap.h`, `gpu_anim.h`)
- `src/ex*/` — CUDA exercise directories (listed under [Examples](#examples))
- `doc/` — Notes on CUDA hardware, profiling, [pageable vs. pinned memory](doc/pageable_vs_pinned_memory.md), and [resource & roofline analysis](doc/resource_and_roofline_analysis.md)
- `extern/GL/` — Bundled GLUT headers, `.lib`, and `.dll` files for Windows (`glut64`/`glut32`)
- `build/bin/` — Output directory for compiled executables and copied runtime DLLs

### Examples

All examples support a 5-candidate block-size sweep, CPU/OpenMP comparison, and `--ncu` (`ncu --launch-skip 2`), unless noted otherwise:

| Target | Source | Description | Flags |
| --- | --- | --- | --- |
| `add_loop_gpu` | `src/ex1_add/add_loop_gpu.cu` | Vector addition | `--ncu` |
| `julia_gpu` | `src/ex2_julia/julia_gpu.cu` | Julia set fractal | `--ncu`, `--gui` |
| `dot` | `src/ex3_dot/dot.cu` | Dot product with dynamic shared-memory reduction | `--ncu` |
| `shared_bitmap` | `src/ex4_shared_bitmap/shared_bitmap.cu` | 2D shared-memory bitmap with tile reversal (2D block-size sweep) | `--ncu`, `--gui` |
| `ripple` | `src/ex5_ripple/ripple.cu` | Ripple pattern; `--gui` animates it until Esc (2D block-size sweep) | `--ncu`, `--gui` |
| `ray` | `src/ex6_ray/ray.cu` | Sphere ray tracer, scene in **constant** memory (2D block-size sweep) | `--ncu`, `--gui` |
| `ray_noconst` | `src/ex6_ray/ray_noconst.cu` | Same ray tracer, scene in **global** memory (2D block-size sweep) | `--ncu`, `--gui` |

The two ray tracers share `src/ex6_ray/ray_common.h` and render the same scene, so their benchmark output can be compared directly.

## Prerequisites

- **NVIDIA CUDA Toolkit** (verified with CUDA 13.0)
- **CMake** 3.20 or newer (3.24+ for `CMAKE_CUDA_ARCHITECTURES=native`; 4.2+ for `Visual Studio 18 2026`)
- **Windows**: Visual Studio 2026 (MSVC `cl.exe`) and optionally **Ninja**
- **Linux**: GCC/Clang + system OpenGL and GLUT (`freeglut3-dev`)

## Build and Run (Windows)

### Option 1: Visual Studio 2026 Generator

From Command Prompt:

```bat
set target=dot
cmake -S . -B build -G "Visual Studio 18 2026" -A x64
cmake --build build --config Release
.\build\bin\Release\%target%.exe
REM Add --gui for bitmap examples to display the window
```

### Option 2: Ninja + Visual Studio Developer Environment

From **x64 Native Tools Command Prompt for VS 2026**, or from a regular Command Prompt after initializing `vcvars64.bat`:

```bat
set target=dot
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
cmake -S . -B build -G Ninja
cmake --build build
.\build\bin\%target%.exe
```

> **Troubleshooting**:
>
> - **`Failed to preprocess host compiler properties`**: If another `cl.exe` is on `PATH` and `vcvars64.bat` was not called, `nvcc` will pick up the wrong `cl.exe`. Clear the failed `build` directory (`rmdir /s /q build`), run `vcvars64.bat` first (or use the Visual Studio 2026 generator), and re-run CMake.
> - **`fatal error C1902: Program database manager mismatch`**: Configure with embedded debug info:
>   ```bat
>   cmake -S . -B build -G Ninja -DCMAKE_POLICY_DEFAULT_CMP0141=NEW -DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded
>   ```

## Adding New Examples

Place any new `.cu` file under `src/` (for example, `src/ex3_example/my_kernel.cu`). CMake (`CONFIGURE_DEPENDS`) will automatically detect it on the next build, link `cuda_common` (including `src/common` and `extern/GL`), and copy `glut64.dll` next to the generated executable in `build/bin/`.

## Debugging a CUDA Program

`CMakeLists.txt` automatically enables CUDA device debug symbols (`-G`) in `Debug` builds.

1. **Configure and build in `Debug` mode (Visual Studio 2026)**:

   ```bat
   cmake -S . -B build -G "Visual Studio 18 2026" -A x64
   cmake --build build --config Debug
   ```

2. **Check for GPU memory/race/sync errors with `compute-sanitizer`**:

   ```bat
   set target=dot
   compute-sanitizer --tool memcheck .\build\bin\Debug\%target%.exe
   compute-sanitizer --tool racecheck .\build\bin\Debug\%target%.exe
   compute-sanitizer --tool initcheck .\build\bin\Debug\%target%.exe
   compute-sanitizer --tool synccheck .\build\bin\Debug\%target%.exe
   ```

   What each tool reports:
   - **`memcheck`**: Out-of-bounds global/shared/local memory accesses, misaligned accesses, invalid device pointers, and device-side memory leaks.
   - **`racecheck`**: Shared-memory data-access hazards (RAW, WAW, WAR races) between threads within the same block.
   - **`initcheck`**: Reads from uninitialized device global memory (for example, forgetting `cudaMemset` or reading unwritten buffer elements).
   - **`synccheck`**: Invalid or divergent thread synchronization (for example, calling `__syncthreads()` inside a conditional branch where not all threads in the block arrive).

   > **Note (Windows WDDM)**: If `compute-sanitizer` reports `Failed to initialize WDDM debugger interface`, run `EnableDebuggerInterface.bat` (from the CUDA Toolkit) once in an **Administrator** Command Prompt and reboot if prompted.

3. **Step-through debugging in Visual Studio**:
   - Open `build\cuda_learning.sln` in Visual Studio 2026.
   - Select the `Debug` configuration, right-click your target (e.g., `add_loop_gpu`) → **Set as Startup Project**.
   - Set breakpoints in `.cu` files and start debugging with **Extensions → Nsight → Start CUDA Debugging (Next-Gen)** (or `F5` for host C++ debugging).

## Profiling a CUDA Program

`CMakeLists.txt` enables `-lineinfo` in non-Debug builds (`ENABLE_CUDA_LINEINFO=ON` by default) and links `CUDA::nvtx3` so you can profile optimized kernels with source line attribution and NVTX markers.

1. **Configure and build in `RelWithDebInfo` (or `Release`) mode (Visual Studio 2026)**:

   ```bat
   cmake -S . -B build -G "Visual Studio 18 2026" -A x64
   cmake --build build --config RelWithDebInfo --clean-first
   ```

2. **Capture a trace and print summary stats with Nsight Systems (`nsys`)**:

   ```bat
   set target=dot
   "C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.5.2\target-windows-x64\nsys.exe" profile --stats=true --force-overwrite=true -o build\%target%_profile .\build\bin\RelWithDebInfo\%target%.exe
   ```

   This prints `cuda_api_sum`, `cuda_gpu_kern_sum`, and `cuda_gpu_mem_time_sum` in the terminal and writes `build\%target%_profile.nsys-rep`.

3. **Inspect the timeline in the GUI**:
   - Open `build\%target%_profile.nsys-rep` in **Nsight Systems** to inspect CPU/GPU overlap, kernel durations, and memory transfers.

4. **Optional: Annotate phases with NVTX**:
   Include `<nvtx3/nvtx3.hpp>` (available via `CUDA::nvtx3`) in your `.cu` file:
   ```cpp
   #include <nvtx3/nvtx3.hpp>
   // ...
   nvtx3::scoped_range r("My Kernel Phase");
   ```
   NVTX ranges will appear automatically in the Nsight Systems timeline and `nvtx_sum` report.

## Benchmarking & Kernel Analysis (CUDA Events + Nsight Compute)

The examples include a CUDA Event sweep across 5 block-size candidates (`{64, 128, 256, 512, 1024}` threads per block):

1. **Run the 100-iteration CUDA Event benchmark**:

   ```bat
   set target=dot
   .\build\bin\RelWithDebInfo\%target%.exe
   ```

   Pass `--gui` to bitmap examples if you also want to open the GLUT window and view the rendered image.

2. **Profile 1 launch per block size with Nsight Compute (`ncu`)**:

   Run from an **Administrator** Command Prompt (required for GPU hardware performance counters):

   ```bat
   set target=dot
   "C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.4.0\target\windows-desktop-win7-x64\ncu.exe" --section Occupancy --section MemoryWorkloadAnalysis --section LaunchStats --launch-skip 2 --launch-count 5 -f -o build\%target%_ncu .\build\bin\RelWithDebInfo\%target%.exe --ncu
   ```

   - `--ncu` runs 1 launch per block-size candidate (`64`, `128`, `256`, `512`, `1024` threads).
   - `--launch-skip 2` skips the initial 2 launches (`CUDA Warmup` and `Pageable`), so `--launch-count 5` captures all 5 block-size candidates cleanly.
   - Open `build\%target%_ncu.ncu-rep` in **NVIDIA Nsight Compute** to inspect **Achieved vs. Theoretical Occupancy**, **Memory Throughput (%)**, and **Registers / Shared Memory per Thread**.
