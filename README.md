# CUDA Learning

CUDA exercises and examples built with CMake, linking the bundled OpenGL/GLUT dependencies in `extern/GL` when needed.

## Project Structure

- `CMakeLists.txt` — Root CMake configuration (`CXX` + `CUDA`, C++17 / CUDA 17, `extern_gl` and `cuda_common` targets)
- `src/CMakeLists.txt` — Automatically discovers `*.cu` files under `src/` and creates an executable for each
- `src/common/` — Shared helper headers (`book.h`, `cpu_anim.h`, `cpu_bitmap.h`, `gpu_anim.h`)
- `src/ex1_add/` — Vector addition example (`add_loop_gpu.cu`)
- `src/ex2_julia/` — Julia set fractal example (`julia_gpu.cu`)
- `src/ex3_dot/` — Dot product with shared-memory reduction (`dot.cu`)
- `extern/GL/` — Bundled GLUT headers, `.lib`, and `.dll` files for Windows (`glut64`/`glut32`)
- `build/bin/` — Output directory for compiled executables and copied runtime DLLs

## Prerequisites

- **NVIDIA CUDA Toolkit** (verified with CUDA 13.0)
- **CMake** 3.20 or newer (3.24+ for `CMAKE_CUDA_ARCHITECTURES=native`; 4.2+ for `Visual Studio 18 2026`)
- **Windows**: Visual Studio 2026 (MSVC `cl.exe`) and optionally **Ninja**
- **Linux**: GCC/Clang + system OpenGL and GLUT (`freeglut3-dev`)

## Build and Run (Windows)

### Option 1: Visual Studio 2026 Generator

From PowerShell or Command Prompt:

```powershell
cmake -S . -B build -G "Visual Studio 18 2026" -A x64
cmake --build build --config Release
.\build\bin\Release\add_loop_gpu.exe
.\build\bin\Release\julia_gpu.exe        # add --gui to display the fractal window
.\build\bin\Release\dot.exe
```

### Option 2: Ninja + Visual Studio Developer Environment

From **x64 Native Tools Command Prompt for VS 2026**, or from a regular Command Prompt after initializing `vcvars64.bat`:

```bat
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"
cmake -S . -B build -G Ninja
cmake --build build
.\build\bin\add_loop_gpu.exe
.\build\bin\julia_gpu.exe
.\build\bin\dot.exe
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
   compute-sanitizer --tool memcheck .\build\bin\Debug\add_loop_gpu.exe
   ```

   Other useful sanitizer tools: `--tool racecheck`, `--tool initcheck`, `--tool synccheck`.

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
   "C:\Program Files\NVIDIA Corporation\Nsight Systems 2025.3.2\target-windows-x64\nsys.exe" profile --stats=true --force-overwrite=true -o build\add_loop_gpu_profile .\build\bin\RelWithDebInfo\add_loop_gpu.exe
   "C:\Program Files\NVIDIA Corporation\Nsight Systems 2025.3.2\target-windows-x64\nsys.exe" profile --stats=true --force-overwrite=true -o build\julia_gpu_profile .\build\bin\RelWithDebInfo\julia_gpu.exe
   "C:\Program Files\NVIDIA Corporation\Nsight Systems 2025.3.2\target-windows-x64\nsys.exe" profile --stats=true --force-overwrite=true -o build\dot_profile .\build\bin\RelWithDebInfo\dot.exe
   ```

   This prints `cuda_api_sum`, `cuda_gpu_kern_sum`, and `cuda_gpu_mem_time_sum` in the terminal and writes `build\add_loop_gpu_profile.nsys-rep` (or `build\julia_gpu_profile.nsys-rep`).

3. **Inspect the timeline in the GUI**:
   - Open `build\add_loop_gpu_profile.nsys-rep` in **Nsight Systems** to inspect CPU/GPU overlap, kernel durations, and memory transfers.

4. **Optional: Annotate phases with NVTX**:
   Include `<nvtx3/nvtx3.hpp>` (available via `CUDA::nvtx3`) in your `.cu` file:
   ```cpp
   #include <nvtx3/nvtx3.hpp>
   // ...
   nvtx3::scoped_range r("My Kernel Phase");
   ```
   NVTX ranges will appear automatically in the Nsight Systems timeline and `nvtx_sum` report.

## Benchmarking & Kernel Analysis (CUDA Events + Nsight Compute)

`add_loop_gpu.exe`, `julia_gpu.exe`, and `dot.exe` all include a CUDA Event sweep across block sizes `{64, 128, 256, 512, 1024}`:

1. **Run the 100-iteration CUDA Event benchmark**:

   ```bat
   .\build\bin\RelWithDebInfo\add_loop_gpu.exe
   .\build\bin\RelWithDebInfo\julia_gpu.exe
   .\build\bin\RelWithDebInfo\dot.exe
   ```

   Pass `--gui` to `julia_gpu.exe` if you also want to open the GLUT window and view the rendered Julia set.

2. **Profile 1 launch per block size with Nsight Compute (`ncu`)**:

   Run from an **Administrator** Command Prompt (required for GPU hardware performance counters):

   ```bat
   ncu --section Occupancy --section MemoryWorkloadAnalysis --section LaunchStats --launch-skip 3 --launch-count 5 -f -o build\add_loop_ncu .\build\bin\RelWithDebInfo\add_loop_gpu.exe --ncu
   ncu --section Occupancy --section MemoryWorkloadAnalysis --section LaunchStats --launch-skip 3 --launch-count 5 -f -o build\julia_ncu .\build\bin\RelWithDebInfo\julia_gpu.exe --ncu
   ncu --section Occupancy --section MemoryWorkloadAnalysis --section LaunchStats --launch-skip 2 --launch-count 5 -f -o build\dot_ncu .\build\bin\RelWithDebInfo\dot.exe --ncu
   ```

   - `--ncu` runs 1 launch per block size (`64`, `128`, `256`, `512`, `1024`).
   - `--launch-skip 3` skips `CUDA Warmup`, `Pageable`, and `Pinned` (`--launch-skip 2` for `dot.exe`, which skips `CUDA Warmup` and `Pageable`), so `--launch-count 5` captures all 5 block-size candidates cleanly.
   - Open `build\add_loop_ncu.ncu-rep` in **NVIDIA Nsight Compute** to inspect **Achieved vs. Theoretical Occupancy**, **Memory Throughput (%)**, and **Registers / Shared Memory per Thread**.
