# CUDA Learning

CUDA exercises and examples built with CMake, linking the bundled OpenGL/GLUT dependencies in `extern/GL` when needed.

## Project Structure

- `CMakeLists.txt` — Root CMake configuration (`CXX` + `CUDA`, C++17 / CUDA 17, `extern_gl` and `cuda_common` targets)
- `src/CMakeLists.txt` — Automatically discovers `*.cu` files under `src/` and creates an executable for each
- `src/common/` — Shared helper headers (`book.h`, `cpu_anim.h`, `cpu_bitmap.h`, `gpu_anim.h`)
- `src/ex1_add/` — Vector addition example (`add_loop_gpu.cu`)
- `extern/GL/` — Bundled GLUT headers, `.lib`, and `.dll` files for Windows (`glut64`/`glut32`)
- `build/bin/` — Output directory for compiled executables and copied runtime DLLs

## Prerequisites

- **NVIDIA CUDA Toolkit** (verified with CUDA 13.0)
- **CMake** 3.20 or newer (3.24+ recommended for `CMAKE_CUDA_ARCHITECTURES=native`)
- **Windows**: Visual Studio 2022 (MSVC `cl.exe`) and optionally **Ninja**
- **Linux**: GCC/Clang + system OpenGL and GLUT (`freeglut3-dev`)

## Build and Run (Windows)

### Option 1: Visual Studio 2022 Generator

From PowerShell or Command Prompt:

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
.\build\bin\Release\add_loop_gpu.exe
```

### Option 2: Ninja + Visual Studio Developer Environment

From **x64 Native Tools Command Prompt for VS 2022** (or after calling `vcvars64.bat`):

```bat
cmake -S . -B build -G Ninja
cmake --build build
.\build\bin\add_loop_gpu.exe
```

> **Note**: If you see `fatal error C1902: Program database manager mismatch`, configure with embedded debug info:
> ```bat
> cmake -S . -B build -G Ninja -DCMAKE_POLICY_DEFAULT_CMP0141=NEW -DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded
> ```

## Adding New Examples

Place any new `.cu` file under `src/` (for example, `src/ex2_julia/julia_gpu.cu`). CMake (`CONFIGURE_DEPENDS`) will automatically detect it on the next build, link `cuda_common` (including `src/common` and `extern/GL`), and copy `glut64.dll` next to the generated executable in `build/bin/`.
