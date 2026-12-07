# Project Instructions

---

## Part I: Project-Specific Configuration

### 1. Project Overview & Tech Stack

- **Project Name:** cuda_learning
- **Core Purpose:** Examples and code for learning CUDA programming, debugging, and profiling.
- **Languages & Standards:**
  - Python: 3.11+
  - C++: C++20
- **Target Platforms:** Windows 11 (MSVC/CUDA), Linux (GCC/HPC), macOS

### 2. Environment & Exact Commands

Always use these exact commands and flags rather than guessing defaults:

- **Environment Activation:** `conda activate env_api`
- **Python Linter & Formatter:**
  ```bash
  ruff check src/ examples/ scripts/ tests/
  ruff format --check src/ examples/ scripts/ tests/
  ```
- **Python Type Checker:**
  ```bash
  mypy --strict src/
  ```
- **Python Unit Tests:**
  ```bash
  pytest -q
  ```
- **C++ Configure & Build:**
  ```bash
  cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo
  cmake --build build --parallel
  ```
- **C++ Tests & Static Analysis:**
  ```bash
  ctest --test-dir build --output-on-failure
  ```

### 3. Repository Layout & "Do Not Touch" Zones

- **Active Directories:**
  - `src/`
  - `tests/`
  - `examples/`
  - `scripts/`
  - `docs/`
- **Do Not Touch (Read-Only / Excluded):**
  - `third_party/`, `external/`, `extern/`
  - `build/`, `*.egg-info/`
  - `.ruff_cache/`, `.mypy_cache/`, `.pytest_cache/`
  - `results/`
  - `legacy/`

### 4. Numerical, Domain & Error-Handling Conventions

- **Floating-Point Precision:** Default to `float64` / `double` on CPU; use `float32` for GPU/rendering buffers by default.
- **Units & Coordinate Systems:** SI units (m, kg, s, N, Pa) everywhere; right-handed Z-up; document units in docstrings.
- **Array / Tensor Shapes:** Document shapes/dimensions for all non-scalar arrays and tensors in docstrings (e.g., `(N, 3)`). Omit dimensions for scalars.
- **Error Handling:** Never silently swallow exceptions or return magic error codes without logging/raising. Validate input shapes, finite values (`NaN`/`Inf`), and boundary conditions at public API boundaries.
- **Determinism:** Pin random seeds in tests and benchmarks; avoid wall-clock dependencies or live network calls in unit tests.

### 5. Modular & Local Context

- Follow any subdirectory instruction files (`GEMINI.md`, `CLAUDE.md`, or `AGENTS.md`, e.g., in `cpp/`, `python/`, `cuda/`) and path-scoped rules (such as `.claude/rules/`) when working in those areas.
- Keep machine-specific or personal overrides (such as local environment paths) in untracked local override files (e.g., `CLAUDE.local.md`) rather than modifying this shared file.

---

## Part II: Universal Engineering Standards

### 6. Git, Commit Discipline & `.gitignore`

- **Commit in clear, logical groups** as you progress. Never bundle unrelated changes (refactoring, features, formatting fixes, tests) into a single commit.
- Verify each logical unit passes its build, lint, type check, and tests before committing.
- Use Conventional Commits: `<type>(<scope>): <concise summary>` (e.g., `feat(mesh): add hexahedral element loader`, `fix(io): handle empty input files`, `test(core): add stiffness matrix unit tests`).
- Never commit build artifacts, temporary logs, large binary outputs, or credentials/secrets.

#### `.gitignore` Maintenance

When initializing a repository or introducing new tools/outputs, ensure `.gitignore` exists at the repo root and covers all relevant categories below:

- **Python Core & Packaging:** `__pycache__/`, `*.py[cod]`, `*.egg-info/`, `.venv/`, `venv/`, `dist/`, `*.whl`
- **Python Tooling & Test Runs (`ruff`, `mypy`, `pytest`):** `.ruff_cache/`, `.mypy_cache/`, `.dmypy.json`, `dmypy.json`, `.pytest_cache/`, `pytestdebug.log`, `.coverage`, `.coverage.*`, `htmlcov/`, `coverage.xml`, `junit.xml`, `.hypothesis/`, `.tox/`, `.nox/`
- **C++ / CMake:** `build/`, `out/`, `CMakeFiles/`, `CMakeCache.txt`, `cmake_install.cmake`, `compile_commands.json`, `*.o`, `*.obj`, `*.a`, `*.lib`, `*.so`, `*.dylib`, `*.dll`, `*.exe`, `*.pdb`, `*.ilk`, `*.exp`
- **CUDA:** `*.cubin`, `*.ptx`, `*.fatbin`, `*.nvcc*`
- **IDEs, Agents & OS:** `.vscode/`, `.idea/`, `CLAUDE.local.md`, `.claude/settings.local.json`, `*.swp`, `*.swo`, `.DS_Store`, `Thumbs.db`
- **Simulation, ML & Secrets:** `results/`, `*.log`, `.env`, `.env.*`, `*.vtk`, `*.vtu`, `*.h5`, `*.hdf5`, `*.pt`, `*.pth`, `*.ckpt`

### 7. File Headers & Documentation (Python & C++)

Every new Python and C++ source/header file must start with a header comment containing author, contact, copyright, and the actual current date (`YYYY-MM-DD`, never a literal placeholder). All public modules, classes, structs, functions, and methods must be documented.

#### Python Header & Docstrings (Google Style / PEP 257)

- Include main purpose, example usage (when helpful), author, contact, copyright, and date.
- Document array/tensor shapes (skip dimensions for scalars). Do not repeat default argument values in docstring descriptions if already declared in the function signature.

```python
"""Brief one-line summary of the module.

Longer description of the module's purpose if needed.

Example:
    >>> from package.module import main_func
    >>> result = main_func(data)

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Copyright: Copyright (c) 2026 Hui Zhang. All rights reserved.
Date: YYYY-MM-DD
"""
```

#### C++ Header & Doxygen Comments

- Use `#pragma once` for headers and Doxygen-style comments (`/** ... */`) for all public classes, structs, and functions.

```cpp
/**
 * @file filename.hpp
 * @brief Brief one-line summary of the file.
 *
 * @author Hui Zhang
 * @contact buaa.zhanghui@gmail.com
 * @copyright Copyright (c) 2026 Hui Zhang. All rights reserved.
 * @date YYYY-MM-DD
 */
```

### 8. Quality Gates

Before declaring any task complete:

1. **Python:** Run `ruff check`, `ruff format --check`, `mypy`, and `pytest` using the exact commands in Section 2 (only targeting directories present in the repo). Add explicit type annotations to all new/modified signatures and attributes. Always write unit tests with `pytest` (not `unittest`, unless extending an existing `unittest` suite).
2. **C++:** Compile cleanly with warnings enabled (`-Wall -Wextra` on GCC/Clang or `/W4` on MSVC) with zero new warnings. Run `clang-format`/`clang-tidy` when configured, and pass `ctest`.

### 9. General Agent Guardrails

- **Verify before finishing:** Never claim a task is complete until all checks pass. If a check cannot be run, explicitly state why.
- **Minimal, focused diffs:** Do not reformat or refactor untouched code outside the current task's scope.
- **Ask before destructive or breaking actions:** Confirm before deleting files, running destructive Git commands (`git reset --hard`, `git push --force`), changing public APIs, or adding new third-party dependencies.
- **Keep docs in sync:** Update `README.md` or design docs whenever CLI flags, build steps, or public interfaces change.
