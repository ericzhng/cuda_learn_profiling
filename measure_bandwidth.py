#!/usr/bin/env python3
"""
Benchmark actual CPU (+ System RAM) and GPU memory & compute bandwidths.
"""

import argparse
import os
import time
import warnings
from multiprocessing import Array, Process

import numpy as np
import numpy.typing as npt

# ---------------------------------------------------------------------------
# CPU & System RAM benchmarks
# ---------------------------------------------------------------------------


def _ram_worker(worker_id, n_elements, iterations, results):
    # Allocate arrays larger than L3 cache per worker so traffic hits system RAM
    a = np.ones(n_elements, dtype=np.float64)
    b = np.empty_like(a)

    # Warm-up pass to page-in memory
    np.copyto(b, a)

    start = time.perf_counter()
    for _ in range(iterations):
        np.copyto(b, a)  # Reads 'a' (8B) + Writes 'b' (8B) = 16B per element
    elapsed = time.perf_counter() - start

    total_bytes = n_elements * 8 * 2 * iterations
    results[worker_id] = (total_bytes / 1e9) / elapsed


def measure_cpu_ram_bandwidth(mb_per_core=128, iterations=20):
    cores = os.cpu_count() or 4
    n_elements = (mb_per_core * 1024 * 1024) // 8
    results = Array("d", cores)

    processes = [
        Process(target=_ram_worker, args=(i, n_elements, iterations, results))
        for i in range(cores)
    ]
    for p in processes:
        p.start()
    for p in processes:
        p.join()

    return sum(float(results[i]) for i in range(cores)), cores


def measure_cpu_compute(
    size: int = 4096,
    iterations: int = 5,
    dtype: npt.DTypeLike = np.float32,
) -> float:
    a = np.random.rand(size, size).astype(dtype)
    b = np.random.rand(size, size).astype(dtype)

    # Warm-up
    _ = a @ b

    start = time.perf_counter()
    for _ in range(iterations):
        _ = a @ b
    elapsed = time.perf_counter() - start

    # FLOPs for N x N GEMM = 2 * N^3
    total_flops = iterations * 2 * (size**3)
    return (total_flops / 1e9) / elapsed


# ---------------------------------------------------------------------------
# GPU benchmarks (PyTorch CUDA)
# ---------------------------------------------------------------------------


def measure_gpu_d2d_bandwidth(size_mb=512, iterations=50):
    import torch

    n_elements = (size_mb * 1024 * 1024) // 4
    src = torch.ones(n_elements, dtype=torch.float32, device="cuda")
    dst = torch.empty_like(src)

    # Warm-up
    for _ in range(5):
        dst.copy_(src)
    torch.cuda.synchronize()

    stream = torch.cuda.current_stream()
    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)

    start_ev.record(stream)
    for _ in range(iterations):
        dst.copy_(src)  # 4B read + 4B write = 8B per element
    end_ev.record(stream)
    torch.cuda.synchronize()

    elapsed_s = start_ev.elapsed_time(end_ev) / 1000.0
    total_bytes = n_elements * 4 * 2 * iterations
    return (total_bytes / 1e9) / elapsed_s


def measure_gpu_pcie_bandwidth(size_mb=256, iterations=20, pinned=True):
    import torch

    n_elements = (size_mb * 1024 * 1024) // 4
    h_buf = torch.ones(n_elements, dtype=torch.float32, pin_memory=pinned)
    d_buf = torch.empty(n_elements, dtype=torch.float32, device="cuda")

    # Warm-up
    d_buf.copy_(h_buf)
    h_buf.copy_(d_buf)
    torch.cuda.synchronize()

    # Host-to-Device
    start = time.perf_counter()
    for _ in range(iterations):
        d_buf.copy_(h_buf)
    torch.cuda.synchronize()
    h2d_s = time.perf_counter() - start

    # Device-to-Host
    start = time.perf_counter()
    for _ in range(iterations):
        h_buf.copy_(d_buf)
    torch.cuda.synchronize()
    d2h_s = time.perf_counter() - start

    total_bytes = n_elements * 4 * iterations
    return (total_bytes / 1e9) / h2d_s, (total_bytes / 1e9) / d2h_s


def measure_gpu_compute(size=8192, iterations=20, dtype_name="fp32"):
    import torch

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    if dtype_name == "fp32":
        dtype = torch.float32
        torch.backends.cuda.matmul.allow_tf32 = False
    elif dtype_name == "tf32":
        dtype = torch.float32
        torch.backends.cuda.matmul.allow_tf32 = True
    elif dtype_name == "fp16":
        dtype = torch.float16
    else:
        raise ValueError(f"Unsupported dtype: {dtype_name}")

    try:
        a = torch.randn(size, size, dtype=dtype, device="cuda")
        b = torch.randn(size, size, dtype=dtype, device="cuda")

        # Warm-up
        for _ in range(5):
            _ = torch.matmul(a, b)
        torch.cuda.synchronize()

        stream = torch.cuda.current_stream()
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)

        start_ev.record(stream)
        for _ in range(iterations):
            _ = torch.matmul(a, b)
        end_ev.record(stream)
        torch.cuda.synchronize()

        elapsed_s = start_ev.elapsed_time(end_ev) / 1000.0
        total_flops = iterations * 2 * (size**3)
        return (total_flops / 1e9) / elapsed_s
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def main():
    parser = argparse.ArgumentParser(
        description="Measure actual CPU (+ RAM) and GPU memory & compute bandwidths."
    )
    parser.add_argument(
        "--skip-cpu", action="store_true", help="Skip CPU/RAM benchmarks."
    )
    parser.add_argument("--skip-gpu", action="store_true", help="Skip GPU benchmarks.")
    args = parser.parse_args()

    ram_bw = fp32_gflops = fp64_gflops = None
    if not args.skip_cpu:
        print("=" * 64)
        print("ACTUAL CPU & SYSTEM RAM BENCHMARK")
        print("=" * 64)
        ram_bw, cores = measure_cpu_ram_bandwidth()
        print(f"System RAM BW ({cores} workers) : {ram_bw:.2f} GB/s")

        fp32_gflops = measure_cpu_compute(dtype=np.float32)
        print(f"CPU Compute FP32 (GEMM)     : {fp32_gflops:,.2f} GFLOPS")
        print(f"CPU Ridge Point (FP32)      : {fp32_gflops / ram_bw:.2f} FLOPs/byte")

        fp64_gflops = measure_cpu_compute(dtype=np.float64)
        print(f"CPU Compute FP64 (GEMM)     : {fp64_gflops:,.2f} GFLOPS")
        print(f"CPU Ridge Point (FP64)      : {fp64_gflops / ram_bw:.2f} FLOPs/byte")

    if not args.skip_gpu:
        print()
        print("=" * 64)
        print("ACTUAL GPU BENCHMARK")
        print("=" * 64)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                import torch
            has_cuda = torch.cuda.is_available()
        except ImportError:
            has_cuda = False

        if not has_cuda:
            print("No CUDA-capable GPU available (or PyTorch CUDA not installed).")
            return

        name = torch.cuda.get_device_name(0)
        print(f"Device                      : {name}")

        d2d_bw = measure_gpu_d2d_bandwidth()
        print(f"VRAM D2D Memory BW          : {d2d_bw:.2f} GB/s")

        h2d_bw, d2h_bw = measure_gpu_pcie_bandwidth(pinned=True)
        print(f"PCIe H2D BW (pinned)        : {h2d_bw:.2f} GB/s")
        print(f"PCIe D2H BW (pinned)        : {d2h_bw:.2f} GB/s")

        gpu_fp32 = measure_gpu_compute(dtype_name="fp32")
        gpu_fp32_ridge = gpu_fp32 / d2d_bw
        print(
            f"GPU Compute FP32 (CUDA)     : {gpu_fp32:,.2f} GFLOPS ({gpu_fp32 / 1000:.2f} TFLOPS)"
        )
        print(f"GPU Ridge Point (FP32)      : {gpu_fp32_ridge:.2f} FLOPs/byte")

        gpu_fp16 = measure_gpu_compute(dtype_name="fp16")
        gpu_fp16_ridge = gpu_fp16 / d2d_bw
        print(
            f"GPU Compute FP16 (Tensor)   : {gpu_fp16:,.2f} GFLOPS ({gpu_fp16 / 1000:.2f} TFLOPS)"
        )
        print(f"GPU Ridge Point (FP16)      : {gpu_fp16_ridge:.2f} FLOPs/byte")

        if ram_bw is not None and fp32_gflops is not None:
            cpu_fp32_ridge = fp32_gflops / ram_bw
            print()
            print("=" * 64)
            print("MEASURED ROOFLINE SUMMARY (FP32)")
            print("=" * 64)
            print(
                f"Memory BW Ratio (VRAM/RAM)  : {d2d_bw / ram_bw:.1f}x ({d2d_bw:.1f} vs {ram_bw:.1f} GB/s)"
            )
            print(
                f"Compute Ratio (GPU/CPU)     : {gpu_fp32 / fp32_gflops:.1f}x ({gpu_fp32:,.0f} vs {fp32_gflops:,.0f} GFLOPS)"
            )
            print(
                f"Ridge Point (GPU vs CPU)    : {gpu_fp32_ridge:.1f} vs {cpu_fp32_ridge:.1f} FLOPs/byte"
            )


if __name__ == "__main__":
    main()
