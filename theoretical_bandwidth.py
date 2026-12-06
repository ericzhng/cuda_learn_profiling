#!/usr/bin/env python3
"""
Calculate theoretical memory and compute bandwidths for CPU (+ System RAM)
and NVIDIA GPU (if available).
"""

import argparse
import contextlib
import ctypes
import os
import platform
import subprocess
import warnings

# ---------------------------------------------------------------------------
# CPU & System RAM helpers
# ---------------------------------------------------------------------------


def get_windows_cpu_info():
    """Query CPU name, base clock (MHz), core counts, and SIMD support on Windows."""
    info = {
        "name": platform.processor() or "Unknown CPU",
        "base_mhz": None,
        "physical_cores": None,
        "logical_cores": os.cpu_count() or 1,
        "simd": "SSE2",
        "simd_bits": 128,
        "has_fma": False,
    }

    with contextlib.suppress(ImportError, OSError):
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        ) as key:
            info["name"] = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
            info["base_mhz"] = float(winreg.QueryValueEx(key, "~MHz")[0])

    # Detect SIMD support via kernel32.IsProcessorFeaturePresent
    # 10: PF_XMMI64_INSTRUCTIONS_AVAILABLE (SSE2)
    # 39: PF_AVX_INSTRUCTIONS_AVAILABLE
    # 40: PF_AVX2_INSTRUCTIONS_AVAILABLE
    # 41: PF_AVX512F_INSTRUCTIONS_AVAILABLE
    with contextlib.suppress(AttributeError, OSError):
        k32 = ctypes.windll.kernel32
        if k32.IsProcessorFeaturePresent(41):
            info["simd"] = "AVX-512"
            info["simd_bits"] = 512
            info["has_fma"] = True
        elif k32.IsProcessorFeaturePresent(40):
            info["simd"] = "AVX2 + FMA"
            info["simd_bits"] = 256
            info["has_fma"] = True
        elif k32.IsProcessorFeaturePresent(39):
            info["simd"] = "AVX"
            info["simd_bits"] = 256
            info["has_fma"] = False

    # Query physical core count via GetLogicalProcessorInformationEx (RelationProcessorCore = 0)
    with contextlib.suppress(AttributeError, OSError, ValueError):
        k32 = ctypes.windll.kernel32
        buf_len = ctypes.c_uint32(0)
        k32.GetLogicalProcessorInformationEx(0, None, ctypes.byref(buf_len))
        if buf_len.value > 0:
            buf = (ctypes.c_ubyte * buf_len.value)()
            if k32.GetLogicalProcessorInformationEx(0, buf, ctypes.byref(buf_len)):
                offset = 0
                cores = 0
                while offset < buf_len.value:
                    # SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX: Relationship (DWORD), Size (DWORD)
                    size = int.from_bytes(bytes(buf[offset + 4 : offset + 8]), "little")
                    cores += 1
                    offset += size
                if cores > 0:
                    info["physical_cores"] = cores

    if info["physical_cores"] is None:
        info["physical_cores"] = max(1, info["logical_cores"] // 2)

    return info


def get_linux_cpu_info():
    """Query CPU info from /proc/cpuinfo and lscpu on Linux."""
    info = {
        "name": platform.processor() or "Unknown CPU",
        "base_mhz": None,
        "physical_cores": None,
        "logical_cores": os.cpu_count() or 1,
        "simd": "SSE2",
        "simd_bits": 128,
        "has_fma": False,
    }
    with contextlib.suppress(OSError):
        with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
        for line in text.splitlines():
            if line.startswith("model name") and ":" in line:
                info["name"] = line.split(":", 1)[1].strip()
                break
        if "avx512f" in text:
            info["simd"], info["simd_bits"], info["has_fma"] = "AVX-512", 512, True
        elif "avx2" in text:
            info["simd"], info["simd_bits"], info["has_fma"] = (
                "AVX2 + FMA",
                256,
                ("fma" in text),
            )
        elif "avx " in text:
            info["simd"], info["simd_bits"], info["has_fma"] = "AVX", 256, False

    with contextlib.suppress(OSError, subprocess.SubprocessError, ValueError):
        out = subprocess.check_output(["lscpu"], text=True, stderr=subprocess.DEVNULL)
        cores_per_socket = sockets = max_mhz = None
        for line in out.splitlines():
            if "Core(s) per socket:" in line:
                cores_per_socket = int(line.split(":", 1)[1].strip())
            elif "Socket(s):" in line:
                sockets = int(line.split(":", 1)[1].strip())
            elif "CPU max MHz:" in line:
                max_mhz = float(line.split(":", 1)[1].strip())
        if cores_per_socket and sockets:
            info["physical_cores"] = cores_per_socket * sockets
        if max_mhz:
            info["base_mhz"] = max_mhz

    if info["physical_cores"] is None:
        info["physical_cores"] = max(1, info["logical_cores"] // 2)

    return info


def get_cpu_info():
    system = platform.system()
    if system == "Windows":
        return get_windows_cpu_info()
    elif system == "Linux":
        return get_linux_cpu_info()
    return {
        "name": platform.processor() or "Unknown CPU",
        "base_mhz": None,
        "physical_cores": max(1, (os.cpu_count() or 2) // 2),
        "logical_cores": os.cpu_count() or 1,
        "simd": "AVX2 + FMA",
        "simd_bits": 256,
        "has_fma": True,
    }


def get_system_ram_info():
    """Return total RAM (GB) and attempt to query DIMM speed (MT/s) & channel count."""
    total_gb = None
    dimm_speeds = []
    dimm_count = 0

    if platform.system() == "Windows":

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            total_gb = stat.ullTotalPhys / (1024**3)

        # Try PowerShell CIM query for DIMM speed (may be blocked in restricted environments)
        with contextlib.suppress(OSError, subprocess.SubprocessError, ValueError):
            cmd = [
                "powershell",
                "-NoProfile",
                "-Command",
                'Get-CimInstance Win32_PhysicalMemory | ForEach-Object { "$($_.ConfiguredClockSpeed),$($_.Speed)" }',
            ]
            out = subprocess.check_output(
                cmd, text=True, stderr=subprocess.DEVNULL, timeout=4
            )
            for line in out.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) == 2:
                    spd = (
                        int(parts[0])
                        if parts[0].isdigit() and int(parts[0]) > 0
                        else (int(parts[1]) if parts[1].isdigit() else 0)
                    )
                    if spd > 0:
                        dimm_speeds.append(spd)
                        dimm_count += 1
    elif platform.system() == "Linux":
        with (
            contextlib.suppress(OSError, ValueError),
            open("/proc/meminfo", encoding="utf-8") as f,
        ):
            for line in f:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    total_gb = kb / (1024**2)
                    break

    return {
        "total_gb": total_gb,
        "dimm_speeds": dimm_speeds,
        "dimm_count": dimm_count,
    }


# ---------------------------------------------------------------------------
# NVIDIA GPU helpers
# ---------------------------------------------------------------------------

# Mapping from CUDA Compute Capability (major, minor) -> FP32 CUDA cores per SM
CORES_PER_SM = {
    (5, 0): 128,
    (5, 2): 128,
    (5, 3): 128,  # Maxwell
    (6, 0): 64,
    (6, 1): 128,
    (6, 2): 128,  # Pascal
    (7, 0): 64,
    (7, 2): 64,
    (7, 5): 64,  # Volta / Turing
    (8, 0): 64,
    (8, 6): 128,
    (8, 7): 128,  # Ampere
    (8, 9): 128,  # Ada Lovelace
    (9, 0): 128,  # Hopper
    (10, 0): 128,
    (12, 0): 128,  # Blackwell
}


def get_gpu_theoretical_info():
    """Query NVIDIA GPU properties via PyTorch / NVML / nvidia-smi."""
    gpus = []

    # Try PyTorch + pynvml first
    with contextlib.suppress(ImportError, RuntimeError, OSError):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            import pynvml  # type: ignore[import-untyped]
            import torch

        if torch.cuda.is_available():
            pynvml.nvmlInit()
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                handle = pynvml.nvmlDeviceGetHandleByIndex(idx)

                bus_width_bits = pynvml.nvmlDeviceGetMemoryBusWidth(handle)
                max_sm_mhz = pynvml.nvmlDeviceGetMaxClockInfo(
                    handle, pynvml.NVML_CLOCK_SM
                )
                max_mem_mhz = pynvml.nvmlDeviceGetMaxClockInfo(
                    handle, pynvml.NVML_CLOCK_MEM
                )

                cc = (props.major, props.minor)
                cores_per_sm = CORES_PER_SM.get(cc, 128)
                total_cores = props.multi_processor_count * cores_per_sm

                # NVML reports GDDR memory clock at half the effective MT/s rate (DDR factor = 2)
                mem_bw_gbs = (max_mem_mhz * 1e6 * 2 * (bus_width_bits / 8)) / 1e9
                # FP32 FMA = 2 FLOPs per cycle per CUDA core
                fp32_gflops = total_cores * 2 * (max_sm_mhz / 1000.0)

                gpus.append(
                    {
                        "index": idx,
                        "name": props.name,
                        "cc": f"{props.major}.{props.minor}",
                        "vram_gb": props.total_memory / (1024**3),
                        "sms": props.multi_processor_count,
                        "cores_per_sm": cores_per_sm,
                        "cuda_cores": total_cores,
                        "bus_width_bits": bus_width_bits,
                        "max_mem_mhz": max_mem_mhz,
                        "max_sm_mhz": max_sm_mhz,
                        "mem_bw_gbs": mem_bw_gbs,
                        "fp32_gflops": fp32_gflops,
                    }
                )
            return gpus

    # Fallback: nvidia-smi CLI if PyTorch/pynvml isn't installed
    with contextlib.suppress(OSError, subprocess.SubprocessError, ValueError):
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,clocks.max.sm,clocks.max.memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 5:
                gpus.append(
                    {
                        "index": int(parts[0]),
                        "name": parts[1],
                        "cc": "unknown (install PyTorch for SM/core count)",
                        "vram_gb": float(parts[2]) / 1024.0,
                        "sms": None,
                        "cores_per_sm": None,
                        "cuda_cores": None,
                        "bus_width_bits": None,
                        "max_mem_mhz": float(parts[4]),
                        "max_sm_mhz": float(parts[3]),
                        "mem_bw_gbs": None,
                        "fp32_gflops": None,
                    }
                )

    return gpus


# ---------------------------------------------------------------------------
# Main report
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Compute theoretical CPU/RAM and GPU memory & compute bandwidths."
    )
    parser.add_argument(
        "--cpu-ghz",
        type=float,
        default=None,
        help="Override CPU clock in GHz (e.g., all-core boost clock like 4.7).",
    )
    parser.add_argument(
        "--fma-units",
        type=int,
        default=2,
        help="Number of SIMD FMA execution units per core (default: 2 for modern x86).",
    )
    parser.add_argument(
        "--ram-mtps",
        type=float,
        default=None,
        help="Override RAM speed in MT/s (e.g., 3200 for DDR4-3200).",
    )
    parser.add_argument(
        "--ram-channels",
        type=int,
        default=2,
        help="Number of memory channels (default: 2 for dual-channel desktop).",
    )
    parser.add_argument(
        "--gpu-ghz",
        type=float,
        default=None,
        help="Override GPU SM clock in GHz (e.g., rated boost clock).",
    )
    args = parser.parse_args()

    # --- CPU & RAM ---
    cpu = get_cpu_info()
    ram = get_system_ram_info()

    cpu_ghz = (
        args.cpu_ghz
        if args.cpu_ghz
        else (cpu["base_mhz"] / 1000.0 if cpu["base_mhz"] else 3.5)
    )
    fma_factor = 2 if cpu["has_fma"] else 1
    fp32_lanes = cpu["simd_bits"] // 32
    fp64_lanes = cpu["simd_bits"] // 64

    cpu_fp32_gflops = (
        cpu["physical_cores"] * cpu_ghz * fp32_lanes * fma_factor * args.fma_units
    )
    cpu_fp64_gflops = (
        cpu["physical_cores"] * cpu_ghz * fp64_lanes * fma_factor * args.fma_units
    )

    print("=" * 64)
    print("CPU & SYSTEM RAM THEORETICAL BANDWIDTH")
    print("=" * 64)
    print(f"CPU Model        : {cpu['name']}")
    print(
        f"Cores            : {cpu['physical_cores']} physical / {cpu['logical_cores']} logical"
    )
    print(
        f"SIMD             : {cpu['simd']} ({cpu['simd_bits']}-bit, {args.fma_units}x FMA units/core)"
    )
    clock_src = (
        "override"
        if args.cpu_ghz
        else ("base clock" if cpu["base_mhz"] else "fallback")
    )
    print(f"Clock Used       : {cpu_ghz:.2f} GHz ({clock_src})")
    print(f"Peak Compute FP32: {cpu_fp32_gflops:,.2f} GFLOPS")
    print(f"Peak Compute FP64: {cpu_fp64_gflops:,.2f} GFLOPS")

    if ram["total_gb"] is not None:
        print(f"System RAM       : {ram['total_gb']:.2f} GB")

    ram_mtps = args.ram_mtps
    ram_channels = args.ram_channels
    if ram_mtps is None and ram["dimm_speeds"]:
        ram_mtps = ram["dimm_speeds"][0]
        if ram["dimm_count"] >= 2:
            ram_channels = min(ram["dimm_count"], 2)  # typical desktop dual-channel

    ram_bw_gbs = None
    if ram_mtps is not None:
        # 8 bytes (64-bit) per channel per transfer
        ram_bw_gbs = (ram_mtps * 1e6 * ram_channels * 8) / 1e9
        print(
            f"RAM Config       : {ram_mtps:.0f} MT/s x {ram_channels} channels (64-bit/ch)"
        )
        print(f"Peak Memory BW   : {ram_bw_gbs:.2f} GB/s")
        print(f"Ridge Point FP32 : {cpu_fp32_gflops / ram_bw_gbs:.2f} FLOPs/byte")
        print(f"Ridge Point FP64 : {cpu_fp64_gflops / ram_bw_gbs:.2f} FLOPs/byte")
    else:
        print(
            "RAM Speed        : Could not auto-detect DIMM speed (pass --ram-mtps, e.g. 3200)"
        )
        print(
            "                   (Reference: Dual-Ch DDR4-3200 = 51.20 GB/s, DDR5-6000 = 96.00 GB/s)"
        )

    # --- GPU ---
    print()
    print("=" * 64)
    print("GPU THEORETICAL BANDWIDTH")
    print("=" * 64)
    gpus = get_gpu_theoretical_info()
    if not gpus:
        print("No NVIDIA CUDA GPU detected.")
        return

    gpu_ridge_fp32 = None
    gpu_mem_bw = None
    for gpu in gpus:
        print(f"GPU [{gpu['index']}]          : {gpu['name']} (CC {gpu['cc']})")
        print(f"VRAM             : {gpu['vram_gb']:.2f} GB")
        if gpu["sms"] is not None:
            print(
                f"SMs / CUDA Cores : {gpu['sms']} SMs x {gpu['cores_per_sm']} = {gpu['cuda_cores']} FP32 cores"
            )
        if gpu["bus_width_bits"] is not None:
            gpu_mem_bw = gpu["mem_bw_gbs"]
            print(
                f"Memory Bus       : {gpu['bus_width_bits']}-bit @ {gpu['max_mem_mhz']} MHz (effective {gpu['max_mem_mhz'] * 2} MT/s)"
            )
            print(f"Peak Memory BW   : {gpu['mem_bw_gbs']:.2f} GB/s")
        if gpu["fp32_gflops"] is not None:
            sm_ghz = args.gpu_ghz if args.gpu_ghz else gpu["max_sm_mhz"] / 1000.0
            fp32_gflops = gpu["cuda_cores"] * 2 * sm_ghz
            print(
                f"SM Clock Used    : {sm_ghz:.3f} GHz ({'override' if args.gpu_ghz else 'NVML max boost'})"
            )
            print(
                f"Peak Compute FP32: {fp32_gflops:,.2f} GFLOPS ({fp32_gflops / 1000.0:.2f} TFLOPS)"
            )
            if gpu["mem_bw_gbs"]:
                gpu_ridge_fp32 = fp32_gflops / gpu["mem_bw_gbs"]
                print(f"Ridge Point FP32 : {gpu_ridge_fp32:.2f} FLOPs/byte")

    print()
    print("=" * 64)
    print("ROOFLINE & CPU vs. GPU SELECTION GUIDELINE")
    print("=" * 64)
    if gpu_ridge_fp32 is not None:
        cpu_ridge_str = (
            f"{cpu_fp32_gflops / ram_bw_gbs:.1f} FLOPs/byte"
            if ram_bw_gbs
            else "~15-20 FLOPs/byte"
        )
        print(
            f"- Higher compute-bound bar on GPU: needs > {gpu_ridge_fp32:.1f} FLOPs/byte "
            f"(vs. {cpu_ridge_str} on CPU) to saturate FP32 cores."
        )
        print(
            f"  Kernels between {cpu_ridge_str} and {gpu_ridge_fp32:.1f} FLOPs/byte "
            "are compute-bound on CPU but memory-bound on GPU."
        )
    if gpu_mem_bw is not None:
        bw_note = (
            f"{gpu_mem_bw / ram_bw_gbs:.1f}x faster than system RAM ({ram_bw_gbs:.1f} GB/s)"
            if ram_bw_gbs
            else "10-25x faster than typical system RAM (29-75 GB/s)"
        )
        print(
            f"- GPU wins once data is in VRAM: {gpu_mem_bw:.1f} GB/s is {bw_note}, "
            "so GPU still dominates memory-bound parallel kernels if PCIe copies are amortized."
        )
    print(
        "- When CPU wins: very small arrays, heavily branched/sequential logic, "
        "or one-shot kernels where PCIe H2D/D2H transfer time exceeds CPU execution."
    )


if __name__ == "__main__":
    main()
