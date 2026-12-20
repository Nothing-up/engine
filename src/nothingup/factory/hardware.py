"""Cross-platform local hardware detection & honest ship-class fit sizer (macOS MLX, Windows/Linux CUDA & CPU)."""

from __future__ import annotations

import ctypes
import importlib.metadata
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from typing import Any

from nothingup.viable import local_desktop


def _detect_ram_gb() -> float:
    system = platform.system()
    if system == "Darwin":
        try:
            raw = int(
                subprocess.check_output(
                    ["/usr/sbin/sysctl", "-n", "hw.memsize"], text=True, timeout=3
                ).strip()
            )
            return round(raw / (1024**3), 1)
        except (OSError, subprocess.SubprocessError, ValueError):
            return 16.0
    if system == "Windows":
        try:
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                return round(stat.ullTotalPhys / (1024**3), 1)
        except (AttributeError, OSError):
            return 16.0
    if os.path.isfile("/proc/meminfo"):
        try:
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return round(kb / (1024**2), 1)
        except (OSError, ValueError, IndexError):
            pass
    return 16.0


def _detect_cpu_brand() -> str:
    system = platform.system()
    if system == "Darwin":
        try:
            brand = subprocess.check_output(
                ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=3
            ).strip()
            if brand:
                return brand
        except (OSError, subprocess.SubprocessError):
            pass
    if os.path.isfile("/proc/cpuinfo"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except (OSError, ValueError, IndexError):
            pass
    return platform.processor() or platform.machine() or "Local CPU"


def _detect_nvidia_gpu() -> tuple[str | None, float]:
    """Probe NVIDIA GPU name and VRAM (GB) via `nvidia-smi` with zero PyTorch import cost."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None, 0.0
    try:
        out = subprocess.check_output(
            [smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=4,
            stderr=subprocess.DEVNULL,
        ).strip()
        first = out.splitlines()[0] if out else ""
        if "," in first:
            name, mem_mb = first.split(",", 1)
            return name.strip(), round(float(mem_mb.strip()) / 1024.0, 1)
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return None, 0.0


def _fit_status(required_gb: float, budget_gb: float) -> str:
    if required_gb <= budget_gb * 0.72:
        return "comfortable"
    if required_gb <= budget_gb:
        return "tight"
    return "cloud"


def probe_hardware() -> dict[str, Any]:
    """Detect local OS, CPU, RAM, Apple Silicon MLX, or NVIDIA CUDA availability with zero network calls."""
    os_name = platform.system()
    os_version = platform.release()
    arch = platform.machine()
    cpus = os.cpu_count() or 1
    chip = _detect_cpu_brand()
    memory_gb = _detect_ram_gb()

    backend = "cpu"
    accelerator = "CPU only"
    accel_budget_gb = round(memory_gb * 0.5, 1)
    mlx_available = False
    mlx_version = "not detected"
    mlx_lm_version = "not detected"
    cuda_available = False
    cuda_device = ""
    torch_version = "not detected"

    if os_name == "Darwin":
        os_version = platform.mac_ver()[0] or os_version
        if importlib.util.find_spec("mlx") is not None:
            mlx_available = True
            backend = "mlx"
            accel_budget_gb = round(memory_gb * 0.72, 1)
            try:
                mlx_version = importlib.metadata.version("mlx")
            except importlib.metadata.PackageNotFoundError:
                mlx_version = "installed"
            if importlib.util.find_spec("mlx_lm") is not None:
                try:
                    mlx_lm_version = importlib.metadata.version("mlx-lm")
                except importlib.metadata.PackageNotFoundError:
                    mlx_lm_version = "installed"
            accelerator = f"Apple Silicon Metal / MLX {mlx_version}"
    else:
        gpu_name, vram_gb = _detect_nvidia_gpu()
        if importlib.util.find_spec("torch") is not None:
            backend = "torch"
            try:
                torch_version = importlib.metadata.version("torch")
            except importlib.metadata.PackageNotFoundError:
                torch_version = "installed"
        if gpu_name:
            cuda_available = True
            cuda_device = gpu_name
            accel_budget_gb = round(vram_gb * 0.85, 1)
            accelerator = f"{gpu_name} ({vram_gb:.1f} GB VRAM)" + (
                f" · PyTorch {torch_version}" if backend == "torch" else " · install PyTorch CUDA"
            )
            if backend != "torch":
                backend = "cuda-no-torch"
        elif backend == "torch":
            accelerator = f"PyTorch {torch_version} (CPU)"

    chip_lower = chip.lower()
    is_fast = (
        cuda_available
        or "max" in chip_lower
        or "ultra" in chip_lower
        or ("pro" in chip_lower and os_name == "Darwin")
    )
    ned_scratch_eta = "~10–25m" if is_fast else "~25–60m"
    ned100m_scratch_eta = "~1–3 weeks" if is_fast else "~4–7 weeks"
    ned100m_lora_eta = "~12–30m" if is_fast else "~25m–1.5h"
    emery_lora_eta = "~30m–1.5h" if is_fast else "~1–3h"
    oneb_lora_eta = "~45m–2h" if is_fast else "~2–4h"

    specs = [
        ("ned-7m", "Ned Kelly", "7M", 0.6, ned_scratch_eta, False, 0.35, "~2–5m"),
        ("ned-100m", "Ned Kelly", "100M", 3.8, ned100m_scratch_eta, True, 1.6, ned100m_lora_eta),
        ("emery-300m", "Fred Emery", "300M", 9.5, "~6+ months", True, 3.6, emery_lora_eta),
        ("onprem-1b", "On-Premise / HF", "1B+", 24.0, "~2+ years", True, 7.5, oneb_lora_eta),
    ]

    class_fits: list[dict[str, Any]] = []
    for cid, label, params, s_gb, s_eta, s_cloud, l_gb, l_eta in specs:
        class_fits.append(
            {
                "id": cid,
                "label": label,
                "params": params,
                "scratch_gb": s_gb,
                "scratch_eta": s_eta,
                "lora_gb": l_gb,
                "lora_eta": l_eta,
                "scratch_status": "cloud" if s_cloud else _fit_status(s_gb, accel_budget_gb),
                "lora_status": _fit_status(l_gb, accel_budget_gb),
            }
        )

    if accel_budget_gb >= 24.0:
        lora_ceiling = "LoRA Fine-Tune locally up to 7B–14B"
    elif accel_budget_gb >= 10.0:
        lora_ceiling = "LoRA Fine-Tune locally up to 3B–7B"
    else:
        lora_ceiling = "LoRA Fine-Tune locally up to 1B–3B"

    return {
        "os": os_name,
        "os_version": os_version,
        "arch": arch,
        "chip": chip,
        "cpus": cpus,
        "memory_gb": memory_gb,
        "accelerator_budget_gb": accel_budget_gb,
        "backend": backend,
        "accelerator": accelerator,
        "mlx_available": mlx_available,
        "mlx_version": mlx_version,
        "mlx_lm_version": mlx_lm_version,
        "cuda_available": cuda_available,
        "cuda_device": cuda_device,
        "torch_version": torch_version,
        "python_path": sys.executable,
        "db_path": str(local_desktop.default_desktop_db_path()),
        "recommended_max_class": f"From Scratch locally: Ned Kelly (7M) · 70M+ pretrains → Cloud GPUs · {lora_ceiling}",
        "class_fits": class_fits,
    }
