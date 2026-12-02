"""
Windows 11 WDDM Physical VRAM Telemetry & Phase-Boundary Cache Guard.

On Windows 11 WDDM, `torch.cuda.mem_get_info()` often misreports nearly the full GPU
capacity as free even while the desktop compositor and other applications occupy 4-6 GB
of physical VRAM. Exceeding the real WDDM eviction cliff (~16.5-16.8 GB on a 20 GB card)
causes silent PCIe paging and 20x-100x slowdowns.

This module queries real Windows GPU Adapter Dedicated Usage counters (when running on
Windows) and provides lightweight phase-boundary allocator cleanup helpers.
"""

from __future__ import annotations

import gc
import os
import subprocess
from typing import Dict, Optional

import torch


def get_wddm_dedicated_vram_gb(timeout_sec: float = 3.0) -> Optional[float]:
    """
    Query real physical GPU Dedicated VRAM usage (in GiB) on Windows via WDDM performance
    counters. Returns `None` on non-Windows platforms or if the counter is unavailable.
    """
    if os.name != "nt":
        return None
    ps_cmd = (
        "$s = (Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage' -ErrorAction SilentlyContinue)"
        ".CounterSamples | Measure-Object CookedValue -Maximum; "
        "if ($s -and $s.Maximum -ne $null) { [Console]::WriteLine([math]::Round($s.Maximum / 1GB, 3)) }"
    )
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        out = proc.stdout.strip()
        return float(out) if out else None
    except Exception:
        return None


def get_torch_vram_gb(device_index: int = 0) -> Dict[str, float]:
    """Return PyTorch CUDA/ROCm allocator stats in GiB."""
    if not torch.cuda.is_available():
        return {"allocated_gb": 0.0, "reserved_gb": 0.0, "max_allocated_gb": 0.0, "total_gb": 0.0}
    props = torch.cuda.get_device_properties(device_index)
    gb = float(1024 ** 3)
    return {
        "allocated_gb": torch.cuda.memory_allocated(device_index) / gb,
        "reserved_gb": torch.cuda.memory_reserved(device_index) / gb,
        "max_allocated_gb": torch.cuda.max_memory_allocated(device_index) / gb,
        "total_gb": props.total_memory / gb,
    }


def flush_phase_cache(device_index: Optional[int] = None, run_gc: bool = False) -> None:
    """
    Synchronize active GPU work and release unused PyTorch caching-allocator blocks between
    heavy pipeline phases (e.g. VAE Encode -> DiT Denoise -> VAE Decode) to stay below the
    Windows WDDM eviction cliff.
    """
    if run_gc:
        gc.collect()
    if torch.cuda.is_available():
        if device_index is not None:
            torch.cuda.synchronize(device_index)
        else:
            torch.cuda.synchronize()
        torch.cuda.empty_cache()


def recommend_safe_budget_gb(
    eviction_cliff_ratio: float = 0.825,
    reserve_margin_gb: float = 1.0,
    device_index: int = 0,
) -> float:
    """
    Estimate the safe additional VRAM budget (in GiB) available to an inference stage
    without triggering Windows WDDM paging.
    """
    if not torch.cuda.is_available():
        return 0.0
    stats = get_torch_vram_gb(device_index)
    cliff_gb = stats["total_gb"] * eviction_cliff_ratio
    if os.name == "nt":
        live_used = get_wddm_dedicated_vram_gb()
        if live_used is not None:
            # Subtract non-PyTorch desktop footprint so PyTorch's own reserved pool isn't double-counted
            desktop_gb = max(0.0, live_used - stats["reserved_gb"])
            return max(0.5, cliff_gb - desktop_gb - reserve_margin_gb)
    return max(0.5, cliff_gb - reserve_margin_gb)
