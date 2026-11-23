"""Hardware discovery and live GPU telemetry (CUDA / NVML).

Discovers installed NVIDIA GPUs, compute architectures (Blackwell, Ada, Ampere,
Turing, Pascal), SM counts, CUDA cores, and Tensor Core capabilities. Queries
lightweight live telemetry (VRAM, temperature, GPU utilization, power) via
standard Windows nvml.dll with safe fallback to PyTorch CUDA.
"""

from __future__ import annotations

import ctypes
import logging
import time
from typing import Any

log = logging.getLogger(__name__)

# Compute capability (major, minor) -> (arch_name, cuda_cores_per_sm, tc_per_sm, tc_desc)
_ARCH_MAP: dict[tuple[int, int], tuple[str, int, int, str]] = {
    (12, 0): ("Blackwell", 128, 4, "Gen 5 (FP16, BF16, FP8, INT8/4)"),
    (10, 0): ("Blackwell DC", 128, 4, "Gen 5 (FP16, BF16, FP8, INT8/4)"),
    (9, 0): ("Hopper", 128, 4, "Gen 4 (FP16, BF16, FP8, INT8/4)"),
    (8, 9): ("Ada Lovelace", 128, 4, "Gen 4 (FP16, BF16, FP8, INT8/4)"),
    (8, 6): ("Ampere", 128, 4, "Gen 3 (FP16, BF16, INT8/4)"),
    (8, 0): ("Ampere A100", 64, 4, "Gen 3 (FP16, BF16, INT8/4)"),
    (7, 5): ("Turing", 64, 8, "Gen 2 (FP16, INT8/4)"),
    (7, 0): ("Volta", 64, 8, "Gen 1 (FP16)"),
    (6, 1): ("Pascal", 128, 0, "Отсутствуют (нет Tensor Cores)"),
    (6, 0): ("Pascal GP100", 64, 0, "Отсутствуют (нет Tensor Cores)"),
    (5, 2): ("Maxwell", 128, 0, "Отсутствуют"),
    (5, 0): ("Maxwell", 128, 0, "Отсутствуют"),
}


class _NVMLUtilization(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class _NVMLMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class NVMLDriver:
    """Zero-dependency wrapper around Windows nvml.dll."""

    def __init__(self) -> None:
        self._lib = None
        self._initialized = False
        self._load()

    def _load(self) -> None:
        try:
            self._lib = ctypes.CDLL("nvml.dll")
            if self._lib.nvmlInit_v2() == 0:
                self._initialized = True
        except Exception:
            self._lib = None
            self._initialized = False

    @property
    def available(self) -> bool:
        return self._initialized and self._lib is not None

    def get_device_count(self) -> int:
        if not self.available:
            return 0
        try:
            cnt = ctypes.c_uint()
            if self._lib.nvmlDeviceGetCount_v2(ctypes.byref(cnt)) == 0:
                return cnt.value
        except Exception:
            pass
        return 0

    def query_metrics(self, index: int) -> dict[str, Any]:
        if not self.available:
            return {}
        try:
            handle = ctypes.c_void_p()
            if self._lib.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(handle)) != 0:
                return {}

            util = _NVMLUtilization()
            has_util = (self._lib.nvmlDeviceGetUtilizationRates(handle, ctypes.byref(util)) == 0)

            temp = ctypes.c_uint()
            has_temp = (self._lib.nvmlDeviceGetTemperature(handle, 0, ctypes.byref(temp)) == 0)

            power = ctypes.c_uint()
            has_power = (self._lib.nvmlDeviceGetPowerUsage(handle, ctypes.byref(power)) == 0)

            mem = _NVMLMemory()
            has_mem = (self._lib.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(mem)) == 0)

            return {
                "gpu_util_pct": int(util.gpu) if has_util else None,
                "mem_util_pct": int(util.memory) if has_util else None,
                "temp_c": int(temp.value) if has_temp else None,
                "power_w": round(power.value / 1000.0, 1) if has_power else None,
                "vram_total_mb": int(mem.total // (1024**2)) if has_mem else None,
                "vram_used_mb": int(mem.used // (1024**2)) if has_mem else None,
                "vram_free_mb": int(mem.free // (1024**2)) if has_mem else None,
            }
        except Exception as e:
            log.debug("NVML metrics query failed for GPU %d: %s", index, e)
            return {}


_nvml: NVMLDriver | None = None


def get_nvml() -> NVMLDriver:
    global _nvml
    if _nvml is None:
        _nvml = NVMLDriver()
    return _nvml


def get_gpu_devices(include_live: bool = True) -> list[dict[str, Any]]:
    """Enumerate all available CUDA GPUs with architecture, cores, and live telemetry."""
    try:
        import torch
        if not torch.cuda.is_available():
            return []
        count = torch.cuda.device_count()
    except Exception:
        return []

    nvml = get_nvml()
    devices = []

    for i in range(count):
        try:
            props = torch.cuda.get_device_properties(i)
            major, minor = props.major, props.minor
            sm_count = props.multi_processor_count
            vram_total_mb = int(props.total_memory // (1024**2))
            cc_tuple = (major, minor)

            arch_name, cores_per_sm, tc_per_sm, tc_desc = _ARCH_MAP.get(
                cc_tuple,
                (f"SM {major}.{minor}", 128, 4 if major >= 7 else 0, "Unknown"),
            )
            cuda_cores = sm_count * cores_per_sm
            tensor_cores = sm_count * tc_per_sm
            is_pascal_or_older = major <= 6

            live_metrics: dict[str, Any] = {}
            if include_live:
                live_metrics = nvml.query_metrics(i)
                # Fallback for VRAM if NVML failed
                if live_metrics.get("vram_free_mb") is None:
                    try:
                        free_b, total_b = torch.cuda.mem_get_info(i)
                        live_metrics["vram_free_mb"] = int(free_b // (1024**2))
                        live_metrics["vram_total_mb"] = int(total_b // (1024**2))
                        live_metrics["vram_used_mb"] = live_metrics["vram_total_mb"] - live_metrics["vram_free_mb"]
                    except Exception:
                        pass

            rec_precision = "fp32" if is_pascal_or_older else "fp16"
            if is_pascal_or_older:
                hint = (
                    "Архитектура Pascal (нет Tensor Cores). Рекомендуется точность FP32: "
                    "в FP16 на Pascal половинная скорость. Полностью разгружает основной GPU от трекинга."
                )
            else:
                hint = (
                    f"Архитектура {arch_name} с аппаратными Tensor Cores ({tensor_cores} шт.). "
                    "Максимальная скорость в FP16 с аппаратным ускорением."
                )

            dev_info = {
                "index": i,
                "id": f"cuda:{i}",
                "name": props.name,
                "arch": arch_name,
                "compute_capability": f"{major}.{minor}",
                "sm_count": sm_count,
                "cuda_cores": cuda_cores,
                "tensor_cores": tensor_cores,
                "tensor_cores_desc": tc_desc,
                "vram_total_mb": live_metrics.get("vram_total_mb") or vram_total_mb,
                "vram_used_mb": live_metrics.get("vram_used_mb"),
                "vram_free_mb": live_metrics.get("vram_free_mb"),
                "temp_c": live_metrics.get("temp_c"),
                "gpu_util_pct": live_metrics.get("gpu_util_pct"),
                "mem_util_pct": live_metrics.get("mem_util_pct"),
                "power_w": live_metrics.get("power_w"),
                "is_pascal_or_older": is_pascal_or_older,
                "recommended_precision": rec_precision,
                "role_hint": hint,
            }
            devices.append(dev_info)
        except Exception as e:
            log.warning("Failed to inspect GPU %d: %s", i, e)

    return devices


_cached_gpu_time: float = 0.0
_cached_gpu_data: list[dict[str, Any]] = []


def get_cached_gpu_summary(cache_ttl_s: float = 0.5) -> list[dict[str, Any]]:
    """Return cached GPU summary (refreshes at most every cache_ttl_s)."""
    global _cached_gpu_time, _cached_gpu_data
    now = time.monotonic()
    if not _cached_gpu_data or (now - _cached_gpu_time) >= cache_ttl_s:
        _cached_gpu_data = get_gpu_devices(include_live=True)
        _cached_gpu_time = now
    return _cached_gpu_data
