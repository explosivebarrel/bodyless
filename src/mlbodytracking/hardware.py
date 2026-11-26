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


class CUDADriver:
    """Zero-dependency wrapper around Windows nvcuda.dll (CUDA Driver API).
    Discovers CUDA devices without importing PyTorch."""

    def __init__(self) -> None:
        self._lib = None
        self.available = False
        try:
            self._lib = ctypes.CDLL("nvcuda.dll")
            if self._lib.cuInit(0) == 0:
                self.available = True
        except Exception:
            self._lib = None
            self.available = False

    def get_devices(self) -> list[dict[str, Any]]:
        if not self.available or self._lib is None:
            return []
        try:
            count = ctypes.c_int()
            if self._lib.cuDeviceGetCount(ctypes.byref(count)) != 0:
                return []
            devs = []
            for i in range(count.value):
                dev = ctypes.c_int()
                if self._lib.cuDeviceGet(ctypes.byref(dev), i) != 0:
                    continue
                name_buf = ctypes.create_string_buffer(256)
                self._lib.cuDeviceGetName(name_buf, 256, dev)
                major = ctypes.c_int()
                minor = ctypes.c_int()
                sm_count = ctypes.c_int()
                # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75
                # CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76
                # CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16
                self._lib.cuDeviceGetAttribute(ctypes.byref(major), 75, dev)
                self._lib.cuDeviceGetAttribute(ctypes.byref(minor), 76, dev)
                self._lib.cuDeviceGetAttribute(ctypes.byref(sm_count), 16, dev)
                total_mem = ctypes.c_size_t()
                self._lib.cuDeviceTotalMem_v2(ctypes.byref(total_mem), dev)
                pci_buf = ctypes.create_string_buffer(32)
                pci_id = None
                if self._lib.cuDeviceGetPCIBusId(pci_buf, 32, dev) == 0:
                    pci_id = pci_buf.value.decode("utf-8", errors="ignore") or None
                devs.append({
                    "index": i,
                    "name": name_buf.value.decode("utf-8", errors="ignore"),
                    "major": major.value,
                    "minor": minor.value,
                    "sm_count": sm_count.value,
                    "total_mb": total_mem.value // (1024**2),
                    "pci_bus_id": pci_id,
                })
            return devs
        except Exception as e:
            log.debug("CUDA driver get_devices failed: %s", e)
            return []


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
        return self._query_metrics(index, pci_bus_id=None)

    def query_metrics_by_pci(self, index: int, pci_bus_id: str | None = None) -> dict[str, Any]:
        return self._query_metrics(index, pci_bus_id=pci_bus_id)

    def _query_metrics(self, index: int, pci_bus_id: str | None = None) -> dict[str, Any]:
        if not self.available:
            return {}
        try:
            handle = ctypes.c_void_p()
            rc = -1
            if pci_bus_id:
                rc = self._lib.nvmlDeviceGetHandleByPciBusId_v2(pci_bus_id.encode("ascii"), ctypes.byref(handle))
            if rc != 0:
                rc = self._lib.nvmlDeviceGetHandleByIndex_v2(index, ctypes.byref(handle))
            if rc != 0:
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
_cuda_drv: CUDADriver | None = None


def get_nvml() -> NVMLDriver:
    global _nvml
    if _nvml is None:
        _nvml = NVMLDriver()
    return _nvml


def get_cuda_driver() -> CUDADriver:
    global _cuda_drv
    if _cuda_drv is None:
        _cuda_drv = CUDADriver()
    return _cuda_drv


def get_gpu_devices(include_live: bool = True) -> list[dict[str, Any]]:
    """Enumerate all available CUDA GPUs with architecture, cores, and live telemetry.
    Prefers native Windows nvcuda.dll + nvml.dll to avoid loading heavy PyTorch DLLs."""
    raw_devices = []
    cuda_drv = get_cuda_driver()
    if cuda_drv.available:
        raw_devices = cuda_drv.get_devices()

    # Fallback to PyTorch only if native driver API yielded no devices
    if not raw_devices:
        try:
            import torch
            if torch.cuda.is_available():
                for i in range(torch.cuda.device_count()):
                    props = torch.cuda.get_device_properties(i)
                    raw_devices.append({
                        "index": i,
                        "name": props.name,
                        "major": props.major,
                        "minor": props.minor,
                        "sm_count": props.multi_processor_count,
                        "total_mb": int(props.total_memory // (1024**2)),
                    })
        except Exception:
            pass

    if not raw_devices:
        return []

    nvml = get_nvml()
    devices = []

    for raw in raw_devices:
        try:
            i = raw["index"]
            major, minor = raw["major"], raw["minor"]
            sm_count = raw["sm_count"]
            vram_total_mb = raw["total_mb"]
            cc_tuple = (major, minor)

            arch_name, cores_per_sm, tc_per_sm, tc_desc = _ARCH_MAP.get(
                cc_tuple,
                (f"SM {major}.{minor}", 128, 4 if major >= 7 else 0, "Unknown"),
            )
            cuda_cores = sm_count * cores_per_sm
            is_gtx16 = "GTX 16" in raw.get("name", "").upper()
            tensor_cores = 0 if is_gtx16 else (sm_count * tc_per_sm)
            if is_gtx16:
                tc_desc = "Отсутствуют (GTX Turing: быстрый FP16 без Tensor Cores)"
            is_pascal_or_older = major <= 6

            live_metrics: dict[str, Any] = {}
            if include_live:
                pci_id = raw.get("pci_bus_id")
                live_metrics = nvml.query_metrics_by_pci(i, pci_id) if pci_id else nvml.query_metrics(i)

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
                "name": raw["name"],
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
            log.warning("Failed to inspect GPU %d: %s", raw.get("index", 0), e)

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


def get_dxgi_index_for_cuda(cuda_index: int) -> int:
    """Map a CUDA device index (cuda:N) to its Windows DXGI adapter index for DirectML."""
    try:
        import ctypes.wintypes as wt

        class _LUID(ctypes.Structure):
            _fields_ = [("LowPart", wt.DWORD), ("HighPart", wt.LONG)]

        class _DXGI_DESC1(ctypes.Structure):
            _fields_ = [
                ("Description", wt.WCHAR * 128),
                ("VendorId", wt.UINT),
                ("DeviceId", wt.UINT),
                ("SubSysId", wt.UINT),
                ("Revision", wt.UINT),
                ("DedicatedVideoMemory", ctypes.c_size_t),
                ("DedicatedSystemMemory", ctypes.c_size_t),
                ("SharedSystemMemory", ctypes.c_size_t),
                ("AdapterLuid", _LUID),
                ("Flags", wt.UINT),
            ]

        devs = get_gpu_devices(include_live=False)
        target_name = next((d["name"] for d in devs if d["index"] == cuda_index), "")
        if not target_name:
            return cuda_index

        dxgi = ctypes.WinDLL("dxgi.dll")
        iid = (ctypes.c_ubyte * 16).from_buffer_copy(
            bytes.fromhex("78ae0a776ff2ba4da829253c83d1b387")
        )
        fac = ctypes.c_void_p()
        if dxgi.CreateDXGIFactory1(iid, ctypes.byref(fac)) != 0:
            return cuda_index
        vt = ctypes.cast(
            ctypes.cast(fac, ctypes.POINTER(ctypes.c_void_p))[0],
            ctypes.POINTER(ctypes.c_void_p),
        )
        EnumAdapters1 = ctypes.WINFUNCTYPE(
            ctypes.c_long, ctypes.c_void_p, wt.UINT, ctypes.POINTER(ctypes.c_void_p)
        )(vt[12])
        i = 0
        while True:
            ad = ctypes.c_void_p()
            if EnumAdapters1(fac, i, ctypes.byref(ad)) != 0:
                break
            avt = ctypes.cast(
                ctypes.cast(ad, ctypes.POINTER(ctypes.c_void_p))[0],
                ctypes.POINTER(ctypes.c_void_p),
            )
            GetDesc1 = ctypes.WINFUNCTYPE(
                ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_DXGI_DESC1)
            )(avt[10])
            desc = _DXGI_DESC1()
            if GetDesc1(ad, ctypes.byref(desc)) == 0:
                if desc.Description.strip().lower() == target_name.strip().lower():
                    return i
            i += 1
    except Exception as e:
        log.debug("DXGI adapter mapping failed for cuda:%d: %s", cuda_index, e)
    return cuda_index


def ort_providers_for_device(device: str) -> list[Any]:
    """Return ONNX Runtime providers for device (cuda:N / cpu), preferring CUDA then DirectML."""
    if device == "cpu":
        return ["CPUExecutionProvider"]
    import onnxruntime as ort

    avail = ort.get_available_providers()
    dev_id = int(device.split(":")[-1]) if ":" in device else 0
    if "CUDAExecutionProvider" in avail:
        return [("CUDAExecutionProvider", {"device_id": dev_id}), "CPUExecutionProvider"]
    if "DmlExecutionProvider" in avail:
        dml_id = get_dxgi_index_for_cuda(dev_id)
        return [("DmlExecutionProvider", {"device_id": dml_id}), "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]
