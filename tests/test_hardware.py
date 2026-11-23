"""Unit tests for hardware discovery, NVML telemetry, and GPU device hot-swapping."""

import pytest
from unittest.mock import MagicMock, patch

from mlbodytracking.hardware import (
    NVMLDriver,
    get_gpu_devices,
    get_cached_gpu_summary,
    _ARCH_MAP,
)


def test_arch_map_definitions():
    """Verify Pascal (GTX 1060) and Blackwell (RTX 5060 Ti) specifications in mapping."""
    # Pascal SM 6.1 (GTX 1060)
    arch, cores_per_sm, tc_per_sm, tc_desc = _ARCH_MAP[(6, 1)]
    assert arch == "Pascal"
    assert cores_per_sm == 128
    assert tc_per_sm == 0  # No Tensor Cores on Pascal
    assert "нет Tensor Cores" in tc_desc or "Отсутствуют" in tc_desc

    # Blackwell SM 12.0 (RTX 5060 Ti)
    arch, cores_per_sm, tc_per_sm, tc_desc = _ARCH_MAP[(12, 0)]
    assert arch == "Blackwell"
    assert cores_per_sm == 128
    assert tc_per_sm == 4
    assert "Gen 5" in tc_desc


def test_nvml_driver_load_safe():
    """NVMLDriver gracefully handles missing nvml.dll or failed init."""
    drv = NVMLDriver()
    # Driver either initializes if nvml.dll exists or stays safe with available=False
    assert isinstance(drv.available, bool)
    if not drv.available:
        assert drv.get_device_count() == 0
        assert drv.query_metrics(0) == {}


def test_get_gpu_devices_mocked():
    """Test get_gpu_devices with a mock dual-GPU setup: RTX 5060 Ti + GTX 1060."""
    class FakeProps:
        def __init__(self, name, major, minor, sm_count, total_memory):
            self.name = name
            self.major = major
            self.minor = minor
            self.multi_processor_count = sm_count
            self.total_memory = total_memory

    mock_devices = [
        FakeProps("NVIDIA GeForce RTX 5060 Ti", 12, 0, 36, 16 * 1024**3),
        FakeProps("NVIDIA GeForce GTX 1060 6GB", 6, 1, 10, 6 * 1024**3),
    ]

    mock_torch = MagicMock()
    mock_torch.cuda.is_available.return_value = True
    mock_torch.cuda.device_count.return_value = 2
    mock_torch.cuda.get_device_properties.side_effect = lambda i: mock_devices[i]

    with patch.dict("sys.modules", {"torch": mock_torch}):
        with patch("mlbodytracking.hardware.get_nvml") as mock_get_nvml:
            fake_nvml = MagicMock()
            fake_nvml.query_metrics.side_effect = lambda i: {
                "vram_total_mb": 16384 if i == 0 else 6144,
                "vram_used_mb": 2048 if i == 0 else 512,
                "vram_free_mb": 14336 if i == 0 else 5632,
                "temp_c": 42 if i == 0 else 38,
                "gpu_util_pct": 15 if i == 0 else 5,
                "mem_util_pct": 10 if i == 0 else 3,
                "power_w": 25.0 if i == 0 else 12.0,
            }
            mock_get_nvml.return_value = fake_nvml

            devs = get_gpu_devices(include_live=True)
            assert len(devs) == 2

            # Dev 0: RTX 5060 Ti
            d0 = devs[0]
            assert d0["id"] == "cuda:0"
            assert d0["name"] == "NVIDIA GeForce RTX 5060 Ti"
            assert d0["arch"] == "Blackwell"
            assert d0["compute_capability"] == "12.0"
            assert d0["cuda_cores"] == 36 * 128  # 4608
            assert d0["tensor_cores"] == 36 * 4   # 144
            assert d0["is_pascal_or_older"] is False
            assert d0["recommended_precision"] == "fp16"
            assert d0["temp_c"] == 42
            assert d0["power_w"] == 25.0

            # Dev 1: GTX 1060 6GB
            d1 = devs[1]
            assert d1["id"] == "cuda:1"
            assert d1["name"] == "NVIDIA GeForce GTX 1060 6GB"
            assert d1["arch"] == "Pascal"
            assert d1["compute_capability"] == "6.1"
            assert d1["cuda_cores"] == 10 * 128  # 1280
            assert d1["tensor_cores"] == 0       # 0
            assert d1["is_pascal_or_older"] is True
            assert d1["recommended_precision"] == "fp32"
            assert d1["temp_c"] == 38
            assert "FP32" in d1["role_hint"]


def test_cached_gpu_summary():
    """Verify cache returns consistent summary without re-polling within TTL."""
    res1 = get_cached_gpu_summary(cache_ttl_s=10.0)
    res2 = get_cached_gpu_summary(cache_ttl_s=10.0)
    assert res1 == res2


def test_api_hardware_and_device_endpoints(tmp_path):
    """Test /api/hardware/gpus and /api/config/device REST endpoints."""
    from fastapi.testclient import TestClient
    from mlbodytracking.config import AppConfig
    from mlbodytracking.server.app import create_app
    from mlbodytracking.capture.source import SourceHub

    class MockCamera:
        kind = "mock"
        index = 0
        opened = True
        fps = 30.0
        mirror_input = False
        def meta(self): return (1280, 720), 0.0
        def info(self): return {"kind": "mock"}
        def read(self): return True, None
        def close(self): pass

    cfg = AppConfig.load(str(tmp_path / "config.json"))
    camera = SourceHub(MockCamera())
    runtime = {"config": cfg}
    app = create_app(camera, cfg.camera, pose_worker=None, solver=None, runtime=runtime)
    client = TestClient(app)

    # 1. GET /api/hardware/gpus
    res = client.get("/api/hardware/gpus")
    assert res.status_code == 200
    data = res.json()
    assert "devices" in data
    assert "active_device" in data
    assert data["active_device"] == cfg.pose.device

    # 2. POST /api/config/device with missing or invalid param
    res_bad = client.post("/api/config/device", json={})
    assert res_bad.status_code == 400
    assert "error" in res_bad.json()

    res_invalid = client.post("/api/config/device", json={"device": "invalid_dev"})
    assert res_invalid.status_code == 400

    # 3. GET /api/status includes hardware block
    status_res = client.get("/api/status")
    assert status_res.status_code == 200
    st = status_res.json()
    assert "hardware" in st
    assert "devices" in st["hardware"]
    assert "active_device" in st["hardware"]
