"""scrcpy frame source: adb parsing, server args, device resolution,
raw H.264 decode (dummy-byte tolerant), source hub hot-swap."""

import io
import time

import av
import cv2
import numpy as np
import pytest

from mlbodytracking.capture.scrcpy import (
    AdbError, AdbTool, ScrcpySource, StreamDown, _StripReader,
    decode_h264_stream)
from mlbodytracking.capture.source import SourceHub


# -- adb ---------------------------------------------------------------------


def test_parse_devices():
    out = ("List of devices attached\n"
           "ABC123\tdevice\n"
           "1.2.3.4:5555\tdevice\n"
           "XYZ\toffline\n"
           "\n")
    devs = AdbTool.parse_devices(out)
    assert ("ABC123", "device") in devs
    assert ("1.2.3.4:5555", "device") in devs
    assert ("XYZ", "offline") in devs
    assert len(devs) == 3


def test_parse_devices_empty():
    assert AdbTool.parse_devices(
        "List of devices attached\n\n") == []


# -- server command line ------------------------------------------------------


def _source(**kw):
    base = dict(adb_path="adb-missing", server_jar="jar-missing",
                server_version="5.0.1")
    base.update(kw)
    return ScrcpySource(**base)


def test_server_cmd_camera():
    cmd = _source()._server_cmd(scid=0x12345)
    assert "com.genymobile.scrcpy.Server 5.0.1" in cmd
    assert "tunnel_forward=true" in cmd
    assert "raw_stream=true" in cmd
    assert "audio=false" in cmd and "control=false" in cmd
    assert "scid=12345" in cmd           # scid travels as hex
    assert "video_source=camera" in cmd
    assert "camera_facing=back" in cmd
    assert "max_size=1280" in cmd and "max_fps=30" in cmd


def test_server_cmd_display_no_camera_args():
    cmd = _source(mode="display")._server_cmd(scid=1)
    assert "video_source=display" in cmd
    assert "camera_facing" not in cmd


def test_server_cmd_explicit_camera_id_and_orientation():
    src = _source(camera_id="2", orientation=90)
    cmd = src._server_cmd(scid=1)
    assert "camera_id=2" in cmd
    assert "camera_facing" not in cmd
    assert "capture_orientation=90" in cmd


def test_server_cmd_orientation_zero():
    src = _source(orientation=0)
    cmd = src._server_cmd(scid=1)
    assert "capture_orientation=0" in cmd


# -- device resolution --------------------------------------------------------


class FakeAdb:
    def __init__(self, devs):
        self.devs = list(devs)
        self.connected = []

    def devices(self):
        return list(self.devs)

    def connect(self, addr):
        self.connected.append(addr)
        self.devs.append((addr, "device"))
        return f"connected to {addr}"


def test_resolve_serial_wifi_already_attached():
    src = _source(transport="wifi", wifi_addr="1.2.3.4:5555")
    adb = FakeAdb([("1.2.3.4:5555", "device")])
    assert src._resolve_serial(adb) == "1.2.3.4:5555"
    assert adb.connected == []


def test_resolve_serial_wifi_connects_first():
    src = _source(transport="wifi", wifi_addr="1.2.3.4:5555")
    adb = FakeAdb([])   # not attached yet -> connect() adds it
    assert src._resolve_serial(adb) == "1.2.3.4:5555"
    assert adb.connected == ["1.2.3.4:5555"]


def test_resolve_serial_wifi_never_shows_up():
    class UnreachableAdb(FakeAdb):
        def connect(self, addr):
            self.connected.append(addr)   # device never appears
            return "failed to connect"

    src = _source(transport="wifi", wifi_addr="9.9.9.9:1")
    adb = UnreachableAdb([("USB1", "device")])
    with pytest.raises(AdbError):
        src._resolve_serial(adb)
    assert adb.connected == ["9.9.9.9:1"]


def test_resolve_serial_single_usb():
    src = _source()
    assert src._resolve_serial(FakeAdb([("USB1", "device")])) == "USB1"


def test_resolve_serial_no_device():
    with pytest.raises(AdbError):
        _source()._resolve_serial(FakeAdb([]))


def test_resolve_serial_multiple_needs_pref():
    src = _source(device_serial="USB2")
    assert src._resolve_serial(
        FakeAdb([("USB1", "device"), ("USB2", "device")])) == "USB2"
    with pytest.raises(AdbError):
        _source()._resolve_serial(
            FakeAdb([("USB1", "device"), ("USB2", "device")]))


# -- raw H.264 decode ---------------------------------------------------------


def _h264_bytes(frames: int = 6) -> bytes:
    """Encode synthetic frames to a raw Annex-B H.264 stream (like scrcpy's)."""
    buf = io.BytesIO()
    container = av.open(buf, "w", format="h264")
    stream = container.add_stream("libx264", rate=30)
    stream.width, stream.height = 64, 48
    stream.pix_fmt = "yuv420p"
    for i in range(frames):
        img = np.full((48, 64, 3), (i * 37) % 255, np.uint8)
        frame = av.VideoFrame.from_ndarray(img, format="bgr24")
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode(None):
        container.mux(packet)
    container.close()
    return buf.getvalue()


class FakeSock:
    """Delivers bytes in small chunks like a real socket."""

    def __init__(self, data: bytes, chunk: int = 257):
        self.data = data
        self.i = 0
        self.chunk = chunk

    def recv(self, n=-1):
        if self.i >= len(self.data):
            return b""
        k = min(self.chunk, len(self.data) - self.i)
        out = self.data[self.i:self.i + k]
        self.i += k
        return out


def test_decode_end_to_end_with_dummy_byte():
    data = b"\x17" + _h264_bytes()      # forward-tunnel dummy byte first
    got = []
    decode_h264_stream(_StripReader(FakeSock(data)), got.append)
    assert len(got) >= 3
    assert got[0].shape == (48, 64, 3)


def test_decode_mirror_flips():
    data = _h264_bytes(3)
    plain, mirrored = [], []
    decode_h264_stream(_StripReader(FakeSock(data)), plain.append)
    decode_h264_stream(_StripReader(FakeSock(data)), mirrored.append,
                       mirror=True)
    assert (mirrored[-1] == cv2.flip(plain[-1], 1)).all()


def test_strip_reader_rejects_garbage_head():
    sock = FakeSock(bytes(range(1, 255)) * 4)   # no start code within limit
    with pytest.raises(StreamDown):
        _StripReader(sock).read()


def test_strip_reader_eof_before_video():
    with pytest.raises(StreamDown):
        _StripReader(FakeSock(b"")).read()


# -- source hub ----------------------------------------------------------------


class FakeSrc:
    kind = "fake"

    def __init__(self):
        self.closed = False
        self.mirror_input = False
        self._frame = np.zeros((2, 2, 3), np.uint8)

    def latest(self):
        return self._frame, 1.0

    def meta(self):
        return (2, 2), 1.0

    opened = True
    fps = 24.0

    def actual_size(self):
        return (2, 2)

    def apply_resolution(self, w, h):
        pass

    def info(self):
        return {"kind": self.kind}

    def close(self):
        self.closed = True


def test_hub_delegates_and_hot_swaps():
    first, second = FakeSrc(), FakeSrc()
    hub = SourceHub(first)
    assert hub.kind == "fake"
    frame, ts = hub.latest()
    assert frame.shape == (2, 2, 3)
    hub.mirror_input = True
    assert first.mirror_input is True
    hub.switch(second)
    assert hub.source is second
    assert hub.mirror_input is False      # delegation follows the new source
    hub.mirror_input = True
    assert second.mirror_input is True
    deadline = time.time() + 2
    while time.time() < deadline and not first.closed:
        time.sleep(0.02)
    assert first.closed                   # old source closed in background
