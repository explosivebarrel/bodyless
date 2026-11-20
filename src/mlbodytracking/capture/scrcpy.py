"""Phone camera over scrcpy: adb tunnel + raw H.264 stream -> PyAV decode.

Our process IS the scrcpy client: the bundled scrcpy-server jar is pushed to
the device and launched in raw-stream mode (scrcpy >= 4) — one socket carrying
raw Annex-B H.264, no frame metadata to parse. This replaces the
scrcpy window -> OBS virtual camera -> OpenCV chain (two extra re-encodes and
three windows). Camera capture needs Android 12+.

Protocol facts (scrcpy doc/develop.md, doc/camera.md):
  adb push scrcpy-server /data/local/tmp/<name>.jar
  adb forward tcp:<port> localabstract:scrcpy_<scid>
  adb shell CLASSPATH=<jar> app_process / com.genymobile.scrcpy.Server <ver>
      tunnel_forward=true audio=false control=false cleanup=false
      raw_stream=true scid=<scid> max_size=<px> max_fps=<fps>
      video_source=camera camera_facing=back
  forward tunnel: the device sends one dummy byte before the stream
"""

import logging
import random
import re
import socket
import subprocess
import threading
import time
from collections import deque

import av
import cv2

log = logging.getLogger(__name__)

REMOTE_JAR = "/data/local/tmp/mlbt_scrcpy_server.jar"
SERVER_CLASS = "com.genymobile.scrcpy.Server"
_START_CODE = b"\x00\x00\x00\x01"


class AdbError(RuntimeError):
    pass


class StreamDown(RuntimeError):
    """Stream died / never started: tear down and reconnect."""


_CAM_LINE = re.compile(
    r"--camera-id=(\d+)\s+\((\w+),\s+(\d+)x(\d+),\s+fps=\{([^}]*)\},\s+"
    r"zoom-range=\[([^\]]*)\]\)")
_SIZE_LINE = re.compile(r"^\s+- (\d+)x(\d+)\s*$")


def list_cameras(scrcpy_exe: str, serial: str | None = None) -> dict:
    """`scrcpy --list-camera-sizes` parsed: cameras with facing, max
    resolution, supported fps set, zoom range and capture size list."""
    args = [scrcpy_exe]
    if serial:
        args += ["--serial", serial]
    args.append("--list-camera-sizes")
    out = subprocess.run(args, capture_output=True, timeout=60)
    text = (out.stdout + b"\n" + out.stderr).decode(errors="replace")
    cams: dict[str, dict] = {}
    order: list[str] = []
    cur: str | None = None
    for line in text.splitlines():
        m = _CAM_LINE.search(line)
        if m:
            cur = m.group(1)
            order.append(cur)
            cams[cur] = {
                "id": cur,
                "facing": m.group(2),
                "max_resolution": f"{m.group(3)}x{m.group(4)}",
                "fps": [int(v) for v in m.group(5).split(",") if v.strip()],
                "zoom_range": [float(v) for v
                               in m.group(6).split(",") if v.strip()],
                "sizes": [],
            }
            continue
        m = _SIZE_LINE.match(line)
        if m and cur is not None:
            cams[cur]["sizes"].append(f"{m.group(1)}x{m.group(2)}")
    return {"cameras": [cams[i] for i in order]}


class AdbTool:
    """Thin adb.exe wrapper. Always uses scrcpy's bundled adb so we never
    fight a second adb server binary over port 5037."""

    def __init__(self, adb_path: str):
        self.adb_path = adb_path

    def _run(self, *args: str, timeout: float = 10.0) -> str:
        try:
            out = subprocess.run([self.adb_path, *args],
                                 capture_output=True, timeout=timeout)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise AdbError(f"adb {' '.join(args[:3])}: {e}") from e
        text = (out.stdout + b"\n" + out.stderr).decode(errors="replace")
        if out.returncode != 0:
            raise AdbError(f"adb {' '.join(args[:3])} rc={out.returncode}: "
                           f"{text.strip()[:200]}")
        return text

    @staticmethod
    def parse_devices(output: str) -> list[tuple[str, str]]:
        """Parse `adb devices` output: [(serial, state), ...]."""
        out = []
        for line in output.splitlines():
            line = line.strip()
            if not line or line.startswith("List of devices") \
                    or line.startswith("*"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                out.append((parts[0], parts[1]))
        return out

    def devices(self) -> list[tuple[str, str]]:
        return self.parse_devices(self._run("devices"))

    def connect(self, addr: str) -> str:
        # adb connect returns rc=0 even on failure — parse the text instead
        text = self._run("connect", addr)
        if "connected to" not in text and "already connected" not in text:
            raise AdbError(f"adb connect {addr}: {text.strip()[:200]}")
        return text.strip()

    def disconnect(self, addr: str) -> str:
        return self._run("disconnect", addr).strip()

    def push(self, serial: str, local: str, remote: str) -> None:
        self._run("-s", serial, "push", local, remote)

    def forward(self, serial: str, tcp_port: int, abstract: str) -> None:
        self._run("-s", serial, "forward", f"tcp:{tcp_port}",
                  f"localabstract:{abstract}")

    def remove_forward(self, serial: str, tcp_port: int) -> None:
        try:
            self._run("-s", serial, "forward", "--remove", f"tcp:{tcp_port}")
        except AdbError:
            pass  # already gone

    def shell(self, serial: str, command: str) -> subprocess.Popen:
        # long-running (the scrcpy server); caller owns the process
        return subprocess.Popen(
            [self.adb_path, "-s", serial, "shell", command],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def decode_h264_stream(reader, on_frame, mirror: bool = False) -> None:
    """Decode a raw Annex-B H.264 stream, calling on_frame(bgr ndarray) per
    frame. Returns after reader EOF (pending frames flushed); raises
    StreamDown/OSError on a dead stream — the caller reconnects either way.

    A bare CodecContext + parse(), NOT av.open(): the h264 demuxer probing
    over a custom file-like object access-violates in PyAV 17 (reproduced on
    the real MediaCodec stream; the same bytes decode fine from a file).
    """
    codec = av.CodecContext.create("h264", "r")
    codec.flags |= av.codec.context.Flags.low_delay

    def emit(packet=None) -> None:
        for frame in codec.decode(packet):
            img = frame.to_ndarray(format="bgr24")
            if mirror:
                img = cv2.flip(img, 1)
            on_frame(img)

    try:
        while True:
            data = reader.read(65536)
            if not data:
                break
            for packet in codec.parse(data):
                emit(packet)
        emit(None)   # reader EOF: flush pending frames, then return
    except StreamDown:
        emit(None)
        raise


class _StripReader:
    """Socket reader that drops any bytes before the first H.264 start code
    (forward-tunnel dummy byte, legacy meta tolerance). The prebuf bytes are
    part of the stream and MUST come back out of read() — they carry the
    SPS/PPS the decoder needs before the first IDR frame."""

    def __init__(self, sock: socket.socket, prebuf: bytes = b""):
        self._sock = sock
        self._buf = prebuf
        self._stripped = False
        self._try_strip()

    def _try_strip(self) -> None:
        i = self._buf.find(_START_CODE)
        if i >= 0:
            self._buf = self._buf[i:]
            self._stripped = True

    def read(self, n: int = -1) -> bytes:
        if not self._stripped:
            while len(self._buf) <= 512:
                chunk = self._sock.recv(4096)
                if not chunk:
                    raise StreamDown("stream closed before video started")
                self._buf += chunk
                self._try_strip()
                if self._stripped:
                    break
            if not self._stripped:
                raise StreamDown("no h264 start code at stream head")
        if self._buf:
            out, self._buf = self._buf, b""
            return out
        return self._sock.recv(65536)


class ScrcpySource:
    """Camera-compatible frame source (latest/meta/fps/opened/actual_size/
    apply_resolution/mirror_input/close) fed by a scrcpy camera stream.

    The constructor does no adb work — the worker thread connects and keeps
    reconnecting every `reconnect_s` until close(), like Camera.
    """

    kind = "scrcpy"

    def __init__(self, adb_path: str, server_jar: str, scrcpy_exe: str = "",
                 mirror_input: bool = False, reconnect_s: float = 2.0,
                 transport: str = "usb", wifi_addr: str = "",
                 device_serial: str = "", mode: str = "camera",
                 camera_facing: str = "back", camera_id: str = "",
                 camera_zoom: float = 1.0,
                 max_size: int = 1280, max_fps: int = 30, orientation: int = 0,
                 server_version: str = ""):
        self._adb_path = adb_path
        self._server_jar = server_jar
        self._scrcpy_exe = scrcpy_exe
        self.mirror_input = mirror_input
        self._reconnect_s = reconnect_s
        self._transport = transport
        self._wifi_addr = wifi_addr
        self._serial_pref = device_serial
        self._mode = mode
        self._camera_facing = camera_facing
        self._camera_id = camera_id
        self.camera_zoom = camera_zoom
        self.max_size = max_size
        self.max_fps = max_fps
        self._orientation = orientation
        self._version = server_version

        self._actual: tuple[int, int] | None = None
        self._sock: socket.socket | None = None
        self._proc: subprocess.Popen | None = None
        self._connected = False
        self._serial = ""
        self._forward_port = 0
        self._head = b""
        self._state = "connecting"
        self._last_error = ""
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._frame = None
        self._ts = 0.0
        self._grab_ts: deque[float] = deque(maxlen=60)
        self._gaps: deque[float] = deque(maxlen=150)   # frame arrival deltas
        self._last_arrival = 0.0
        self.phone_temp: float | None = None   # battery temp, °C (throttle sign)
        self._temp_thread = threading.Thread(target=self._temp_watcher,
                                             name="scrcpy-temp", daemon=True)
        self._temp_thread.start()
        self._thread = threading.Thread(target=self._loop,
                                        name="scrcpy-source", daemon=True)
        self._thread.start()

    # -- camera-compatible interface -----------------------------------------

    def latest(self) -> tuple:
        with self._lock:
            if self._frame is None:
                return None, 0.0
            return self._frame.copy(), self._ts

    def meta(self) -> tuple:
        with self._lock:
            size = ((self._frame.shape[1], self._frame.shape[0])
                    if self._frame is not None else None)
            return size, self._ts

    @property
    def opened(self) -> bool:
        return self._connected

    @property
    def fps(self) -> float:
        with self._lock:
            ts = list(self._grab_ts)
        if len(ts) < 2:
            return 0.0
        span = ts[-1] - ts[0]
        return (len(ts) - 1) / span if span > 0 else 0.0

    def actual_size(self) -> tuple[int, int] | None:
        with self._lock:
            return self._actual

    def apply_resolution(self, width: int, height: int) -> None:
        # scrcpy max_size caps the larger side; closing the socket makes the
        # worker tear down and restart the stream with the new max_size.
        # Close under the lock: a concurrent _teardown could null _sock right
        # between the check and the close (audit issue 1.3)
        self.max_size = max(int(width), int(height))
        self._set_state("reconnecting")
        with self._lock:
            sock = self._sock
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass

    def info(self) -> dict:
        with self._lock:
            gaps = sorted(self._gaps)
        frame_ms = None
        if gaps:
            n = len(gaps)
            frame_ms = {"p50": round(gaps[n // 2] * 1000),
                        "p90": round(gaps[int(n * 0.9)] * 1000),
                        "max": round(gaps[-1] * 1000), "n": n}
        return {"kind": self.kind, "state": self._state,
                "mode": self._mode, "transport": self._transport,
                "serial": self._serial, "max_size": self.max_size,
                "max_fps": self.max_fps, "orientation": self._orientation,
                "camera_id": self._camera_id,
                "camera_facing": self._camera_facing,
                "camera_zoom": self.camera_zoom,
                "frame_ms": frame_ms,
                "phone_temp": self.phone_temp,
                "error": self._last_error or None,
                "opened": self.opened, "fps": round(self.fps, 1),
                # scrcpy's max_fps is a device-side hint: the camera silently
                # clamps to what it supports at this size (and thermally),
                # so surface requested-vs-actual instead of failing silently
                "fps_clamped": (self.opened and self.fps > 0
                                and self.fps < 0.8 * self.max_fps)}

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        self._teardown()

    # -- worker ---------------------------------------------------------------

    def _temp_watcher(self) -> None:
        """Battery temperature every 15 s — thermal throttling of the phone
        camera shows up as an fps drop long before anything else does."""
        while not self._stop.wait(15.0):
            if not self._serial:
                continue
            try:
                out = subprocess.run(
                    [self._adb_path, "-s", self._serial, "shell",
                     "dumpsys battery | grep temperature"],
                    capture_output=True, timeout=15)
                m = re.search(r"temperature:\s*(\d+)",
                              out.stdout.decode(errors="replace"))
                if m:
                    self.phone_temp = int(m.group(1)) / 10.0
            except (OSError, subprocess.TimeoutExpired):
                pass

    def _set_state(self, state: str) -> None:
        self._state = state

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._start_stream()
                self._pump()
                raise StreamDown("stream ended")
            except (StreamDown, AdbError, OSError, av.FFmpegError) as e:
                self._last_error = str(e)[:200]
                # surface the device-side scrcpy error when it died with us
                if self._proc is not None and self._proc.poll() is not None \
                        and self._proc.stderr is not None:
                    tail = (self._proc.stderr.read() or b"") \
                        .decode(errors="replace").strip()
                    if tail:
                        self._last_error = f"{self._last_error} | " \
                                           f"device: {tail[:160]}"
                self._set_state("reconnecting")
            finally:
                self._teardown()
            self._stop.wait(self._reconnect_s)

    def _detect_version(self) -> str:
        if self._version:
            return self._version
        if self._scrcpy_exe:
            try:
                out = subprocess.run([self._scrcpy_exe, "--version"],
                                     capture_output=True, timeout=10)
                text = (out.stdout + out.stderr).decode(errors="replace")
                m = re.search(r"scrcpy (\d+\.\d+(?:\.\d+)?)", text)
                if m:
                    return m.group(1)
            except (OSError, subprocess.TimeoutExpired):
                pass
        raise AdbError("scrcpy server version unknown — set source.server_version")

    def _resolve_serial(self, adb: AdbTool) -> str:
        if self._transport == "wifi" and self._wifi_addr:
            ip = self._wifi_addr.split(":")[0]
            for serial, state in adb.devices():
                if serial == self._wifi_addr and state == "device":
                    return serial
            adb.connect(self._wifi_addr)
            for serial, state in adb.devices():
                if serial == self._wifi_addr and state == "device":
                    return serial
            raise AdbError(f"adb connect {self._wifi_addr} failed")
        devs = [(s, st) for s, st in adb.devices() if st == "device"]
        if self._serial_pref:
            if any(s == self._serial_pref for s, _ in devs):
                return self._serial_pref
            raise AdbError(f"device {self._serial_pref} not attached")
        if not devs:
            raise AdbError("no adb device attached")
        if len(devs) > 1:
            raise AdbError(f"multiple adb devices {devs} — set source.device_serial")
        return devs[0][0]

    def _server_cmd(self, scid: int) -> str:
        args = [f"CLASSPATH={REMOTE_JAR}", "app_process", "/", SERVER_CLASS,
                self._detect_version(),
                "tunnel_forward=true", "audio=false", "control=false",
                "cleanup=false", "raw_stream=true",
                f"scid={scid:x}",
                f"max_size={self.max_size}", f"max_fps={self.max_fps}",
                f"video_source={self._mode}"]
        if self._mode == "camera":
            if self._camera_id:
                args.append(f"camera_id={self._camera_id}")
            else:
                args.append(f"camera_facing={self._camera_facing}")
            if self.camera_zoom and self.camera_zoom != 1.0:
                args.append(f"camera_zoom={self.camera_zoom}")
        if self._orientation is not None:
            args.append(f"capture_orientation={self._orientation}")
        return " ".join(args)

    @staticmethod
    def _pick_port() -> int:
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        return port

    def _start_stream(self) -> None:
        self._set_state("connecting")
        adb = AdbTool(self._adb_path)
        self._serial = self._resolve_serial(adb)
        adb.push(self._serial, self._server_jar, REMOTE_JAR)
        # scid travels and formats as hex: the server parses it with radix 16
        # and listens on localabstract:scrcpy_%08x
        scid = random.getrandbits(31)
        self._forward_port = self._pick_port()
        adb.forward(self._serial, self._forward_port, f"scrcpy_{scid:08x}")
        self._proc = adb.shell(self._serial, self._server_cmd(scid))
        self._sock, self._head = self._wait_socket(self._forward_port)

    def _wait_socket(self, port: int) -> tuple[socket.socket, bytes]:
        """Wait for a *live* stream. adb accepts local TCP connections even
        when nothing listens on the device yet and closes them right after —
        so TCP success proves nothing. Only the first data bytes (dummy byte
        or H.264 head) prove the device side is connected; until then we
        reconnect the local end."""
        deadline = time.time() + 10.0
        while time.time() < deadline:
            if self._stop.is_set():
                raise StreamDown("closed")
            if self._proc is not None and self._proc.poll() is not None:
                tail = b""
                if self._proc.stderr is not None:
                    tail = self._proc.stderr.read() or b""
                raise StreamDown(f"scrcpy server exited: "
                                 f"{tail.decode(errors='replace').strip()[:200]}")
            try:
                s = socket.create_connection(("127.0.0.1", port), timeout=2.0)
            except OSError:
                time.sleep(0.3)
                continue
            s.settimeout(1.5)
            try:
                head = s.recv(4096)
            except socket.timeout:
                s.close()               # device side not connected yet
                time.sleep(0.3)
                continue
            if not head:
                s.close()               # adb closed it: device side gone
                time.sleep(0.3)
                continue
            s.settimeout(10.0)
            return s, head
        raise StreamDown(f"no stream on tcp/{port} — device side never came up")

    def _pump(self) -> None:
        reader = _StripReader(self._sock, prebuf=self._head)
        store = self._store_frame
        decode_h264_stream(reader, store)

    def _store_frame(self, img) -> None:
        now = time.time()
        # mirror read per frame: the flag toggles live (the decoder thread
        # captured it once at start and a toggle did nothing until reconnect)
        if self.mirror_input:
            img = cv2.flip(img, 1)
        first = False
        with self._lock:
            if self._last_arrival:
                self._gaps.append(now - self._last_arrival)
            self._last_arrival = now
            self._frame = img
            self._ts = now
            self._actual = (img.shape[1], img.shape[0])
            self._grab_ts.append(now)
            if not self._connected:
                self._connected = True
                first = True
        self._set_state("streaming")
        if first:
            log.info("scrcpy: streaming %sx%s from %s (%s/%s)",
                     img.shape[1], img.shape[0], self._serial,
                     self._transport, self._mode)

    def _teardown(self) -> None:
        self._connected = False
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self._proc is not None:
            self._proc.terminate()
            self._proc = None
        # best-effort forward cleanup; a stale forward is harmless
        if self._serial and self._forward_port:
            try:
                AdbTool(self._adb_path).remove_forward(self._serial,
                                                       self._forward_port)
            except (AdbError, OSError):
                pass
        self._forward_port = 0
        self._serial = ""
