"""Native BodyLess OpenVR driver UDP output (127.0.0.1:39571).

Sends compact 36-byte binary TrackerPacket frames (`magic=0x424C5452`) to our
C++ OpenVR driver (`driver_bodyless.dll`), which exposes BODYLESS_0..7 as
GenericTrackers in SteamVR without touching hand controller bindings.
"""

from __future__ import annotations

import json
import os
import socket
import struct
import subprocess
from pathlib import Path
from typing import Any

PACKET_MAGIC = 0x424C5452  # "BLTR"
PACKET_STRUCT = struct.Struct("<IBBH7f")  # 36 bytes
ALIGN_MAGIC = 0x424C5441   # "BLTA"
ALIGN_STRUCT = struct.Struct("<IB3x")     # 8 bytes

OPENVR_TRACKER_SLOTS: dict[str, int] = {
    "hip": 0,      # Waist
    "chest": 1,    # Chest
    "r_foot": 2,   # Right Foot
    "l_foot": 3,   # Left Foot
    "r_knee": 4,   # Right Knee
    "l_knee": 5,   # Left Knee
    "r_elbow": 6,  # Right Elbow
    "l_elbow": 7,  # Left Elbow
}

_STEAMVR_ROLES: dict[int, str] = {
    0: "TrackerRole_Waist",
    1: "TrackerRole_Chest",
    2: "TrackerRole_RightFoot",
    3: "TrackerRole_LeftFoot",
    4: "TrackerRole_RightKnee",
    5: "TrackerRole_LeftKnee",
    6: "TrackerRole_RightElbow",
    7: "TrackerRole_LeftElbow",
}


def pack_tracker_packet(
    slot: int,
    active: bool,
    pos_xyz: tuple[float, float, float] | list[float] | Any = (0.0, 0.0, 0.0),
    quat_xyzw: tuple[float, float, float, float] | list[float] | Any = (0.0, 0.0, 0.0, 1.0),
) -> bytes:
    return PACKET_STRUCT.pack(
        PACKET_MAGIC,
        int(slot) & 0xFF,
        1 if active else 0,
        0,
        float(pos_xyz[0]),
        float(pos_xyz[1]),
        float(pos_xyz[2]),
        float(quat_xyzw[0]),
        float(quat_xyzw[1]),
        float(quat_xyzw[2]),
        float(quat_xyzw[3]),
    )


class OpenVRNativeSender:
    """Sends body trackers over localhost UDP to driver_bodyless.dll."""

    def __init__(self, ip: str = "127.0.0.1", port: int = 39571) -> None:
        self.ip = ip
        self.port = int(port)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sent_frames = 0

    def reconnect(self, ip: str, port: int) -> None:
        self.ip = ip
        self.port = int(port)

    def send(self, trackers: list) -> None:
        by_name = {t.name: t for t in trackers}
        chunks: list[bytes] = []

        if any(t.name in OPENVR_TRACKER_SLOTS for t in trackers):
            for name, slot_id in sorted(OPENVR_TRACKER_SLOTS.items(), key=lambda kv: kv[1]):
                t = by_name.get(name)
                if t is None:
                    continue
                chunks.append(pack_tracker_packet(slot_id, True, t.position, t.quat_xyzw))
        else:
            for i, t in enumerate(trackers[:8]):
                chunks.append(pack_tracker_packet(i, True, t.position, t.quat_xyzw))

        if chunks:
            self._sock.sendto(b"".join(chunks), (self.ip, self.port))
            self.sent_frames += 1

    def align_to_hmd(self) -> None:
        """Ask driver_bodyless.dll to align its WorldFromDriver transform to the live HMD pose."""
        self._sock.sendto(ALIGN_STRUCT.pack(ALIGN_MAGIC, 1), (self.ip, self.port))

    def reset_align(self) -> None:
        """Reset driver_bodyless.dll WorldFromDriver transform back to identity."""
        self._sock.sendto(ALIGN_STRUCT.pack(ALIGN_MAGIC, 2), (self.ip, self.port))

    def disable_all(self) -> None:
        payload = b"".join(pack_tracker_packet(i, False) for i in range(len(OPENVR_TRACKER_SLOTS)))
        try:
            self._sock.sendto(payload, (self.ip, self.port))
        except Exception:
            pass

    def close(self) -> None:
        self.disable_all()
        try:
            self._sock.close()
        except Exception:
            pass


def _find_steam_dir() -> Path | None:
    for p in (
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Steam",
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Steam",
        Path(r"D:\Steam"),
    ):
        if (p / "steamapps" / "common" / "SteamVR").exists():
            return p
    return None


def _driver_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "drivers" / "bodyless_openvr" / "driver" / "bodyless"


def is_openvr_driver_installed() -> bool:
    vrpath = Path(os.environ.get("LOCALAPPDATA", "")) / "openvr" / "openvrpaths.vrpath"
    if not vrpath.exists():
        return False
    try:
        data = json.loads(vrpath.read_text(encoding="utf-8"))
        drv = str(_driver_dir()).lower()
        return any(str(Path(p)).lower() == drv for p in data.get("external_drivers", []))
    except Exception:
        return False


def install_openvr_driver() -> dict[str, Any]:
    drv = _driver_dir()
    dll = drv / "bin" / "win64" / "driver_bodyless.dll"
    if not dll.exists():
        return {"error": f"driver DLL not built: {dll}"}
    steam_dir = _find_steam_dir()
    if steam_dir is None:
        return {"error": "SteamVR installation not found"}
    vrpathreg = steam_dir / "steamapps" / "common" / "SteamVR" / "bin" / "win64" / "vrpathreg.exe"
    if not vrpathreg.exists():
        return {"error": f"vrpathreg.exe not found at {vrpathreg}"}

    proc = subprocess.run([str(vrpathreg), "adddriver", str(drv)], capture_output=True, text=True, timeout=5)
    if proc.returncode != 0:
        return {"error": (proc.stderr or proc.stdout or "vrpathreg adddriver failed").strip()}

    # Pre-assign BODYLESS_0..7 tracker roles in steamvr.vrsettings
    settings_p = steam_dir / "config" / "steamvr.vrsettings"
    if settings_p.exists():
        try:
            cfg = json.loads(settings_p.read_text(encoding="utf-8"))
            trackers = cfg.setdefault("trackers", {})
            for idx, role in _STEAMVR_ROLES.items():
                trackers[f"/devices/bodyless/BODYLESS_{idx}"] = role
            cfg.setdefault("steamvr", {})["activateMultipleDrivers"] = True
            settings_p.write_text(json.dumps(cfg, indent=3), encoding="utf-8")
        except Exception as exc:
            return {"installed": True, "driver_path": str(drv), "warning": f"roles not written: {exc}"}

    return {"installed": True, "driver_path": str(drv)}


def uninstall_openvr_driver() -> dict[str, Any]:
    drv = _driver_dir()
    steam_dir = _find_steam_dir()
    if steam_dir is None:
        return {"error": "SteamVR installation not found"}
    vrpathreg = steam_dir / "steamapps" / "common" / "SteamVR" / "bin" / "win64" / "vrpathreg.exe"
    if not vrpathreg.exists():
        return {"error": f"vrpathreg.exe not found at {vrpathreg}"}
    proc = subprocess.run([str(vrpathreg), "removedriver", str(drv)], capture_output=True, text=True, timeout=5)
    if proc.returncode != 0:
        return {"error": (proc.stderr or proc.stdout or "vrpathreg removedriver failed").strip()}
    return {"installed": False, "driver_path": str(drv)}
