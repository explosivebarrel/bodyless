"""Mock SlimeVR server: FK-replay of what BodyLess feeds, no GUI needed.

Listens on UDP 6969 (pass another port as argv[1] to sit beside the real
server), answers the handshake magic, parses packets 15/17/27, runs the
fed quaternions through the ported server FK (output/slimevr_fk.py) and
prints joint positions next to the positions BodyLess sends. The FK
joints should land on the fed positions: any drift is a convention bug.

  python scripts/probe_slimevr.py [port]
"""
import socket
import struct
import sys
import time

import numpy as np

sys.path.insert(0, "src")
from mlbodytracking.output.slimevr import TRACKER_MAP               # noqa: E402
from mlbodytracking.output.slimevr_fk import fk_skeleton            # noqa: E402

NAME_BY_SID = {sid: name for name, (sid, _pos) in TRACKER_MAP.items()}
LENGTHS = {"hip_w": 0.32, "thigh": 0.42, "shin": 0.43, "foot_len": 0.25,
           "waist": 0.30}


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 6969
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", port))
    sock.settimeout(0.5)
    print(f"mock SlimeVR server on 127.0.0.1:{port} — start BodyLess")

    num = 0
    quat = {}            # sid -> fed quaternion (xyzw)
    pos = {}             # sid -> fed position (our frame)
    last_print = 0.0
    while True:
        try:
            data, addr = sock.recvfrom(4096)
        except socket.timeout:
            continue
        if len(data) < 12:
            continue
        pid, _pnum = struct.unpack(">iq", data[:12])
        payload = data[12:]
        if pid == 3:
            sock.sendto(b"\x03Hey OVR =D 5" + b"\x00" * 52, addr)
            quat.clear()
            pos.clear()
            print("handshake ok — streaming...")
        elif pid == 15 and len(payload) >= 2:
            print(f"  sensor {payload[0]} registered "
                  f"(position byte {payload[6] if len(payload) > 6 else '?'})")
        elif pid == 17 and len(payload) >= 18:
            sid = payload[0]
            quat[sid] = struct.unpack(">ffff", payload[2:18])
        elif pid == 27 and len(payload) >= 13:
            sid = payload[0]
            pos[sid] = struct.unpack(">fff", payload[1:13])
        elif pid == 10:
            num += 1
            sock.sendto(struct.pack(">iq", 10, num) + payload[:4], addr)

        now = time.monotonic()
        if now - last_print < 0.5 or not quat or not pos:
            continue
        last_print = now
        fed_q = {NAME_BY_SID[s]: q for s, q in quat.items() if s in NAME_BY_SID}
        fed_p = {NAME_BY_SID[s]: p for s, p in pos.items() if s in NAME_BY_SID}
        if not {"hip", "r_knee", "l_knee"} <= set(fed_q):
            continue
        hip_srv = np.array(fed_p.get("hip", (0, 1, 0)), dtype=float) \
            * np.array([1.0, 1.0, -1.0])          # our frame -> server frame
        joints = fk_skeleton(fed_q, hip_srv, LENGTHS)
        lines = []
        for side in ("r", "l"):
            for jname, tname in ((f"{side}_knee", f"{side}_knee"),
                                 (f"{side}_ankle", f"{side}_ankle")):
                fk = joints[jname]
                our = np.array(fed_p.get(tname, (np.nan,) * 3), dtype=float) \
                    * np.array([1.0, 1.0, -1.0])
                d = float(np.linalg.norm(fk - our)) if np.isfinite(our).all() \
                    else float("nan")
                lines.append(f"{jname}: fk=({fk[0]:+.2f},{fk[1]:+.2f},{fk[2]:+.2f}) "
                             f"ours=({our[0]:+.2f},{our[1]:+.2f},{our[2]:+.2f}) "
                             f"d={d * 100:.1f}cm")
        print(" | ".join(lines))


if __name__ == "__main__":
    main()
