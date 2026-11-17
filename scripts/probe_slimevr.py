"""Live probe: does our SlimeVR UDP framing work against the real server?

Framing A: >i q  (u32 packet id, u64 packet number) — new protocol.
Framing B: >BB   (u8 id, u8 number) — legacy.
Server responds to a handshake with the magic string 'Hey OVR =D 5'.
"""
import socket
import struct
import time
import sys

SERVER = ("127.0.0.1", 6969)
PROTO_VER = 7

def hs_payload():
    # boardType, imuType, mcuType, 12B imu info, protocolVersion,
    # len+nul-terminated fw string, 6B mac
    fw = b"MLBT\x00"
    return (struct.pack(">III", 0, 0, 0) + b"\x00" * 12 +
            struct.pack(">I", PROTO_VER) + bytes([len(fw)]) + fw +
            b"\x01\x02\x03\x04\x05\x06")

def sensor_info(framer, num, sid, status=1, stype=0, pos=0, dtype=0):
    payload = bytes([sid, status, stype, 0, 0, 1, pos, dtype])
    return framer(15, num, payload)

def rotation(framer, num, sid, q_xyzw):
    return framer(17, num, bytes([sid, 1]) +
                  struct.pack(">ffff", *q_xyzw) + b"\x00")

def position(framer, num, sid, xyz):
    return framer(27, num, bytes([sid]) + struct.pack(">fff", *xyz))

def main():
    s = socket.socket(socket.AF_UDP if hasattr(socket, "AF_UDP") else socket.AF_INET,
                      socket.SOCK_DGRAM)
    s.settimeout(2.0)
    for name, framer in (
            ("A: >iq", lambda i, n, p: struct.pack(">iq", i, n) + p),
            ("B: >BB", lambda i, n, p: struct.pack(">BB", i, n) + p)):
        s.sendto(framer(3, 0, hs_payload()), SERVER)
        try:
            data, addr = s.recvfrom(1024)
            ok = b"Hey OVR =D 5" in data
            print(f"framing {name}: response={data[:20]!r} magic={ok}")
            if not ok:
                continue
            fr = framer
            # sensor info: 0=waist(HIP 6), 1=r_foot(12), 2=l_foot(11)
            for n_i, (sid, pos) in enumerate(((0, 6), (1, 12), (2, 11))):
                s.sendto(sensor_info(fr, n_i + 1, sid, pos=pos), SERVER)
                time.sleep(0.05)
            # stream 3 seconds of poses at ~30 Hz
            num = 10
            t0 = time.time()
            f = 0
            while time.time() - t0 < 3.0:
                f += 1
                ang = 0.3 * f / 90
                q = (0.0, 0.0, float(np_sin(ang)), float(np_cos(ang)))
                for sid, (xyz) in ((0, (0.0, 0.0, 1.0)),
                                   (1, (0.15, 0.0, 0.05)),
                                   (2, (-0.15, 0.0, 0.05))):
                    s.sendto(rotation(fr, num, sid, q), SERVER); num += 1
                    s.sendto(position(fr, num, sid, xyz), SERVER); num += 1
                time.sleep(1 / 30)
            print(f"streamed {f} frames with framing {name}")
            return
        except socket.timeout:
            print(f"framing {name}: no response")
    print("no framing produced a handshake response")

def np_sin(x):
    import math
    return math.sin(x)

def np_cos(x):
    import math
    return math.cos(x)

if __name__ == "__main__":
    main()
