"""Measure delivery jitter on the live server: WS status inter-message
gaps and MJPEG frame gaps. Evidence for the "data arrives in bursts"
report — distinguishes server-side stalls from client-side render jank.

Usage: python scripts/measure_delivery.py [port] [seconds]
"""

import asyncio
import json
import sys
import time
import urllib.request

import aiohttp

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8104
DUR = float(sys.argv[2]) if len(sys.argv) > 2 else 15.0


def stats(gaps):
    if not gaps:
        return "no samples"
    gaps = sorted(gaps)
    n = len(gaps)
    p50 = gaps[n // 2]
    p90 = gaps[int(n * 0.9)]
    p99 = gaps[min(n - 1, int(n * 0.99))]
    mx = gaps[-1]
    burst = sum(1 for g in gaps if g > 0.15)
    return (f"n={n} p50={p50*1000:.0f}ms p90={p90*1000:.0f}ms "
            f"p99={p99*1000:.0f}ms max={mx*1000:.0f}ms "
            f"gaps>150ms: {burst}")


async def ws_probe():
    async with aiohttp.ClientSession() as s:
        async with s.ws_connect(
                f"http://127.0.0.1:{PORT}/ws/status") as ws:
            await ws.receive_json()  # first frame carries the full ring
            gaps, sizes, t_prev = [], [], time.perf_counter()
            t_end = t_prev + DUR
            while time.perf_counter() < t_end:
                msg = await ws.receive_json()
                t = time.perf_counter()
                gaps.append(t - t_prev)
                sizes.append(len(json.dumps(msg.get("telemetry", {})
                                            .get("records", []))))
                t_prev = t
    print("WS status:", stats(gaps))
    print(f"  telemetry records/frame: avg="
          f"{sum(sizes)/max(len(sizes),1):.1f} max={max(sizes)}")


async def mjpeg_probe():
    async with aiohttp.ClientSession() as s:
        async with s.get(f"http://127.0.0.1:{PORT}/video.mjpeg?scale=0.5"
                         "&fps=10") as r:
            frames, gaps, t_prev = 0, [], time.perf_counter()
            t_end = t_prev + DUR
            buf = b""
            async for chunk in r.content.iter_chunked(65536):
                buf += chunk
                while b"--frame" in buf:
                    t = time.perf_counter()
                    if frames > 0:
                        gaps.append(t - t_prev)
                    t_prev = t
                    frames += 1
                    buf = buf.split(b"--frame", 1)[1]
                if time.perf_counter() > t_end:
                    break
    print("MJPEG:", stats(gaps), f"frames={frames}")


async def main():
    await asyncio.gather(ws_probe(), mjpeg_probe())


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    asyncio.run(main())
