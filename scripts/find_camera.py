"""Enumerate DirectShow camera indices that currently deliver frames.

On this machine OBS Virtual Camera is usually index 4, but the index shifts
after reboots — run this and put the working index into config.json.

Usage: python scripts/find_camera.py
"""

import cv2

working = []
for i in range(10):
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    ok, frame = cap.read()
    if ok:
        working.append(i)
        h, w = frame.shape[:2]
        print(f"camera {i}: OK, {w}x{h}")
    else:
        print(f"camera {i}: -")
    cap.release()

print("Working IDs:", working or "none found")
