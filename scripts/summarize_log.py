import re
import sys
import os

LOG = os.path.join(os.environ.get("TEMP", r"C:\Users\BlackX\AppData\Local\Temp"),
                   "footage_mhmr5.log")

for line in open(LOG, encoding="utf-8", errors="ignore"):
    if "'path'" not in line:
        continue
    p = re.search(r"'path': '([^']+)'", line).group(1)
    p = p.replace("assets/test/actions_footage\\", "")
    inf = re.search(r"'infer_ms_mean': ([\d.]+)", line)
    sent = re.search(r"'sent': (\d+)", line)
    fps = re.search(r"'replay_fps': ([\d.]+)", line)
    fs = re.search(r"'foot_pos_std_m': ([\d.]+)", line)
    bs = re.search(r"'body_score_mean': ([\d.]+)", line)
    print(f"{p[:40]:40} infer={inf.group(1) if inf else '?':>6} "
          f"sent={sent.group(1) if sent else '?':>4} "
          f"fps={fps.group(1) if fps else '?':>5} "
          f"foot_std={fs.group(1) if fs else '?'} "
          f"score={bs.group(1) if bs else '?'}")
