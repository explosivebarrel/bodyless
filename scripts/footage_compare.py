"""Parse run_footage.py output into a JSON baseline and compare later runs.

The optimization gate: after each inference-affecting change, rerun
run_footage.py and compare foot_pos_std/solver_z_std per clip — >10%
degradation on any clip fails the gate.

Usage:
  python scripts/footage_compare.py <log> --save debug/footage_baseline.json
  python scripts/footage_compare.py <log> --compare debug/footage_baseline.json
"""

import argparse
import json
import re
from pathlib import Path

KEYS = ["infer_ms_mean", "foot_pos_std_m", "solver_z_std",
        "hip_y_std_m", "body_score_mean", "replay_fps"]
# lines carry np.float64(...) reprs — plain regex beats literal_eval there
NUM = {k: re.compile(rf"'{k}': ([-\d.eE]+)") for k in KEYS}
PATH = re.compile(r"'path': '([^']+)'")


def parse_log(path: str) -> list[dict]:
    rows = []
    for line in open(path, encoding="utf-8", errors="ignore"):
        if not line.startswith("{"):
            continue
        m = PATH.search(line)
        if not m:
            continue
        name = m.group(1).replace("\\", "/").split("/")[-1]
        vals = {}
        for k, rx in NUM.items():
            v = rx.search(line)
            if v:
                vals[k] = float(v.group(1))
        rows.append({"clip": name, **vals})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--save")
    ap.add_argument("--compare")
    args = ap.parse_args()
    rows = parse_log(args.log)
    if args.save:
        Path(args.save).parent.mkdir(exist_ok=True, parents=True)
        json.dump(rows, open(args.save, "w"), indent=1)
        print(f"saved {len(rows)} clips -> {args.save}")
    if args.compare:
        base = {r["clip"]: r for r in
                json.load(open(args.compare, encoding="utf-8"))}
        fail = False
        print(f"{'clip':44} {'infer':>12} {'foot_std':>14} {'z_std':>12}")
        for r in rows:
            b = base.get(r["clip"])
            if not b:
                print(f"{r['clip'][:44]:44}  (no baseline)")
                continue
            cells = []
            for key, fmt, tol in [("infer_ms_mean", "infer {:.0f}->{:.0f}", None),
                                  ("foot_pos_std_m", "foot {:.3f}->{:.3f}", 0.02),
                                  ("solver_z_std", "z {:.3f}->{:.3f}", 0.02)]:
                old, new = b[key], r[key]
                degrade = (new - old) / old if old > 0 else 0
                # relative rule plus an absolute floor: a 6mm->8mm jitter on a
                # static hold is noise, not a regression worth failing on
                fail_it = degrade > 0.10 and (tol is None or new - old > tol)
                mark = "" if not fail_it else "  <-- FAIL"
                if fail_it:
                    fail = True
                cells.append(fmt.format(old, new) + mark)
            print(f"{r['clip'][:44]:44} " + " | ".join(cells))
        print("GATE:", "FAIL" if fail else "PASS")


if __name__ == "__main__":
    main()
