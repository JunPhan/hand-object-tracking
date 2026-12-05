"""
sample_strips.py — the random sample of journeys (tools/sample_journeys.py's
draw, the same seed) as picture strips, one per journey, for judging them
without a player: 8 frames from just before the pick to just after the end,
the clip's own drawing on them (the item's number, box and way).

    python tools/sample_strips.py --clips data/clips.json --camera "Camera 3" \
        --days 2026-11-25 2026-11-26 2026-11-27 2026-11-28 2026-11-30 2026-12-01 \
        --n 100 --out tools/out/sample_c3

Writes <out>/sample.csv (the draw: n, clip, item, number, state, offsets,
file; a "verdict" column to fill: right / no pick / wrong end / wrong who /
cannot tell) and <out>/strips/NNN.jpg.
"""

import argparse
import csv
import os
import random
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sample_journeys import candidates  # noqa: E402

FIELDS = ["n", "day", "camera", "clip", "item", "no", "state", "name", "pick_s", "end_s", "verdict", "note", "file"]


def strip(path, pick, end, label, tile_w=480):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 15
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    mid = (pick + end) / 2
    ts = [pick - 1.5, pick, pick + 1.0, mid, end - 1.0, end, end + 1.0, end + 2.5]
    tiles = []
    for t in ts:
        t = min(max(0.0, t), max(0.0, dur - 0.1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, f = cap.read()
        if not ok:
            f = np.zeros((270, 480, 3), np.uint8)
        f = cv2.resize(f, (tile_w, int(tile_w * f.shape[0] / f.shape[1])))
        cv2.putText(f, f"{t:.1f}s", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(f, f"{t:.1f}s", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        tiles.append(f)
    h = max(x.shape[0] for x in tiles)
    tiles = [cv2.copyMakeBorder(x, 0, h - x.shape[0], 0, 0, cv2.BORDER_CONSTANT) for x in tiles]
    grid = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])])
    bar = np.zeros((30, grid.shape[1], 3), np.uint8)
    cv2.putText(bar, label, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return np.vstack([bar, grid])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--clips", nargs="+", default=["data/clips.json"])
    ap.add_argument("--camera", help="only this camera")
    ap.add_argument("--days", nargs="*")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    cands = [c for c in candidates(a.clips, set(a.days or [])) if not a.camera or c["camera"] == a.camera]
    picked = random.Random(a.seed).sample(cands, min(a.n, len(cands)))
    os.makedirs(os.path.join(a.out, "strips"), exist_ok=True)
    print(f"{len(cands)} journeys, {len(picked)} drawn (seed {a.seed})")
    with open(os.path.join(a.out, "sample.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for i, c in enumerate(picked, 1):
            label = (f"#{i}  {c['day']} {c['camera']}  Mon {c['no']}  state {c['state']}  "
                     f"pick {c['pick_s']:.1f}s end {c['end_s']:.1f}s")
            cv2.imwrite(os.path.join(a.out, "strips", f"{i:03d}.jpg"),
                        strip(c["file"], c["pick_s"], c["end_s"], label), [cv2.IMWRITE_JPEG_QUALITY, 82])
            w.writerow({"n": i, **{k: c[k] for k in FIELDS if k in c}, "verdict": "", "note": ""})
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
