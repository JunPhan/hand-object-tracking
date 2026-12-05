"""
loc_error.py — how close the system's item boxes and points were to the true
boxes drawn with tools/annotate_boxes.py, and how long items were followed by
the hand only.

    python tools/loc_error.py boxes_gt.csv tools/out/cameras_<time>/positions/<day>.csv [--json out.json]

For each frame with a true box (label "box"), the positions row of the same
camera, item and time:
    IoU                 of the system's box (none: 0) with the true box
    success@0.5 / @0.3  share of frames with IoU at least that
    centre error        the system's point (path) to the true box's centre,
                        as a share of the frame width and in true-box diagonals
    point inside        share of frames whose point lies in the true box
split by the tracking state when the row was written (source: hands23 = the
hand model saw it held in the last 2.5 s, box = only the item's box, hand =
only the hand). Labels "hidden" / "none" are counted apart ("none": the system
followed an item no one held).

Hand-only stretches (from the positions alone, every held item): how much of
the held time had no box, and how long such stretches lasted.
"""

import argparse
import csv
import json
import math
from collections import defaultdict

import numpy as np


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def fnum(s):
    return float(s) if s not in ("", None) else None


def stats(rows):
    if not rows:
        return None
    ious = np.array([r["iou"] for r in rows])
    ce = np.array([r["centre_w"] for r in rows])
    cd = np.array([r["centre_diag"] for r in rows])
    return {"n": len(rows), "iou_mean": round(float(ious.mean()), 3), "iou_median": round(float(np.median(ious)), 3),
            "success_0.5": round(float((ious >= 0.5).mean()), 3), "success_0.3": round(float((ious >= 0.3).mean()), 3),
            "has_box": round(float(np.mean([r["has_box"] for r in rows])), 3),
            "centre_err_w_median": round(float(np.median(ce)), 4), "centre_err_w_p90": round(float(np.percentile(ce, 90)), 4),
            "centre_err_diag_median": round(float(np.median(cd)), 2),
            "point_inside": round(float(np.mean([r["inside"] for r in rows])), 3)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("truth", help="boxes_gt.csv from tools/annotate_boxes.py")
    ap.add_argument("positions", nargs="+")
    ap.add_argument("--json", help="write the numbers here")
    ap.add_argument("--aspect", type=float, default=16 / 9, help="frame width / height (centre error in widths)")
    a = ap.parse_args()

    pos = {}
    by_item = defaultdict(list)
    for p in a.positions:
        with open(p, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                pos[(r["camera"], int(r["time_ms"]), r["item"])] = r
                if r["state"] == "held":
                    by_item[(r["camera"], r["item"])].append((int(r["time_ms"]), r["source"], r["box_x1"] != ""))

    labels = defaultdict(int)
    rows = []
    with open(a.truth, encoding="utf-8") as f:
        for g in csv.DictReader(f):
            labels[g["label"]] += 1
            if g["label"] != "box":
                continue
            r = pos.get((g["camera"], int(g["time_ms"]), g["item"]))
            if r is None:
                labels["box, no positions row"] += 1
                continue
            gt = tuple(float(g[k]) for k in ("x1", "y1", "x2", "y2"))
            sb = tuple(fnum(r[k]) for k in ("box_x1", "box_y1", "box_x2", "box_y2"))
            has_box = None not in sb
            x, y = float(r["x"]), float(r["y"])
            gc = ((gt[0] + gt[2]) / 2, (gt[1] + gt[3]) / 2)
            dx, dy = (x - gc[0]), (y - gc[1]) / a.aspect          # y in widths
            diag = math.hypot(gt[2] - gt[0], (gt[3] - gt[1]) / a.aspect)
            rows.append({"source": r["source"], "iou": iou(sb, gt) if has_box else 0.0, "has_box": has_box,
                         "centre_w": math.hypot(dx, dy), "centre_diag": math.hypot(dx, dy) / max(diag, 1e-6),
                         "inside": gt[0] <= x <= gt[2] and gt[1] <= y <= gt[3]})

    report = {"labels": dict(labels), "all": stats(rows),
              "by_source": {s: stats([r for r in rows if r["source"] == s]) for s in sorted({r["source"] for r in rows})}}

    # hand-only stretches: consecutive rows of one held item with no box
    held_s, hand_s, stretches = 0.0, 0.0, []
    for pts in by_item.values():
        pts.sort()
        run = None
        for (t0, src, box), (t1, _, _) in zip(pts, pts[1:]):
            dt = min((t1 - t0) / 1000, 1.0)         # a gap over 1 s is not followed time
            held_s += dt
            if src == "hand" and not box:
                hand_s += dt
                run = (run or 0.0) + dt
            elif run is not None:
                stretches.append(run)
                run = None
        if run is not None:
            stretches.append(run)
    report["hand_only"] = {"held_s": round(held_s, 1), "hand_only_share": round(hand_s / held_s, 3) if held_s else None,
                           "stretches": len(stretches),
                           "stretch_median_s": round(float(np.median(stretches)), 2) if stretches else None,
                           "stretch_p90_s": round(float(np.percentile(stretches, 90)), 2) if stretches else None}

    print(f"labels: {dict(labels)}")
    for name, s in [("all", report["all"]), *report["by_source"].items()]:
        if s:
            print(f"{name:<8} n {s['n']:>4}  IoU mean {s['iou_mean']:.3f}  success@0.5 {s['success_0.5']:.2f}  "
                  f"@0.3 {s['success_0.3']:.2f}  centre err {s['centre_err_w_median']:.3f} W "
                  f"({s['centre_err_diag_median']:.2f} diag)  inside {s['point_inside']:.2f}")
    h = report["hand_only"]
    print(f"hand only: {h['hand_only_share']} of {h['held_s']} s held; {h['stretches']} stretches, "
          f"median {h['stretch_median_s']} s, p90 {h['stretch_p90_s']} s")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)
        print(f"-> {a.json}")


if __name__ == "__main__":
    main()
