"""
annotate_boxes.py — the true box of an item in hand, drawn by hand on frames
picked at random, for tools/loc_error.py to compare with the system's boxes.

    python tools/run_cameras.py <cam3>.mp4 <cam4>.mp4                 (writes positions/ under its out dir)
    python tools/annotate_boxes.py tools/out/cameras_<time>/positions/<day>.csv \
        --video "Camera 3=data/recordings/<id3>_<time>.mp4" --video "Camera 4=data/recordings/<id4>_<time>.mp4" \
        --n 150 --out boxes_gt.csv

Frames are drawn from the moments an item was held (one at most every --every
seconds per item, then --n of them at random, --seed fixed). Each shows a small
white "+" where the system thinks the item is, only to say WHICH item is meant
(the one held by the person at the +); its box is not shown.

    drag a box round the item (again to redo, c clears), Enter / Space   keep it
    h                                         held but hidden (in the fist, behind the body)
    n                                         no item in hand there (the system was wrong)
    s                                         skip (cannot tell)
    q / Esc                                   stop; what was done is kept

Rows already in --out are not asked again (a stopped session goes on).
Boxes are saved as shares of the frame (0..1), like positions.
"""

import argparse
import csv
import json
import os
import random
from collections import defaultdict

import cv2

FIELDS = ["camera", "time_ms", "item", "label", "x1", "y1", "x2", "y2"]


def video_start(path):
    meta = os.path.splitext(path)[0] + ".json"
    if os.path.isfile(meta):
        with open(meta, encoding="utf-8") as f:
            return float(json.load(f)["startedAt"])
    raise SystemExit(f"no {meta}: the recording's start time is needed (tools/record_camera.py writes it)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("positions", nargs="+", help="positions csv(s) of the run")
    ap.add_argument("--video", action="append", required=True, metavar="CAMERA=FILE",
                    help="the recording of each camera, by the camera name in positions")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--every", type=float, default=1.0, help="seconds between two candidate frames of one item")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="boxes_gt.csv")
    a = ap.parse_args()

    videos = {}
    for v in a.video:
        cam, _, path = v.partition("=")
        videos[cam] = (path, video_start(path))

    last = defaultdict(lambda: -1e18)
    cands = []
    for p in a.positions:
        with open(p, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["state"] != "held" or r["camera"] not in videos:
                    continue
                t = int(r["time_ms"])
                key = (r["camera"], r["item"])
                if t - last[key] >= a.every * 1000:
                    last[key] = t
                    cands.append((r["camera"], t, r["item"], float(r["x"]), float(r["y"])))
    random.Random(a.seed).shuffle(cands)
    picked = cands[:a.n]
    print(f"{len(cands)} candidate frames, {len(picked)} picked (seed {a.seed})")

    done = set()
    if os.path.isfile(a.out):
        with open(a.out, encoding="utf-8") as f:
            done = {(r["camera"], int(r["time_ms"]), r["item"]) for r in csv.DictReader(f)}
    new_file = not os.path.isfile(a.out)
    out = open(a.out, "a", newline="", encoding="utf-8")
    w = csv.writer(out)
    if new_file:
        w.writerow(FIELDS)

    caps = {cam: cv2.VideoCapture(path) for cam, (path, _) in videos.items()}
    win = "annotate: box the item | h hidden  n none  s skip  q quit"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    for i, (cam, t, item, x, y) in enumerate(picked):
        if (cam, t, item) in done:
            continue
        cap = caps[cam]
        fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, round((t / 1000 - videos[cam][1]) * fps)))
        ok, frame = cap.read()
        if not ok:
            print(f"{cam} {t}: no frame, skipped")
            continue
        H, W = frame.shape[:2]
        show = frame.copy()
        px, py = int(x * W), int(y * H)
        cv2.drawMarker(show, (px, py), (255, 255, 255), cv2.MARKER_CROSS, 18, 2)
        cv2.putText(show, f"{i + 1}/{len(picked)}  {cam}  item {item}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        # drag with the left button (drawn as it goes), drag again to redo, c clears;
        # Enter / Space keeps the box (cv2.selectROI does not take the drag on OpenCV 5)
        drag = {"a": None, "b": None, "down": False}

        def on_mouse(ev, mx, my, _flags, _p):
            mx, my = min(max(mx, 0), W - 1), min(max(my, 0), H - 1)
            if ev == cv2.EVENT_LBUTTONDOWN:
                drag.update(a=(mx, my), b=(mx, my), down=True)
            elif ev == cv2.EVENT_MOUSEMOVE and drag["down"]:
                drag["b"] = (mx, my)
            elif ev == cv2.EVENT_LBUTTONUP and drag["down"]:
                drag.update(b=(mx, my), down=False)

        cv2.setMouseCallback(win, on_mouse)
        quit_ = False
        while True:
            view = show.copy()
            if drag["a"] and drag["b"]:
                cv2.rectangle(view, drag["a"], drag["b"], (0, 255, 0), 2)
            cv2.imshow(win, view)
            key = cv2.waitKey(20) & 0xFF
            if key == 255:
                continue
            if key in (ord("q"), 27):
                quit_ = True
                break
            if key == ord("c"):
                drag.update(a=None, b=None, down=False)
                continue
            if key in (ord("h"), ord("n"), ord("s")):
                break
            if key in (13, 10, 32):
                (x1, y1), (x2, y2) = drag["a"] or (0, 0), drag["b"] or (0, 0)
                if abs(x2 - x1) >= 3 and abs(y2 - y1) >= 3:
                    break
        if quit_:
            break
        label, box = None, ("", "", "", "")
        if key == ord("h"):
            label = "hidden"
        elif key == ord("n"):
            label = "none"
        elif key == ord("s"):
            label = "skip"
        else:
            label = "box"
            box = (round(min(x1, x2) / W, 4), round(min(y1, y2) / H, 4),
                   round(max(x1, x2) / W, 4), round(max(y1, y2) / H, 4))
        w.writerow([cam, t, item, label, *box])
        out.flush()
    out.close()
    cv2.destroyAllWindows()
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
