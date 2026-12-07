"""
sample_journeys.py — a random sample of item journeys from the clips, judged
one by one (not clips the viewer chose, and per item, not per clip).

    python tools/sample_journeys.py --clips data/clips.json --days 2026-11-25 2026-11-30 --n 100 --out sample.csv
    python tools/sample_journeys.py --clips tools/out/ssrc/full/TN9/cameras_*/clips.json --n 50 --out sample_tn9.csv
    python tools/sample_journeys.py --days 2026-12-01 2026-12-02 2026-12-03 2026-12-04 2026-12-05         --per-item --skip-camera Home --n 200 --out ../docs/bao-cao/thuc-nghiem/danh_gia_kltn.csv

Every item of every item clip of those days is a candidate; --n of them are
drawn (--seed fixed, so the sample can be told and redrawn). Each is played
from 2 s before its pick to 2 s after its end, with the system's drawing (its
number on it), then judged:

    1  right       a real pick of a real object, and its end right (put down where it lies /
                   carried out of the picture)
    2  no pick     nothing was taken (a face, a keyboard, a touch, a chair...)
    3  wrong end   a real pick, but the end is wrong (put down elsewhere, "carried out" while
                   still there, cut in two)
    4  wrong who   a real pick, the end right, but the item / person mixed with another
    s  cannot tell        r  play again        q  stop (what was done is kept)

A verdict key works while the clip plays too: once you can tell, press it and the next one
starts. Rows already in --out are not asked again, so a stopped run goes on where it stopped.

--per-item: an item seen by two cameras is in several clips (each camera's, the joined one);
draw each item once, in the clip with the most cameras (else the one that shows most of it).
"""

import argparse
import csv
import glob
import json
import os
import random
import time

import cv2

VERDICTS = {ord("1"): "right", ord("2"): "no pick", ord("3"): "wrong end", ord("4"): "wrong who",
            ord("s"): "cannot tell"}


def candidates(clip_files, days):
    out = []
    for cf in clip_files:
        root = os.path.dirname(os.path.abspath(cf))
        with open(cf, encoding="utf-8") as f:
            clips = json.load(f)
        for c in clips:
            if c.get("trigger") != "item" or not c.get("file"):
                continue
            day = time.strftime("%Y-%m-%d", time.localtime(c["startedAt"] / 1000))
            if days and day not in days:
                continue
            path = os.path.join(root, c["file"])
            if not os.path.isfile(path):
                continue
            for it in c.get("items") or []:
                if it.get("pickOffsetMs") is None:
                    continue
                out.append({"clip": c["id"], "file": path, "camera": c.get("cameraName", ""), "day": day,
                            "cams": len(c.get("cameraIds") or [c.get("cameraId")]),
                            "item": it["id"], "no": it.get("no"), "state": it.get("state"),
                            "pick_s": it["pickOffsetMs"] / 1000,
                            "end_s": (it.get("endOffsetMs") or c.get("durationMs", 0)) / 1000,
                            "name": it.get("name") or ""})
    return out


def per_item(cands):
    best = {}
    for c in cands:
        k = (c["cams"], c["end_s"] - c["pick_s"])
        if c["item"] not in best or k > best[c["item"]][0]:
            best[c["item"]] = (k, c)
    return [c for _, c in sorted(best.values(), key=lambda kc: (kc[1]["day"], kc[1]["clip"], kc[1]["item"]))]


def play(path, a, b, label):
    """Plays a..b; returns the key that stopped it early (a verdict, r, q), else None."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(a * fps)))
    n = int((b - a) * fps)
    for _ in range(max(1, n)):
        ok, frame = cap.read()
        if not ok:
            break
        cv2.putText(frame, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow("journey", frame)
        key = cv2.waitKey(max(1, int(1000 / fps / 1.5))) & 0xFF   # 1.5x
        if key == ord(" "):                                        # space: to the end
            break
        if key in VERDICTS or key in (ord("r"), ord("q"), 27):
            cap.release()
            return key
    cap.release()
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--clips", nargs="+", default=["data/clips.json"], help="clips.json file(s) (globs work)")
    ap.add_argument("--days", nargs="*", help="only clips of these days (YYYY-MM-DD)")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--camera", help="only this camera's clips")
    ap.add_argument("--skip-camera", nargs="*", default=[], help="leave out these cameras' clips (by name)")
    ap.add_argument("--per-item", action="store_true", help="each item once (see above)")
    ap.add_argument("--sample", help="judge the journeys of this list (tools/sample_strips.py's sample.csv) "
                                     "instead of drawing them here")
    ap.add_argument("--out", default="sample.csv")
    a = ap.parse_args()

    if a.sample:
        with open(a.sample, encoding="utf-8-sig") as f:
            picked = [{**r, "pick_s": float(r["pick_s"]), "end_s": float(r["end_s"])} for r in csv.DictReader(f)]
        print(f"{len(picked)} journeys from {a.sample}")
    else:
        files = [f for pat in a.clips for f in glob.glob(pat)]
        cands = [c for c in candidates(files, set(a.days or []))
                 if (not a.camera or c["camera"] == a.camera) and c["camera"] not in a.skip_camera]
        if a.per_item:
            cands = per_item(cands)
        picked = random.Random(a.seed).sample(cands, min(a.n, len(cands)))
        print(f"{len(cands)} journeys, {len(picked)} drawn (seed {a.seed})")

    fields = ["n", "day", "camera", "clip", "item", "no", "state", "name", "pick_s", "end_s", "verdict", "file"]
    done = set()
    if os.path.isfile(a.out):
        with open(a.out, encoding="utf-8") as f:
            done = {(r["clip"], r["item"]) for r in csv.DictReader(f)}
    new = not os.path.isfile(a.out)
    with open(a.out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        for i, c in enumerate(picked, 1):
            if (c["clip"], str(c["item"])) in done:
                continue
            label = f"{i}/{len(picked)}  Mon {c['no']} ({c['state']})  1 right 2 no pick 3 wrong end 4 wrong who"
            while True:
                key = play(c["file"], max(0.0, c["pick_s"] - 2), c["end_s"] + 2, label)
                if key is None:
                    key = cv2.waitKey(0) & 0xFF
                while key not in VERDICTS and key not in (ord("r"), ord("q"), 27):
                    key = cv2.waitKey(0) & 0xFF
                if key == ord("r"):
                    continue
                break
            if key in (ord("q"), 27):
                break
            w.writerow({"n": i, **{k: c[k] for k in fields if k in c}, "verdict": VERDICTS[key]})
            f.flush()
    cv2.destroyAllWindows()

    with open(a.out, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["verdict"] != "cannot tell"]
    if rows:
        k = sum(r["verdict"] == "right" for r in rows)
        n = len(rows)
        z = 1.96
        p = k / n
        d = 1 + z * z / n
        c = (p + z * z / (2 * n)) / d
        h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
        print(f"right {k}/{n} = {p:.3f}, 95% Wilson {c - h:.3f}-{c + h:.3f}")
        for v in ("no pick", "wrong end", "wrong who"):
            print(f"  {v}: {sum(r['verdict'] == v for r in rows)}")


if __name__ == "__main__":
    main()
