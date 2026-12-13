"""
overlap_check.py — how well the spot map (tracking/overlap) learns from a
recording of the Monitor's boxes (camera_frame: boxes with keypoints and the
person's id on every camera), and what it would say about the ids.

    python tools/overlap_check.py data/overlap/live_20261208_a.jsonl [--aspect 1.778]

Record one with the server running (both cameras, people at work):
    python tools/overlap_check.py --record data/overlap/live.jsonl --seconds 600

Prints: when the map was trusted, its fit and tolerance; then, over the
frames after that, pairs of people the map puts at one spot in the two
cameras (same id / two ids) and ids it finds at two spots at once.
"""

import argparse
import asyncio
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tracking import overlap  # noqa: E402


def record(path, seconds, url="ws://127.0.0.1:8765"):
    import time
    import websockets

    async def run():
        async with websockets.connect(url, max_size=None) as ws:
            await ws.send(json.dumps({"type": "list_cameras", "requestId": "1"}))
            cams = None
            while cams is None:
                m = await ws.recv()
                if isinstance(m, str) and json.loads(m).get("requestId") == "1":
                    cams = [c["id"] for c in json.loads(m)["data"] if c.get("enabled")]
            await ws.send(json.dumps({"type": "watch", "cameraIds": cams, "requestId": "2"}))
            end = time.time() + seconds
            with open(path, "w") as f:
                while time.time() < end:
                    m = await ws.recv()
                    if isinstance(m, bytes):
                        continue
                    d = json.loads(m)
                    if d.get("type") == "camera_frame":
                        f.write(json.dumps({"cam": d["cameraId"], "t": d["timestampMs"] / 1000,
                                            "boxes": d["boxes"]}) + "\n")
    asyncio.run(run())


def frames(path, aspect):
    """-> [(cam, t, {key: (gid, point, good)})], one per analysed frame (the Monitor
    repeats an analysis on the frames between); point: overlap.anchor's."""
    out, last = [], {}
    for line in open(path):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:     # the last line, still being written
            continue
        sig = json.dumps(r["boxes"], sort_keys=True)
        if last.get(r["cam"]) == sig:
            continue
        last[r["cam"]] = sig
        people = {}
        for k, b in enumerate(r["boxes"]):
            kp = np.asarray(b["keypoints"], float) * [aspect, 1.0, 1.0] if b.get("keypoints") else None
            box = (b["x1"] * aspect, b["y1"], b["x2"] * aspect, b["y2"])
            pt = overlap.anchor(kp, box, 1.0, 1.0)            # x in picture heights
            people[b.get("trackId", f"k{k}")] = (b.get("trackId"), pt, pt[2])
        out.append((r["cam"], r["t"], people))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--aspect", type=float, default=16 / 9)
    ap.add_argument("--record", action="store_true", help="record LOG from the running server first")
    ap.add_argument("--seconds", type=float, default=600)
    a = ap.parse_args()
    if a.record:
        record(a.log, a.seconds)
    fr = frames(a.log, a.aspect)
    ov = overlap.Overlap(overlap.Params(fit_thread=False))     # replayed faster than live: fits in step
    cams = sorted({c for c, _, _ in fr})
    print(f"{len(fr)} frames, cameras {cams}, {fr[-1][1] - fr[0][1]:.0f} s")
    trusted_at = None
    stats = Counter()
    twos = Counter()
    ones = Counter()
    for cam, t, people in fr:
        ov.observe(cam, t, people)
        if trusted_at is None and len(cams) > 1 and ov.trusted(*cams[:2]):
            trusted_at = t
            print(f"trusted after {t - fr[0][1]:.0f} s: {ov.status()}")
        if trusted_at is None:
            continue
        for other in cams:
            if other == cam or other not in ov.now or abs(ov.now[other][0] - t) > ov.p.sync_s:
                continue
            theirs = {k: pt for k, (g, pt, _) in ov.now[other][1].items()}
            gid_of = {k: g for k, (g, pt, _) in ov.now[other][1].items()}
            mine = {k: pt for k, (g, pt, _) in people.items()}
            for k, (g, pt, _) in people.items():
                k2 = ov.at_spot(cam, pt, other, theirs)
                if k2 is not None and ov.at_spot(other, theirs[k2], cam, mine) == k:
                    g2 = gid_of[k2]
                    stats["same id" if g == g2 else "two ids"] += 1
                    if g != g2:
                        ones[tuple(sorted((str(g), str(g2))))] += 1
                if g is not None:
                    for k2, g2 in gid_of.items():
                        if g2 == g:
                            ap_ = ov.apart(cam, pt, other, theirs[k2])
                            stats[f"same id, apart={ap_}"] += 1
                            if ap_:
                                twos[g] += 1
    print(f"end: {ov.status()}")
    print("pairs at one spot / one id at two spots:", dict(stats))
    print("two ids at one spot (frames):", ones.most_common(10))
    print("one id at two spots (frames):", twos.most_common(10))


if __name__ == "__main__":
    main()
