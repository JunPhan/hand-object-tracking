"""
latency_report.py — sums up a --timing-log run (and the GPU while it ran).

    nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader,nounits -l 1 > gpu.csv
    python server.py --timing-log timing.jsonl          (cameras live, people at work, ~10 min)
    python tools/latency_report.py timing.jsonl --gpu gpu.csv --skip 60

Per camera:
    sent / analysed / shown fps   what the camera sent, what went through the
                                  models, what went on screen (shown is not analysed)
    skipped                       1 - analysed / sent: frames never analysed
    frame age                     decoded -> its analysis starts (waiting for the GPU)
    result                        decoded -> its result (boxes, items) is ready
    engine / items                ms of pose + tracking / of the item following
    event lag                     an event's own moment (a pick: when the hand
                                  took it) -> the frame that reported it
All from when the server decoded the frame: the camera and network before it
are not included. --skip drops the first seconds (models warming up).
Writes <log>.report.json.
"""

import argparse
import csv
import json
import os
import time
from collections import Counter, defaultdict

import numpy as np


def pct(v):
    if not v:
        return None
    a = np.asarray(v, float)
    return {"n": len(a), "p50": round(float(np.percentile(a, 50)), 1), "p95": round(float(np.percentile(a, 95)), 1),
            "max": round(float(a.max()), 1), "mean": round(float(a.mean()), 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("log", help="the --timing-log file")
    ap.add_argument("--gpu", help="nvidia-smi csv (timestamp, utilization %%, memory MiB) taken meanwhile")
    ap.add_argument("--skip", type=float, default=30.0, help="seconds from the start left out (warm-up)")
    a = ap.parse_args()

    rows = [json.loads(line) for line in open(a.log, encoding="utf-8") if line.strip()]
    start = min((r["wall"] for r in rows if r["kind"] == "start"), default=None)
    frames, rates, looks = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in rows:
        if r["kind"] == "frame" and (start is None or r["t"] - start >= a.skip):
            frames[r["camera"]].append(r)
        elif r["kind"] == "rate" and (start is None or r["wall"] - start >= a.skip):
            rates[r["camera"]].append(r)
        elif r["kind"] == "hands23" and (start is None or r["wall"] - start >= a.skip):
            looks[r["camera"]].append(r)
    t_from = (start + a.skip) if start is not None else None
    t_to = max((r["t"] for fr in frames.values() for r in fr), default=None)

    report = {"skip_s": a.skip, "cameras": {}}
    for cam in sorted(set(frames) | set(rates)):
        fr, ra = frames[cam], rates[cam]
        span = sum(r["span"] for r in ra)
        fps = {k: round(sum(r[f"{k}_fps"] * r["span"] for r in ra) / span, 2) if span else None
               for k in ("sent", "analysed", "shown")}
        steps = defaultdict(list)
        for r in fr:
            for k, v in r.get("steps", {}).items():
                if not k.endswith(" n"):
                    steps[k].append(v)
        lags = defaultdict(list)
        for r in fr:
            for e in r.get("events", []):
                lags[e["type"]].append(e["lag_s"])
        report["cameras"][cam] = {
            "fps": fps,
            "skipped": round(1 - fps["analysed"] / fps["sent"], 3) if fps["sent"] else None,
            "frame_age_ms": pct([r["age_ms"] for r in fr]),
            "result_ms": pct([r["result_ms"] for r in fr]),
            "engine_ms": pct([r["engine_ms"] for r in fr]),
            "items_ms": pct([r["items_ms"] for r in fr]),
            "steps_ms": {k: pct(v) for k, v in sorted(steps.items())},
            "event_lag_s": {k: pct(v) for k, v in sorted(lags.items())},
        }
        lk = looks.get(cam, [])
        if lk and t_from is not None and t_to is not None and t_to > t_from:
            report["cameras"][cam]["hands23"] = {      # ms: the look, waiting for the shared model included
                "per_s": round(len(lk) / (t_to - t_from), 2),
                "ms": pct([r["ms"] for r in lk]), "result_age_ms": pct([r["frame_age_ms"] for r in lk]),
                # since 2026-12-05: the model's own time, the resize (overlapped), frames per look
                "gpu_ms": pct([r["gpu_ms"] for r in lk if "gpu_ms" in r]),
                "prep_ms": pct([r["prep_ms"] for r in lk if "prep_ms" in r]),
                "batch": dict(sorted(Counter(r.get("batch", 1) for r in lk).items()))}
    if a.gpu:
        util, mem = [], []
        with open(a.gpu, "rb") as f:          # PowerShell 5 ">" writes UTF-16
            raw = f.read()
        text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8-sig")
        for row in csv.reader(text.splitlines()):
            try:
                when = time.mktime(time.strptime(row[0].strip().split(".")[0], "%Y/%m/%d %H:%M:%S"))
                if t_from is not None and t_to is not None and not t_from <= when <= t_to:
                    continue                  # only while the server ran (past the warm-up)
                util.append(float(row[1]))
                mem.append(float(row[2]))
            except (IndexError, ValueError):
                continue
        report["gpu"] = {"util_pct": pct(util), "memory_mib": pct(mem)}
    else:                                     # the server's own samples (nvr/timing_log)
        g = [r for r in rows if r["kind"] == "gpu"
             and (t_from is None or t_to is None or t_from <= r["wall"] <= t_to)]
        if g:
            report["gpu"] = {"util_pct": pct([r["util"] for r in g]), "memory_mib": pct([r["mem_mib"] for r in g]),
                             "server_mib": pct([r["proc_mib"] for r in g])}

    for cam, c in report["cameras"].items():
        print(f"== {cam}")
        print(f"  fps sent {c['fps']['sent']}  analysed {c['fps']['analysed']}  shown {c['fps']['shown']}"
              f"  skipped {c['skipped']}")
        for k in ("frame_age_ms", "result_ms", "engine_ms", "items_ms"):
            v = c[k]
            if v:
                print(f"  {k:<14} p50 {v['p50']:>7}  p95 {v['p95']:>7}  max {v['max']:>7}  (n {v['n']})")
        for k, v in c["event_lag_s"].items():
            print(f"  lag {k:<10} p50 {v['p50']:>5} s  p95 {v['p95']:>5} s  (n {v['n']})")
        if c.get("hands23"):
            h = c["hands23"]
            print(f"  hands23 {h['per_s']}/s  ms p50 {h['ms']['p50']} p95 {h['ms']['p95']}"
                  f"  result age p50 {h['result_age_ms']['p50']} p95 {h['result_age_ms']['p95']}")
            if h.get("gpu_ms"):
                print(f"           model ms p50 {h['gpu_ms']['p50']} p95 {h['gpu_ms']['p95']}"
                      + (f"  resize ms p50 {h['prep_ms']['p50']}" if h.get("prep_ms") else "")
                      + f"  frames a look {h['batch']}")
    if "gpu" in report:
        g = report["gpu"]
        print(f"== GPU  util p50 {g['util_pct']['p50']}%  p95 {g['util_pct']['p95']}%   "
              f"memory max {g['memory_mib']['max']} MiB"
              + (f" (the server {g['server_mib']['max']} MiB)" if (g.get("server_mib") or {}).get("max") else ""))
    out = os.path.splitext(a.log)[0] + ".report.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
