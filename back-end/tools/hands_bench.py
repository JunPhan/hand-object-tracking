"""
hands_bench.py — the hand model (Hands23) with two cameras: one camera at a
time, as before, against both cameras' frames in one batch (hand_model._Batcher).

    python tools/hands_bench.py data/recordings/<cam1>_<time>.mp4 data/recordings/<cam2>_<time>.mp4

Two parts, both on two recordings made at the same time (one per camera):

1. Same results? The same frame pairs through the old way (one frame at a
   time) and the new one (batched); how many looks say the same thing (hand
   count, side, contact, held) and how close the boxes are (IoU).
2. Replay: each recording played in real time by a thread of its own, as a
   camera's analysis loop does (--fps frames analysed a second, each handed
   to the hand model, which takes LOOKS_PER_S of them). Per mode, --seconds:
       legacy   each camera a thread of its own, the model under one lock,
                the resize inside it (the code before 2026-12-05)
       batch    one thread for the model, both cameras' frames together,
                the resize done while the GPU works on the batch before
       serial   that thread, one frame a look (MAX_BATCH 1), the resize
                still done ahead
   Measured per camera: looks a second, handed in -> result (ms), frame age
   at the result (ms); the GPU's use (%), batch sizes.

Only the hand model runs (no pose, no YOLOE): this measures the hand model
alone. Stop the server first: it shares the GPU (the tool lists other
programs on the GPU and marks the run "gpu_shared" if there are any).

Writes tools/out/hands_bench_<time>/: result.json (every number and the
settings) and timing_<mode>.jsonl (every look). --report FILE: a copy of
result.json there too (e.g. docs/bao-cao/_nguon/hands23_batch.json).
"""

import argparse
import json
import os
import platform
import sys
import threading
import time
from collections import Counter, deque

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from nvr import timing_log  # noqa: E402
from tracking import hand_model  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FPS_SKEW = 0.08
MODES = {                    # mode -> hand_model settings (legacy: LegacyFeed below)
    "legacy": {},
    "batch": {"BATCH": True, "MAX_BATCH": 4},     # frames waiting together in one batch (BATCH_WAIT_MS as set)
    "serial": {"BATCH": True, "MAX_BATCH": 1},    # one frame a look, the resize still overlapped (the default)
}


def pct(v):
    if not v:
        return None
    a = np.asarray(v, float)
    return {"n": len(a), "mean": round(float(a.mean()), 1), "p50": round(float(np.percentile(a, 50)), 1),
            "p95": round(float(np.percentile(a, 95)), 1), "max": round(float(a.max()), 1)}


def gpu_others():
    """Other programs on the GPU now (pynvml): [(pid, name)]."""
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        out = []
        for p in pynvml.nvmlDeviceGetComputeRunningProcesses(h) + pynvml.nvmlDeviceGetGraphicsRunningProcesses(h):
            if p.pid == os.getpid():
                continue
            try:
                name = pynvml.nvmlSystemGetProcessName(p.pid)
                name = name.decode() if isinstance(name, bytes) else name
            except Exception:
                name = "?"
            out.append((p.pid, os.path.basename(name)))
        return sorted(set(out))
    except Exception:
        return []


def iou(p, q):
    ix = max(0.0, min(p[2], q[2]) - max(p[0], q[0]))
    iy = max(0.0, min(p[3], q[3]) - max(p[1], q[1]))
    u = (p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - ix * iy
    return ix * iy / u if u > 0 else 0.0


# ---------------------------------------------------------------- 1. same results
def same_results(m, videos, pairs, step_s):
    caps = [cv2.VideoCapture(v) for v in videos]
    frames = []
    for k in range(pairs):
        fr = []
        for c in caps:
            c.set(cv2.CAP_PROP_POS_MSEC, (5 + k * step_s) * 1000)
            ok, f = c.read()
            fr.append(f if ok else None)
        if all(f is not None for f in fr):
            frames.append(fr)
    for c in caps:
        c.release()
    for _ in range(3):                      # warm-up
        m.detect_many(frames[0])
        m.detect(frames[0][0])
    looks = same_count = same_all = 0
    ious, t_old, t_new = [], [], []
    for fr in frames:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        old = [m.detect(f) for f in fr]
        t1 = time.perf_counter()
        new = m.detect_many(fr)
        t2 = time.perf_counter()
        t_old.append((t1 - t0) * 1000)
        t_new.append((t2 - t1) * 1000)
        for a, b in zip(old, new):
            looks += 1
            if len(a) != len(b):
                continue
            same_count += 1
            ok = True
            for x, y in zip(sorted(a, key=lambda h: h.box), sorted(b, key=lambda h: h.box)):
                ious.append(iou(x.box, y.box))
                ok &= (x.side, x.contact, x.held, x.obj_box is None) == (y.side, y.contact, y.held, y.obj_box is None)
            same_all += ok
    return {
        "frame_pairs": len(frames), "looks": looks,
        "same_hand_count": same_count, "same_hand_count_side_contact_held": same_all,
        "box_iou": {"min": round(min(ious), 4), "mean": round(float(np.mean(ious)), 4)} if ious else None,
        "two_frames_one_at_a_time_ms": pct(t_old), "two_frames_one_batch_ms": pct(t_new),
    }


# ---------------------------------------------------------------- 2. replay
class LegacyFeed:
    """HandsFeed before 2026-12-05: a thread per camera, the whole look (resize
    included) under the model's one lock, the newest frame handed in."""

    lock = threading.Lock()

    def __init__(self, model, name):
        self.m, self.name, self.rate = model, name, hand_model.LOOKS_PER_S
        self.last_t, self.done = -1e9, deque()
        self.cond, self.frame = threading.Condition(), None
        threading.Thread(target=self._run, daemon=True).start()

    def submit(self, t, img, scale=1.0, offset=(0, 0)):
        if t - self.last_t < 1.0 / self.rate:
            return
        self.last_t = t
        with self.cond:
            self.frame = (t, img, time.perf_counter())
            self.cond.notify()

    def take(self):
        out = list(self.done)
        self.done.clear()
        return out

    def _run(self):
        while True:
            with self.cond:
                self.cond.wait_for(lambda: self.frame is not None)
                (t, img, handed), self.frame = self.frame, None
            picked = time.perf_counter()
            st = {}
            with LegacyFeed.lock:
                t_in = time.perf_counter()
                hands = self.m.detect_many([img], st)[0]
            done = time.perf_counter()
            self.done.append((t, hands))
            timing_log.write({"kind": "hands23", "camera": self.name, "wall": round(time.time(), 3),
                              "ms": round((done - handed) * 1000, 1), "frame_age_ms": round((time.time() - t) * 1000, 1),
                              "wait_ms": round((t_in - handed) * 1000, 1), "lock_wait_ms": round((t_in - picked) * 1000, 1),
                              "batch": 1, **st})


def play(video, feed, fps, until, stats):
    """A camera's analysis loop: the frame of now, every 1/fps s, handed to the hand model."""
    cap = cv2.VideoCapture(video)
    vfps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    start, pos = time.perf_counter(), 0
    tick = start
    while time.perf_counter() < until:
        want = int((time.perf_counter() - start) * vfps)
        while pos < want:                   # frames of the time passed: decoded and dropped
            if not cap.grab():
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                start, pos, want = time.perf_counter(), 0, 0
                break
            pos += 1
        ok, img = cap.retrieve()
        if ok:
            feed.submit(time.time(), img)
            stats["handed"] += 1
        stats["results"] += len(feed.take())
        tick += 1.0 / fps
        time.sleep(max(0.0, tick - time.perf_counter()))
    cap.release()


def replay(mode, m, videos, names, fps, seconds, out_dir):
    path = os.path.join(out_dir, f"timing_{mode}.jsonl")
    keep = {k: getattr(hand_model, k) for k in ("BATCH", "MAX_BATCH")}
    for k, v in MODES[mode].items():
        setattr(hand_model, k, v)
    timing_log.open_log(path)
    feeds = [LegacyFeed(m, n) if mode == "legacy" else hand_model.HandsFeed(m, name=n) for n in names]
    t0 = time.time()
    until = time.perf_counter() + seconds
    stats = [{"handed": 0, "results": 0} for _ in feeds]
    # live, two cameras are not in step (2026-11 log: 10.3 and 11.2 frames analysed a second):
    # the second plays FPS_SKEW faster, so the two drift through every phase
    threads = [threading.Thread(target=play, args=(v, f, fps * (1 + FPS_SKEW * i), until, s))
               for i, (v, f, s) in enumerate(zip(videos, feeds, stats))]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    time.sleep(1.0)
    for f in feeds:
        if hasattr(f, "close"):
            f.close()
    timing_log._file.close()
    timing_log._file = None
    for k, v in keep.items():
        setattr(hand_model, k, v)
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    skip = 5.0                              # the first seconds left out (threads starting)
    looks = [r for r in rows if r["kind"] == "hands23" and r["wall"] - t0 >= skip]
    gpu = [r for r in rows if r["kind"] == "gpu" and r["wall"] - t0 >= skip]
    span = seconds - skip
    res = {"cameras": {}, "batch_sizes": dict(sorted(Counter(r["batch"] for r in looks).items())),
           "gpu_util_pct": pct([r["util"] for r in gpu]), "gpu_mem_mib": pct([r["mem_mib"] for r in gpu])}
    for n, s in zip(names, stats):
        lk = [r for r in looks if r["camera"] == n]
        res["cameras"][n] = {
            "looks_per_s": round(len(lk) / span, 2),
            "handed_to_result_ms": pct([r["ms"] for r in lk]),
            "frame_age_at_result_ms": pct([r["frame_age_ms"] for r in lk]),
            "wait_ms": pct([r["wait_ms"] for r in lk]),
            "frames_handed_per_s": round(s["handed"] / seconds, 2),
        }
    seen = {}
    for r in looks:                         # one row per camera per look: the look's GPU time once
        seen[(r["wall"], r["batch"])] = r.get("gpu_ms")
    gms = [v for v in seen.values() if v is not None]
    res["gpu_ms_per_look"] = pct(gms)
    res["gpu_busy_share"] = round(sum(gms) / 1000 / span, 3)
    res["looks_per_s_all_cameras"] = round(len(looks) / span, 2)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("videos", nargs=2, help="two recordings made at the same time, one per camera")
    ap.add_argument("--names", default="Camera 1,Camera 2")
    ap.add_argument("--fps", type=float, default=10.0, help="frames analysed a second per camera (live: ~10 with two)")
    ap.add_argument("--seconds", type=float, default=90.0, help="replay length per mode")
    ap.add_argument("--modes", default="legacy,batch,serial")
    ap.add_argument("--pairs", type=int, default=40, help="frame pairs for the same-results check (0: skip it)")
    ap.add_argument("--step", type=float, default=3.0, help="s between those frame pairs")
    ap.add_argument("--set", nargs="*", default=[], help="as server.py --set, e.g. hand_model.LOOKS_PER_S=3")
    ap.add_argument("--report", help="a copy of result.json here too")
    a = ap.parse_args()

    from tracking import knobs
    knobs.configure(sets=a.set)
    names = [n.strip() for n in a.names.split(",")][:2]
    out_dir = os.path.join(HERE, "out", time.strftime("hands_bench_%Y%m%d_%H%M%S"))
    os.makedirs(out_dir, exist_ok=True)
    others = gpu_others()
    idle = None
    try:
        import pynvml
        pynvml.nvmlInit()
        idle = pynvml.nvmlDeviceGetUtilizationRates(pynvml.nvmlDeviceGetHandleByIndex(0)).gpu
    except Exception:
        pass
    if others:
        print(f"[bench] other programs on the GPU: {others} -- the numbers are not clean (stop the server)")

    m = hand_model.shared("cuda:0")
    if not m.ready():
        raise SystemExit(f"Hands23 not available: {m.error}")
    caps = [cv2.VideoCapture(v) for v in a.videos]
    sizes = [[int(c.get(cv2.CAP_PROP_FRAME_WIDTH)), int(c.get(cv2.CAP_PROP_FRAME_HEIGHT)),
              round(c.get(cv2.CAP_PROP_FPS), 2)] for c in caps]
    for c in caps:
        c.release()

    result = {
        "when": time.strftime("%Y-%m-%d %H:%M:%S"),
        "settings": {
            "videos": [os.path.basename(v) for v in a.videos], "video_w_h_fps": sizes, "cameras": names,
            "analysed_fps_per_camera": a.fps, "replay_s_per_mode": a.seconds, "warmup_skipped_s": 5.0,
            "looks_per_s_per_camera_max": hand_model.LOOKS_PER_S, "min_size": hand_model.MIN_SIZE,
            "batch_wait_ms": hand_model.BATCH_WAIT_MS, "fps_skew": FPS_SKEW, "max_batch": hand_model.MAX_BATCH,
            "fast_resize": hand_model.FAST_RESIZE, "fp16": bool(getattr(m, "fp16", False)),
            "model": "Hands23, Faster R-CNN X101-32x8d FPN (detectron2)", "set": a.set,
        },
        "machine": {
            "gpu": torch.cuda.get_device_name(0),
            "gpu_mem_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1),
            "cpu": platform.processor(), "cpu_threads": os.cpu_count(), "os": platform.platform(),
            "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "opencv": cv2.__version__,
        },
        "gpu_shared_with": [f"{pid} {name}" for pid, name in others],
        "gpu_shared": bool(others),
        "gpu_util_pct_before": idle,      # other programs listed but the GPU idle (an editor): clean enough
    }
    if a.pairs:
        print("[bench] same results ...")
        result["same_results"] = same_results(m, a.videos, a.pairs, a.step)
        print(json.dumps(result["same_results"], indent=1))
    result["replay"] = {}
    for mode in [x.strip() for x in a.modes.split(",") if x.strip()]:
        print(f"[bench] replay {mode}, {a.seconds:.0f} s ...")
        result["replay"][mode] = replay(mode, m, a.videos, names, a.fps, a.seconds, out_dir)
        print(json.dumps(result["replay"][mode], indent=1))
    result["gpu_shared_with_after"] = [f"{pid} {name}" for pid, name in gpu_others()]

    with open(os.path.join(out_dir, "result.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    if a.report:
        with open(a.report, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=1)
    print(f"-> {out_dir}")


if __name__ == "__main__":
    main()
