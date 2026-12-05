"""
overlap_bench.py — the server's camera loop (nvr/cameras.CameraWorker), fed the
same two recordings in real time, once per mode: pose and item following one
after the other per frame (sequential, --no-overlap) against the next frame's
pose running while the item following works on the frame before (overlap).

    python tools/overlap_bench.py data/recordings/<cam1>_<time>.mp4 data/recordings/<cam2>_<time>.mp4 \\
        --names "Camera 3" "Camera 4" --truth data/experiments/truth_V21.csv --rounds 2

Unlike run_cameras.py (every frame analysed, in turn), here each camera is a
real CameraWorker: its reader thread decodes the recording at the recording's
own rate, in real time, keeping only the newest frame (as StreamSource does
with a camera, the camera's tone from data/cameras.json applied to every
frame); run() takes as many frames as the models keep up with; _show() makes
the display JPEGs. So the frames analysed a second are what the server would
manage on these moments, and both modes get exactly the same pictures.

Per run (one mode, the whole overlap of the two recordings): frames analysed a
second per camera, result / pose / item following ms (by the number of people
in the frame), the GPU's use, this process's CPU (cores), and the item events,
scored against --truth (tools/score.py) when given. The modes alternate
(sequential, overlap, sequential, ...) so a slow minute of the machine does
not land on one mode only. Stop the server first: it shares the CPU and GPU.

Writes tools/out/overlap_bench_<time>/: result.json, timing_<mode>_<round>.jsonl,
events_<mode>_<round>.csv (+ score). --report FILE: a copy of result.json.
Server options go after "--".
"""

import argparse
import asyncio
import csv
import json
import os
import subprocess
import sys
import threading
import time
from collections import defaultdict

import cv2
import numpy as np
import psutil

HERE = os.path.dirname(os.path.abspath(__file__))
BACK_END = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, BACK_END)
sys.path.insert(0, HERE)
import server  # noqa: E402
from nvr import cameras as cams  # noqa: E402
from nvr import timing_log  # noqa: E402
from pose import engine  # noqa: E402
from tracking import following, identity  # noqa: E402
from run_cameras import Hub, start_of  # noqa: E402


class ReplaySource(cams.StreamSource):
    """StreamSource on a recording: decoded on its own thread at the recording's
    own rate, in real time from `offset` s into it, newest frame kept."""

    def __init__(self, path, offset, tone, seconds):
        self.path, self.offset, self.seconds = path, offset, seconds
        self.ended = threading.Event()
        self.wall0 = None
        super().__init__("", tone)       # starts _run

    def _run(self):
        cap = cv2.VideoCapture(self.path)
        cap.set(cv2.CAP_PROP_POS_MSEC, self.offset * 1000)
        while self.wall0 is None and self.running:   # both cameras start together (go())
            time.sleep(0.005)
        while self.running:
            ok, frame = cap.read()
            if not ok:
                break
            pos = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 - self.offset
            if pos > self.seconds:
                break
            wait = self.wall0 + pos - time.time()
            if wait > 0:
                time.sleep(wait)
            shown = self.tone.apply(frame)
            with self.cond:
                self.raw, self.frame, self.t = frame, shown, time.time()
                self.seq += 1
                self.cond.notify_all()
        cap.release()
        self.ended.set()


def camera_tones():
    """name -> tone of the cameras in data/cameras.json (the live cameras' picture settings)."""
    path = os.path.join(BACK_END, "data", "cameras.json")
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        return {}
    cams_ = d if isinstance(d, list) else d.get("cameras", [])
    return {c.get("id"): c.get("tone") for c in cams_ if isinstance(c, dict)}


def pct(v):
    if not v:
        return None
    a = np.asarray(v, float)
    return {"n": len(a), "p50": round(float(np.percentile(a, 50)), 1), "p95": round(float(np.percentile(a, 95)), 1),
            "mean": round(float(a.mean()), 1)}


async def one_run(mode, rnd, videos, names, tones, starts, seconds, out_dir):
    engine.cfg.overlap = mode == "overlap"
    identity._shared = None              # every run starts with nobody known (ids, item numbers)
    tag = f"{mode}_{rnd}"
    log = os.path.join(out_dir, f"timing_{tag}.jsonl")
    timing_log.open_log(log)
    hub = Hub(os.path.join(out_dir, f"clips_{tag}"))
    hub.publish_frame = lambda *a, **k: None
    clock0 = max(starts)                 # both recordings running
    events = []
    real_apply = following.apply

    def apply(sess, t, img, out, camera=None):
        res = real_apply(sess, t, img, out, camera)
        for ev in out.get("eval_events", out.get("events")) or ():
            events.append({**ev, "camera": (camera or {}).get("name")})
        return res

    following.apply = apply
    sources = []
    real_source = cams.StreamSource
    try:
        workers = []
        for k, (path, name) in enumerate(zip(videos, names)):
            cid = os.path.basename(path).split("_")[0]
            src = ReplaySource(path, clock0 - starts[k], tones.get(cid), seconds)
            sources.append(src)
            cams.StreamSource = lambda url, tone=None, src=src: src
            w = cams.CameraWorker(hub, {"id": f"cam{k + 1}", "name": name, "url": "replay"})
            hub.workers[w.id] = w
            workers.append(w)
        cams.StreamSource = real_source
        proc = psutil.Process()
        cpu0, wall0 = proc.cpu_times(), time.time()
        for s in sources:
            s.wall0 = wall0
        while not all(s.ended.is_set() for s in sources):
            await asyncio.sleep(0.2)
        cpu1, wall1 = proc.cpu_times(), time.time()
        await asyncio.sleep(1.0)         # the last frames' analysis
        for w in workers:
            await w.stop()
        await hub.joiner.flush()
    finally:
        following.apply = real_apply
        cams.StreamSource = real_source
        timing_log._file.close()
        timing_log._file = None

    # events.csv as run_cameras writes it (seconds from the start of the shared clock)
    ids = identity.shared()
    ev_path = os.path.join(out_dir, f"events_{tag}.csv")
    with open(ev_path, "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f)
        wr.writerow(["time_s", "camera", "type", "item", "person", "x", "y"])
        for ev in events:
            person = ids.final_person(ev["person"]) if ev.get("person") is not None else None
            wr.writerow([round(ev["t"] - wall0 + (clock0 - min(starts)), 2), ev["camera"], ev["type"],
                         ids.final_item(ev["item"]), "" if person is None else person,
                         "" if ev.get("x") is None else ev["x"], "" if ev.get("y") is None else ev["y"]])

    rows = [json.loads(line) for line in open(log, encoding="utf-8") if line.strip()]
    skip = 10.0                          # the first seconds: models' first calls, both readers starting
    fr = [r for r in rows if r["kind"] == "frame" and r["t"] - wall0 >= skip]
    span = (wall1 - wall0) - skip
    res = {"mode": mode, "round": rnd, "seconds": round(wall1 - wall0, 1),
           "cpu_cores": round(((cpu1.user + cpu1.system) - (cpu0.user + cpu0.system)) / (wall1 - wall0), 2),
           "gpu_util_pct": pct([r["util"] for r in rows if r["kind"] == "gpu" and r["wall"] - wall0 >= skip]),
           "cameras": {}, "by_people": {}, "events": len(events)}
    for name in names:
        f_ = [r for r in fr if r["camera"] == name]
        res["cameras"][name] = {"analysed_fps": round(len(f_) / span, 2),
                                "result_ms": pct([r["result_ms"] for r in f_]),
                                "pose_ms": pct([r.get("pose_ms", r["engine_ms"]) for r in f_]),
                                "items_ms": pct([r["items_ms"] for r in f_])}
    by = defaultdict(list)
    for r in fr:
        by[min(r["steps"].get("people n", 0), 6)].append(r)
    for n, rs in sorted(by.items()):
        res["by_people"][n] = {"frames": len(rs), "result_ms": pct([r["result_ms"] for r in rs])["p50"],
                               "pose_ms": pct([r.get("pose_ms", r["engine_ms"]) for r in rs])["p50"],
                               "items_ms": pct([r["items_ms"] for r in rs])["p50"]}
    # frames analysed a second while n people were in the picture: per camera, per 5 s
    win = defaultdict(list)
    for r in fr:
        win[(r["camera"], int((r["t"] - wall0) // 5))].append(r["steps"].get("people n", 0))
    fps_by = defaultdict(list)
    for v in win.values():
        if len(v) >= 3:
            fps_by[min(int(round(np.mean(v))), 6)].append(len(v) / 5)
    res["fps_by_people"] = {n: {"fps_p50": round(float(np.median(v)), 2), "windows_5s": len(v)}
                            for n, v in sorted(fps_by.items())}
    return res, ev_path


def score(ev_path, truth):
    """tools/score.py on one run's events -> its score.json (dict), or None."""
    if not truth:
        return None
    out = subprocess.run([sys.executable, os.path.join(HERE, "score.py"), ev_path, truth],
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    path = os.path.join(os.path.dirname(ev_path), "score.json")
    if out.returncode != 0 or not os.path.isfile(path):
        return {"error": (out.stderr or out.stdout)[-500:]}
    with open(path, encoding="utf-8") as f:
        s = json.load(f)
    os.replace(path, os.path.splitext(ev_path)[0] + ".score.json")
    return s


def summary(runs):
    """Mean over rounds, per mode."""
    out = {}
    for mode in sorted({r["mode"] for r in runs}):
        rs = [r for r in runs if r["mode"] == mode]
        cams_ = rs[0]["cameras"].keys()
        out[mode] = {
            "rounds": len(rs),
            "analysed_fps_per_camera": {c: round(float(np.mean([r["cameras"][c]["analysed_fps"] for r in rs])), 2)
                                        for c in cams_},
            "result_ms_p50": {c: round(float(np.mean([r["cameras"][c]["result_ms"]["p50"] for r in rs])), 1)
                              for c in cams_},
            "cpu_cores": round(float(np.mean([r["cpu_cores"] for r in rs])), 2),
            "gpu_util_p50": round(float(np.mean([r["gpu_util_pct"]["p50"] for r in rs if r["gpu_util_pct"]])), 1),
            "events": [r["events"] for r in rs],
        }
    return out


def main():
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("videos", nargs=2, help="two recordings of the same moments, one per camera")
    ap.add_argument("--names", nargs=2, default=["Camera 1", "Camera 2"],
                    help="camera names (those of --truth, e.g. 'Camera 3' 'Camera 4' for V21)")
    ap.add_argument("--modes", default="sequential,overlap")
    ap.add_argument("--rounds", type=int, default=2, help="runs per mode, alternating")
    ap.add_argument("--seconds", type=float, default=None, help="play this much (default: all both share)")
    ap.add_argument("--truth", help="truth.csv to score each run against (tools/score.py)")
    ap.add_argument("--report", help="a copy of result.json here too")
    a = ap.parse_args(argv)

    starts = [start_of(p) for p in a.videos]
    if any(s is None for s in starts):
        raise SystemExit("a recording has no start time (<video>.json or <id>_YYYYmmdd_HHMMSS in its name)")
    lengths = []
    for p in a.videos:
        c = cv2.VideoCapture(p)
        lengths.append(c.get(cv2.CAP_PROP_FRAME_COUNT) / (c.get(cv2.CAP_PROP_FPS) or 15))
        c.release()
    clock0 = max(starts)
    seconds = min(s + n for s, n in zip(starts, lengths)) - clock0 - 0.5
    if a.seconds:
        seconds = min(seconds, a.seconds)

    others = [p.info for p in psutil.process_iter(["pid", "name", "cmdline"])
              if p.info["name"] and "python" in p.info["name"].lower() and p.pid != os.getpid()
              and any("server.py" in x and "lsp_server" not in x for x in (p.info["cmdline"] or []))]
    if others:
        print(f"[bench] the server is running (pid {[o['pid'] for o in others]}): stop it first, it shares the CPU and GPU")

    out_dir = os.path.join(HERE, "out", time.strftime("overlap_bench_%Y%m%d_%H%M%S"))
    os.makedirs(out_dir, exist_ok=True)
    cfg = server.parse_args(extra)
    cfg.data_dir = out_dir
    cfg.debug_timing = True              # the ms per step and the people in the frame (as --timing-log does)
    server.load_models(cfg)
    tones = camera_tones()

    modes = [m.strip() for m in a.modes.split(",") if m.strip()]
    plan = [(m, r + 1) for r in range(a.rounds) for m in (modes if r % 2 == 0 else modes[::-1])]
    runs = []
    for mode, rnd in plan:
        print(f"[bench] {mode} round {rnd}: {seconds:.0f} s ...", flush=True)
        res, ev_path = asyncio.run(one_run(mode, rnd, a.videos, a.names, tones, starts, seconds, out_dir))
        res["score"] = score(ev_path, a.truth)
        runs.append(res)
        print(json.dumps({k: res[k] for k in ("mode", "round", "cpu_cores", "events")}
                         | {"fps": {c: v["analysed_fps"] for c, v in res["cameras"].items()}}), flush=True)

    import platform
    import torch
    result = {
        "when": time.strftime("%Y-%m-%d %H:%M:%S"),
        "settings": {"videos": [os.path.basename(v) for v in a.videos], "names": a.names,
                     "seconds_per_run": round(seconds, 1), "rounds": a.rounds, "order": [f"{m}_{r}" for m, r in plan],
                     "camera_fps": engine.cfg.camera_fps, "display_fps": getattr(engine.cfg, "display_fps", None),
                     "server_options": extra, "tones": {k: v for k, v in tones.items() if k in
                                                        [os.path.basename(p).split("_")[0] for p in a.videos]},
                     "truth": os.path.basename(a.truth) if a.truth else None, "warmup_skipped_s": 10.0},
        "machine": {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                    "cpu": platform.processor(), "cpu_threads": os.cpu_count(), "os": platform.platform(),
                    "torch": torch.__version__},
        "server_running_meanwhile": bool(others),
        "summary": summary(runs),
        "runs": runs,
    }
    with open(os.path.join(out_dir, "result.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    if a.report:
        with open(a.report, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=1)
    print(json.dumps(result["summary"], indent=1))
    print(f"-> {out_dir}")


if __name__ == "__main__":
    main()
