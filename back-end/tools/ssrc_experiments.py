"""
ssrc_experiments.py — every offline run of the SSRC paper's revision, from
one manifest: the full system on each scenario (TN1-TN9), each rule turned
off on the scenarios that need it (ablation), and each main threshold moved
(sensitivity). Runs tools/run_cameras.py with --sync-models (same results
every run), then tools/score.py; a run already done is not run again.

    python tools/ssrc_experiments.py data/experiments/ssrc.json main
    python tools/ssrc_experiments.py data/experiments/ssrc.json ablate
    python tools/ssrc_experiments.py data/experiments/ssrc.json sens
    python tools/ssrc_experiments.py data/experiments/ssrc.json summary      (the table of all done)
    ... --one-camera     every run with --no-cross-camera (no ReID, no ids across
                         cameras: the paper's single-camera system), out to ssrc_<name>_motcam/
    ... --current        the server's settings as they are now, not PAPER_SET (the code as
                         it is, re-measured), out to ssrc_<name>_current/

The manifest (paths from back-end/):

    {"cameras": ["Camera 3", "Camera 4"],
     "TN1": {"videos": ["data/recordings/22d050b924bf_<time>.mp4", "data/recordings/652a75df50f5_<time>.mp4"],
             "truth": "data/experiments/truth_TN1.csv"},
     ...}

truth_TNx.csv is score.py's format, camera names as in "cameras".
Out: tools/out/ssrc_<manifest name>/<config>/<TN>/cameras_*/ (events.csv, positions/, clips),
tools/out/ssrc_<manifest name>/<config>/score.json and summary.csv.
Check that no live server shares the GPU first (the runs are not timed, but
slow) — nvidia-smi.
"""

import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BACK = os.path.dirname(HERE)
OUT = os.path.join(HERE, "out", "ssrc")

# rule -> the scenarios where it has work to do (KichBan_ThucNghiem)
ABLATE = {
    "vittrack": ["TN1", "TN7"],
    "yoloe": ["TN3", "TN7"],
    "dualbg": ["TN1", "TN7"],
    "handstill": ["TN1", "TN7"],
    "hysteresis": ["TN1", "TN2"],
    "rejoin": ["TN4", "TN5"],
    "ownbody": ["TN2", "TN9"],
    "crosscam": ["TN3", "TN4", "TN5", "TN6"],      # --no-cross-camera
}
# threshold -> (default, the values tried): the defaults x0.5 / x1.5 (hold_on / hold_off kept apart)
SENS = {
    "hands.win_s": (2.0, [1.0, 3.0]),
    "hands.hold_on": (0.5, [0.35, 0.65]),
    "hands.hold_off": (0.2, [0.1, 0.3]),
    "follow.move_min": (1.0, [0.5, 1.5]),
    "models.track_score": (0.3, [0.15, 0.45]),
}
SENS_TN = ["TN1", "TN2", "TN3", "TN4", "TN5", "TN6", "TN7", "TN8"]


def configs(manifest, which):
    tns = [k for k in manifest if k != "cameras"]
    if which == "main":
        return [("full", [], tns)]
    if which == "ablate":
        out = []
        for rule, want in ABLATE.items():
            if rule == "crosscam" and len(manifest["cameras"]) < 2:
                continue                                     # one camera: nothing to join
            use = [t for t in want if t in tns] or tns     # other recordings: all of them
            server = ["--no-cross-camera"] if rule == "crosscam" else ["--ablate", rule]
            out.append((f"no-{rule}", server, use))
        return out
    if which == "sens":
        use = [t for t in SENS_TN if t in tns] or tns      # other recordings: all of them
        return [(f"{key}={v}", ["--set", f"{key}={v}"], use) for key, (_, vals) in SENS.items() for v in vals]
    raise SystemExit(f"no {which}")


def run_dir(config, tn):
    return os.path.join(OUT, config.replace("=", "_"), tn)


def events_of(config, tn):
    done = sorted(glob.glob(os.path.join(run_dir(config, tn), "cameras_*", "events.csv")))
    return done[-1] if done else None


ONE_CAMERA = False   # --one-camera: every run with --no-cross-camera
CURRENT = False      # --current: no PAPER_SET


# the settings the paper's numbers were run with, where the server's defaults changed since
# (2026-12-06: hands.min_held 1 -> 2, follow.unseen_s 0 -> 20): its tables come out the same
PAPER_SET = ["hands.min_held=1", "follow.unseen_s=0"]


def pin_paper(server):
    """server options -> the same with PAPER_SET in its --set (one --set: a second would
    replace the first); a setting the config gives itself wins."""
    server = list(server)
    if "--set" not in server:
        return server + ["--set", *PAPER_SET]
    i = server.index("--set") + 1
    given = {s.split("=")[0] for s in server[i:] if "=" in s}
    return server[:i] + [s for s in PAPER_SET if s.split("=")[0] not in given] + server[i:]


def run(manifest, config, server, tn):
    if ONE_CAMERA and "--no-cross-camera" not in server:
        server = [*server, "--no-cross-camera"]
    if not CURRENT:
        server = pin_paper(server)
    if events_of(config, tn):
        return
    m = manifest[tn]
    out = run_dir(config, tn)
    os.makedirs(out, exist_ok=True)
    cmd = [sys.executable, os.path.join(HERE, "run_cameras.py"), *m["videos"],
           "--names", *manifest["cameras"][:len(m["videos"])], "--out", out,
           "--", "--sync-models", *server]
    print(f"\n### {config} {tn}: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    with open(os.path.join(out, "run.log"), "w", encoding="utf-8") as log:
        r = subprocess.run(cmd, cwd=BACK, stdout=log, stderr=subprocess.STDOUT)
    print(f"    {'ok' if r.returncode == 0 else f'FAILED ({r.returncode}), see run.log'} in {time.time() - t0:.0f} s",
          flush=True)


def score(manifest, config, tns):
    args = []
    for tn in tns:
        ev = events_of(config, tn)
        if ev:
            args += ["--run", tn, ev, manifest[tn]["truth"]]
    if not args:
        return None
    out = os.path.join(OUT, config.replace("=", "_"), "score.json")
    subprocess.run([sys.executable, os.path.join(HERE, "score.py"), *args, "--out", out], cwd=BACK,
                   stdout=subprocess.DEVNULL)
    return out


def f1_of(rep, tn=None):
    """-> (pick F1, put F1) of one scenario (tn) or pooled."""
    if tn is None:
        if "pooled" in rep:
            return tuple(rep["pooled"]["events"][k]["f1"] for k in ("pick", "put"))
        if len(rep["runs"]) != 1:
            return (None, None)
        tn = next(iter(rep["runs"]))
    r = rep["runs"].get(tn)
    if r is None:
        return (None, None)
    return tuple(r["events"][f"(all)/{k}"]["f1"] for k in ("pick", "put"))


def summary(manifest):
    rows = []
    for which in ("main", "ablate", "sens"):
        for config, _, tns in configs(manifest, which):
            path = score(manifest, config, tns)
            if not path or not os.path.isfile(path):
                continue
            with open(path, encoding="utf-8") as f:
                rep = json.load(f)
            row = {"group": which, "config": config}
            for tn in tns:
                pk, pt = f1_of(rep, tn)
                row[f"{tn} pick F1"], row[f"{tn} put F1"] = pk, pt
            # the full system on the same scenarios, to compare with
            if which != "main":
                full = score(manifest, "full", tns)
                if full:
                    with open(full, encoding="utf-8") as f:
                        fr = json.load(f)
                    row["full pick F1"], row["full put F1"] = f1_of(fr)
            row["pick F1"], row["put F1"] = f1_of(rep)
            rows.append(row)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("group", "config"), k))
    out = os.path.join(OUT, "summary.csv")
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    for r in rows:
        print(f"{r['group']:<7}{r['config']:<26} pick F1 {r['pick F1'] if r['pick F1'] is None else round(r['pick F1'], 3)}"
              f"  put F1 {r['put F1'] if r['put F1'] is None else round(r['put F1'], 3)}"
              + (f"   (full on the same: {r.get('full pick F1')}, {r.get('full put F1')})" if r["group"] != "main" else ""))
    print(f"-> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("manifest")
    ap.add_argument("what", choices=("main", "ablate", "sens", "all", "summary"))
    ap.add_argument("--only", nargs="*", help="only these scenarios (TN1 ...)")
    ap.add_argument("--one-camera", action="store_true",
                    help="every run with --no-cross-camera (no ReID); out to ssrc_<name>_motcam/")
    ap.add_argument("--current", action="store_true",
                    help="the server's settings as they are now, without PAPER_SET; out to ssrc_<name>_current/")
    a = ap.parse_args()
    global OUT, ONE_CAMERA, CURRENT
    ONE_CAMERA, CURRENT = a.one_camera, a.current
    OUT = os.path.join(HERE, "out", "ssrc_" + os.path.splitext(os.path.basename(a.manifest))[0]
                       + ("_motcam" if a.one_camera else "") + ("_current" if a.current else ""))
    with open(a.manifest, encoding="utf-8") as f:
        manifest = json.load(f)
    for tn, m in manifest.items():
        if tn != "cameras":
            for p in [*m["videos"], m["truth"]]:
                if not os.path.isfile(os.path.join(BACK, p)):
                    raise SystemExit(f"{tn}: no {p}")
    if a.what != "summary":
        for which in (("main", "ablate", "sens") if a.what == "all" else (a.what,)):
            for config, server, tns in configs(manifest, which):
                for tn in tns:
                    if not a.only or tn in a.only:
                        run(manifest, config, server, tn)
    summary(manifest)


if __name__ == "__main__":
    main()
