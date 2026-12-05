"""
score.py — how right the item tracker was, against what really happened.

    python tools/run_cameras.py <cam1>.mp4 <cam2>.mp4          -> tools/out/cameras_<time>/events.csv
    python tools/score.py tools/out/cameras_<time>/events.csv truth.csv

truth.csv is written by hand while watching the recordings (the times are the
seconds run_cameras prints, from the start of the shared clock):

    time_s,camera,type,item,person
    12.5,Camera 3,pick,monster,A
    15.0,Lab,pick,monster,A          (the same pick seen by the other camera too)
    31.2,Lab,put,monster,A

    type    pick | put   (put = put down; carried out of every picture is not marked)
    item    your own name for the thing (one name per real object)
    person  your own name for the person (one name per real person)

A system event matches a true one of the same camera and type within
--tolerance seconds (each used once, nearest first). Reported:

    picks / puts    found / true (recall), right / reported (precision), per camera
    items           each real object: how many item ids the system gave it
                    (1 = its id held across cameras); each item id: how many
                    real objects it stood for (1 = never two things mixed)
    people          the same for people: ids per real person (1 = never a new
                    id), real people per id (1 = never two people merged)

Writes score.json next to events.csv.
"""

import argparse
import csv
import json
import math
import os
import statistics
from collections import defaultdict

TYPES = {"pick": "pick", "pick?": "pick", "repick": "pick", "placed": "put", "put": "put"}


def read(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def match(system, truth, tol):
    """-> [(true row, system row or None)], [unmatched system rows], per (camera, type)."""
    pairs, extra = [], []
    keys = {(r["camera"], r["type"]) for r in truth} | {(r["camera"], r["type"]) for r in system}
    for key in sorted(keys):
        sys_rows = sorted((r for r in system if (r["camera"], r["type"]) == key), key=lambda r: r["t"])
        true_rows = sorted((r for r in truth if (r["camera"], r["type"]) == key), key=lambda r: r["t"])
        left = list(sys_rows)
        for g in true_rows:
            near = [s for s in left if abs(s["t"] - g["t"]) <= tol]
            best = min(near, key=lambda s: abs(s["t"] - g["t"])) if near else None
            if best is not None:
                left.remove(best)
            pairs.append((g, best))
        extra += left
    return pairs, extra


def spread(pairs, true_key, sys_key):
    """true name -> set of system ids, system id -> set of true names (matched events only)."""
    t2s, s2t = defaultdict(set), defaultdict(set)
    for g, s in pairs:
        if s is None or s[sys_key] in ("", None):
            continue
        t2s[g[true_key]].add(s[sys_key])
        s2t[s[sys_key]].add(g[true_key])
    return t2s, s2t


def wilson(k, n, z=1.96):
    """95% Wilson interval of k successes in n (None when n = 0)."""
    if not n:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def f1(p, r):
    return None if p is None or r is None or p + r == 0 else 2 * p * r / (p + r)


def load(events, truth_path):
    system = []
    for r in read(events):
        if r["type"] in TYPES:
            system.append({**r, "t": float(r["time_s"]), "type": TYPES[r["type"]]})
    truth = [{**r, "t": float(r["time_s"]), "type": TYPES[r["type"].strip()]} for r in read(truth_path)
             if (r.get("duyet") or "").strip().lower() != "xoa"]      # rows struck out on review
    return system, truth


def tally(pairs, extra, kind, cam="(all)"):
    mine = [(g, s) for g, s in pairs if g["type"] == kind and cam in ("(all)", g["camera"])]
    wrong = [s for s in extra if s["type"] == kind and cam in ("(all)", s["camera"])]
    found = sum(1 for _, s in mine if s is not None)
    reported = found + len(wrong)
    rec = found / len(mine) if mine else None
    prec = found / reported if reported else None
    dt = sorted(s["t"] - g["t"] for g, s in mine if s is not None)   # + = the system was late
    return {"true": len(mine), "found": found, "reported": reported,
            "recall": rec, "recall_ci": wilson(found, len(mine)),
            "precision": prec, "precision_ci": wilson(found, reported), "f1": f1(prec, rec),
            "dt_median_s": statistics.median(dt) if dt else None,
            "dt_abs_p95_s": sorted(abs(x) for x in dt)[max(0, math.ceil(0.95 * len(dt)) - 1)] if dt else None}


def fmt(x, nd=2):
    return "" if x is None else f"{x:.{nd}f}"


def score(pairs, extra, cams):
    rep = {"events": {}}
    for cam in cams + ["(all)"]:
        for kind in ("pick", "put"):
            rep["events"][f"{cam}/{kind}"] = tally(pairs, extra, kind, cam)
    for what, true_key, sys_key in (("items", "item", "item"), ("people", "person", "person")):
        t2s, s2t = spread(pairs, true_key, sys_key)
        split = {k: sorted(v) for k, v in t2s.items() if len(v) > 1}
        mixed = {k: sorted(v) for k, v in s2t.items() if len(v) > 1}
        kept = sum(1 for v in t2s.values() if len(v) == 1)
        rep[what] = {"true": len(t2s), "one_id": kept, "split": split, "mixed": mixed}
    return rep


def print_events(rep):
    print(f"{'camera':<16}{'type':<6}{'found':>8}{'recall':>8}{'95% CI':>14}{'reported':>10}"
          f"{'precision':>11}{'95% CI':>14}{'F1':>6}{'dt med':>8}{'|dt| p95':>9}")
    for key, e in rep["events"].items():
        cam, kind = key.rsplit("/", 1)
        ci = lambda c: "" if c is None else f"{c[0]:.2f}-{c[1]:.2f}"
        print(f"{cam:<16}{kind:<6}{e['found']:>4}/{e['true']:<3}{fmt(e['recall']):>8}{ci(e['recall_ci']):>14}"
              f"{e['reported']:>10}{fmt(e['precision']):>11}{ci(e['precision_ci']):>14}{fmt(e['f1']):>6}"
              f"{fmt(e['dt_median_s'], 1):>8}{fmt(e['dt_abs_p95_s'], 1):>9}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("events", nargs="?", help="events.csv from tools/run_cameras.py")
    ap.add_argument("truth", nargs="?", help="the hand-written truth.csv")
    ap.add_argument("--run", nargs=3, action="append", metavar=("NAME", "EVENTS", "TRUTH"),
                    help="score several recordings (one per scenario) and the lot together; repeatable")
    ap.add_argument("--tolerance", type=float, default=3.0, help="seconds a system event may be off")
    ap.add_argument("--out", help="score.json here (default: next to the (first) events.csv)")
    a = ap.parse_args()
    runs = [("", a.events, a.truth)] if a.events and a.truth else []
    runs += a.run or []
    if not runs:
        ap.error("give EVENTS TRUTH or --run NAME EVENTS TRUTH")

    report = {"tolerance_s": a.tolerance, "runs": {}}
    all_pairs, all_extra = [], []
    for name, events, truth_path in runs:
        system, truth = load(events, truth_path)
        pairs, extra = match(system, truth, a.tolerance)
        cams = sorted({g["camera"] for g, _ in pairs} | {s["camera"] for s in extra})
        rep = score(pairs, extra, cams)
        if not name:
            report.update(rep)
        else:
            report["runs"][name] = rep
            print(f"\n== {name} ({events})")
        print_events(rep)
        for what in ("items", "people"):
            w = rep[what]
            print(f"{what}: {w['one_id']}/{w['true']} kept one id"
                  + (f"; split: {w['split']}" if w["split"] else "")
                  + (f"; ids standing for several: {w['mixed']}" if w["mixed"] else ""))
        # names are per recording: keep them apart when pooling
        tag = lambda r: {**r, "camera": r["camera"], "item": f"{name}:{r.get('item', '')}",
                         "person": f"{name}:{r.get('person', '')}"}
        all_pairs += [(tag(g), None if s is None else s) for g, s in pairs]
        all_extra += extra
    if len(runs) > 1:
        pooled = {"events": {k: tally(all_pairs, all_extra, k) for k in ("pick", "put")}}
        found = sum(1 for _, s in all_pairs if s is not None)
        reported = found + len(all_extra)
        rec = found / len(all_pairs) if all_pairs else None
        prec = found / reported if reported else None
        pooled["events"]["pick+put"] = {"true": len(all_pairs), "found": found, "reported": reported,
                                        "recall": rec, "recall_ci": wilson(found, len(all_pairs)),
                                        "precision": prec, "precision_ci": wilson(found, reported),
                                        "f1": f1(prec, rec)}
        report["pooled"] = pooled
        print("\n== all runs")
        for k, e in pooled["events"].items():
            print(f"{k:<9} recall {e['found']}/{e['true']} = {fmt(e['recall'])} {e['recall_ci']}  "
                  f"precision {e['found']}/{e['reported']} = {fmt(e['precision'])} {e['precision_ci']}  "
                  f"F1 {fmt(e['f1'])}")

    out = a.out or os.path.join(os.path.dirname(os.path.abspath(runs[0][1])), "score.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
