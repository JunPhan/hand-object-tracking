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
import os
from collections import defaultdict

TYPES = {"pick": "pick", "pick?": "pick", "placed": "put", "put": "put"}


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


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("events", help="events.csv from tools/run_cameras.py")
    ap.add_argument("truth", help="the hand-written truth.csv")
    ap.add_argument("--tolerance", type=float, default=3.0, help="seconds a system event may be off")
    a = ap.parse_args()

    system = []
    for r in read(a.events):
        if r["type"] in TYPES:
            system.append({**r, "t": float(r["time_s"]), "type": TYPES[r["type"]]})
    truth = [{**r, "t": float(r["time_s"]), "type": TYPES[r["type"].strip()]} for r in read(a.truth)]
    pairs, extra = match(system, truth, a.tolerance)

    report = {"tolerance_s": a.tolerance, "events": {}}
    print(f"{'camera':<16}{'type':<6}{'found':>8}{'recall':>8}{'reported':>10}{'precision':>11}")
    for cam in sorted({g["camera"] for g, _ in pairs} | {s["camera"] for s in extra}) + ["(all)"]:
        for kind in ("pick", "put"):
            mine = [(g, s) for g, s in pairs if g["type"] == kind and cam in ("(all)", g["camera"])]
            wrong = [s for s in extra if s["type"] == kind and cam in ("(all)", s["camera"])]
            found = sum(1 for _, s in mine if s is not None)
            reported = found + len(wrong)
            rec = found / len(mine) if mine else None
            prec = found / reported if reported else None
            report["events"][f"{cam}/{kind}"] = {"true": len(mine), "found": found, "reported": reported,
                                                 "recall": rec, "precision": prec}
            print(f"{cam:<16}{kind:<6}{found:>4}/{len(mine):<3}{'' if rec is None else f'{rec:.2f}':>8}"
                  f"{reported:>10}{'' if prec is None else f'{prec:.2f}':>11}")

    for what, true_key, sys_key in (("items", "item", "item"), ("people", "person", "person")):
        t2s, s2t = spread(pairs, true_key, sys_key)
        split = {k: sorted(v) for k, v in t2s.items() if len(v) > 1}
        mixed = {k: sorted(v) for k, v in s2t.items() if len(v) > 1}
        kept = sum(1 for v in t2s.values() if len(v) == 1)
        report[what] = {"true": len(t2s), "one_id": kept, "split": split, "mixed": mixed}
        print(f"\n{what}: {kept}/{len(t2s)} kept one id"
              + (f"; split: {split}" if split else "") + (f"; ids standing for several: {mixed}" if mixed else ""))

    out = os.path.join(os.path.dirname(os.path.abspath(a.events)), "score.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
