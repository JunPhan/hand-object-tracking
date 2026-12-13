"""
knobs.py — switches for experiments (the SSRC paper's ablation and
sensitivity runs): turn one rule off, or change one threshold, without
editing the code. Off by default: nothing set, the server behaves as always.

    server.py / run_cameras.py -- --ablate vittrack,dualbg --set hands.hold_on=0.6 follow.move_min=0.5

--ablate (RULES below):
    vittrack    no VitTrack: an item's box only where Hands23 / YOLOE saw it
    yoloe       no YOLOE search for an item the hand model lost
    dualbg      no "box lying still" put-down (dual background, static share)
    handstill   no "hand stood still, then left, the spot changed" put-down
    hysteresis  one threshold (hold_on both ways) and no merge wait
    rejoin      a new track id never takes over the items of one just lost
    ownbody     no "the object is the holder's own face / chest / arm" filter
    overlap     no camera-to-camera spot map (tracking/overlap): ids across cameras by looks
                and events only, as before 2026-12-08

--set SECTION.NAME=VALUE: SECTION is a Params dataclass (follow, hands,
identity, models, overlap) or a tracking module (item_tracker, follow, following,
identity, hand_model) whose UPPERCASE constant is replaced.
"""

import dataclasses
import importlib

RULES = ("vittrack", "yoloe", "dualbg", "handstill", "hysteresis", "rejoin", "ownbody", "overlap")
PARAMS = ("follow", "hands", "identity", "models", "overlap")     # Params dataclasses, see apply()

OFF = set()
SET = {}             # "section.name" -> raw string value
SYNC = False         # --sync-models: Hands23, YOLOE, ReID and naming inline, so a recording gives
                     # the same results every run (the ablation compares like with like)


def off(rule):
    return rule in OFF


def _value(raw, current):
    if isinstance(current, bool):
        if raw.lower() in ("1", "true", "yes", "on"):
            return True
        if raw.lower() in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"not a true / false: {raw}")
    if isinstance(current, int):
        return int(float(raw)) if float(raw).is_integer() else float(raw)
    if isinstance(current, float):
        return float(raw)
    return raw


def configure(ablate=None, sets=None, sync=False):
    """--ablate "a,b", --set ["x.y=1", ...], --sync-models -> OFF, SET, SYNC; module constants replaced now."""
    global SYNC
    SYNC = bool(sync)
    OFF.clear()
    SET.clear()
    for rule in (r.strip() for r in (ablate or "").split(",")):
        if not rule:
            continue
        if rule not in RULES:
            raise SystemExit(f"--ablate: no rule {rule!r} (rules: {', '.join(RULES)})")
        OFF.add(rule)
    for item in sets or []:
        key, sep, raw = item.partition("=")
        section, _, name = key.strip().partition(".")
        if not sep or not name:
            raise SystemExit(f"--set: {item!r} is not SECTION.NAME=VALUE")
        if name.isupper():
            mod = importlib.import_module(f"tracking.{section}")
            if not hasattr(mod, name):
                raise SystemExit(f"--set: tracking.{section} has no {name}")
            setattr(mod, name, _value(raw, getattr(mod, name)))
        elif section not in PARAMS:
            raise SystemExit(f"--set: {section!r} is not one of {', '.join(PARAMS)} (or a module with UPPERCASE name)")
        SET[f"{section}.{name}"] = raw.strip()
    if OFF or SET or SYNC:
        print(f"[knobs] off: {sorted(OFF) or '-'}  set: {SET or '-'}  models inline: {SYNC}")


def done(fn, *args):
    """fn(*args) now, as a finished Future (the --sync-models stand-in for pool.submit)."""
    from concurrent.futures import Future
    f = Future()
    try:
        f.set_result(fn(*args))
    except Exception as e:  # noqa: BLE001  the caller reads it as it would a worker's
        f.set_exception(e)
    return f


def apply(p, section):
    """The --set values of `section` (and its --ablate effects) onto Params `p`; -> p."""
    names = {f.name for f in dataclasses.fields(p)}
    for key, raw in SET.items():
        sec, _, name = key.partition(".")
        if sec != section:
            continue
        if name not in names:
            raise SystemExit(f"--set: {section} Params has no {name} (has: {', '.join(sorted(names))})")
        setattr(p, name, _value(raw, getattr(p, name)))
    if section == "hands" and off("hysteresis"):
        p.hold_off = p.hold_on - 1e-6        # on at >= hold_on, off just under it: one threshold
        p.merge_s = 0.0                      # an end is an end at once
    return p
