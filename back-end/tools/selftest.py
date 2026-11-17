"""
selftest.py — synthetic scenes through the whole item tracker, no GPU, no video.

    python tools/selftest.py      (from back-end/)

A drawn room with a red item, a stick person whose keypoints we set, 15 fps.
The action model (VideoMAE) and the hand model (Hands23) are stand-ins that
report what the scene script says:
  pick, then the action model's put-down   -> pick, placed where the hand put it
  pick, carry, put down (no put-down seen) -> placed where it lies (the hand stood still, left,
                                              the spot changed)
  the same with an item box (a stand-in for item_models)
                                           -> placed by the box: still, hand gone, static foreground
  the box tracker slides onto the hand     -> still placed where the item lies
  the track id changes while carrying      -> the item stays followed (handover)
  pick, walk out of the picture            -> carried out
  a put-down with no pick seen             -> pick? + placed (the way rebuilt from the hand)
  the same hand picks again, no put-down seen -> the first item ends before the second pick
  one body tracked twice                   -> one pick (action_model's dedupe)
  the hand model sees an object held with a flicker -> one item, its way the object's places
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
from tracking import item_tracker  # noqa: E402

FPS = 15
W, H = 400, 300
ITEM = (10, 40, 30, 60)                      # x1, y1, x2, y2: where the item lies before the pick
RED, CABINET_GREY, FLOOR = (30, 30, 220), (150, 150, 150), (90, 110, 90)


def person(wrist_r=(55, 200), elbow_r=(58, 150), face="profile", wrist_l=(145, 200), elbow_l=(142, 150)):
    kp = np.zeros((17, 3), np.float32)
    kp[5], kp[6] = (135, 100, .9), (65, 100, .9)
    kp[7], kp[9] = (*elbow_l, .9), (*wrist_l, .9)
    kp[8], kp[10] = (*elbow_r, .9), (*wrist_r, .9)
    kp[11], kp[12] = (118, 200, .9), (82, 200, .9)
    kp[13], kp[14], kp[15], kp[16] = (118, 250, .9), (82, 250, .9), (118, 290, .9), (82, 290, .9)
    if face == "front":
        kp[0], kp[1], kp[2] = (100, 60, .9), (108, 55, .9), (92, 55, .9)
        kp[3], kp[4] = (118, 58, .9), (82, 58, .9)
    else:  # profile: nose and one eye and ear
        kp[0], kp[2], kp[4] = (90, 60, .9), (95, 55, .9), (105, 58, .9)
    return kp


REACH = dict(wrist_r=(22, 50), elbow_r=(45, 85))


def frame(item_in_place=True, red_in_hand=None, red_lying=None):
    img = np.full((H, W, 3), FLOOR, np.uint8)
    img[0:130, 0:45] = CABINET_GREY
    rng = np.random.default_rng(len(str(red_in_hand)))
    img[:] = np.clip(img.astype(int) + rng.integers(-3, 4, img.shape), 0, 255).astype(np.uint8)
    if item_in_place:
        x1, y1, x2, y2 = ITEM
        img[y1:y2, x1:x2] = RED
    for spot in (red_in_hand, red_lying):    # an item held past the wrist / lying on the floor
        if spot is not None:
            x, y = spot
            img[y - 8:y + 12, x - 10:x + 10] = RED
    # the person: a body-coloured blob
    img[95:205, 60:140] = (60, 60, 160)
    return img


def box_of(kp, right=None):
    seen = kp[kp[:, 2] > 0, 0]                      # unset keypoints sit at (0, 0)
    return (min(seen.min(), 60), 40, right if right is not None else max(150, seen.max()), 290)


def run(script, tracker, tid=1, leave_s=4.0):
    """script: [(frames, kp, image)] -> events (then everyone leaves for leave_s)."""
    t, events = 0.0, []
    for n, kp, img in script:
        for _ in range(n):
            events += tracker.update(t, img, [(tid, kp, box_of(kp))])
            t += 1 / FPS
    for _ in range(int(leave_s * FPS)):
        events += tracker.update(t, frame(False), [])
        t += 1 / FPS
    return events


class Scripted:
    """Stands in for action_model.ActionWatch: the events of a script, each
    reported about 1 s after it happened (as the real model's window lags)."""

    def __init__(self, evs):
        self.evs = list(evs)

    def update(self, t, img, people):
        due = [e for e in self.evs if e["t"] + 1.0 <= t]
        self.evs = [e for e in self.evs if e not in due]
        return due


def act(kind, t, point, tid=1, side="right"):
    return {"kind": kind, "tid": tid, "side": side, "t": t, "point": point, "score": 0.5, "label": kind}


class RedVision:
    """Stands in for item_models.Vision: the item is the red blob out of its place."""

    @staticmethod
    def _red(img):
        m = (img[..., 2] > 180) & (img[..., 1] < 80)
        m[:, :50] = False                          # where it lay before the pick
        ys, xs = np.nonzero(m)
        if len(xs) < 4:
            return None
        return float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)

    def find(self, img, tip, torso, look=None, img_lab=None, novel=None, full=None):
        b = self._red(img)
        if b is None or (novel is not None and novel(b) < 0.3):   # as item_models: only something new there
            return None
        return b, "box"

    def tracker(self, img, box):
        return object()

    def step(self, tracker, img):
        b = self._red(img)
        return None if b is None else (b, 1.0)

    def segment(self, img, box, full=None):
        b = self._red(img)
        return None if b is None else (b, ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2))


class HandVision(RedVision):
    """Finds the item like RedVision, but its tracker follows the hand (set
    .hand each frame): a tracker that slid onto the hand that let the item go."""
    hand = None

    def step(self, tracker, img):
        if self.hand is None:
            return None
        x, y = self.hand
        return (x - 10, y - 10, x + 10, y + 10), 1.0


def kinds(events):
    return [e["type"] for e in events]


def check(ok, good, line):
    print(f"{'PASS' if good else 'FAIL'}  {line}")
    return ok and good


def main():
    from tracking import action_model, follow, hand_model

    ok = True
    stand, reach = person(), person(**REACH)
    hand_r = (55, 213)                       # where the right hand holds the item
    put = person(wrist_r=(230, 200), elbow_r=(175, 175))
    lie = (249, 209)                         # the put-down hand's tip, where the item stays
    pick = act("pick", 1.5, (25, 55))        # during the reach (frames 15-30)
    carry_and_put = [(15, stand, frame()), (15, reach, frame()), (30, stand, frame(False, hand_r)),
                     (15, put, frame(False, lie)), (45, stand, frame(False, None, lie))]

    # the action model sees both the pick and the put-down
    tracker = item_tracker.ItemTracker(actions=Scripted([pick, act("put", 4.3, lie)]))
    events = run(carry_and_put, tracker)
    tr = tracker.follow.trails[0] if tracker.follow.trails else None
    good = (kinds(events).count("pick") == 1 and "placed" in kinds(events) and tr is not None
            and tr.state == "placed" and np.hypot(tr.end[0] - lie[0], tr.end[1] - lie[1]) < 12)
    ok = check(ok, good, f"pick, then the action model's put-down -> placed: {sorted(set(kinds(events)))}, "
                         f"ends at {None if tr is None or tr.end is None else tuple(round(v) for v in tr.end)}")

    # only the pick is seen: the hand's own rule finds where it was put down
    tracker = item_tracker.ItemTracker(actions=Scripted([pick]))
    events = run(carry_and_put, tracker)
    tr = tracker.follow.trails[0] if tracker.follow.trails else None
    good = (tr is not None and tr.state == "placed" and np.hypot(tr.end[0] - lie[0], tr.end[1] - lie[1] + 2) < 12
            and len(tr.path) >= 3)
    ok = check(ok, good, f"pick, carry, put down (no put-down seen) -> placed where it lies: "
                         f"{sorted(set(kinds(events)))}, ends at "
                         f"{None if tr is None or tr.end is None else tuple(round(v) for v in tr.end)} (item at {lie}), "
                         f"{0 if tr is None else len(tr.path)} path points")

    # the same with an item box: the path is the box, the put-down is seen on it
    tracker = item_tracker.ItemTracker(vision=RedVision(), actions=Scripted([pick]))
    events = run(carry_and_put, tracker)
    tr = tracker.follow.trails[0] if tracker.follow.trails else None
    good = (tr is not None and tr.state == "placed" and tr.box is not None and tr.label == "box"
            and np.hypot(tr.end[0] - lie[0], tr.end[1] - lie[1] - 2) < 6)
    ok = check(ok, good, f"... with an item box -> placed by the box: {sorted(set(kinds(events)))}, ends at "
                         f"{None if tr is None or tr.end is None else tuple(round(v) for v in tr.end)}, "
                         f"box {None if tr is None else tr.box}")

    # the box tracker slides off the item onto the hand that lets it go: the
    # box then moves with the hand and never rests, so the hand's own rule
    # (still, then away, the spot changed) must still see the put-down
    vision = HandVision()
    tracker = item_tracker.ItemTracker(vision=vision, actions=Scripted([pick]))
    events, t = [], 0.0
    for n, kp, img in carry_and_put:
        for _ in range(n):
            vision.hand = follow.hand_tip(kp, "right")
            events += tracker.update(t, img, [(1, kp, box_of(kp))])
            t += 1 / FPS
    tr = tracker.follow.trails[0] if tracker.follow.trails else None
    good = tr is not None and tr.state == "placed" and np.hypot(tr.end[0] - lie[0], tr.end[1] - lie[1]) < 15
    ok = check(ok, good, f"the box tracker slides onto the hand at the put-down -> still placed: "
                         f"{sorted(set(kinds(events)))}, ends at "
                         f"{None if tr is None or tr.end is None else tuple(round(v) for v in tr.end)}")

    # the track id changes while carrying (the detector lost them a moment):
    # the item's way goes on with the new id, it does not end as "carried out"
    tracker = item_tracker.ItemTracker(actions=Scripted([pick]))
    tracker._rejoin = lambda *a, **k: None          # as when the clothes check fails
    pre = [(15, stand, frame()), (15, reach, frame()), (30, stand, frame(False, hand_r))]
    events, t = [], 0.0
    for tid, (n, kp, img) in [(1, s_) for s_ in pre] + [(2, (40, stand, frame(False, hand_r)))]:
        for _ in range(n):
            events += tracker.update(t, img, [(tid, kp, box_of(kp, 150))])
            t += 1 / FPS
    got = kinds(events)
    tr = tracker.follow.trails[0] if tracker.follow.trails else None
    good = ("handover" in got and "carried_out" not in got and tr is not None
            and tr.state == "held" and tr.person.tid == 2)
    ok = check(ok, good, f"the track id changes while carrying -> the item stays followed: "
                         f"{sorted(set(got))}, held by #{None if tr is None else tr.person.tid}")

    # pick, then walk out of the picture holding it
    tracker = item_tracker.ItemTracker(actions=Scripted([pick]))
    events = run(pre + [(20, stand, frame(False, hand_r))], tracker, leave_s=10.0)   # gone after ~3 s + 6 s
    tr = tracker.follow.trails[0] if tracker.follow.trails else None
    good = "carried_out" in kinds(events) and tr is not None and tr.state == "gone"
    ok = check(ok, good, f"pick, walk out of the picture -> carried out: {sorted(set(kinds(events)))}")

    # a put-down with no pick seen: the item came with that hand
    tracker = item_tracker.ItemTracker(actions=Scripted([act("put", 4.3, lie)]))
    events = run(carry_and_put, tracker)
    got = kinds(events)
    tr = tracker.follow.trails[0] if tracker.follow.trails else None
    good = got.count("pick?") == 1 and "placed" in got and tr is not None and len(tr.path) >= 3
    ok = check(ok, good, f"a put-down with no pick seen -> pick? + placed, the way rebuilt from the hand: "
                         f"{sorted(set(got))}, {0 if tr is None else len(tr.path)} path points")

    # the action model saw a pick, missed the put-down, then saw the same hand
    # pick again: the first item ends where the hand was before the second pick
    tracker = item_tracker.ItemTracker(actions=Scripted([act("pick", 1.0, (60, 205)), act("pick", 6.0, (230, 205))]))
    walk = [person(wrist_r=(55 + 1.5 * i, 200), elbow_r=(58 + 1.5 * i, 150)) for i in range(120)]
    events, t = [], 0.0
    for kp in [stand] * 15 + walk + [walk[-1]] * 45:
        events += tracker.update(t, frame(False), [(1, kp, box_of(kp))])
        t += 1 / FPS
    first = next((tr for tr in tracker.follow.trails if tr.item.id == 1), None)
    second = next((tr for tr in tracker.follow.trails if tr.item.id == 2), None)
    inferred = [e for e in events if e["type"] == "placed" and e.get("inferred")]
    good = (first is not None and first.state == "placed" and bool(inferred)
            and max(p[0] for p in first.path[:-1]) <= 5.5 + 1e-6 and first.end[0] < 180   # the hand was at x ~190 by then
            and second is not None and second.state == "held")
    ok = check(ok, good, f"the same hand picks again, no put-down seen -> the first item ends before the second "
                         f"pick: {sorted(set(kinds(events)))}, first {None if first is None else first.state} at x "
                         f"{None if first is None or first.end is None else round(first.end[0])}, second "
                         f"{None if second is None else second.state}")

    # one body seen as two tracks (two ids, two boxes): one pick, not two
    class Fake:
        now = 0.0

        def scores(self, clips):
            s = 0.6 if 2.0 <= Fake.now <= 2.6 else 0.05
            return [(s, 0.0, "Picking [something] up")] * len(clips)

    watch = action_model.ActionWatch(Fake())
    img = np.zeros((H, W, 3), np.uint8)
    kp2 = stand.copy()
    kp2[:, 0] += 6                                   # the twin box: a few px off
    picks = []
    for k in range(int(5 * FPS)):
        Fake.now = k / FPS
        out = watch.update(Fake.now, img, [(1, stand, (60, 40, 150, 290)), (7, kp2, (66, 40, 156, 290))])
        picks += [e for e in out if e["kind"] == "pick"]
    ok = check(ok, len(picks) == 1, f"one body tracked twice -> one pick: {[(e['tid'], e['side']) for e in picks]}")

    # the hand model sees an object held from 1 s to 4 s, moving right (and
    # losing it for half a second in between: a flicker, the same hold), then
    # the hand empty: one item, its way the object's places, put down where the
    # object was last held
    class FakeFeed:
        def __init__(self):
            self.due = []

        def submit(self, t, img, scale=1.0, offset=(0, 0)):   # answers in the caller's coordinates
            if 1.0 <= t <= 4.0 and not 2.2 <= t <= 2.7:
                x = 160 + 20 * (t - 1.0)
                h = hand_model.Hand((x - 15, 190, x + 15, 220), "right", 0.9, "object",
                                    (x - 10, 180, x + 10, 200), 0.8, "neither held", True)
            else:
                h = hand_model.Hand((150, 190, 180, 220), "right", 0.9, "none")
            self.due.append((t, [h]))

        def take(self):
            out, self.due = self.due, []
            return out

    tracker = item_tracker.ItemTracker(actions=Scripted([]), hands=FakeFeed())

    def holder(t):                           # the hand reaches out, carries the object right, rests
        x = 100 + 100 * min(max(t - 0.3, 0.0), 0.6) + 20 * min(max(t - 1.0, 0.0), 3.0)
        return person(wrist_r=(x, 200), elbow_r=(x - 40, 170))
    events, t = [], 0.0
    for _ in range(int(8 * FPS)):
        events += tracker.update(t, frame(False), [(1, holder(t), (60, 40, 230, 290))])
        t += 1 / FPS
    trails = tracker.follow.trails
    tr = trails[0] if trails else None
    good = (len(trails) == 1 and tr.state == "placed" and kinds(events).count("pick") == 1
            and abs(tr.end[0] - 220) <= 12 and abs(tr.path[0][1] - 160) <= 12 and len(tr.path) >= 4)
    ok = check(ok, good, f"the hand model: held 1-4 s with a flicker, moving right -> one item, taken at x "
                         f"{None if tr is None else round(tr.path[0][1])}, put at x "
                         f"{None if tr is None or tr.end is None else round(tr.end[0])} (object last at 220): "
                         f"{sorted(set(kinds(events)))}, {len(trails)} item(s)")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
