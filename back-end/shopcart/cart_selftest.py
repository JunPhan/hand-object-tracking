"""
cart_selftest.py — synthetic scenes through the whole cart, no GPU, no video.

    python cart_selftest.py

A drawn shelf with a red item, a stick person whose keypoints we set, 15 fps:
  take, carry, hands empty           -> pick, hands_empty (its way ends where last held)
  take, carry, walk off carrying     -> pick, carried
  take, put it back                  -> pick, returned
  touch without taking               -> touch, no item
  a small item, a sweeping reach     -> pick, its way stays drawn
  an item near the shelf's colour    -> pick (its print and edges go: SSIM)
  anywhere (no shelf zone): take from a desk, put down elsewhere -> pick, placed there
  anywhere: touch the desk, take nothing -> touch, no way drawn
  take, carry, put it down off-shelf -> pick, placed where it lies
  the same with an item box (a stand-in for cart_vision's models)
                                     -> placed by the box: still, hand gone, static foreground
  the action model (stand-in): a missed put-down, one body tracked twice
  the hand model (stand-in): held with a flicker -> one item, its way the object's places
"""

import numpy as np

import cart

FPS = 15
W, H = 400, 300
SHELF = [np.array([[0, 0], [45, 0], [45, 130], [0, 130]], np.float32)]
ITEM = (10, 40, 30, 60)                      # x1, y1, x2, y2 on the shelf
DESK_ITEM = (238, 82, 258, 102)              # anywhere: an item on a desk, in no shelf zone
SMALL = (14, 44, 30, 60)                     # 16 x 16 px: a lipstick, a pen (0.026 torso lengths²)
RED, SHELF_GREY, FLOOR = (30, 30, 220), (150, 150, 150), (90, 110, 90)
BEIGE = (150, 168, 182)                       # close to the shelf: Lab distance ~9, under the old bar 16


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


def frame(item_on_shelf=True, red_in_hand=None, red_lying=None, item=ITEM, color=RED):
    img = np.full((H, W, 3), FLOOR, np.uint8)
    img[0:130, 0:45] = SHELF_GREY
    rng = np.random.default_rng(len(str(red_in_hand)))
    img[:] = np.clip(img.astype(int) + rng.integers(-3, 4, img.shape), 0, 255).astype(np.uint8)
    if item_on_shelf:
        x1, y1, x2, y2 = item
        img[y1:y2, x1:x2] = color
    for spot in (red_in_hand, red_lying):    # an item held past the wrist / lying on the floor
        if spot is not None:
            x, y = spot
            img[y - 8:y + 12, x - 10:x + 10] = RED
    # the person: a body-coloured blob, so the shelf really is covered by them
    img[95:205, 60:140] = (60, 60, 160)
    return img


def run(script, tracker=None):
    """script: [(frames, kp, image)] or [(frames, kp, image, box_right)] -> events.
    box_right: the box's right edge (W = touching the frame border)."""
    tr = tracker or cart.CartTracker()
    t, events = 0.0, []
    for n, kp, img, *right in script:
        for _ in range(n):
            seen = kp[kp[:, 2] > 0, 0]                      # unset keypoints sit at (0, 0)
            box = (min(seen.min(), 60), 40, right[0] if right else max(150, seen.max()), 290)
            events += tr.update(t, img, [(1, kp, box)], SHELF)
            t += 1 / FPS
    for _ in range(int(4 * FPS)):            # leave: judge the end
        events += tr.update(t, frame(False), [], SHELF)
        t += 1 / FPS
    return events


class RedVision:
    """Stands in for cart_vision.Vision: the item is the red blob off the shelf."""

    @staticmethod
    def _red(img):
        m = (img[..., 2] > 180) & (img[..., 1] < 80)
        m[:, :50] = False                          # the shelf
        ys, xs = np.nonzero(m)
        if len(xs) < 4:
            return None
        return float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)

    def find(self, img, tip, torso, look=None, img_lab=None, novel=None, full=None):
        b = self._red(img)
        if b is None or (novel is not None and novel(b) < 0.3):   # as cart_vision: only something new there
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


def main():
    stand, reach = person(), person(**REACH)
    hand_r = (55, 213)                       # where the right hand holds the item
    cases = {
        "take, carry, hands empty -> hands_empty": (
            [(15, stand, frame()), (15, reach, frame()), (45, stand, frame(False, hand_r)),
             (30, stand, frame(False))],
            {"pick", "hands_empty"}, set()),
        "take, walk off carrying -> still carried": (
            [(15, stand, frame()), (15, reach, frame()), (60, stand, frame(False, hand_r))],
            {"pick"}, {"hands_empty"}),
        "take, put back -> returned": (
            [(15, stand, frame()), (15, reach, frame()), (40, stand, frame(False, hand_r)),
             (15, reach, frame(False)), (30, stand, frame())],
            {"pick", "returned"}, {"hands_empty"}),
        "take, hands 'empty' while cut by the frame edge -> still carried": (
            [(15, stand, frame()), (15, reach, frame()), (45, stand, frame(False, hand_r)),
             (30, stand, frame(False), W)],
            {"pick"}, {"hands_empty"}),
        "take twice, carry both -> both carried": (
            [(15, stand, frame()), (15, reach, frame()), (40, stand, frame(False, hand_r)),
             (15, reach, frame(False, hand_r)), (60, stand, frame(False, hand_r))],
            {"pick"}, {"hands_empty"}),
        "touch without taking -> no item": (
            [(15, stand, frame()), (15, reach, frame()), (40, stand, frame())],
            {"touch"}, {"pick", "pick?"}),
    }
    ok = True
    for name, (script, want, never) in cases.items():
        got = set(kinds(run(script)))
        good = want <= got and not (never & got)
        ok &= good
        print(f"{'PASS' if good else 'FAIL'}  {name}: {sorted(got - {'left'})}")

    # a small item taken with a reach that sweeps along the shelf: the spot
    # (every wrist position, grown) is big, the change a small part of it, but
    # one item-sized blob: still a pick, and the way drawn since the hand left
    # the shelf is kept, not cancelled
    sweep = [person(wrist_r=(22, y), elbow_r=(45, y + 35)) for y in (25, 45, 65, 85, 105)]
    tracker = cart.CartTracker()
    events = run([(15, stand, frame(item=SMALL))] + [(3, kp, frame(item=SMALL)) for kp in sweep]
                 + [(45, stand, frame(False, hand_r))], tracker)
    got = set(kinds(events))
    touch = next((e for e in events if e["type"] in ("pick", "touch")), {})
    good = "pick" in got and bool(tracker.follow.trails)
    ok &= good
    print(f"{'PASS' if good else 'FAIL'}  small item, sweeping reach -> pick, way kept: {sorted(got - {'left'})}, "
          f"changed {touch.get('changed')}, blob {touch.get('blob')}, {len(tracker.follow.trails)} way(s) drawn")

    # an item close to the shelf's colour (a beige box on a light shelf): on a
    # clean picture the bar comes down to the camera's noise, so it still counts
    tracker = cart.CartTracker()
    events = run([(15, stand, frame(color=BEIGE)), (15, reach, frame(color=BEIGE)),
                  (45, stand, frame(False, hand_r))], tracker)
    got = set(kinds(events))
    first = next((e for e in events if e["type"] in ("pick", "touch")), {})
    good = "pick" in got
    ok &= good
    print(f"{'PASS' if good else 'FAIL'}  item near the shelf's colour -> pick: {sorted(got - {'left'})}, "
          f"changed {first.get('changed')}, blob {first.get('blob')}")

    # anywhere (a lab): the item lies on a desk, in no shelf zone; the whole
    # picture is the surface. Taken with the left hand, put down elsewhere.
    desk_reach = person(wrist_l=(246, 94), elbow_l=(196, 106))
    desk_put = person(wrist_l=(250, 240), elbow_l=(200, 190))
    held_l, lie_l = (146, 215), (266, 256)
    tracker = cart.CartTracker(anywhere=True)
    events = run([(15, stand, frame(item=DESK_ITEM)), (15, desk_reach, frame(item=DESK_ITEM)),
                  (30, stand, frame(False, held_l)), (15, desk_put, frame(False, lie_l)),
                  (45, stand, frame(False, None, lie_l))], tracker)
    got = set(kinds(events))
    trail = tracker.follow.trails[0] if tracker.follow.trails else None
    good = ("pick" in got and "placed" in got and "returned" not in got and trail is not None
            and trail.state == "placed" and np.hypot(trail.end[0] - lie_l[0], trail.end[1] - lie_l[1]) < 25)
    ok &= good
    where = None if trail is None or trail.end is None else tuple(round(v) for v in trail.end)
    print(f"{'PASS' if good else 'FAIL'}  anywhere: take from a desk, put down elsewhere -> pick, placed: "
          f"{sorted(got - {'left'})}, ends at {where} (item at {lie_l})")

    # anywhere, a hand that rests on the desk and comes back takes nothing,
    # and no way is drawn (ways appear only once a take is confirmed)
    tracker = cart.CartTracker(anywhere=True)
    events = run([(15, stand, frame(item=DESK_ITEM)), (15, desk_reach, frame(item=DESK_ITEM)),
                  (45, stand, frame(item=DESK_ITEM))], tracker)
    got = set(kinds(events))
    drawn = tracker.follow.snapshot(W, H, skip_provisional=True)
    good = "touch" in got and not ({"pick", "pick?"} & got) and not drawn
    ok &= good
    print(f"{'PASS' if good else 'FAIL'}  anywhere: touch the desk, take nothing -> no item, nothing drawn: "
          f"{sorted(got - {'left'})}, {len(drawn)} way(s) drawn")

    # put down off the shelf: the path ends where the item lies
    put = person(wrist_r=(230, 200), elbow_r=(175, 175))
    lie = (249, 209)                          # the put-down hand's tip, where the item stays
    tracker = cart.CartTracker()
    events = run([(15, stand, frame()), (15, reach, frame()), (30, stand, frame(False, hand_r)),
                  (15, put, frame(False, lie)), (45, stand, frame(False, None, lie))], tracker)
    got = set(kinds(events))
    placed = [e for e in events if e["type"] == "placed"]
    trail = tracker.follow.trails[0] if tracker.follow.trails else None
    good = (bool(placed) and "hands_empty" not in got and trail is not None
            and trail.state == "placed" and np.hypot(trail.end[0] - lie[0], trail.end[1] - lie[1] + 2) < 12
            and len(trail.path) >= 3)
    ok &= good
    where = None if trail is None or trail.end is None else tuple(round(v) for v in trail.end)
    print(f"{'PASS' if good else 'FAIL'}  take, carry, put down off the shelf -> placed: "
          f"{sorted(got - {'left'})}, ends at {where} (item at {lie}), "
          f"{0 if trail is None else len(trail.path)} path points")

    # the same with an item box: the path is the box, the put-down is seen on it
    tracker = cart.CartTracker(vision=RedVision())
    events = run([(15, stand, frame()), (15, reach, frame()), (30, stand, frame(False, hand_r)),
                  (15, put, frame(False, lie)), (45, stand, frame(False, None, lie))], tracker)
    got = set(kinds(events))
    trail = tracker.follow.trails[0] if tracker.follow.trails else None
    good = ("placed" in got and "hands_empty" not in got and trail is not None
            and trail.state == "placed" and trail.box is not None and trail.label == "box"
            and np.hypot(trail.end[0] - lie[0], trail.end[1] - lie[1] - 2) < 6)
    ok &= good
    where = None if trail is None or trail.end is None else tuple(round(v) for v in trail.end)
    print(f"{'PASS' if good else 'FAIL'}  ... with an item box -> placed by the box: "
          f"{sorted(got - {'left'})}, ends at {where}, box {None if trail is None else trail.box}")

    # the tracker slides off the item onto the hand that lets it go (the hand
    # covers the item as it puts it down): the box then moves with the hand and
    # never rests, so the hand's own rule (still, then away, the spot changed)
    # must still see the put-down
    import cart_follow
    vision = HandVision()
    tracker = cart.CartTracker(vision=vision)
    script = [(15, stand, frame()), (15, reach, frame()), (30, stand, frame(False, hand_r)),
              (15, put, frame(False, lie)), (45, stand, frame(False, None, lie))]
    events, t = [], 0.0
    for n, kp, img in script:
        for _ in range(n):
            vision.hand = cart_follow.hand_tip(kp, "right")
            seen = kp[kp[:, 2] > 0, 0]
            events += tracker.update(t, img, [(1, kp, (min(seen.min(), 60), 40, max(150, seen.max()), 290))], SHELF)
            t += 1 / FPS
    got = set(kinds(events))
    trail = tracker.follow.trails[0] if tracker.follow.trails else None
    good = ("placed" in got and trail is not None and trail.state == "placed"
            and np.hypot(trail.end[0] - lie[0], trail.end[1] - lie[1]) < 15)
    ok &= good
    where = None if trail is None or trail.end is None else tuple(round(v) for v in trail.end)
    print(f"{'PASS' if good else 'FAIL'}  tracker slides onto the hand at the put-down -> still placed: "
          f"{sorted(got - {'left'})}, ends at {where} (item at {lie})")

    # the track id changes while carrying (the detector lost them a moment):
    # the item's way goes on with the new id, it does not end as "carried out"
    tracker = cart.CartTracker()
    tracker._rejoin = lambda *a, **k: None          # as when the clothes check fails
    pre = [(15, stand, frame()), (15, reach, frame()), (30, stand, frame(False, hand_r))]
    events, t = [], 0.0
    for tid, (n, kp, img) in [(1, s_) for s_ in pre] + [(2, (40, stand, frame(False, hand_r)))]:
        for _ in range(n):
            seen = kp[kp[:, 2] > 0, 0]
            events += tracker.update(t, img, [(tid, kp, (min(seen.min(), 60), 40, 150, 290))], SHELF)
            t += 1 / FPS
    got = kinds(events)
    trail = tracker.follow.trails[0] if tracker.follow.trails else None
    good = ("handover" in got and "carried_out" not in got and trail is not None
            and trail.state == "held" and trail.person.tid == 2)
    ok &= good
    print(f"{'PASS' if good else 'FAIL'}  track id changes while carrying -> the item stays followed: "
          f"{sorted(set(got) - {'left'})}, held by #{None if trail is None else trail.person.tid}")

    # the action model saw a pick, missed the put-down, then saw the same hand
    # pick again: the first item ends where the hand was before the second pick
    # instead of following the hand on
    class Scripted:
        def __init__(self, evs):
            self.evs = list(evs)

        def update(self, t, img, people):
            due = [e for e in self.evs if e["t"] + 1.0 <= t]   # the model answers ~1 s late
            self.evs = [e for e in self.evs if e not in due]
            return due

    def act(kind, t, point):
        return {"kind": kind, "tid": 1, "side": "right", "t": t, "point": point, "score": 0.5, "label": kind}

    tracker = cart.CartTracker(anywhere=True, actions=Scripted([act("pick", 1.0, (60, 205)),
                                                                act("pick", 6.0, (230, 205))]))
    walk = [person(wrist_r=(55 + 1.5 * i, 200), elbow_r=(58 + 1.5 * i, 150)) for i in range(120)]
    events, t = [], 0.0
    for kp in [stand] * 15 + walk + [walk[-1]] * 45:
        seen = kp[kp[:, 2] > 0, 0]
        events += tracker.update(t, frame(False), [(1, kp, (min(seen.min(), 60), 40, max(150, seen.max()), 290))], SHELF)
        t += 1 / FPS
    first = next((tr for tr in tracker.follow.trails if tr.item.id == 1), None)
    second = next((tr for tr in tracker.follow.trails if tr.item.id == 2), None)
    inferred = [e for e in events if e["type"] == "placed" and e.get("inferred")]
    good = (first is not None and first.state == "placed" and bool(inferred)
            and max(p[0] for p in first.path[:-1]) <= 5.5 + 1e-6 and first.end[0] < 180   # the hand was at x ~190 by then
            and second is not None and second.state == "held")
    ok &= good
    print(f"{'PASS' if good else 'FAIL'}  action model: same hand picks again, no put-down seen -> the first item "
          f"ends before the second pick: {sorted(set(kinds(events)) - {'left'})}, first "
          f"{None if first is None else first.state} at x {None if first is None or first.end is None else round(first.end[0])} "
          f"(way up to {None if first is None or len(first.path) < 2 else round(first.path[-2][0], 2)} s), second "
          f"{None if second is None else second.state}")

    # one body seen as two tracks (two ids, two boxes): one pick, not two
    import cart_action

    class Fake:
        now = 0.0

        def scores(self, clips):
            s = 0.6 if 2.0 <= Fake.now <= 2.6 else 0.05
            return [(s, 0.0, "Picking [something] up")] * len(clips)

    watch = cart_action.ActionWatch(Fake())
    img = np.zeros((H, W, 3), np.uint8)
    kp2 = stand.copy()
    kp2[:, 0] += 6                                   # the twin box: a few px off
    picks = []
    for k in range(int(5 * FPS)):
        Fake.now = k / FPS
        out = watch.update(Fake.now, img, [(1, stand, (60, 40, 150, 290)), (7, kp2, (66, 40, 156, 290))])
        picks += [e for e in out if e["kind"] == "pick"]
    good = len(picks) == 1
    ok &= good
    print(f"{'PASS' if good else 'FAIL'}  action model: one body tracked twice -> one pick: "
          f"{[(e['tid'], e['side'], e['t']) for e in picks]}")

    # the hand model (Hands23) sees an object held from 1 s to 4 s, moving right
    # (and losing it for half a second in between: a flicker, the same hold),
    # then the hand empty: one item, its way the object's places, put down
    # where the object was last held
    import cart_hands

    class FakeFeed:
        def __init__(self):
            self.due = []

        def submit(self, t, img, scale=1.0, offset=(0, 0)):   # answers in the caller's coordinates
            if 1.0 <= t <= 4.0 and not 2.2 <= t <= 2.7:
                x = 160 + 20 * (t - 1.0)
                h = cart_hands.Hand((x - 15, 190, x + 15, 220), "right", 0.9, "object",
                                    (x - 10, 180, x + 10, 200), 0.8, "neither held", True)
            else:
                h = cart_hands.Hand((150, 190, 180, 220), "right", 0.9, "none")
            self.due.append((t, [h]))

        def take(self):
            out, self.due = self.due, []
            return out

    tracker = cart.CartTracker(anywhere=True, actions=Scripted([]), hands=FakeFeed())
    # the hand reaches out (0.3-0.9 s), then carries the object right, then rests
    def holder(t):
        x = 100 + 100 * min(max(t - 0.3, 0.0), 0.6) + 20 * min(max(t - 1.0, 0.0), 3.0)
        return person(wrist_r=(x, 200), elbow_r=(x - 40, 170))
    events, t = [], 0.0
    for _ in range(int(8 * FPS)):
        events += tracker.update(t, frame(False), [(1, holder(t), (60, 40, 230, 290))], SHELF)
        t += 1 / FPS
    trails = tracker.follow.trails
    tr = trails[0] if trails else None
    good = (len(trails) == 1 and tr.state == "placed" and kinds(events).count("pick") == 1
            and abs(tr.end[0] - 220) <= 12 and abs(tr.path[0][1] - 160) <= 12 and len(tr.path) >= 4)
    ok &= good
    print(f"{'PASS' if good else 'FAIL'}  hand model: held 1-4 s with a flicker, moving right -> one item, "
          f"taken at x {None if tr is None else round(tr.path[0][1])}, put at x "
          f"{None if tr is None or tr.end is None else round(tr.end[0])} (object last at 220): "
          f"{sorted(set(kinds(events)) - {'left'})}, {len(trails)} item(s)")

    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
