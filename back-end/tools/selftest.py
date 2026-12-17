"""
selftest.py — synthetic scenes through the whole item tracker, no GPU, no video.

    python tools/selftest.py      (from back-end/)

A drawn room with a red item, a stick person whose keypoints we set, 15 fps.
The hand model (Hands23) and the item models are stand-ins that report what
the scene script says:
  the hand model sees the pick, then the item is carried and put down (no
  model sees the put-down)                 -> placed where it lies (the hand stood
                                              still, left, the spot changed)
  the same with an item box (a stand-in for item_models)
                                           -> placed by the box: still, hand gone, static foreground
  the box tracker slides onto the hand     -> still placed where the item lies
  the track id changes while carrying      -> the item stays followed (handover)
  pick, walk out of the picture            -> carried out
  put down, the hand stays beside it       -> placed after 8 s still, hand or not
  ... the person lost while it lay still   -> placed, not carried out
  the hand model sees an object held with a flicker -> one item, its way the object's places
  seen in hand, then hidden, carried out      -> its way ends where it was last seen
  ... and brought back into the picture       -> the same way goes on
Across cameras (tracking/identity, made-up ReID looks):
  a person seen by camera A, then by camera B  -> one id; someone else -> another id
  a look-alike while the person is in the picture -> not them
  an item picked (and seen) in A, its holder in B -> followed in B too, same id; put down in B ->
                                                 ended in A too
  one pick seen by two cameras under two ids  -> one person, one item
  someone new in a camera, holding something, while an item is on its way
                                              -> that person, that item
  one item in hand in each of two cameras, held at once -> one item, one person
  a pick while two items are in hand elsewhere -> not merged
  a half-seen person as close to two look-alikes -> the one in another camera now
  two items in hand in each of two cameras    -> matched by their colours
  saved and read back (a restart)             -> the same ids, item ids go on
Notifications (nvr/notify, a stand-in Telegram): after hours, carried out, the review buttons
A sensor device over HTTP (nvr/sensor_http): found by a UDP ask, readings with the token taken, a wrong token
  refused; a temperature / humidity alarm (high or low) after 2 readings in a row, cleared with a margin
Climate on Telegram: too high, back within limits (and for how long not), a device offline, the digest
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
from tracking import follow, identity, item_tracker  # noqa: E402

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


class SeesPick:
    """Stands in for hand_model.HandsFeed: the hand model sees the object in
    the right hand at `at` from t0 to t1 (the reach), then no hand at all
    (the body hides it: nothing said, the item is still held)."""

    def __init__(self, t0=1.0, t1=1.6, at=(22, 50)):
        self.t0, self.t1, self.at, self.due = t0, t1, at, []

    def submit(self, t, img, scale=1.0, offset=(0, 0)):
        from tracking import hand_model
        hands = []
        if self.t0 <= t <= self.t1:
            x, y = self.at
            hands = [hand_model.Hand((x - 12, y - 12, x + 12, y + 12), "right", 0.9, "object",
                                     (x - 10, y - 10, x + 10, y + 10), 0.8, "neither held", True)]
        self.due.append((t, hands))

    def take(self):
        out, self.due = self.due, []
        return out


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
    from tracking import follow, hand_model

    ok = True
    stand, reach = person(), person(**REACH)
    hand_r = (55, 213)                       # where the right hand holds the item
    put = person(wrist_r=(230, 200), elbow_r=(175, 175))
    lie = (249, 209)                         # the put-down hand's tip, where the item stays
    carry_and_put = [(15, stand, frame()), (15, reach, frame()), (30, stand, frame(False, hand_r)),
                     (15, put, frame(False, lie)), (45, stand, frame(False, None, lie))]

    # the hand model sees the pick; nothing sees the put-down: the hand's own rule finds it
    tracker = item_tracker.ItemTracker(hands=SeesPick())
    events = run(carry_and_put, tracker)
    tr = tracker.follow.trails[0] if tracker.follow.trails else None
    good = (kinds(events).count("pick") == 1 and tr is not None and tr.state == "placed"
            and np.hypot(tr.end[0] - lie[0], tr.end[1] - lie[1] + 2) < 12 and len(tr.path) >= 3)
    ok = check(ok, good, f"pick, carry, put down (no put-down seen) -> placed where it lies: "
                         f"{sorted(set(kinds(events)))}, ends at "
                         f"{None if tr is None or tr.end is None else tuple(round(v) for v in tr.end)} (item at {lie}), "
                         f"{0 if tr is None else len(tr.path)} path points")

    # (follow.Params.touch, off on the server) a touch, not a pick: the hand model sees the
    # item in the hand a moment, the hand goes back, the item never left its place -> no item
    tracker = item_tracker.ItemTracker(follow_params=follow.Params(touch=True), hands=SeesPick())
    events = run([(15, stand, frame()), (15, reach, frame()), (40, stand, frame())], tracker)
    good = kinds(events).count("pick") == 1 and "touched" in kinds(events) and not tracker.follow.trails
    ok = check(ok, good, f"touched, the hand went back, the item still in its place -> no item: "
                         f"{sorted(set(kinds(events)))}, {len(tracker.follow.trails)} way(s) left")

    # ... but an item taken: a pick, also when the hand model first sees it already lifted
    # (its box mostly above where it lay) and it was put down only 3 s before (23/11: a
    # phone moved to the table was judged a touch, no clip)
    tracker = item_tracker.ItemTracker(follow_params=follow.Params(touch=True), vision=RedVision(),
                                       hands=SeesPick(t0=6.0, t1=6.6, at=(22, 31)))
    events = run([(45, stand, frame(False)), (45, stand, frame()), (15, reach, frame()),
                  (30, stand, frame(False, hand_r)), (30, put, frame(False, lie))], tracker)
    good = "touched" not in kinds(events) and kinds(events).count("pick") == 1 and tracker.follow.trails
    ok = check(ok, good, f"an item put down 3 s before, then taken -> a pick, not a touch: "
                         f"{sorted(set(kinds(events)))}")

    # the same with an item box: the path is the box, the put-down is seen on it
    tracker = item_tracker.ItemTracker(vision=RedVision(), hands=SeesPick())
    events = run(carry_and_put, tracker)
    tr = tracker.follow.trails[0] if tracker.follow.trails else None
    good = (tr is not None and tr.state == "placed" and tr.box is not None
            and np.hypot(tr.end[0] - lie[0], tr.end[1] - lie[1] - 2) < 8)
    ok = check(ok, good, f"... with an item box -> placed by the box: {sorted(set(kinds(events)))}, ends at "
                         f"{None if tr is None or tr.end is None else tuple(round(v) for v in tr.end)}, "
                         f"box {None if tr is None else tr.box}")

    # the box tracker slides off the item onto the hand that lets it go: the
    # box then moves with the hand and never rests, so the hand's own rule
    # (still, then away, the spot changed) must still see the put-down
    vision = HandVision()
    tracker = item_tracker.ItemTracker(vision=vision, hands=SeesPick())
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
    tracker = item_tracker.ItemTracker(hands=SeesPick())
    tracker._rejoin = lambda *a, **k: None          # as when the clothes check fails
    pre = [(15, stand, frame()), (15, reach, frame()), (30, stand, frame(False, hand_r))]
    events, t = [], 0.0
    for tid, (n, kp, img) in [(1, s_) for s_ in pre] + [(2, (60, stand, frame(False, hand_r)))]:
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
    tracker = item_tracker.ItemTracker(hands=SeesPick())
    events = run(pre + [(20, stand, frame(False, hand_r))], tracker, leave_s=26.0)
    # gone ~3 s after the last sight (lost) + 20 s of their spot still (hidden_quiet_s)
    tr = tracker.follow.trails[0] if tracker.follow.trails else None
    good = "carried_out" in kinds(events) and tr is not None and tr.state == "gone"
    ok = check(ok, good, f"pick, walk out of the picture -> carried out: {sorted(set(kinds(events)))}")

    # pick, then the pose model loses them where they are (sitting behind a high
    # chair back: 0.11 on 2026-11-19) while they keep moving there: not carried out
    tracker = item_tracker.ItemTracker(hands=SeesPick())
    events, t = [], 0.0
    for n, kp, img in pre + [(20, stand, frame(False, hand_r))]:
        for _ in range(n):
            events += tracker.update(t, img, [(1, kp, box_of(kp))])
            t += 1 / FPS
    for k in range(int(40 * FPS)):              # unseen, but their body moves where they were
        img = frame(False)
        dx = 8 if (k // 4) % 2 else -8          # rocking a little, as someone working at a desk
        img[95:205] = np.roll(img[95:205], dx, axis=1)
        events += tracker.update(t, img, [])
        t += 1 / FPS
    tr = tracker.follow.trails[0] if tracker.follow.trails else None
    good = "carried_out" not in kinds(events) and tr is not None and tr.state == "held"
    ok = check(ok, good, f"pick, then unseen for 40 s where they kept moving -> still held, not carried out: "
                         f"{sorted(set(kinds(events)))}, {None if tr is None else tr.state}")

    # put down on the desk, the hand stays beside it (sitting at the desk), then
    # the detector loses the person (behind the chair). 2026-11-19 the item lay
    # there 2 min, still "held"; the person lost, it ended "carried out" and the
    # notification said so with the item in the picture.
    # hand ~45 px from the item: not "away" (0.6 torso), not over it either
    beside = person(wrist_r=(205, 200), elbow_r=(170, 175))
    lying_from = (sum(n for n, _, _ in pre) + 15) / FPS          # after the put-down frames
    cases = (
        # 1. the hand stays: lying still that long is put down, hand or not
        (60, None, lambda tr: tr.t_end - lying_from < 12, "still 8 s with the hand beside -> placed then"),
        # 2. lost before that, the slow background already took the item in (here at
        #    once: long_alpha as fast as the short one, as after 2 min): the box lay
        #    still when they vanished, so it stayed
        (3, follow.Params(long_alpha=0.15), lambda tr: True, "person lost while it lay still -> placed"),
    )
    for stay_s, params, in_time, rule in cases:
        tracker = item_tracker.ItemTracker(follow_params=params, vision=RedVision(), hands=SeesPick())
        script = pre + [(15, put, frame(False, lie)), (int(stay_s * FPS), beside, frame(False, None, lie)),
                        (int(12 * FPS), None, frame(False, None, lie))]    # no one seen, the item still there
        events, t = [], 0.0
        for n, kp, img in script:
            for _ in range(n):
                events += tracker.update(t, img, [] if kp is None else [(1, kp, box_of(kp))])
                t += 1 / FPS
        tr = tracker.follow.trails[0] if tracker.follow.trails else None
        good = ("carried_out" not in kinds(events) and tr is not None and tr.state == "placed"
                and np.hypot(tr.end[0] - lie[0], tr.end[1] - lie[1] - 2) < 10 and in_time(tr))
        ok = check(ok, good, f"put down, hand beside it: {rule}: {sorted(set(kinds(events)))}, "
                             f"{None if tr is None else tr.state} "
                             f"{'' if tr is None or tr.t_end is None else f'{tr.t_end - lying_from:.1f} s after it lay'} at "
                             f"{None if tr is None or tr.end is None else tuple(round(v) for v in tr.end)}")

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

    tracker = item_tracker.ItemTracker(hands=FakeFeed())
    tracker.follow.p.move_min = 0.0          # a 60 px way, under a torso: still an item (not what this tests)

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

    # the hand model sees the object 1-2.5 s (x 160 -> 190), then nothing (the body hides it); the
    # person walks on to x ~350 and out of the picture -> carried out, its way ending where it was
    # last seen (~190), not where the hand walked off
    class HiddenFeed(FakeFeed):
        def submit(self, t, img, scale=1.0, offset=(0, 0)):
            hands = []
            if 1.0 <= t <= 2.5:
                x = 160 + 20 * (t - 1.0)
                hands = [hand_model.Hand((x - 15, 190, x + 15, 220), "right", 0.9, "object",
                                         (x - 10, 180, x + 10, 200), 0.8, "neither held", True)]
            self.due.append((t, hands))

    tracker = item_tracker.ItemTracker(hands=HiddenFeed())

    def walker(t):
        x = 160 + 20 * min(max(t - 1.0, 0.0), 1.5) + 60 * max(t - 2.5, 0.0)
        return person(wrist_r=(x, 200), elbow_r=(x - 40, 170))
    events, t = [], 0.0
    while t < 5.0:
        kp = walker(t)
        events += tracker.update(t, frame(False), [(1, kp, (kp[6, 0] - 40, 40, kp[6, 0] + 60, 290))])
        t += 1 / FPS
    for _ in range(int(26 * FPS)):           # out of the picture (lost, then their spot still 20 s)
        events += tracker.update(t, frame(False), [])
        t += 1 / FPS
    tr = tracker.follow.trails[0] if tracker.follow.trails else None
    good = (tr is not None and tr.state == "gone" and abs(tr.end[0] - 190) <= 15
            and max(q[1] for q in tr.path) <= 205)
    ok = check(ok, good, f"seen in hand until x 190, then hidden; walked on to x ~350 and out -> carried out, "
                         f"its way ending at x {None if tr is None or tr.end is None else round(tr.end[0])} "
                         f"(state {None if tr is None else tr.state}, farthest point "
                         f"{None if tr is None else round(max(q[1] for q in tr.path))})")
    # ... and back in the picture with it (the registry hands it back): the same way goes on
    start = tr.path[0][1:] if tr is not None else None
    back = []
    for _ in range(3):
        kp = person(wrist_r=(120, 200), elbow_r=(80, 170))
        back += tracker.update(t, frame(False), [(2, kp, (60, 40, 200, 290))])
        t += 1 / FPS
    back += tracker.carry_in(t, 2, tr.item.id if tr is not None else 0, None)
    trails = tracker.follow.trails
    good = (tr is not None and len(trails) == 1 and trails[0] is tr and tr.active and tr.path[0][1:] == start
            and kinds(back) == ["carried_in"])
    ok = check(ok, good, f"carried out, then back in with it -> the same way goes on ({len(trails)} way(s), "
                         f"taken from x {None if start is None else round(start[0])} still, "
                         f"{'held' if tr is not None and tr.active else 'ended'})")
    ok = back_by_whom(ok)
    ok = repick(ok)
    ok = across_cameras(ok)
    ok = picked_apart_held_at_once(ok)
    ok = spots_across_cameras(ok)
    ok = stale_and_place(ok)
    ok = unseen_not_followed(ok)
    ok = one_id_one_body(ok)
    ok = pose_duplicates(ok)
    ok = crowded_lab(ok)
    ok = picks_again(ok)
    ok = box_by_the_hand(ok)
    ok = object_in_hand(ok)
    ok = object_switch(ok)
    ok = two_hands_two_things(ok)
    ok = other_hand_takes(ok)
    ok = let_go_hand_on(ok)
    ok = repick_right_there(ok)
    ok = repick_after_unseen_put(ok)
    ok = one_odd_look(ok)
    ok = spot_off_picture(ok)
    ok = camera_moved(ok)
    ok = item_named(ok)
    ok = lies_where_put(ok)
    ok = put_back_in_place(ok)
    ok = own_body_not_item(ok)
    ok = late_pick_off_own_body(ok)
    ok = moved_close_to_camera(ok)
    ok = still_picker_gets_id(ok)
    ok = box_stuck_on_background(ok)
    ok = put_down_before_leaving(ok)
    ok = settles_after_let_go(ok)
    ok = rolls_out_of_hand(ok)
    ok = let_go_too_soon(ok)
    ok = held_twice_by_one(ok)
    ok = falls_out_of_hand(ok)
    ok = late_look_catches_up(ok)
    ok = huge_object_box_ignored(ok)
    ok = hand_moving_in_place(ok)
    ok = path_drawn_in_steps(ok)
    ok = lying_item_taken_again(ok)
    ok = camera_tone(ok)
    ok = notifications(ok)
    ok = sensor_device(ok)
    ok = climate_notifications(ok)
    ok = one_body_two_boxes(ok)
    ok = item_colours(ok)
    ok = clip_cleanup(ok)
    ok = faces_blurred(ok)
    ok = clip_blurred_for_telegram(ok)
    ok = clip_access_log(ok)
    raise SystemExit(0 if ok else 1)


def repick(ok):
    """2026-11-25: a bottle let go and taken again a moment later at the same
    spot became two items. Held 1-3 s, put down (the hand empty), taken again
    0.3 s after the put-down at the same place: one item, its way goes on."""
    from tracking import hand_model

    class Feed:
        again = None                         # when the object is in the hand again

        def __init__(self):
            self.due = []

        def submit(self, t, img, scale=1.0, offset=(0, 0)):
            held = 1.0 <= t <= 3.0 or (self.again is not None and self.again <= t <= self.again + 2.0)
            if held:
                h = hand_model.Hand((155, 190, 185, 220), "right", 0.9, "object",
                                    (160, 180, 180, 200), 0.8, "neither held", True)
            else:
                h = hand_model.Hand((150, 190, 180, 220), "right", 0.9, "none")
            self.due.append((t, [h]))

        def take(self):
            out, self.due = self.due, []
            return out
    feed = Feed()
    tracker = item_tracker.ItemTracker(hands=feed)
    tracker.follow.p.move_min = 0.0             # held in place here: still an item (not what this tests)
    kp = person(wrist_r=(170, 200), elbow_r=(130, 170))
    events, t = [], 0.0
    while t < 14.0:
        new = tracker.update(t, frame(False), [(1, kp, (60, 40, 230, 290))])
        if feed.again is None and "placed" in kinds(new):
            feed.again = t + 0.3
        events += new
        t += 1 / FPS
    trails = tracker.follow.trails
    good = (feed.again is not None and len(trails) == 1 and kinds(events).count("pick") == 1
            and kinds(events).count("repick") == 1 and trails[0].state == "placed")
    return check(ok, good, f"put down, taken again 0.3 s later at the same spot -> one item, its way goes on: "
                           f"{kinds(events)}, {len(trails)} item(s)")


def unseen_not_followed(ok):
    """2026-12-06 10:38, Camera 1, item 113: seen held 2 s, then minutes of the hand and
    VitTrack alone, the way over a drawer, a power strip, a seated man's back. Not seen by
    the hand model for follow.unseen_s: no longer followed, its way back where it was last
    seen, still held; seen again: followed again."""
    from tracking import hand_model

    class Feed:
        def __init__(self):
            self.due = []

        def submit(self, t, img, scale=1.0, offset=(0, 0)):
            hands = []
            if 1.0 <= t <= 2.5 or 30.0 <= t <= 31.5:
                x = 160 + 20 * (t - 1.0) if t <= 2.5 else 300.0
                hands = [hand_model.Hand((x - 15, 190, x + 15, 220), "right", 0.9, "object",
                                         (x - 10, 180, x + 10, 200), 0.8, "neither held", True)]
            self.due.append((t, hands))       # between: no hand of theirs seen (the body hides it)

        def take(self):
            out, self.due = self.due, []
            return out

    tracker = item_tracker.ItemTracker(hands=Feed())
    tracker.follow.p.move_min = 0.0

    def hand_x(t):
        if t <= 2.5:
            return 160 + 20 * max(t - 1.0, 0.0)
        if t < 29.5:
            return 190 + 100 * abs(np.sin(0.3 * (t - 2.5)))   # the hand wanders about, the object unseen
        return 300.0

    def step(t):
        x = hand_x(t)
        kp = person(wrist_r=(x, 200), elbow_r=(x - 40, 170))
        return tracker.update(t, frame(False), [(1, kp, (x - 100, 40, x + 60, 290))])

    t, mid = 0.0, None
    while t < 32.0:
        step(t)
        if mid is None and t >= 28.0:
            tr = tracker.follow.trails[0] if tracker.follow.trails else None
            mid = (tr is not None and tr.active and tr.frozen, round(max(q[1] for q in tr.path)) if tr else None)
        t += 1 / FPS
    tr = tracker.follow.trails[0] if tracker.follow.trails else None
    good = (mid is not None and mid[0] and mid[1] is not None and mid[1] <= 205
            and tr is not None and tr.active and not tr.frozen and abs(tr.path[-1][1] - 300) <= 25)
    ok = check(ok, good, f"seen held 1-2.5 s, then 27 s unseen while the hand wanders -> at 28 s "
                         f"{'not followed' if mid and mid[0] else 'still followed'}, way back to x <= "
                         f"{None if mid is None else mid[1]}; seen again at x 300 -> followed again "
                         f"(way ends at x {None if tr is None else round(tr.path[-1][1])})")

    # 2026-12-06 11:00-11:03, Camera 1: a man on the phone, each new look of it (a new hold)
    # a new item while the last one, unseen, was no longer followed: a pick by the holder of
    # an unseen item, of its size, is that item; of another size, another thing
    tracker = item_tracker.ItemTracker(hands=Feed())
    tracker.follow.p.move_min = 0.0
    t = 0.0
    while t < 25.0:
        step(t)
        t += 1 / FPS
    person_ = next(iter(tracker.people.values()), None)
    tr = tracker.follow.trails[0] if tracker.follow.trails else None
    frozen = tr is not None and tr.frozen

    def pick(box):
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        return tracker._hold_event(t, {"kind": "pick", "key": id(person_), "hold": 99, "side": "right",
                                       "t": t, "point": (cx, cy), "box": box})
    same = pick((290, 180, 310, 200)) if person_ is not None else None
    n_same = len(tracker.follow.trails)
    other = pick((200, 100, 300, 260)) if person_ is not None else None   # 40 times the area
    n_other = len(tracker.follow.trails)
    good = frozen and same == [] and n_same == 1 and kinds(other or []) == ["pick"] and n_other == 2
    ok = check(ok, good, f"held, unseen 22 s (not followed), then a pick by the holder of its size -> "
                         f"{'that item' if same == [] and n_same == 1 else f'{n_same} items'}; "
                         f"of 40x its area -> {'a new item' if n_other == 2 else f'{n_other} items'}")

    # 2026-12-14 15:12, Camera 1: the holder of an item no longer followed left; someone
    # else, seen, worked where they had sat, so their last box kept moving (hidden_motion)
    # and the item stayed held there 3 min (hidden_max_s). That motion is not theirs: it ends
    class Quiet(Feed):
        def submit(self, t, img, scale=1.0, offset=(0, 0)):
            self.due.append((t, []) if t > 25.0 else (t, None))
            if self.due[-1][1] is None:
                self.due.pop()
                super().submit(t, img, scale, offset)

    tracker = item_tracker.ItemTracker(hands=Quiet())
    tracker.follow.p.move_min = 0.0
    other = person(wrist_r=(110, 260), elbow_r=(100, 220))      # beside them all along, tracked
    beside = (60, 60, 260, 290)
    t = 0.0
    while t < 25.0:
        x = hand_x(t)
        kp = person(wrist_r=(x, 200), elbow_r=(x - 40, 170))
        tracker.update(t, frame(False), [(1, kp, (x - 100, 40, x + 60, 290)), (2, other, beside)])
        t += 1 / FPS
    tr = tracker.follow.trails[0] if tracker.follow.trails else None
    frozen = tr is not None and tr.frozen and tr.person.tid == 1
    events, ended_at = [], None
    for k in range(int(30 * FPS)):              # they are gone; the one beside works there, moving
        img = frame(False)
        img[95:205] = np.roll(img[95:205], 8 if (k // 4) % 2 else -8, axis=1)
        events += tracker.update(t, img, [(2, other, beside)])
        if ended_at is None and tr is not None and not tr.active:
            ended_at = t - 25.0
        t += 1 / FPS
    good = frozen and ended_at is not None and ended_at < 28.0     # lost ~3 s + hidden_quiet_s, not hidden_max_s
    return check(ok, good, f"not followed, its holder gone, someone else seen moving at their seat -> ended after "
                           f"{'never' if ended_at is None else f'{ended_at:.1f} s'} "
                           f"({sorted(set(kinds(events)))}, {None if tr is None else tr.state})")


def stale_and_place(ok):
    """2026-11-25, Camera 3 + Camera 4: (1) an item only the hand had followed
    for minutes in one camera kept a real item in hand in both cameras from
    being paired; (2) a person at a picture's edge, their track broken, got a
    new id (a body cut by the edge gives no look)."""
    rng = np.random.default_rng(11)
    bases = [b / np.linalg.norm(b) for b in rng.normal(0, 1, (2, 512))]

    def look(base):
        v = base + rng.normal(0, 0.03, base.shape)
        return v / np.linalg.norm(v)
    left, right = (0, 0, 50, 150), (300, 0, 350, 150)
    ids, t = identity.Registry(), 0.0
    for _ in range(4):
        ids.update("X", t, {1: left}, {1: look(bases[0])})
        ids.update("Y", t, {5: left, 6: right}, {5: look(bases[0]), 6: look(bases[1])})
        t += 0.5
    ghost = ids.new_item_id()                # someone else's pick in Y, then only their hand for 25 s
    ids.picked("Y", "Cam Y", ghost, 6, t)
    ids.holding("Y", t, {ghost: 6}, seen={ghost})
    for _ in range(50):
        ids.update("X", t, {1: left}, {})
        ids.update("Y", t, {5: left}, {})
        ids.holding("Y", t, {ghost: 6}, seen={ghost}, seen_now=set())
        t += 0.5
    a, b = ids.new_item_id(), ids.new_item_id()
    ids.picked("X", "Cam X", a, 1, t)        # one bottle: picked in X, seen picked in Y 4 s later
    ids.picked("Y", "Cam Y", b, 5, t + 4.0)
    t += 4.0
    for _ in range(6):
        ids.update("X", t, {1: left}, {})
        ids.update("Y", t, {5: left}, {})
        ids.holding("X", t, {a: 1}, seen={a})
        ids.holding("Y", t, {ghost: 6, b: 5}, seen={ghost, b}, seen_now={b})
        t += 0.5
    ren = ids.renamed("Y")
    ok = check(ok, ren == {b: a}, f"a bottle in hand in X and in Y while Y's hand-only guess is 25 s stale -> "
                                  f"one item {ren} (the guess is not counted)")

    # a track breaks at the picture's edge; the new one starts where they were, no look at all
    z, t = identity.Registry(), 0.0
    for _ in range(4):
        got = z.update("Z", t, {1: left}, {1: look(bases[0])})
        t += 0.5
    first = got[1]
    t += 0.5                                 # lost for half a second
    for k in range(6):                       # moving a little: a person, not a chair
        box = (left[0] + 10 * k, left[1], left[2] + 10 * k, left[3])
        got = z.update("Z", t, {2: box}, {})
        t += 0.25
    later = None
    t += 6.0                                 # someone at the same place 6 s later: not them by place alone
    for k in range(int(3 * z.p.wait_s / 0.25) + 4):
        box = (left[0] + 10 * (k % 4), left[1], left[2] + 10 * (k % 4), left[3])
        later = z.update("Z", t, {3: box}, {})
        t += 0.25
    good = got[2] == first and later[3] not in (None, first)
    return check(ok, good, f"a track broken at the edge, a new one where #{first} was 0.5 s before, no look -> "
                           f"#{got[2]}; someone there 6 s later -> #{later[3]}")


def crowded_lab(ok):
    """2026-11-25 15:14-15:20 log (--debug-identity), a crowded lab:
    (1) a look tying ten people gave a stranger the id of the one in the other camera;
    (2) one id, two bodies: the body that had the id first kept it over one that looked
        just like it (0.23 vs 0.01), again and again;
    (3) a neighbour's pick next to an item someone holds became that item."""
    from tracking import hand_model
    rng = np.random.default_rng(31)
    c = rng.normal(0, 1, 512)
    c /= np.linalg.norm(c)

    def near(base, k):                       # a look about k away (1 - cosine) from base
        r = rng.normal(0, 1, 512)
        r -= (r @ base) * base
        r /= np.linalg.norm(r)
        a = 1.0 - k
        return a * base + np.sqrt(1 - a * a) * r
    people = [near(c, 0.06) for _ in range(5)]   # five people dressed alike (~0.12 apart)
    ids, t = identity.Registry(), 0.0
    def moving(x0, n):                       # a person's box, moving a little (not a chair)
        return (x0 + 10 * min(n, 1), 0, x0 + 50 + 10 * min(n, 1), 150)
    for n in range(6):
        got = ids.update("A", t, {i + 1: moving(60 * i, n) for i in range(5)},
                         {i + 1: near(people[i], 0.01) for i in range(5)})
        t += 0.5
    t += 3.0                                 # they left A; the third is in B now
    for n in range(6):
        ids.update("B", t, {9: moving(0, n)}, {9: near(people[2], 0.01)})
        t += 0.5
    third = ids.gid("B", 9)
    for n in range(int(ids.p.wait_s / 0.5) + 3):  # a stranger in C, looking like all five alike
        ids.update("B", t, {9: moving(0, 6)}, {})
        new = ids.update("C", t, {20: moving(0, n)}, {20: near(c, 0.01)})
        t += 0.5
    ok = check(ok, third == got[3] and new[20] not in (None, third),
               f"a look as close to five people as to each other, the third of them in another camera now -> "
               f"not them: #{new[20]} (the third is #{third})")

    # one id on two bodies: the one that looks like the person keeps it, not the one that had it first
    k, t = identity.Registry(), 0.0
    a, b = near(c, 0.3), near(c, 0.3)
    for n in range(6):
        got = k.update("K", t, {1: moving(0, n), 2: moving(300, n)}, {1: near(a, 0.01), 2: near(b, 0.01)})
        t += 0.5
    pa = got[1]
    k.tracks[("K", 2)].gid, k.tracks[("K", 2)].assigned = pa, 0.0     # a weak rule gave track 2 #pa first
    got = k.update("K", t, {1: moving(0, 6), 2: moving(300, 6)}, {1: near(a, 0.01), 2: near(b, 0.01)})
    ok = check(ok, got[1] == pa and got[2] != pa,
               f"two bodies under #{pa}, the earlier one unlike it -> the one that looks like #{pa} keeps it: {got}")

    # neighbours at desks side by side: B picks up their own thing next to what A holds
    class Feed:
        def __init__(self):
            self.due = []

        def submit(self, t, img, scale=1.0, offset=(0, 0)):
            hands = [hand_model.Hand((88, 188, 112, 212), "right", 0.9, "object", (90, 190, 110, 210),
                                     0.8, "neither held", True)] if t >= 1.0 else []
            if t >= 2.0:
                hands.append(hand_model.Hand((113, 188, 137, 212), "left", 0.9, "object", (115, 190, 135, 210),
                                             0.8, "neither held", True))
            self.due.append((t, hands))

        def take(self):
            out, self.due = self.due, []
            return out
    tracker = item_tracker.ItemTracker(hands=Feed())
    pa_kp = person(wrist_r=(100, 200), elbow_r=(70, 160), wrist_l=(60, 200), elbow_l=(55, 160))
    pb_kp = person(wrist_r=(190, 200), elbow_r=(185, 160), wrist_l=(125, 200), elbow_l=(150, 160))
    pb_kp[:, 0] += 0                         # B sits to the right of A
    events, t = [], 0.0
    for _ in range(int(5 * FPS)):
        events += tracker.update(t, frame(False), [(1, pa_kp, (20, 40, 115, 290)), (2, pb_kp, (110, 40, 215, 290))])
        t += 1 / FPS
    picks = [e for e in events if e["type"] == "pick"]
    owners = sorted({tr.person.tid for tr in tracker.follow.trails if tr.active})
    return check(ok, len(picks) == 2 and owners == [1, 2],
                 f"neighbours side by side, B picks up their own thing next to A's -> two items "
                 f"({len(picks)} picks, held by {owners}, events {sorted(set(kinds(events)))})")


def lies_where_put(ok):
    """2026-11-27 01:18:45: the hand model last saw a pen in the hand in the
    air, the hand laid it on the desk 0.9 s later, VitTrack lost the thin pen:
    the dot stayed where the pen had been (wall and desk there, no name). The
    new patch by the hand's way after that look is where it lies; not when the
    end box is on something new, the patch is away from the way, or another
    item put down there owns it."""
    from concurrent.futures import Future
    from types import SimpleNamespace

    def setup(patch_box, end_box, way, other_box=None, frames=40):
        f = follow.Follower()
        bg = np.full((300, 400, 3), 100.0, np.float32)
        free = np.zeros((300, 400), np.uint8)
        for _ in range(3):
            f.scene(bg, free)
        cur = bg.copy()
        x0, y0, x1, y1 = patch_box
        cur[y0:y1, x0:x1] += 60.0                  # the pen lying there now (~2 s: still in the fast background)
        for _ in range(frames):
            f.scene(cur, free)
        tr = follow.Trail(item=SimpleNamespace(id=7, look=None), person=SimpleNamespace(tid=1))
        tr.state, tr.torso, tr.box = "placed", 100.0, end_box
        tr.held = (1.0, (end_box[0] + end_box[2]) / 2, (end_box[1] + end_box[3]) / 2, end_box)
        tr.path = list(way)
        tr.end = tr.path[-1][1:]
        f.trails.append(tr)
        if other_box is not None:
            o = follow.Trail(item=SimpleNamespace(id=6, look=None), person=SimpleNamespace(tid=1))
            o.state, o.box = "placed", other_box
            f.trails.append(o)
        return f, tr

    pen, air = (250, 200, 290, 208), (150, 150, 190, 180)
    way = [(1.0, 170.0, 165.0), (1.5, 230.0, 190.0), (1.8, 268.0, 203.0), (2.5, 330.0, 240.0)]
    f, tr = setup(pen, air, way)
    got = f._lies_at(tr, air)
    found = got is not None and abs(got[0] - 250) <= 3 and abs(got[2] - 290) <= 3 and abs(got[1] - 200) <= 3

    class Namer:
        def submit(self, crop):
            fut = Future()
            fut.set_result(("bút", "pen", 0.9))
            return fut
    f.namer, tr.name_due = Namer(), 0.0
    f._name_items(1.0, np.zeros((300, 400, 3), np.uint8), None)
    moved = tr.end is not None and abs(tr.end[0] - 270) <= 3 and abs(tr.end[1] - 204) <= 3
    f._name_items(1.1, np.zeros((300, 400, 3), np.uint8), None)
    named = tr.name == "bút"

    f2, tr2 = setup(pen, (248, 198, 292, 210), way)            # the end box on the pen: keep it
    on_it = f2._lies_at(tr2, tr2.box) is None
    far_way = [(1.0, 170.0, 165.0), (1.5, 120.0, 120.0), (2.5, 60.0, 80.0)]
    f3, tr3 = setup(pen, air, far_way)                            # the hand never went by the patch
    away = f3._lies_at(tr3, air) is None
    f4, tr4 = setup(pen, air, way, other_box=(245, 195, 295, 213))   # item 6 put down there before
    owned = f4._lies_at(tr4, air) is None
    f5, tr5 = setup(pen, air, way, frames=1)                     # just there: a hand, not lying still
    moving = f5._lies_at(tr5, air) is None
    # 2026-11-30 19:50: let go, it rolled off across the desk, away from the hand's way: a new
    # still patch of its size within lies_roll of the end box is where it lies; farther, not
    f6, tr6 = setup((300, 150, 340, 180), air, far_way)
    got6 = f6._lies_at(tr6, air)
    rolled = got6 is not None and abs(got6[0] - 300) <= 3 and abs(got6[2] - 340) <= 3
    f7, tr7 = setup((360, 250, 400, 280), air, far_way)
    too_far = f7._lies_at(tr7, air) is None
    # 2026-12-01 01:35: the new still patch by the hand's way was the sitting holder's own forearm
    # (the pose model left it uncovered): in the colours of their clothes / arms -> not the item
    f8, tr8 = setup(pen, air, way)
    tr8.person.self_look = [np.full((200, 3), 160.0, np.float32)]
    own_arm = f8._lies_at(tr8, air) is None
    f9, tr9 = setup(pen, air, way)
    tr9.person.self_look = [np.full((200, 3), 20.0, np.float32)]
    other_shirt = f9._lies_at(tr9, air) is not None
    good = (found and moved and named and on_it and away and owned and moving and rolled and too_far
            and own_arm and other_shirt)
    return check(ok, good, f"end box where the item was last seen in the air, the pen lying by the hand's way "
                           f"-> dot and picture there (found {found}, moved {moved}, named {named}); end box on "
                           f"it, patch off the way, patch of another item, patch not still -> kept ({on_it}, "
                           f"{away}, {owned}, {moving}); rolled off the way, its size, 150 px -> there "
                           f"({rolled}), 230 px -> not ({too_far}); the patch in the holder's clothes colours "
                           f"-> not ({own_arm}), in other colours -> there ({other_shirt})")


def put_back_in_place(ok):
    """2026-11-28 15:29: a bottle lifted and set back in its place (both
    cameras); VitTrack had slid onto the wall beside it and the dot went there.
    The place looks again as before the pick, unlike while it was gone: the dot
    goes back there. Not when the place is still empty, when something else
    lies there, or (waiting) while the hand covers it."""
    from types import SimpleNamespace
    bottle, wall = (250, 150, 290, 260), (60, 100, 120, 200)

    def run(back_look, cover_until=0.0, end_box=None):
        f = follow.Follower()
        bg = np.full((300, 400, 3), 100.0, np.float32)
        bg[:, :, 1] = np.linspace(80, 160, 400, dtype=np.float32)[None, :]   # a wall with some texture
        free = np.zeros((300, 400), np.uint8)
        with_item = bg.copy()
        x0, y0, x1, y1 = bottle
        with_item[y0:y1, x0:x1] = (30.0, 120.0, 140.0)               # the dark bottle
        for _ in range(5):
            f.scene(with_item, free)
        f.now = 0.0
        tr = follow.Trail(item=SimpleNamespace(id=9, look=None), person=SimpleNamespace(tid=1))
        tr.torso, tr.path = 100.0, [(0.0, 270.0, 205.0)]
        f.mark_origin(tr, bottle)
        f.trails.append(tr)
        t = 0.0
        while t < 1.5:                                               # taken away to the left
            f.scene(bg, free)
            tr.path.append((t, 90.0, 150.0))
            if tr.origin is not None:
                f._touched(t, tr, bg, free)
            t += 1 / 15
        taken = tr.taken_from is not None
        now = bg.copy()
        if back_look is not None:
            now[y0 + 3:y1 + 3, x0 - 2:x1 - 2] = back_look           # set down a little off
        end_box = end_box or wall
        tr.state, tr.t_end, tr.box, tr.end = "placed", t, end_box, _c(end_box)
        tr.name_due = t
        while tr.name_due is not None and t < 6.0:
            covered = free.copy()
            if t < tr.t_end + cover_until:
                covered[y0 - 20:y1 + 20, x0 - 20:x1 + 20] = 1           # the hand still over it
            f.scene(now, covered)
            f._name_items(t, None, None)
            t += 1 / 15
        return taken, tr

    def at_bottle(tr):
        return abs(tr.end[0] - 268) <= 6 and abs(tr.end[1] - 208) <= 6

    taken, tr = run((30.0, 120.0, 140.0))
    back = taken and at_bottle(tr)
    _, tr2 = run((30.0, 120.0, 140.0), cover_until=1.0)
    waited = at_bottle(tr2)
    _, tr3 = run(None)
    empty = tr3.end == _c(wall)
    _, tr4 = run((200.0, 60.0, 200.0))                                # a white mug there instead
    other = tr4.end == _c(wall)
    # nothing new at the wall box, nothing by the hand: where it lies is not known (no dot later)
    unsure = tr3.place_unsure and tr4.place_unsure and not tr.place_unsure
    # 19:08: its box on it already, set back where the slow background still has it: confirmed,
    # not "nothing new"
    _, tr5 = run((30.0, 120.0, 140.0), end_box=(246.0, 150.0, 290.0, 262.0))
    confirmed = at_bottle(tr5) and not tr5.place_unsure
    unsure = unsure and confirmed
    good = back and waited and empty and other and unsure
    return check(ok, good, f"an item set back where it was taken from, its box on the wall beside -> the dot "
                           f"back on it ({back}), also once the hand is off it ({waited}); place still empty, "
                           f"another thing there -> kept ({empty}, {other}) and marked place unsure; its box on it already -> "
                           f"confirmed, not unsure ({unsure})")


def own_body_not_item(ok):
    """2026-11-28 17:31: a man close to the cameras touched his forehead and his
    shirt; the hand model saw a hold each time and items 269-271 were put down on
    him. A hold on the holder's own face or chest is no pick; a hold on the desk
    beside him, or an item held up in front of his chest but mostly off it, is."""
    from types import SimpleNamespace
    from tracking.item_tracker import _on_own_body
    p = SimpleNamespace(kp=person(face="front"), torso=100.0)
    forehead = _on_own_body(p, (100, 50), (92, 42, 110, 58))
    shirt = _on_own_body(p, (100, 130), (90, 120, 112, 140))
    desk = not _on_own_body(p, (170, 210), (160, 200, 180, 220))
    beside = not _on_own_body(p, (140, 125), (125, 110, 190, 150))   # held out past the shoulder
    no_hips = person(face="front")
    no_hips[11, 2] = no_hips[12, 2] = 0.0
    hidden = _on_own_body(SimpleNamespace(kp=no_hips, torso=100.0), (100, 130), (90, 120, 112, 140))
    unknown = not _on_own_body(SimpleNamespace(kp=None, torso=100.0), (100, 50), None)
    # 2026-12-01 15:03: boxed on his hair (his back to the camera: no face), his collar, his cuff
    back = person(face="front")
    back[:5, 2] = 0.0
    b = SimpleNamespace(kp=back, torso=100.0)
    hair = _on_own_body(b, (100, 45), (90, 35, 110, 55))
    collar = _on_own_body(b, (100, 92), (90, 86, 110, 98))
    cuff = _on_own_body(b, (57, 185), (54, 178, 60, 192))
    cup = not _on_own_body(b, (54, 218), (45, 205, 65, 230))       # held in the hand, past the wrist
    good = forehead and shirt and desk and beside and hidden and unknown and hair and collar and cuff and cup
    return check(ok, good, f"a hold on one's own forehead / shirt -> no pick ({forehead}, {shirt}, hips hidden "
                           f"{hidden}); on the desk, held out past the shoulder, no skeleton -> a pick "
                           f"({desk}, {beside}, {unknown}); on the hair, collar, cuff -> no pick ({hair}, "
                           f"{collar}, {cuff}); a cup in the hand past the wrist -> a pick ({cup})")


def late_pick_off_own_body(ok):
    """2026-12-08 02:39, Camera Mobile: a man close to the camera held a box up in
    front of his face, then lowered it: the hand model's pick was on his face (no
    pick, rightly) and the hold that went on was dropped for good: the box was
    never picked. A hold first seen on the holder's own body is a pick once a look
    of it is off them; one let go on them (a face scratched) never is."""
    class Feed:
        def submit(self, t, img, scale=1.0, offset=(0, 0)):
            pass

        def take(self):
            return []

    tracker = item_tracker.ItemTracker(hands=Feed())
    for i in range(5):
        tracker.update(i / FPS, frame(False), [(1, person(face="front"), (40, 40, 160, 290))])
    person_ = next(iter(tracker.people.values()))

    def ev(kind, hold, t, box):
        pt = None if box is None else ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        return tracker._hold_event(t, {"kind": kind, "key": id(person_), "hold": hold, "side": "right",
                                       "t": t, "point": pt, "box": box})
    face, desk = (92, 42, 110, 58), (160, 200, 180, 220)
    on_face = ev("pick", 1, 1.0, face) + ev("hold", 1, 1.2, face)
    lowered = ev("hold", 1, 1.6, desk)
    tr = tracker.follow.trails[0] if tracker.follow.trails else None
    late = kinds(lowered) == ["pick"] and on_face == [] and tr is not None and tr.origin is None
    scratch = ev("pick", 2, 5.0, face) + ev("put", 2, 5.5, None) + ev("hold", 2, 6.0, desk)
    stale = ev("pick", 3, 10.0, face) + ev("hold", 3, 80.0, desk)
    good = late and scratch == [] and stale == [] and len(tracker.follow.trails) == 1
    return check(ok, good, f"held up to the face, then lowered -> {kinds(lowered) or 'no pick'} (no origin: "
                           f"{tr is not None and tr.origin is None}); a face scratched, let go there -> "
                           f"{kinds(scratch) or 'no pick'}; on the face 70 s, then off -> {kinds(stale) or 'no pick'}")


def moved_close_to_camera(ok):
    """2026-12-08, Camera Mobile: a man close to the camera, his torso 400-580 px of
    a 540 px picture; a box he held up moved 200 px and never counted as on the
    move (move_min, 1 torso), so it never showed. Close up, a third of the
    picture's height is enough; far off, a torso still is."""
    from collections import deque
    from types import SimpleNamespace
    f = follow.Follower()
    f.lab = np.zeros((540, 960, 3), np.float32)

    def went(dx, torso):
        tr = follow.Trail(SimpleNamespace(), SimpleNamespace(), path=[(0.0, 300.0, 200.0)],
                          recent=deque(maxlen=1), t_start=0.0)
        for i in range(1, 31):                 # 1 s there, then 2 s held still at the end
            f._add(tr, 0.1 * i, 300.0 + dx * min(i, 10) / 10, 200.0, torso)
        return tr.moved
    close = went(200, 500.0)
    close_small = not went(120, 500.0)
    far = not went(80, 100.0) and went(130, 100.0)
    good = close and close_small and far
    return check(ok, good, f"torso 500 px of a 540 px picture: 200 px -> {'moved' if close else 'not moved'}, "
                           f"120 px -> {'not moved' if close_small else 'moved'}; torso 100: 80 px not, "
                           f"130 px moved -> {far}")


def still_picker_gets_id(ok):
    """2026-11-28 17:54: a man standing still behind the desk had no id (a box
    that never moves and looks the same is held back: maybe a chair), and the
    item he took went by "#None". A track that picks something up is a person:
    it gets an id at the next frame, and the item's journey takes it."""
    from tracking import identity
    r = identity.Registry()
    v, box, t = np.ones(512, np.float32), {5: (100, 50, 200, 400)}, 0.0
    for i in range(60):
        before = r.update("Camera 3", t, box, {5: v} if i % 5 == 0 else {})
        t += 1 / 15
    r.picked("Camera 3", "Camera 3", 4886, 5, t)
    after = r.update("Camera 3", t + 1 / 15, box, {})
    good = before[5] is None and after[5] is not None and r.journeys[4886].gid == after[5]
    return check(ok, good, f"a still box with one look all along -> no id ({before[5]}); it picks an item up -> "
                           f"an id ({after[5]}), the item's holder too ({r.journeys[4886].gid})")


def box_stuck_on_background(ok):
    """2026-11-28 18:17: the holder stood at the picture's edge (no hand seen),
    VitTrack's box stayed on a shelf corner 20 s while the item was "held": the
    dot stood in mid-air. A box still on the plain background while the hand is
    unseen is not the item; a box on something new, or by a hand in view, stays."""
    from types import SimpleNamespace

    class Vision:
        def tracker(self, img, box):
            return object()

        def step(self, tracker, img):
            return (self.box,)

    def run(patch, tip):
        f = follow.Follower(vision=Vision())
        bg = np.full((300, 400, 3), 100.0, np.float32)
        bg[:, :, 1] = np.linspace(80, 160, 400, dtype=np.float32)[None, :]
        free = np.zeros((300, 400), np.uint8)
        for _ in range(5):
            f.scene(bg, free)
        cur = bg.copy()
        box = (300.0, 40.0, 330.0, 80.0)
        if patch:
            cur[40:80, 300:330] = (30.0, 120.0, 140.0)       # the item itself, held still there
        f.vision.box = box
        tr = follow.Trail(item=SimpleNamespace(id=12, look=None), person=SimpleNamespace(tid=1))
        tr.torso, tr.tracker, tr.box = 100.0, object(), box
        t = 0.0
        while t < 3.5 and tr.box is not None:
            f.scene(cur, free)
            f._follow_box(t, tr, np.zeros((300, 400, 3), np.uint8), free, tip, 100.0)
            t += 1 / 15
        return tr.box is None

    dropped = run(False, None)
    kept_new = not run(True, None)
    kept_hand = not run(False, (315.0, 70.0))
    good = dropped and kept_new and kept_hand
    return check(ok, good, f"the hand unseen, the box 2 s still on the plain wall -> dropped ({dropped}); on "
                           f"something new there, or the hand by it -> kept ({kept_new}, {kept_hand})")


def put_down_before_leaving(ok):
    """2026-12-02 16:16:43 (Camera 3): a can set on the table, the hand model saw it
    there, then saw the empty hand "holding" at the edge as the man walked out: the
    can ended "carried out" while it stood on the table. The holder out of sight, a
    recent look where something new now lies still is where it was put down; not
    where it was taken from (that place is new too: the item is gone from it), and
    nothing when nothing lies there."""
    from types import SimpleNamespace

    def run(lies, looks):
        f = follow.Follower()
        bg = np.full((300, 400, 3), 100.0, np.float32)
        bg[:, :, 1] = np.linspace(80, 160, 400, dtype=np.float32)[None, :]
        bg[200:240, 60:80] = (40.0, 130.0, 130.0)          # the item where it was taken from
        free = np.zeros((300, 400), np.uint8)
        for _ in range(5):
            f.scene(bg, free)
        cur = bg.copy()
        cur[200:240, 60:80] = bg[200:240, 100:120]          # taken away: the place as around it
        if lies:
            cur[150:200, 250:270] = (40.0, 130.0, 130.0)    # set down on the table
        for _ in range(20):                                 # ~1.3 s: the fast background takes it in
            f.scene(cur, free)
        tr = follow.Trail(item=SimpleNamespace(id=121, t_pick=0.0), person=SimpleNamespace(tid=1))
        tr.origin_box = (60.0, 200.0, 80.0, 240.0)
        tr.looks.extend(looks)
        tr.t_gone = 6.0
        return f._left_lying(tr, free)

    origin, table, edge = (3.0, (60.0, 200.0, 80.0, 240.0)), (4.5, (250.0, 150.0, 270.0, 200.0)), \
        (5.5, (380.0, 160.0, 399.0, 200.0))
    on_table = run(True, [origin, table, edge])
    carried = run(False, [origin, table, edge])
    old = run(True, [(1.0, table[1]), edge])                # seen there too long before they went
    good = on_table == (260.0, 175.0) and carried is None and old is None
    return check(ok, good, f"set down, then out of sight: lies where last seen on the table -> put down there "
                           f"({on_table}); nothing there -> carried out ({carried is None}); a look 5 s before "
                           f"-> not used ({old is None})")


def settles_after_let_go(ok):
    """Where an item lies is final settle_s (3 s) after the hand lets go: till
    then the box goes on following it (it slid a little after the last look)
    and the dot with it; a box going off with the hand is not followed."""
    from types import SimpleNamespace

    class Vision:
        def __init__(self, boxes):
            self.boxes = boxes

        def tracker(self, img, box):
            return object()

        def step(self, tracker, img):
            return (self.boxes.pop(0),) if self.boxes else None

    def run(boxes):
        f = follow.Follower(vision=Vision(boxes))
        bg = np.full((300, 400, 3), 100.0, np.float32)
        free = np.zeros((300, 400), np.uint8)
        f.scene(bg, free)
        it = SimpleNamespace(id=21, look=None)
        tr = follow.Trail(item=it, person=SimpleNamespace(tid=1))
        tr.torso, tr.tracker, tr.box, tr.path = 100.0, object(), (100.0, 100.0, 140.0, 120.0), [(0.0, 120.0, 110.0)]
        f.trails.append(tr)
        f.finish(1.0, it, "placed", (120.0, 110.0))
        cur = bg.copy()
        cur[100:140, 100:140] = (30.0, 120.0, 140.0)     # the item lying there, new to the scene
        ends, t = [], 1.0
        while t < 5.0:
            f.update(t, cur, free, {}, np.zeros((300, 400, 3), np.uint8))
            ends.append((round(t, 2), tr.end, tr.name_due is None))
            t += 1 / 15
        return tr, ends

    slide = [(100.0, 100.0 + 2 * i, 140.0, 120.0 + 2 * i) for i in range(1, 11)] + [(100.0, 120.0, 140.0, 140.0)] * 80
    tr, ends = run(slide)
    followed = abs(tr.end[1] - 130.0) <= 1.0                      # slid 20 px down, the dot with it
    final_at = next(t for t, _, done in ends if done)
    in_time = 3.9 <= final_at <= 4.2 and all(not done for t, _, done in ends if t < 3.9)
    off = [(100.0 + 20 * i, 100.0, 140.0 + 20 * i, 120.0) for i in range(1, 30)]    # off with the hand
    tr2, _ = run(off)
    stayed = abs(tr2.end[0] - 120.0) <= 1.0
    creep = [(100.0 + 3 * i, 100.0, 140.0 + 3 * i, 120.0) for i in range(1, 60)]    # 3 px a frame onto the wall
    tr3, _ = run(creep)
    held_on = 125.0 <= tr3.end[0] <= 145.0                     # followed a little, stopped near the item's edge
    good = followed and in_time and stayed and held_on
    return check(ok, good, f"let go: the box follows the item lying there, the dot with it ({tr.end}); where it "
                           f"lies final 3 s later ({final_at}); a box going off with the hand -> the dot stays "
                           f"({tr2.end}); creeping off it onto the wall -> stops ({tr3.end})")


def rolls_out_of_hand(ok):
    """2026-12-01: a black bottle slipped out of the hand and rolled off; its box
    moved fast after the let-go, was taken for the hand going away and dropped,
    and the dot stayed at the hand. A box moving on its own, on moving pixels,
    away from every hand is the item rolling: followed until it stops. The same
    box moving with a hand at it is still not followed."""
    from types import SimpleNamespace

    class Vision:
        def __init__(self, boxes):
            self.boxes = boxes

        def tracker(self, img, box):
            return object()

        def step(self, tracker, img):
            return (self.boxes[0],) if self.boxes else None

    def box_at(k):                                   # 12 px a frame for 15 frames, then lying still
        k = min(k, 15)
        return (100.0 + 12 * k, 100.0, 140.0 + 12 * k, 140.0)

    def run(hand_with_it):
        v = Vision([box_at(0)])
        f = follow.Follower(vision=v)
        bg = np.full((300, 400, 3), 100.0, np.float32)
        free = np.zeros((300, 400), np.uint8)
        for _ in range(5):
            f.scene(bg, free)
        it = SimpleNamespace(id=31, look=None)
        tr = follow.Trail(item=it, person=SimpleNamespace(tid=1))
        tr.torso, tr.tracker, tr.box, tr.path = 100.0, object(), box_at(0), [(0.0, 120.0, 120.0)]
        f.trails.append(tr)
        f.finish(1.0, it, "placed", (120.0, 120.0))
        t, k = 1.0 + 1 / 15, 1
        while t < 9.0:
            b = box_at(k)
            v.boxes = [b]
            cur = bg.copy()
            cur[int(b[1]):int(b[3]), int(b[0]):int(b[2])] = (30.0, 120.0, 140.0)   # the bottle, where it is now
            seen = {}
            if hand_with_it:                         # a hand carrying it off: the hand going away
                kp = np.zeros((17, 3), np.float32)
                kp[10] = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, 0.9)
                seen = {1: (kp, 100.0, SimpleNamespace(tid=2))}
            f.update(t, cur, free, seen, np.zeros((300, 400, 3), np.uint8))
            t, k = t + 1 / 15, k + 1
        return tr

    rolled = run(False)
    carried = run(True)
    good = (abs(rolled.end[0] - 300.0) <= 2.0 and rolled.name_due is None and not rolled.place_unsure
            and abs(carried.end[0] - 120.0) <= 13.0)
    return check(ok, good, f"slipped out of the hand and rolled 180 px: followed to where it lies "
                           f"({tuple(round(v) for v in rolled.end)}, final {rolled.name_due is None}); "
                           f"the box moving with a hand at it -> not followed ({tuple(round(v) for v in carried.end)})")


def let_go_too_soon(ok):
    """2026-12-01 01:48: a mouse lying in the palm; the hand model said "let go"
    while it was still in the hand, the item ended there and was never followed
    again (dropped later: no dot). Let go, the box going on with a hand, nothing
    where it was let go: still in that hand (follow.reheld). The item lying where
    it was let go: the box slid onto the hand, not followed."""
    from types import SimpleNamespace

    class Vision:
        def __init__(self):
            self.box = None

        def tracker(self, img, box):
            return object()

        def step(self, tracker, img):
            return (self.box,)

    def box_at(k):                                   # 6 px a frame with the hand
        return (100.0 + 6 * k, 100.0, 140.0 + 6 * k, 140.0)

    def run(lies_there):
        v = Vision()
        v.box = box_at(0)
        f = follow.Follower(vision=v)
        bg = np.full((300, 400, 3), 100.0, np.float32)
        free = np.zeros((300, 400), np.uint8)
        for _ in range(5):
            f.scene(bg, free)
        it = SimpleNamespace(id=41, look=None)
        holder = SimpleNamespace(tid=5)
        tr = follow.Trail(item=it, person=holder)
        tr.torso, tr.tracker, tr.box, tr.path = 100.0, object(), box_at(0), [(0.0, 120.0, 120.0)]
        f.trails.append(tr)
        f.finish(1.0, it, "placed", (120.0, 120.0))
        t, k, reheld = 1.0 + 1 / 15, 1, None
        while t < 3.5 and reheld is None:
            b = box_at(k)
            v.box = b
            cur = bg.copy()
            if lies_there == "in":
                cur[100:140, 100:140] = (60.0, 60.0, 160.0)                          # the item, let go there
            elif lies_there == "beside":                                             # ... beside the let-go box
                cur[100:140, 142:172] = (60.0, 60.0, 160.0)
            cur[int(b[1]):int(b[3]), int(b[0]):int(b[2])] = (30.0, 120.0, 140.0)    # the hand (and mouse)
            kp = np.zeros((17, 3), np.float32)
            kp[10] = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, 0.9)
            f.update(t, cur, free, {1: (kp, 100.0, holder)}, np.zeros((300, 400, 3), np.uint8))
            reheld = next((r for r in f.reheld if r[0] is tr), None)
            t, k = t + 1 / 15, k + 1
        return tr, reheld

    tr, got = run(False)
    still_in_hand = got is not None and got[1].tid == 5 and got[2] == "right" and abs(tr.end[0] - 120.0) <= 8.0
    tr2, got2 = run("in")
    slid = got2 is None and tr2.tracker is None and abs(tr2.end[0] - 120.0) <= 8.0
    # 2026-12-01 02:49: the hand model's let-go box a little off the item, which lay beside it
    tr3, got3 = run("beside")
    beside = got3 is None
    return check(ok, still_in_hand and slid and beside,
                 f"\"let go\" but the box goes on with the hand, nothing where it was let go -> still in "
                 f"#5's hand ({still_in_hand}); the item lying where it was let go -> the box slid onto the "
                 f"hand, not followed ({slid}); lying beside the let-go box -> not in the hand ({beside})")


def falls_out_of_hand(ok):
    """A thing let go falls out of the hand, too fast and blurred for VitTrack:
    what moves off from where it was let go (no one over it, not the hand) is
    followed down, the box and dot with it, and where it stops it lies (VitTrack
    starts there). The hand going away alone (covered by its person) is no fall."""
    from types import SimpleNamespace

    class Vision:
        def __init__(self):
            self.started = []

        def tracker(self, img, box):
            self.started.append(tuple(box))
            return object()

        def step(self, tracker, img):
            return None                              # VitTrack has lost it

    def run(falls):
        v = Vision()
        f = follow.Follower(vision=v)
        bg = np.full((300, 400, 3), 100.0, np.float32)
        free = np.zeros((300, 400), np.uint8)
        for _ in range(5):
            f.scene(bg, free)
        it = SimpleNamespace(id=51, look=None)
        tr = follow.Trail(item=it, person=SimpleNamespace(tid=1))
        tr.torso, tr.box, tr.path = 100.0, (180.0, 60.0, 200.0, 80.0), [(0.0, 190.0, 70.0)]
        f.trails.append(tr)
        f.finish(1.0, it, "placed", (190.0, 70.0))
        t, k = 1.0 + 1 / 15, 1
        while t < 6.0:
            cur = bg.copy()
            covered = free.copy()
            covered[40:100, 200:260] = 1                 # the hand, going nowhere
            if falls:
                y = min(70 + 30 * k, 250)                 # 30 px a frame down to the floor at y 250
                cur[int(y) - 10:int(y) + 10, 180:200] = (30.0, 120.0, 140.0)
            f.update(t, cur, covered, {}, np.zeros((300, 400, 3), np.uint8))
            t, k = t + 1 / 15, k + 1
        return tr, v

    tr, v = run(True)
    followed = tr.end is not None and abs(tr.end[1] - 250.0) <= 8 and abs(tr.end[0] - 190.0) <= 8
    way = len(tr.path) >= 4                               # the fall is drawn
    started = bool(v.started) and abs((v.started[-1][1] + v.started[-1][3]) / 2 - 250.0) <= 8
    final = tr.name_due is None
    tr2, v2 = run(False)
    no_fall = tr2.end is not None and abs(tr2.end[1] - 70.0) <= 1 and not v2.started
    good = followed and way and started and final and no_fall
    return check(ok, good, f"fell out of the hand 180 px: followed down to where it lies ({followed}, "
                           f"{tuple(round(x) for x in tr.end)}), its way drawn ({way}), VitTrack on it there "
                           f"({started}), final ({final}); the hand going away alone -> no fall ({no_fall})")


def late_look_catches_up(ok):
    """A hand model look comes back a few frames late. VitTrack used to start
    on the newest frame with the look's older box: off the item, which had moved
    on (2026-11-28 18:40: item 440's way looped up to the shelf). Now it starts
    on the look's own frame and catches up; a look that agrees with VitTrack's
    box of its moment leaves VitTrack going."""
    from types import SimpleNamespace

    def true_box(k):                          # the item moves 6 px right a frame
        return (100.0 + 6 * k, 100.0, 130.0 + 6 * k, 140.0)

    class Vision:                             # an ideal VitTrack: follows the item from its start
        def tracker(self, img, box):
            return {"k": int(img[0, 0, 0]), "box": box}

        def step(self, tr, img):
            d = 6 * (int(img[0, 0, 0]) - tr["k"])
            b = tr["box"]
            return ((b[0] + d, b[1], b[2] + d, b[3]),)

    f = follow.Follower(vision=Vision())
    frames = []
    for k in range(11):
        img = np.zeros((300, 400, 3), np.uint8)
        img[0, 0, 0] = k
        frames.append((k / 15, img, None))
    f.frames.extend(frames)
    tr = follow.Trail(item=SimpleNamespace(id=30, look=None), person=SimpleNamespace(tid=1))
    tr.torso, tr.path = 100.0, [(0.0, 115.0, 120.0)]
    b7 = true_box(7)
    tr.held = (7 / 15, *_c(b7), b7)            # the look of frame 7, back at frame 10
    f._restart_on_look(10 / 15, tr, frames[-1][1])
    caught = tr.box is not None and abs(tr.box[0] - true_box(10)[0]) < 0.5
    tr.box_hist.clear()
    tr.box_hist.extend((k / 15, true_box(k)) for k in range(11))
    tr.tracker = object()
    tr.held = (8 / 15, *_c(true_box(8)), true_box(8))
    agrees = f._look_agrees(tr)
    off = (300.0, 20.0, 330.0, 60.0)
    tr.held = (8 / 15, *_c(off), off)
    differs = not f._look_agrees(tr)
    good = caught and agrees and differs
    return check(ok, good, f"a look 3 frames late -> VitTrack starts on its frame and catches up to the item now "
                           f"(box x {tr.box and round(tr.box[0])}, item at {true_box(10)[0]:.0f}: {caught}); a look "
                           f"where VitTrack was -> it goes on ({agrees}); elsewhere -> start again ({differs})")


def huge_object_box_ignored(ok):
    """2026-11-28 18:57: a man close to Camera 4 set a bottle down; the hand
    model's object box took half the picture and the way, then the put-down,
    went with his hand onto his shirt. A look whose box is over a fifth of the
    picture is not taken; a bottle-sized one is."""
    from types import SimpleNamespace
    f = follow.Follower()
    f.scene(np.full((360, 640, 3), 100.0, np.float32), np.zeros((360, 640), np.uint8))
    it = SimpleNamespace(id=40, look=None)
    tr = follow.Trail(item=it, person=SimpleNamespace(tid=1))
    f.trails.append(tr)
    f.held_at(it, 1.0, (300.0, 200.0), (60.0, 40.0, 560.0, 340.0))
    ignored = tr.held is None
    f.held_at(it, 1.1, (300.0, 200.0), (280.0, 150.0, 320.0, 260.0))
    taken = tr.held is not None and tr.held[0] == 1.1
    good = ignored and taken and f.too_big((60, 40, 560, 340)) and not f.too_big((280, 150, 320, 260))
    return check(ok, good, f"a held look whose box is 65 % of the picture -> not taken ({ignored}); a bottle's box "
                           f"-> taken ({taken})")


def hand_moving_in_place(ok):
    """2026-11-30: five people typing and talking at the desks, the hand model
    now and then "holding" by a hand that never went anywhere: a pick and a
    put-down on the same spot, a new number every few seconds. An item let go
    where it was taken, its way never away from there (move_min), is no item:
    "still", its trail gone, not shown while held. Another camera that still
    has it in hand keeps it (the views differ)."""
    from tracking import hand_model, identity

    class Feed:
        def __init__(self):
            self.due = []

        def submit(self, t, img, scale=1.0, offset=(0, 0)):
            if 1.0 <= t <= 3.0:
                h = hand_model.Hand((155, 190, 185, 220), "right", 0.9, "object",
                                    (160, 180, 180, 200), 0.8, "neither held", True)
            else:
                h = hand_model.Hand((150, 190, 180, 220), "right", 0.9, "none")
            self.due.append((t, [h]))

        def take(self):
            out, self.due = self.due, []
            return out
    tracker = item_tracker.ItemTracker(hands=Feed())
    kp = person(wrist_r=(170, 200), elbow_r=(130, 170))
    events, t, shown = [], 0.0, False
    while t < 8.0:
        events += tracker.update(t, frame(False), [(1, kp, (60, 40, 230, 290))])
        shown |= any(it["moved"] for it in tracker.follow.snapshot(W, H))
        t += 1 / FPS
    dropped = "still" in kinds(events) and "placed" not in kinds(events) and not tracker.follow.trails
    r = identity.Registry()
    r.journeys[1] = identity.Journey(1, "A", 0.0)
    r.journeys[1].cams.update({"A": "held", "B": "held"})
    r.still("A", 1, 2.0)
    kept = r.journeys[1].state == "held"
    r.journeys[2] = identity.Journey(2, "A", 0.0)
    r.journeys[2].cams["A"] = "held"
    r.still("A", 2, 2.0)
    gone = r.journeys[2].state == "touched"
    good = dropped and not shown and kept and gone
    return check(ok, good, f"held 2 s, let go where taken, never moved -> no item ({kinds(events)}), never shown "
                           f"({not shown}); another camera still holding it -> kept there ({kept}); none -> "
                           f"dropped everywhere ({gone})")


def path_drawn_in_steps(ok):
    """follow.gate_path: an item used on one spot (a mouse: back and forth), then
    carried, put back and forth between two spots, moved a little and left there,
    carried on: a few points, not a scribble; the short move and the stop are drawn
    (14/12: a mouse in use filled the picture with lines). Path points come only as
    the item moves, so the stops are gaps in time."""
    pts, t = [(0.0, 100.0, 100.0)], 0.0
    for k in range(40):                        # 4 s on one spot, 10 px back and forth
        t += 0.1
        pts.append((t, 100.0 + 10 * ((k + 1) % 2), 100.0))
    for x in range(110, 230, 10):              # carried 120 px
        t += 0.05
        pts.append((t, float(x), 100.0))
    for k in range(6):                         # back and forth 220 <-> 270
        t += 0.3
        pts.append((t, 270.0 if k % 2 == 0 else 220.0, 100.0))
    t += 2.0                                   # still 2 s at 220, then a short move (18 px)
    pts += [(t, 229.0, 100.0), (t + 0.1, 238.0, 100.0)]
    t += 2.1                                   # still 2 s there, then carried on
    for x in range(248, 420, 10):
        pts.append((t, float(x), 100.0))
        t += 0.05
    r = 40.0
    got = follow.gate_path(pts, r, 1.0)
    xs = [round(x) for _, x, _ in got]
    off = follow.gate_path(pts, 0.0, 1.0)
    spots = sorted(set(xs))                    # back and forth: the same points again, one line
    good = (got[0] == pts[0] and got[-1] == pts[-1] and len(spots) <= 10 and any(236 <= x <= 238 for x in xs)
            and not any(100 < x < 140 for x in xs) and off == pts)
    return check(ok, good, f"a way drawn in steps of {r:.0f} px: {len(pts)} points -> {len(spots)} spots, x {xs}; "
                           f"step 0 keeps all {len(off)}")


def lying_item_taken_again(ok):
    """2026-11-30 15:35: a mouse moved about by #1549 became items 591, 593,
    594, 596, 597, 598, a new number for every grip on it (the re-pick rule
    allowed only 2 s, and only its own putter). A pick where an item lies, of
    its size, within 120 s, by anyone, is that item again; another size, a bit
    farther, or no size to compare is a new item."""
    from types import SimpleNamespace
    tracker = item_tracker.ItemTracker()
    mouse = (200.0, 200.0, 230.0, 220.0)
    it = item_tracker.Item(1, 1, "right", 0.0, (215.0, 210.0), True)
    tr = follow.Trail(item=it, person=SimpleNamespace(tid=1))
    tr.state, tr.t_end, tr.end, tr.box = "placed", 10.0, (215.0, 210.0), mouse
    tracker.follow.trails.append(tr)
    other = SimpleNamespace(tid=2, aliases=[], torso=100.0)
    same = tracker._just_put(other, (220.0, 212.0), 40.0, (205.0, 202.0, 236.0, 222.0)) is tr
    bigger = tracker._just_put(other, (220.0, 212.0), 40.0, (150.0, 150.0, 290.0, 290.0)) is None
    farther = tracker._just_put(other, (215.0 + 80.0, 210.0), 40.0, (280.0, 200.0, 310.0, 220.0)) is None
    no_size = tracker._just_put(other, (220.0, 212.0), 40.0, None) is None
    too_late = tracker._just_put(other, (220.0, 212.0), 200.0, (205.0, 202.0, 236.0, 222.0)) is None
    owner = SimpleNamespace(tid=1, aliases=[], torso=100.0)
    just = tracker._just_put(owner, (215.0 + 80.0, 210.0), 11.0, None) is tr      # its putter, 1 s later
    # 2026-12-01 02:01: taken again 48 px from its dot, at the edge of the box where it lies
    tr.box = (200.0, 200.0, 270.0, 240.0)
    at_edge = tracker._just_put(other, (272.0, 238.0), 40.0, (245.0, 220.0, 290.0, 252.0)) is tr
    tr.box = mouse
    # 2026-12-01 02:01:35: dropped to the floor by its putter, picked up there 3 s later, 200 px lower
    tr.put_at = tr.end
    dropped = tracker._just_put(owner, (230.0, 410.0), 13.0, (215.0, 400.0, 246.0, 420.0)) is tr
    up = tracker._just_put(owner, (230.0, 10.0), 13.0, (215.0, 0.0, 246.0, 20.0)) is None      # above: not a fall
    other_drop = tracker._just_put(other, (230.0, 410.0), 13.0, (215.0, 400.0, 246.0, 420.0)) is None
    late_drop = tracker._just_put(owner, (230.0, 410.0), 17.0, (215.0, 400.0, 246.0, 420.0)) is None
    # 2026-12-01 02:19: its putter grips it again a minute later right where it lies, boxed 3x bigger
    regrip = tracker._just_put(owner, (230.0, 222.0), 70.0, (204.0, 205.0, 256.0, 240.0)) is tr
    # 2026-12-01 02:38:39: let go by the cup, still seen lying there; 1 s later its putter takes the mouse
    # on the pad ~1 torso off: another thing. Taken where it lies: that item
    bg = np.full((300, 400, 3), 100.0, np.float32)
    free = np.zeros((300, 400), np.uint8)
    for _ in range(3):
        tracker.follow.scene(bg, free)
    cur = bg.copy()
    cur[200:220, 200:230] = (30.0, 120.0, 140.0)
    tracker.follow.scene(cur, free)
    tr.box = mouse                                  # (a first frame of a new size clears boxes)
    lies_other = tracker._just_put(owner, (215.0 + 80.0, 210.0), 11.0, None) is None
    lies_same = tracker._just_put(owner, (216.0, 211.0), 11.0, None) is tr
    good = (same and bigger and farther and no_size and too_late and just and at_edge
            and dropped and up and other_drop and late_drop and regrip and lies_other and lies_same)
    return check(ok, good, f"a mouse lying 30 s, taken by another person at its spot, its size -> that item "
                           f"({same}); a bigger thing, 80 px off, no size, after 190 s -> a new item ({bigger}, "
                           f"{farther}, {no_size}, {too_late}); its putter 1 s later, 80 px off -> that item ({just}); "
                           f"at the edge of its box -> that item ({at_edge}); dropped, picked up 200 px lower by its "
                           f"putter 3 s later -> that item ({dropped}); higher up, by someone else, 7 s later -> "
                           f"new ({up}, {other_drop}, {late_drop}); gripped again right there a minute later, boxed 3x -> "
                           f"that item ({regrip}); still seen lying there: a pick 80 px off -> new ({lies_other}), "
                           f"on it -> that item ({lies_same})")


def held_twice_by_one(ok):
    """2026-12-01 15:22: #1998 held a power bank (item 125); the hand model saw
    it on a new hold and it became item 138 too. Let go: 138 lay down, 125's box
    went on with the hand. A pick on what the picker already holds is that item."""
    tracker = item_tracker.ItemTracker()
    p = item_tracker.Person(1, 0.0, 0.0)
    p.torso = 100.0
    it = item_tracker.Item(1, 1, "right", 0.0, (200.0, 200.0), True)
    p.items.append(it)
    tr = tracker.follow.start(0.0, p, it, float("inf"), 100.0)
    tr.box = (180.0, 180.0, 220.0, 230.0)
    same = tracker._held_by_self(p, (205.0, 205.0), 5.0, (185.0, 185.0, 225.0, 232.0)) is it
    other = tracker._held_by_self(p, (320.0, 205.0), 5.0, (300.0, 185.0, 340.0, 232.0)) is None
    return check(ok, same and other, f"a pick on what they hold already -> that item ({same}); a thing in "
                                     f"the other hand, apart -> a new one ({other})")


def camera_tone(ok):
    """A camera's picture tone, set by hand (nvr/tone.py): all zero leaves the
    picture as it is; warmth/tint from auto_balance make a bluish grey wall
    grey; values are kept to -100..100; the camera store keeps the tone and
    drops it when it is all zero again."""
    import tempfile
    from nvr import store
    from nvr.tone import Tone, auto_balance, clean_tone
    wall = np.full((360, 640, 3), (200, 180, 160), np.uint8)       # B, G, R: a cool grey
    same = Tone(None).apply(wall) is wall and Tone({"warmth": 0}).identity
    got = auto_balance(wall)
    fixed = Tone(got).apply(wall)[0, 0].astype(int)
    grey = int(fixed.max() - fixed.min()) <= 8
    clamped = clean_tone({"warmth": 300, "tint": "x"}) == {"brightness": 0, "contrast": 0, "saturation": 0,
                                                            "warmth": 100, "tint": 0}
    brighter = int(Tone({"brightness": 30}).apply(wall).mean()) > int(wall.mean())
    with tempfile.TemporaryDirectory() as d:
        cams = store.CameraStore(d) if hasattr(store, "CameraStore") else None
        kept = dropped = True
        if cams is not None:
            c = cams.save({"name": "T", "source": "usb", "url": "usb:7", "enabled": False,
                           "tone": {"warmth": 20}})
            kept = c.get("tone", {}).get("warmth") == 20
            c = cams.save({"id": c["id"], "tone": {"warmth": 0}})
            dropped = "tone" not in c
    good = same and grey and clamped and brighter and kept and dropped
    return check(ok, good, f"picture tone: zero -> untouched ({same}); auto white balance on a bluish wall "
                           f"{got} -> grey {fixed.tolist()} ({grey}); clamped ({clamped}); brighter ({brighter}); "
                           f"saved with the camera ({kept}), gone when reset ({dropped})")


def _c(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def item_named(ok):
    """An item put down is named from its picture a moment later (item_names,
    CLIP; a stand-in here): the picture is of the item's last box, the name
    shows on the item; nothing is named while it is held."""
    from concurrent.futures import Future
    from tracking import hand_model

    class Namer:                              # stands in for item_names.Namer
        crops = []

        def submit(self, crop):
            self.crops.append(crop.shape)
            f = Future()
            f.set_result(("kéo", "scissors", 0.9))
            return f

    class Feed:
        def __init__(self):
            self.due = []

        def submit(self, t, img, scale=1.0, offset=(0, 0)):
            if 1.0 <= t <= 3.0:
                h = hand_model.Hand((155, 190, 185, 220), "right", 0.9, "object", (160, 180, 180, 200), 0.8,
                                    "neither held", True)
            else:
                h = hand_model.Hand((150, 190, 180, 220), "right", 0.9, "none")
            self.due.append((t, [h]))

        def take(self):
            out, self.due = self.due, []
            return out
    tracker = item_tracker.ItemTracker(hands=Feed())
    tracker.follow.p.move_min = 0.0          # held in place, never on the move: still named (not what this tests)
    namer = Namer()
    tracker.follow.namer = namer
    kp = person(wrist_r=(170, 200), elbow_r=(130, 170))
    away = person(wrist_l=(120, 200), elbow_l=(125, 150))   # hands back by the sides: the item in view
    t, named_while_held = 0.0, False
    while t < 11.0:                            # put down ~6.3 s, final settle_s later
        tracker.update(t, frame(False), [(1, kp if t < 5.0 else away, (60, 40, 230, 290))])
        tr = tracker.follow.trails[0] if tracker.follow.trails else None
        if tr is not None and tr.active and tr.name:
            named_while_held = True
        t += 1 / FPS
    hidden = not tracker.follow.snapshot(W, H) and len(tracker.follow.trails) == 1   # show_ended_s: kept, not sent
    tracker.follow.p.show_ended_s = 60.0
    snap = tracker.follow.snapshot(W, H)
    name = snap[0].get("name") if snap else None
    good = name == "kéo" and len(namer.crops) == 1 and not named_while_held and hidden
    return check(ok, good, f"an item put down -> its picture named once ({len(namer.crops)} picture(s)), the "
                           f"name on the item: {name!r}; none while held; 4.7 s after, named -> no longer "
                           f"sent, still kept ({hidden})")


def camera_moved(ok):
    """2026-11-26 20:57: Camera 3 adjusted by hand; the old background and the
    dots of items put down before stayed, on what the camera now saw."""
    from types import SimpleNamespace
    rng = np.random.default_rng(5)
    a = rng.uniform(0, 255, (360, 640, 3)).astype(np.float32)
    b = np.roll(a, 120, axis=1)               # the camera turned: everything shifted
    f = follow.Follower()
    done, held = SimpleNamespace(active=False), SimpleNamespace(active=True)
    free = np.zeros((360, 640), np.uint8)
    for _ in range(20):
        f.scene(a, free)
    f.trails = [done, held]
    for _ in range(f.p.scene_frames + 1):
        f.scene(b, free)
    reset = f.trails == [held] and float(np.abs(f.bg - b).mean()) < 1.0
    g = follow.Follower()                       # someone right in front of the camera: no telling
    for _ in range(20):
        g.scene(a, free)
    g.trails = [done]
    near = free.copy()
    near[:, :560] = 1                           # covered by a person but a strip
    for _ in range(g.p.scene_frames + 1):
        g.scene(b, near)
    kept = g.trails == [done]
    return check(ok, reset and kept, f"the camera turned -> background learned again, old put-down dots gone "
                                     f"({'yes' if reset else 'no'}); a person covering most of the picture -> "
                                     f"not judged ({'kept' if kept else 'reset'})")


def spot_off_picture(ok):
    """2026-11-26 20:57: a hand raised to the top edge, its tip (the wrist pushed
    on along the forearm) above the picture: the put-down spot there crashed a
    frame's analysis (ValueError, shapes (0,51) vs (356,51))."""
    f = follow.Follower()
    img = np.zeros((360, 640, 3), np.float32)
    f.scene(img, np.zeros((360, 640), np.uint8))
    out = [f._spot(0.0, pt, 60.0) for pt in ((300.0, -5.0), (-3.0, 100.0), (700.0, 100.0), (300.0, 380.0))]
    inside = f._spot(0.0, (300.0, 3.0), 60.0)
    good = all(o is None for o in out) and inside is not None and inside.disk.shape == inside.valid.shape
    return check(ok, good, "a put-down spot for a hand tip above / beside / below the picture -> none (it "
                           "crashed a frame); at the very edge inside -> a spot, its masks the same size")


def back_by_whom(ok):
    """2026-11-30 18:36 (Camera 3, item 1131): an item carried out of the picture by
    someone lost by the shelf, their id (identity) then given to a man sitting in
    the middle all along: the item jumped across the picture into his hand. Back
    in only with someone whose track began after it was lost, at an edge or where
    it was last seen."""
    from tracking import hand_model

    class Feed:
        def __init__(self):
            self.due = []

        def submit(self, t, img, scale=1.0, offset=(0, 0)):
            hands = []
            if 1.0 <= t <= 2.5:
                x = 160 + 20 * (t - 1.0)
                hands = [hand_model.Hand((x - 15, 190, x + 15, 220), "right", 0.9, "object",
                                         (x - 10, 180, x + 10, 200), 0.8, "neither held", True)]
            self.due.append((t, hands))

        def take(self):
            out, self.due = self.due, []
            return out

    tracker = item_tracker.ItemTracker(hands=Feed())
    tracker.follow.p.move_min = 0.0
    seated = person(wrist_r=(250, 160), elbow_r=(240, 130))
    seated_box = (230, 60, 330, 200)         # in the middle, away from every edge

    def walker(t):
        x = 160 + 20 * min(max(t - 1.0, 0.0), 1.5) + 60 * max(t - 2.5, 0.0)
        return person(wrist_r=(x, 200), elbow_r=(x - 40, 170))
    t = 0.0
    while t < 5.0:
        kp = walker(t)
        tracker.update(t, frame(False), [(1, kp, (kp[6, 0] - 40, 40, kp[6, 0] + 60, 290)), (5, seated, seated_box)])
        t += 1 / FPS
    for _ in range(int(26 * FPS)):           # the walker out of the picture; the seated man stays
        tracker.update(t, frame(False), [(5, seated, seated_box)])
        t += 1 / FPS
    tr = tracker.follow.trails[0] if tracker.follow.trails else None
    item = tr.item.id if tr is not None else 0
    all_along = tracker.carry_in(t, 5, item, None)
    for _ in range(3):                       # someone walking in at the left edge
        kp = person(wrist_r=(40, 200), elbow_r=(20, 170))
        tracker.update(t, frame(False), [(5, seated, seated_box), (7, kp, (0, 40, 90, 290))])
        t += 1 / FPS
    at_edge = tracker.carry_in(t, 7, item, None)
    good = (tr is not None and not all_along and kinds(at_edge) == ["carried_in"]
            and tr.active and tr.person.tid == 7)
    return check(ok, good, f"carried out, its holder's id then on the man sitting in the middle all along -> "
                           f"not back with him ({kinds(all_along)}); someone in at the edge -> back "
                           f"({kinds(at_edge)})")


def let_go_hand_on(ok):
    """2026-11-30 (Camera 3): an item put down, the hand going on: the way and the
    box went on with the hand for about 3 s (the hand model's share over 2 s,
    then the 1.5 s wait for a flicker) before the put-down. The holding hand
    seen empty: shown where it was last held meanwhile (only what is shown)."""
    from tracking import hand_model

    def obj_x(t):
        return 160.0 + 60.0 * min(max(t - 1.0, 0.0), 2.0)       # carried 160 -> 280, then lies there

    def wrist_x(t):
        return obj_x(t) + 100.0 * max(t - 3.0, 0.0) if t < 4.0 else 380.0   # the hand goes on to 380

    class Feed:
        def __init__(self):
            self.due = []

        def submit(self, t, img, scale=1.0, offset=(0, 0)):
            x, ox = wrist_x(t), obj_x(t)
            if 1.0 <= t <= 3.0:
                h = hand_model.Hand((x - 15, 190, x + 15, 220), "right", 0.9, "object",
                                    (ox - 10, 180, ox + 10, 200), 0.8, "neither held", True)
            else:
                h = hand_model.Hand((x - 15, 190, x + 15, 220), "right", 0.9, "none")
            self.due.append((t, [h]))

        def take(self):
            out, self.due = self.due, []
            return out

    tracker = item_tracker.ItemTracker(hands=Feed())
    events, t, live_max, placed_at = [], 0.0, 0.0, None
    while t < 8.0:
        kp = person(wrist_r=(wrist_x(t), 200), elbow_r=(wrist_x(t) - 40, 170))
        ev = tracker.update(t, frame(False), [(1, kp, (60, 40, 400, 290))])
        events += ev
        if placed_at is None and "placed" in kinds(ev):
            placed_at = t
        for it in tracker.follow.snapshot(W, H):  # what the screen shows: its way and its box
            xs = [x * W for x, _ in it["path"]] + ([it["box"][2] * W - 10] if it["box"] else [])
            live_max = max([live_max, *xs])
        t += 1 / FPS
    tr = tracker.follow.trails[0] if tracker.follow.trails else None
    good = (tr is not None and tr.state == "placed" and abs(tr.end[0] - 280) <= 15 and live_max <= 300
            and placed_at is not None)
    return check(ok, good, f"carried to x 280 and let go, the hand on to 380 -> shown never past x "
                           f"{round(live_max)} (<= 300), put at x {None if tr is None or tr.end is None else round(tr.end[0])}"
                           f", told at {None if placed_at is None else round(placed_at, 1)} s (let go at 3 s)")


def repick_right_there(ok):
    """2026-11-30 20:03 (Camera 3, #1822): a small thing turned over in the fingers,
    let go and taken again 0.3 s later 13 px off; Hands23 boxed it with more hand
    (3x the area): a new number each time, the way in pieces. Right there, the
    size may differ up to REPICK_SIZE; a step beside it (a plate by a flask just
    let go, 2026-11-26), the usual 2.5."""
    from types import SimpleNamespace
    tracker = item_tracker.ItemTracker()
    person_ = item_tracker.Person(1, 0.0, 0.0)
    person_.torso = 100.0
    tracker.people[1] = person_
    item = item_tracker.Item(5, 1, "right", 1.0, (200.0, 190.0), True, via_hands=True)
    tr = follow.Trail(item=item, person=person_)
    small = (276.0, 184.0, 288.0, 196.0)               # 12 x 12
    tr.state, tr.t_end, tr.end, tr.torso = "placed", 3.0, (282.0, 190.0), 100.0
    tr.held, tr.box = (3.0, 282.0, 190.0, small), small
    tracker.follow.trails.append(tr)
    big = (274.0, 180.0, 294.0, 202.0)                 # 20 x 22: 3x the area
    there = tracker._just_put(person_, (285.0, 191.0), 3.4, big)
    beside = tracker._just_put(person_, (322.0, 190.0), 3.4, (310.0, 182.0, 334.0, 198.0))   # 40 px off, 2.7x
    good = there is tr and beside is None
    return check(ok, good, f"let go and taken again 3 px off, boxed 3x larger -> the same item ({there is tr}); "
                           f"40 px off, 2.7x -> another thing ({beside is None})")


def repick_after_unseen_put(ok):
    """2026-12-02 15:46 (Camera 3, #2192): a black can held to a black shirt, its box
    stuck on the door frame; the holder crouched, the hand left the box: "put down"
    there by the box rule, the hand model never saw the hand empty. Taken again 4.7 s
    later, 0.8 torso off: one item (REPICK_UNSEEN_S), not 105 and 106. Seen let go,
    the same pick is another item; after REPICK_UNSEEN_S too."""
    tracker = item_tracker.ItemTracker()
    person_ = item_tracker.Person(1, 0.0, 0.0)
    person_.torso = 100.0
    tracker.people[1] = person_
    item = item_tracker.Item(5, 1, "right", 1.0, (200.0, 190.0), True, via_hands=True)
    tr = follow.Trail(item=item, person=person_)
    can = (490.0, 150.0, 510.0, 230.0)                 # 20 x 80, stuck on the door frame
    tr.state, tr.t_end, tr.end, tr.torso = "placed", 20.3, (500.0, 190.0), 100.0
    tr.held, tr.box = (16.7, 500.0, 190.0, (485.0, 160.0, 515.0, 220.0)), can
    tracker.follow.trails.append(tr)
    picked = (565.0, 160.0, 595.0, 220.0)              # in the hand again, 80 px off
    tr.put_unseen = True
    unseen = tracker._just_put(person_, (580.0, 190.0), 25.0, picked)
    late = tracker._just_put(person_, (580.0, 190.0), 27.0, picked)
    tr.put_unseen = False
    seen = tracker._just_put(person_, (580.0, 190.0), 25.0, picked)
    good = unseen is tr and late is None and seen is None
    return check(ok, good, f"put down by a rule (let go unseen), taken again 4.7 s later 0.8 torso off -> the "
                           f"same item ({unseen is tr}); 6.7 s later -> another ({late is None}); "
                           f"seen let go -> another ({seen is None})")


def one_odd_look(ok):
    """2026-11-30 20:19-20:24 (Camera 3): a small thing in the fingers, one look
    boxed with much more hand (3x-87x the area): "another thing in the hand", the
    first put down at once and a new item 0.2 s later, a way in many pieces. One
    odd look is not another thing; the same other thing two looks in a row is."""
    from tracking import hand_model
    torso = 100.0

    def run(odd_at):
        w = hand_model.HoldWatch()
        ev = []
        for k in range(14):
            x = 200.0 + 8 * k
            b = (x - 10, 190.0, x + 10, 210.0)              # 20 x 20, carried right
            if k in odd_at:
                b = (x + 15, 160.0, x + 75, 220.0)          # 60 x 60 beside it: 9x, the arm boxed
            c = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
            ev += w._look(k * 0.25, "p", (c, "right", b, 0.9), torso)
        return [e["kind"] for e in ev if e["kind"] != "hold"]
    once = run({6})
    twice = run({6, 7})
    good = once == ["pick"] and twice[:3] == ["pick", "put", "pick"]
    return check(ok, good, f"carried, one look boxed 9x larger -> one hold ({once}); two looks in a row -> "
                           f"another thing ({twice[:3]})")


def two_hands_two_things(ok):
    """2026-11-30 16:37 (Camera 3): one hand typing, the other on the mouse, Hands23
    sure of one, then of the other, in turn. One hold for both hands took the
    surer each look: its place jumped 160 px between the hands four times a
    second, a way long enough for an item "on the move" that never moved. A hold
    a hand: two holds, each where its hand is."""
    from tracking import hand_model
    w = hand_model.HoldWatch()
    kp = person()                            # right wrist (55, 200), left wrist (145, 200)
    torso = 100.0
    people = [("p", kp, torso, (40.0, 40.0, 160.0, 300.0))]
    keys = (40.0, 195.0, 70.0, 215.0)        # under the right hand
    mouse = (135.0, 195.0, 155.0, 215.0)     # under the left
    events = []
    for k in range(16):                      # 4 s, 4 looks a second
        t = k * 0.25
        right = hand_model.Hand((40.0, 185.0, 70.0, 215.0), "right", 0.9, "object", keys,
                                0.8 if k % 2 else 0.6, "neither held", True)
        left = hand_model.Hand((130.0, 185.0, 160.0, 215.0), "left", 0.9, "object", mouse,
                               0.6 if k % 2 else 0.8, "neither held", True)
        events += w.update(t, people, [(t, [right, left])])
    xs = {}
    for e in events:
        if e["kind"] in ("pick", "hold"):
            xs.setdefault(e["hold"], []).append(e["point"][0])
    spans = sorted((round(min(v)), round(max(v))) for v in xs.values())
    picks = [e["kind"] for e in events].count("pick")
    good = picks == 2 and spans == [(55, 55), (145, 145)]
    return check(ok, good, f"one hand on the keys, the other on the mouse, Hands23 surer of each in turn -> "
                           f"a hold a hand ({picks} picks), each where its hand is: x {spans}")


def other_hand_takes(ok):
    """2026-11-30 18:04 (Camera 3, item 1062): one hand on a toy on the desk, the
    other takes an object up and carries it off. One hold for both: taken "from"
    the toy (the red ring on the other hand), its way jumping to the object. A
    hold a hand: the item is taken where the object was and goes with it; the
    toy is no item (held where it lay, never moved)."""
    from tracking import hand_model

    class Feed:
        def __init__(self):
            self.due = []

        def submit(self, t, img, scale=1.0, offset=(0, 0)):
            hands = [hand_model.Hand((40.0, 185.0, 70.0, 215.0), "right", 0.9, "object",
                                     (45.0, 205.0, 65.0, 225.0), 0.9 if t < 3.0 else 0.0, "neither held",
                                     t < 3.0)]       # the right hand on the toy, sure, until 3 s
            x = carried_x(t)
            if 1.0 <= t <= 4.0:              # the left hand takes the object at x 145 and carries it right
                hands.append(hand_model.Hand((x - 15, 185.0, x + 15, 215.0), "left", 0.9, "object",
                                             (x - 10, 175.0, x + 10, 195.0), 0.6, "neither held", True))
            else:
                hands.append(hand_model.Hand((x - 15, 185.0, x + 15, 215.0), "left", 0.9, "none"))
            self.due.append((t, hands))

        def take(self):
            out, self.due = self.due, []
            return out

    def carried_x(t):
        return 145.0 + 60.0 * min(max(t - 1.5, 0.0), 2.5)     # 145 -> 295

    tracker = item_tracker.ItemTracker(hands=Feed())
    events, t = [], 0.0
    while t < 9.0:
        kp = person(wrist_l=(carried_x(t), 200.0), elbow_l=(carried_x(t) - 20, 160.0))
        events += tracker.update(t, frame(False), [(1, kp, (40, 40, 320, 290))])
        t += 1 / FPS
    picks = [e for e in events if e["type"] == "pick"]
    items = [tr for tr in tracker.follow.trails if tr.item.id in {e["item"] for e in picks}]
    carried = [tr for tr in items if tr.state == "placed"]
    tr = carried[0] if carried else None
    good = (len(carried) == 1 and abs(tr.path[0][1] - 145) <= 12 and abs(tr.end[0] - 295) <= 20
            and "still" in kinds(events))
    return check(ok, good, f"one hand on a toy, the other takes an object and carries it off -> one item "
                           f"({len(carried)}), taken at x {None if tr is None else round(tr.path[0][1])} (object at "
                           f"145, not the toy at 55), put at x {None if tr is None or tr.end is None else round(tr.end[0])}"
                           f" (295); the toy: {'still' if 'still' in kinds(events) else 'an item'}")


def object_switch(ok):
    """2026-11-26 16:35 (clips 163529, 163553): glasses put down and the hand
    on a bag next to them; a flask put down and the hand on a plate. Hands23
    went on saying "held", its object now the second thing: both items were
    "put down" there. The boxes of those clips (960 x 540)."""
    from tracking import hand_model
    w = hand_model.HoldWatch()
    torso = 150.0
    kp = np.zeros((17, 3))
    events = []

    def look(t, box):
        c = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        return w._look(t, "p", (c, "right", box, 0.9), torso)
    flask = (432.0, 340.0, 499.0, 475.0)
    plate = (528.0, 373.0, 595.0, 416.0)
    for k in range(8):                       # the flask in hand 2 s, then the hand on the plate
        events += look(k * 0.25, flask)
    for k in range(8, 12):
        events += look(k * 0.25, plate)
    kinds_ = [e["kind"] for e in events if e["kind"] != "hold"]
    put = next((e for e in events if e["kind"] == "put"), None)
    flask_c = ((flask[0] + flask[2]) / 2, (flask[1] + flask[3]) / 2)
    good = (kinds_[:2] == ["pick", "put"] and put is not None
            and np.hypot(put["point"][0] - flask_c[0], put["point"][1] - flask_c[1]) < 5)
    carried = hand_model.HoldWatch()          # carried: the box changes size a little, moves: one hold
    ev2 = []
    for k in range(12):
        b = (300.0 + 15 * k, 300.0, 360.0 + 15 * k + (10 if k % 2 else 0), 370.0)
        c = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
        ev2 += carried._look(k * 0.25, "p", (c, "right", b, 0.9), torso)
    good = good and [e["kind"] for e in ev2 if e["kind"] != "hold"] == ["pick"]
    # 2026-11-27 01:38:23: a flask put down, the hand on the steel mug right beside it; the
    # centres closer than half the flask, the mug box all but outside the flask's
    beside = hand_model.HoldWatch()
    ev4 = []
    big, mug = (110.0, 123.0, 206.0, 338.0), (201.0, 222.0, 243.0, 315.0)
    for k in range(12):
        b = big if k < 8 else mug
        c = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
        ev4 += beside._look(k * 0.25, "p", (c, "right", b, 0.9), torso)
    put4 = next((e for e in ev4 if e["kind"] == "put"), None)
    beside_ok = put4 is not None and put4["box"] == big and abs(put4["point"][0] - 158) < 5
    good = good and beside_ok
    part = hand_model.HoldWatch()              # a part of the held thing seen (inside its box): one hold
    ev5 = []
    for k in range(12):
        b = big if k < 8 else (130.0, 130.0, 170.0, 200.0)
        c = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
        ev5 += part._look(k * 0.25, "p", (c, "right", b, 0.9), torso)
    good = good and "put" not in [e["kind"] for e in ev5]
    # 2026-12-02 15:07 (clip 150715): a can carried across the room, boxed with the shirt
    # (130 px), then alone (15 x 30 px) two looks in a row, 1.7 torso lengths on: the
    # same can, not "put down" in mid-air where the shirt box was
    carry = hand_model.HoldWatch()
    ev6 = []
    for k in range(14):
        x = 640.0 - 18 * k
        b = (x - 65, 110.0, x + 65, 300.0) if k < 8 else (x - 160, 65.0, x - 144, 95.0)
        c = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
        ev6 += carry._look(k * 0.25, "p", (c, "right", b, 0.9), 130.0)
    carried_ok = [e["kind"] for e in ev6 if e["kind"] != "hold"] == ["pick"]
    good = good and carried_ok

    # the whole way through the item tracker: the flask ends where it was let go, not on the plate
    class Feed:
        def __init__(self):
            self.due = []

        def submit(self, t, img, scale=1.0, offset=(0, 0)):
            if 1.0 <= t < 3.0:
                hb, ob = (150.0, 190.0, 180.0, 220.0), (150.0, 150.0, 172.0, 225.0)     # the flask
            elif 3.0 <= t < 5.0:
                hb, ob = (185.0, 190.0, 215.0, 220.0), (185.0, 200.0, 215.0, 215.0)     # the plate by it
            else:
                hb, ob = (185.0, 190.0, 215.0, 220.0), None
            h = (hand_model.Hand(hb, "right", 0.9, "object", ob, 0.8, "neither held", True) if ob
                 else hand_model.Hand(hb, "right", 0.9, "none"))
            self.due.append((t, [h]))

        def take(self):
            out, self.due = self.due, []
            return out
    tracker = item_tracker.ItemTracker(hands=Feed())
    tracker.follow.p.move_min = 0.0         # held in place here: still an item (not what this tests)
    kp = person(wrist_r=(170, 200), elbow_r=(130, 170))
    ev3, t = [], 0.0
    while t < 9.0:
        ev3 += tracker.update(t, frame(False), [(1, kp, (60, 40, 230, 290))])
        t += 1 / FPS
    flask_tr = tracker.follow.trails[0] if tracker.follow.trails else None
    good = (good and flask_tr is not None and flask_tr.state == "placed" and "repick" not in kinds(ev3)
            and abs(flask_tr.end[0] - 161) < 15)
    return check(ok, good, f"the hand lets a flask go and rests on a plate, Hands23 still 'holding': the flask "
                           f"put down where it was ({kinds_[:3]}; through the tracker: {kinds(ev3)}, ends at x "
                           f"{None if flask_tr is None or flask_tr.end is None else round(flask_tr.end[0])}); "
                           f"the hand on a mug beside the flask -> the flask's place and box ({beside_ok}); "
                           f"an object carried along, or a part of it seen, stays one hold; carried and boxed "
                           f"otherwise 1.6 torso on -> one hold ({carried_ok})")


def object_in_hand(ok):
    """2026-11-26 16:09 (Camera 3, 640 x 360 working frame): Hands23 paired a
    hand on the desk with a toy on a shelf far above it, then with a box over
    half the picture; both were taken as "the object in hand". Neither can be."""
    from tracking import hand_model
    w = hand_model.HoldWatch()
    hand = (300.0, 280.0, 340.0, 320.0)                  # a hand on the desk, ~40 px
    bottle = (310.0, 250.0, 350.0, 300.0)                # in it
    toy = (442.0, 101.0, 493.0, 184.0)                   # on the shelf, ~100 px above
    huge = (180.0, 170.0, 520.0, 300.0)                  # over the person and the desk
    mk = lambda ob: hand_model.Hand(hand, "right", 0.9, "object", ob, 0.8, "neither held", True)
    good = w._in_hand(mk(bottle), 150.0) and not w._in_hand(mk(toy), 150.0) and not w._in_hand(mk(huge), 150.0)
    return check(ok, good, "Hands23's object for a hand on the desk: a bottle in it -> the object; a toy on a "
                           "shelf above, a box over half the picture -> not (and not an empty hand either)")


def box_by_the_hand(ok):
    """2026-11-26 15:14:06 (clip 151352_5b98e9): scissors let go, the hand moved
    on, YOLOE boxed an ashtray by the hand 0.2 s later and the scissors were
    "put down" on it. The numbers of that clip (640 x 360 working frame)."""
    from types import SimpleNamespace
    f = follow.Follower()
    tr = SimpleNamespace(held=(0.0, 330.0, 263.0, (307.0, 245.0, 352.0, 281.0)))   # the scissors, last seen
    ashtray, scissors = (422.0, 241.0, 448.0, 259.0), (310.0, 250.0, 350.0, 285.0)
    good = (f.not_the_held(tr, ashtray, 0.2) and not f.not_the_held(tr, scissors, 0.2)
            and not f.not_the_held(tr, ashtray, 1.5))
    return check(ok, good, "a box by the hand 0.2 s after the scissors were last seen: the ashtray 105 px off -> "
                           "not the item; the scissors' own place -> the item; 1.5 s later the hand may carry it")


def picks_again(ok):
    """2026-11-25 16:42: one man #994 in Camera 3 and #891 in Camera 4, two
    people at the desk in each picture; every pick of his seen by both, never
    joined (the items' colours tell nothing). Picking things up at the same
    moment again and again is one person; two people who pick together as
    often with each other's look-alike are not told apart."""
    rng = np.random.default_rng(41)
    a3, a4, b3, b4 = (v / np.linalg.norm(v) for v in rng.normal(0, 1, (4, 512)))   # the views unlike

    def look(base):
        v = base + rng.normal(0, 0.03, 512)
        return v / np.linalg.norm(v)

    def moving(x0, n):
        return (x0 + 10 * min(n, 1), 0, x0 + 50 + 10 * min(n, 1), 150)
    ids, t = identity.Registry(), 0.0
    for n in range(6):                       # the man (track 1 / 11) and his neighbour (2 / 12) in both cameras
        g3 = ids.update("C3", t, {1: moving(0, n), 2: moving(300, n)}, {1: look(a3), 2: look(b3)})
        g4 = ids.update("C4", t, {11: moving(0, n), 12: moving(300, n)}, {11: look(a4), 12: look(b4)})
        t += 0.5
    first = (g3[1], g4[11])
    joined = None
    for k in range(3):                       # three picks of his, each seen by both cameras 1 s apart
        t += 20.0
        ids.update("C3", t, {1: moving(0, 6), 2: moving(300, 6)}, {})
        ids.update("C4", t, {11: moving(0, 6), 12: moving(300, 6)}, {})
        i3, i4 = ids.new_item_id(), ids.new_item_id()
        ids.picked("C3", "Cam 3", i3, 1, t)
        got = ids.picked("C4", "Cam 4", i4, 11, t + 1.0)
        if got == i3 and joined is None:
            joined = k + 1
        for i, c in ((i3, "C3"), (i4, "C4")):
            ids.ended(c, i, "placed", t + 3.0)
    # two people who always pick things up together: every pair coincides as often, no telling
    two, t2 = identity.Registry(), 0.0
    for n in range(6):
        h3 = two.update("C3", t2, {1: moving(0, n), 2: moving(300, n)}, {1: look(a3), 2: look(b3)})
        h4 = two.update("C4", t2, {11: moving(0, n), 12: moving(300, n)}, {11: look(a4), 12: look(b4)})
        t2 += 0.5
    for k in range(4):
        t2 += 20.0
        for c, tids in (("C3", (1, 2)), ("C4", (11, 12))):
            two.update(c, t2, {tid: moving(300 * (tid % 10 - 1), 6) for tid in tids}, {})
        picks = [("C3", 1, 0.0), ("C3", 2, 0.2), ("C4", 11, 1.0), ("C4", 12, 1.2)]
        for c, tid, dt in picks:
            i = two.new_item_id()
            two.picked(c, c, i, tid, t2 + dt)
            two.ended(c, i, "placed", t2 + 3.0)
    apart = len({two.gid("C3", 1), two.gid("C3", 2), two.gid("C4", 11), two.gid("C4", 12)}) == 4
    ok = check(ok, apart, f"two people in each camera always picking together -> no one merged: "
                          f"{[two.gid('C3', 1), two.gid('C3', 2), two.gid('C4', 11), two.gid('C4', 12)]}")
    good = (first[0] != first[1] and ids.gid("C3", 1) == ids.gid("C4", 11)
            and ids.gid("C3", 2) != ids.gid("C3", 1) and joined == 3)
    return check(ok, good, f"one man #{first[0]} / #{first[1]} in two cameras (the two views unlike), his picks "
                           f"seen by both -> one person #{ids.gid('C4', 11)} and one item from pick {joined} on "
                           f"(his neighbour stays #{ids.gid('C3', 2)})")


def pose_duplicates(ok):
    """2026-11-25 15:14: the pose model boxed one seated person 5-6 times (whole
    body, upper body, with the chair); each box became a track and an id. One
    box per body before tracking, but not someone sitting behind (other joints)."""
    from pose.engine import one_box_per_body
    front, behind = (100, 100, 300, 500), (150, 120, 280, 420)
    kf, kb = np.zeros((17, 3)), np.zeros((17, 3))
    kf[:, 2] = kb[:, 2] = 0.9
    kf[:, 0], kf[:, 1] = 200, np.linspace(130, 480, 17)
    kb[:, 0], kb[:, 1] = 230, np.linspace(130, 250, 17)        # head and shoulders elsewhere
    twice = kf.copy()
    twice[:, 0] += 5
    xy, conf = np.array([front, behind], float), np.array([0.9, 0.8])
    two = one_box_per_body(xy, conf, np.stack([kf, kb]))
    one = one_box_per_body(xy, conf, np.stack([kf, twice]))
    apart = one_box_per_body(np.array([front, (400, 100, 600, 500)], float), conf)
    return check(ok, two == [0, 1] and one == [0] and apart == [0, 1],
                 f"pose boxes: one body boxed twice -> {one}; someone sitting behind, inside the box, other "
                 f"joints -> {two}; side by side -> {apart}")


def one_id_one_body(ok):
    """2026-11-25 15:03, Camera 3 + 4: one id on two or three people at once
    (#882 x3, #878 x2). One id is one body in a picture, whatever said otherwise."""
    rng = np.random.default_rng(23)
    bases = [b / np.linalg.norm(b) for b in rng.normal(0, 1, (3, 512))]

    def look(base):
        v = base + rng.normal(0, 0.03, base.shape)
        return v / np.linalg.norm(v)
    left, mid, right = (0, 0, 50, 150), (150, 0, 200, 150), (300, 0, 350, 150)
    ids, t = identity.Registry(), 0.0
    for _ in range(4):                       # two people side by side in K
        got = ids.update("K", t, {1: left, 2: right}, {1: look(bases[0]), 2: look(bases[1])})
        t += 0.5
    a, b = got[1], got[2]
    ids.link("K", 2, 1)                      # the item tracker: "handover" of #a's item to track 2
    got = ids.update("K", t, {1: left, 2: right}, {})
    linked = got[2]
    merged = ids._merge(a, b)                # an old pick coincidence says one person: they were together
    ids.tracks[("K", 2)].gid = a             # whatever slipped through: two bodies under #a
    t += 0.5
    got = ids.update("K", t, {1: left, 2: right}, {})
    for _ in range(int(ids.p.wait_s / 0.5) + 2):      # track 2 decided again: #b by its look
        t += 0.5
        got2 = ids.update("K", t, {1: left, 2: right}, {2: look(bases[1])})
    good = (linked == b and merged is False and a in ids.people and b in ids.people
            and got[1] == a and got[2] != a and got2[2] == b)
    ok = check(ok, good, f"two people in one picture: a handover link (track 2 stays #{linked}), a merge "
                         f"({'refused' if merged is False else 'done'}), two boxes under #{a} -> #{got[1]} keeps it, "
                         f"the other decided again: #{got2[2]}")

    # 2026-12-14 14:47, Camera 2: the man at the picture's edge lost, the hand of the man beside
    # him (tracked all along) at his item: a handover, and #7125 went to the neighbour. Two
    # tracks in the picture together for long are two people, however the first was lost
    w, t = identity.Registry(), 0.0
    for _ in range(6):
        got = w.update("W", t, {1: left, 2: right}, {1: look(bases[0]), 2: look(bases[1])})
        t += 0.5
    edge, side = got[1], got[2]
    for _ in range(4):                       # the man at the edge lost (out of the picture) 2 s
        w.update("W", t, {2: right}, {})
        t += 0.5
    w.link("W", 2, 1)
    got = w.update("W", t, {2: right}, {})
    # the man back under a new track id, started after the old one was lost: still linked
    w.update("W", t, {2: right, 7: left}, {})
    t += 0.5
    w.link("W", 7, 1)
    rejoined = w.update("W", t, {2: right, 7: left}, {})[7]
    ok = check(ok, got[2] == side and rejoined == edge,
               f"a neighbour tracked all along takes over the lost man's item: stays #{got[2]} (not "
               f"#{edge}); the man back under a new track id: #{rejoined}")

    # someone walks in front of a seated person: the seated one's track is lost, a new track starts
    # there while the walker's box covers the place -> not the seated person by place alone
    z, t = identity.Registry(), 0.0
    for _ in range(4):
        got = z.update("Z", t, {1: left, 9: right}, {1: look(bases[0]), 9: look(bases[2])})
        t += 0.5
    seated, walker = got[1], got[9]
    z.update("Z", t, {9: (10, 0, 60, 150)}, {})         # the walker over the seat, the seated one hidden
    t += 0.5
    for k in range(6):
        box = (left[0] + 6 * k, left[1], left[2] + 6 * k, left[3])
        got = z.update("Z", t, {9: (10, 0, 60, 150), 3: box}, {})
        t += 0.25
    return check(ok, got[3] != seated, f"a walker covering the seat when a new track starts there -> not "
                                       f"#{seated} by place alone: #{got[3]} (walker #{walker})")


class TwoHands:
    """The hand model sees one object held at `at` from t0 on, by two hands a
    few px apart: one arm boxed as two people (#1, #2) by the pose model."""

    def __init__(self, t0=1.0, at=(55, 200), move=(1.5, 0.0)):
        self.t0, self.at, self.move, self.due = t0, at, move, []

    def submit(self, t, img, scale=1.0, offset=(0, 0)):
        from tracking import hand_model
        hands = []
        if t >= self.t0:
            x = self.at[0] + self.move[0] * (t - self.t0) * FPS
            y = self.at[1] + self.move[1] * (t - self.t0) * FPS
            for dx in (0, 6):                         # one hand nearer each track's wrist
                hands.append(hand_model.Hand((x + dx - 12, y - 12, x + dx + 12, y + 12), "right", 0.9, "object",
                                             (x - 10, y - 10, x + 10, y + 10), 0.8, "neither held", True))
        self.due.append((t, hands))

    def take(self):
        out, self.due = self.due, []
        return out


def one_body_two_boxes(ok):
    """One arm, two tracks at once, both hands on the same object -> one item."""
    tracker = item_tracker.ItemTracker(hands=TwoHands())
    a = person(wrist_r=(55, 200))
    t, events = 0.0, []
    for _ in range(int(4 * FPS)):
        dx = max(0.0, (t - 1.0) * FPS * 1.5)
        a = person(wrist_r=(55 + dx, 200), elbow_r=(58 + dx, 150))
        b = person(wrist_r=(61 + dx, 200), elbow_r=(64 + dx, 150))   # the same arm, boxed again
        events += tracker.update(t, frame(False), [(1, a, box_of(a)), (2, b, box_of(b))])
        t += 1 / FPS
    picks = [e for e in events if e["type"] == "pick"]
    held = [tr for tr in tracker.follow.trails if tr.active]
    good = len(picks) == 1 and len(held) == 1
    return check(ok, good, f"one arm boxed as two people, both hands on one object -> one item "
                           f"({len(picks)} pick(s), {len(held)} held, events {sorted(set(kinds(events)))})")


def item_colours(ok):
    """following.item_colour on plain patches (BGR), and a washed-out mint green."""
    from tracking.following import item_colour, main_colour
    want = {"đỏ": (30, 30, 220), "xanh dương": (200, 80, 20), "xanh lá": (40, 180, 40), "vàng": (20, 220, 230),
            "trắng": (245, 245, 245), "đen": (15, 15, 15), "xám": (128, 128, 128), "nâu": (30, 60, 110),
            "tím": (160, 40, 120), "xanh lá nhạt": (110, 125, 100),   # the lab's mint jug, as the camera sees it
            "đen ám xanh": (70, 50, 40), "xanh dương đậm": (68, 42, 31)}   # a black can under a cool cast; navy
    got = {}
    for name, bgr in want.items():
        img = np.zeros((40, 40, 3), np.uint8)
        img[:] = bgr
        img[:8] = (150, 170, 200)                # fingers along the edge: outside the middle looked at
        got[name] = item_colour(img, (0, 0, 40, 40))
    votes = {"đen": 47, "xám": 20, "xanh lá": 30, "nâu": 5}      # the jug's looks, the box slipping off it
    picked = main_colour(votes), main_colour({"xám": 40, "cam": 30}), main_colour({"xám": 40, "đỏ": 5})
    got["votes"] = "/".join(picked)
    good = (all(got[n] == n.replace(" nhạt", "").replace(" ám xanh", "").replace(" đậm", "") for n in want) and item_colour(img, (0, 0, 3, 3)) is None
            and picked == ("xanh lá", "xám", "xám"))
    return check(ok, good, f"item colours named: {', '.join(f'{n}->{g}' for n, g in got.items())} (votes: green jug / grey + hand / grey)")


def clip_cleanup(ok):
    """ClipStore.delete_many: one call, a clip reviewed Correct is kept."""
    import tempfile
    from nvr.store import ClipStore
    with tempfile.TemporaryDirectory() as d:
        store = ClipStore(d)
        for cid, review in (("a", "pending"), ("b", "false_alarm"), ("c", "confirmed"), ("d", "pending")):
            _, rel = store.new_file("cam", 0)
            open(os.path.join(d, rel), "wb").close()
            store.add({"id": cid, "startedAt": 0, "review": review, "file": rel})
        deleted, kept = store.delete_many(["a", "b", "c", "zz"])
        left = sorted(c["id"] for c in ClipStore(d).all())
        files = sum(len(f) for _, _, f in os.walk(os.path.join(d, "clips")))
    good = sorted(deleted) == ["a", "b"] and kept == ["c"] and left == ["c", "d"] and files == 2
    return check(ok, good, f"delete many clips -> deleted {sorted(deleted)}, kept {kept}, left {left}, {files} files")


def sensor_device(ok):
    """An ESP32's readings over the sensor HTTP port, on 127.0.0.1."""
    import asyncio
    import json as js
    import tempfile
    import urllib.error
    import urllib.request

    from nvr.sensor_http import SensorHttp
    from nvr.sensors import SensorHub, SensorStore

    tmp = tempfile.mkdtemp()
    seen = []

    def post(port, sid, token, body):
        req = urllib.request.Request(f"http://127.0.0.1:{port}/sensors/{sid}", data=js.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "X-Sensor-Token": token})
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status
        except urllib.error.HTTPError as e:
            return e.code

    async def scene():
        hub = SensorHub(tmp, SensorStore(tmp), seen.append, lambda *a: "camera off", lambda cid: False)
        hub.start()
        humid = hub.save({"name": "Lab humidity", "type": "humidity", "feed": "external", "intervalS": 30})
        temp = hub.save({"name": "Lab temperature", "type": "temperature", "feed": "external",
                         "intervalS": 30, "threshold": 35})
        http = SensorHttp(hub, asyncio.get_running_loop(), "127.0.0.1", 0)
        port = http.httpd.server_address[1]
        http.start()
        token = hub.token_of(humid["id"])

        def discover():                  # what the ESP32 does on a new Wi-Fi
            import socket
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as u:
                u.settimeout(2)
                u.sendto(b"LAB-SENSORS?", ("127.0.0.1", port))
                return u.recvfrom(64)[0].decode()
        found = await asyncio.to_thread(discover)

        async def send(sid, tok, value):
            return await asyncio.to_thread(post, port, sid, tok, {"value": value})
        # one 72 alone (a DHT11's odd reading): nothing; 72, 73: too humid; 68.5 is
        # within the 3 % margin; 66.9, 66.5: back; 29, 28: too dry (low limit 30);
        # 31 is within the margin; 34, 35: back
        codes = [await send(humid["id"], token, v) for v in (60.0, 72.0, 60.0, 72.0, 73.0, 68.5, 66.9, 66.5, 29.0, 28.0, 31.0, 34.0, 35.0)]
        wrong = await send(humid["id"], "nope", 50.0)
        other = await send(temp["id"], token, 30.0)            # the humidity's token on the temperature
        ttok = hub.token_of(temp["id"])
        temps = [await send(temp["id"], ttok, v) for v in (35.5, 35.8, 34.6, 33.9, 33.5)]
        http.stop()
        await hub.stop()
        return humid, codes, wrong, other, temps, found

    humid, codes, wrong, other, temps, found = asyncio.run(scene())
    flips = [(e["event"]["sensorName"], e["event"]["kind"], e["event"]["value"], e["event"].get("alarm"))
             for e in seen if e["type"] == "sensor_event" and e["event"]["kind"] in ("triggered", "cleared")]
    listed_token = any("token" in m.get("reading", {}) for m in seen)
    good = (found.split()[0] == "LAB-SENSORS" and found.split()[1] == "127.0.0.1" and codes == [204] * 13 and wrong == 401 and other == 401 and temps == [204] * 5 and not listed_token
            and "token" not in humid
            and flips == [("Lab humidity", "triggered", 73.0, "high"), ("Lab humidity", "cleared", 66.5, None),
                          ("Lab humidity", "triggered", 28.0, "low"), ("Lab humidity", "cleared", 35.0, None),
                          ("Lab temperature", "triggered", 35.8, "high"), ("Lab temperature", "cleared", 33.5, None)])
    return check(ok, good, f"sensor device over HTTP: found by broadcast ({found!r}), readings {codes + temps}, wrong token {wrong}, another "
                           f"sensor's token {other}; an alarm after 2 readings in a row, high and low, cleared with a margin: {flips}")


def climate_notifications(ok):
    """nvr/notify's temperature / humidity messages: too high, back (with how
    long), a device without readings for offlineMinutes, the digest's lines."""
    import time
    import types

    from nvr import notify

    sent = []
    sensors = {"h1": {"id": "h1", "name": "Lab humidity", "type": "humidity", "threshold": 70.0,
                      "thresholdLow": 30.0, "intervalS": 30.0, "enabled": True}}
    hub = types.SimpleNamespace(sensors=types.SimpleNamespace(store=types.SimpleNamespace(get=sensors.get)))
    n = object.__new__(notify.Notifier)
    n.hub, n.tg = hub, object()
    n.settings = {"enabled": True, "offlineMinutes": 2, "cooldownMinutes": 5,
                  "recipients": [{"kinds": list(notify.KINDS)}]}
    n.last_sent, n.held, n.sensors_off, n.alarm_since, n.climate, n.climate_day = {}, {}, {}, {}, {}, ""
    n.queue = types.SimpleNamespace(put_nowait=lambda m: sent.append(m[1]))
    t0 = time.time() - 3600

    def reading(dt, value, on):
        n.on_broadcast({"type": "sensor_reading", "reading": {"sensorId": "h1", "ts": (t0 + dt) * 1000,
                                                              "value": value, "triggered": on}})

    def event(dt, kind, value, alarm=None):
        n.on_broadcast({"type": "sensor_event", "event": {"sensorId": "h1", "sensorName": "Lab humidity",
                        "type": "humidity", "kind": kind, "value": value, "alarm": alarm,
                        "ts": (t0 + dt) * 1000, "message": "", "cameraId": None}})
    reading(0, 61.0, False)
    reading(30, 73.0, True)
    event(30, "triggered", 73.0, "high")
    for k in range(1, 50):                       # 25 min too humid
        reading(30 + 30 * k, 74.0, True)
    reading(1530, 66.0, False)
    event(1530, "cleared", 66.0)
    event(1600, "offline", None)
    n.sensors_off["h1"] = (time.time() - 200, False)   # offline for 200 s now (> 2 min)
    n._check_sensors()
    event(1900, "online", 60.0)
    lines = n._climate_lines()
    good = (len(sent) == 4 and "Độ ẩm cao" in sent[0] and "73 %" in sent[0] and "trên ngưỡng 70 %" in sent[0]
            and "về bình thường" in sent[1] and "25 phút" in sent[1]
            and "mất kết nối" in sent[2] and "có số đo lại" in sent[3]
            and lines == ["Độ ẩm (Lab humidity): 61–74 %, vượt ngưỡng 25 phút"])
    return check(ok, good, f"climate notifications: too humid, back after 25 min, offline, back online "
                           f"({len(sent)} messages); digest: {lines}")


def notifications(ok):
    """nvr/notify against a stand-in Telegram (nothing leaves the machine)."""
    import asyncio
    import tempfile
    import time
    import types

    from nvr import notify

    sent = []

    class FakeTelegram:
        def __init__(self, token):
            pass

        def call(self, method, files=None, timeout=20, **p):
            if method == "getMe":
                return {"username": "lab_bot"}
            if method == "getUpdates":
                time.sleep(0.1)
                return []
            sent.append({"method": method, "chat": str(p.get("chat_id")), "text": p.get("text") or p.get("caption"),
                         "file": bool(files), "silent": p.get("disable_notification"),
                         "buttons": bool(p.get("reply_markup"))})
            return {}

    real = notify.Telegram
    notify.Telegram = FakeTelegram
    os.environ["TELEGRAM_BOT_TOKEN"] = "0:test"
    tmp = tempfile.mkdtemp()
    cams = {"c1": {"id": "c1", "name": "Cam 1"}}
    reviews = []
    clip = {"id": "k1", "cameraId": "c1", "cameraName": "Cam 1", "startedAt": int(time.time() * 1000),
            "review": "pending", "items": [{"id": 7, "trackId": 3, "state": "gone", "pickOffsetMs": 1000,
                                             "endOffsetMs": 2000, "path": [[0.1, 0.1]], "end": None}]}
    hub = types.SimpleNamespace(
        cameras=types.SimpleNamespace(all=lambda: list(cams.values()), get=cams.get),
        clips=types.SimpleNamespace(all=lambda: [clip], get=lambda cid: clip, file_path=lambda c: None,
                                    review=lambda cid, r, by: reviews.append((cid, r, by)) or clip),
        workers={}, broadcast=lambda m: None)
    worker = types.SimpleNamespace(id="c1", camera=cams["c1"], ring=[])
    # item 8 "carried out", but back in a hand before the message was due (a holder
    # the pose model lost behind a chair): no message for it
    back_clip = {**clip, "id": "k2", "items": [{**clip["items"][0], "id": 8}]}
    trail8 = types.SimpleNamespace(item=types.SimpleNamespace(id=8), state="held")
    hub.workers["c1"] = types.SimpleNamespace(session=types.SimpleNamespace(following=types.SimpleNamespace(
        tracker=types.SimpleNamespace(follow=types.SimpleNamespace(trails=[trail8])))))

    early = []                                  # "carried out" messages sent before the wait was over

    async def scene():
        n = notify.Notifier(hub, tmp, tmp)
        n.save({"enabled": True, "afterHours": {"from": "00:00", "to": "23:59"}, "cooldownMinutes": 5,
                "recipients": [{"name": "Admin", "chatId": "11", "kinds": list(notify.KINDS)},
                               {"name": "Group", "chatId": "-22", "kinds": ["gone"], "images": False,
                                "quietFrom": "00:00", "quietTo": "23:59"}]})
        n.start()
        n.gone_confirm_s = 0.3
        t = time.time()
        n.on_item_events(worker, t, [{"type": "pick", "item": 5, "person": 2}], b"", [])
        n.on_item_events(worker, t, [{"type": "pick", "item": 6, "person": 2}], b"", [])
        n.on_broadcast({"type": "clip_saved", "clip": clip})
        n.on_broadcast({"type": "clip_saved", "clip": clip})
        n.on_broadcast({"type": "clip_saved", "clip": back_clip})
        early.extend(m for m in sent if m["text"] and "ra khỏi mọi camera" in m["text"])
        await asyncio.sleep(0.6)                # past gone_confirm_s
        await n.queue.join()
        await n._update({"callback_query": {"id": "q", "data": "rv:k1:f", "from": {"username": "an"},
                                            "message": {"chat": {"id": 11}, "message_id": 1}}})
        await n._update({"callback_query": {"id": "q", "data": "rv:k1:c", "from": {"username": "x"},
                                            "message": {"chat": {"id": 99}, "message_id": 1}}})
        await n.stop()

    asyncio.run(scene())
    notify.Telegram = real
    after = [m for m in sent if m["text"] and "ngoài giờ" in m["text"]]
    gone = [m for m in sent if m["text"] and "ra khỏi mọi camera" in m["text"]]
    group = [m for m in gone if m["chat"] == "-22"]
    good = (len(after) == 1 and len(gone) == 2 and all(m["buttons"] for m in gone) and not early
            and not any("Món 8" in m["text"] for m in gone)
            and group and group[0]["silent"] and not group[0]["file"]
            and reviews == [("k1", "false_alarm", "telegram:an")])
    return check(ok, good, f"notifications: a pick after hours -> 1 message (the second held back: {len(after)}); "
                           f"an item carried out -> once to each after the wait ({len(early)} before), with Correct / Wrong "
                           f"({len(gone)}), none for an item back in a hand meanwhile; the group "
                           f"silent and text only; Wrong pressed -> {reviews}; a stranger's press refused")


def spots_across_cameras(ok):
    """tracking/overlap: two cameras seeing part of a room in common (a 3D room, people as 17
    keypoints, projected). The views' geometry is learned from people moving alike in both;
    then a half-seen newcomer takes the id of the one at their spot in the other camera, two ids
    swapped in one camera are made right, and a moved camera is learned again."""
    from collections import deque
    from tracking import overlap
    rng = np.random.default_rng(23)
    W, H = 1920, 1080
    UP = np.array([0.0, 1.0, 0.0])
    # COCO keypoints of a person standing at the origin: height, sideways (metres)
    KH = np.array([1.62, 1.66, 1.66, 1.63, 1.63, 1.42, 1.42, 1.12, 1.12, 0.85, 0.85, 0.95, 0.95,
                   0.52, 0.52, 0.08, 0.08])
    KX = np.array([0, -.03, .03, -.08, .08, -.2, .2, -.25, .25, -.27, .27, -.12, .12, -.12, .12, -.12, .12])

    def camera(pos, at):
        pos, at = np.array(pos, float), np.array(at, float)
        z = (at - pos) / np.linalg.norm(at - pos)
        x = np.cross(UP, z)
        x /= np.linalg.norm(x)
        y = -np.cross(z, x)                  # down in the picture
        return pos, np.stack([x, y, z])

    P_CAM = camera((0.3, 2.8, 0.3), (5.0, 0.8, 4.0))        # two corners of the room, the views
    Q_CAM = camera((8.0, 2.2, 7.0), (3.5, 0.8, 3.0))        # meeting in its middle
    Q_MOVED = camera((0.5, 2.4, 7.0), (4.5, 0.8, 3.0))

    def project(cam, at, sit=False):
        """A person standing (or sitting) at floor point `at` (x, z) -> (keypoints px, box) or None."""
        pos, R = cam
        hgt = KH * (0.72 if sit else 1.0)
        pts = np.stack([at[0] + KX, hgt, np.full(17, at[1])], axis=1)
        c = (pts - pos) @ R.T
        u = 1000 * c[:, 0] / c[:, 2] + W / 2
        v = 1000 * c[:, 1] / c[:, 2] + H / 2
        seen = (c[:, 2] > 0.5) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        if seen.sum() < 8:
            return None
        kp = np.stack([u, v, np.where(seen, 0.9, 0.0)], axis=1)
        return kp, (u[seen].min() - 20, v[seen].min() - 30, u[seen].max() + 20, v[seen].max() + 20)

    def look(base, d=0.0):
        v = base + rng.normal(0, 0.02, 512)
        v /= np.linalg.norm(v)
        if d:
            r = rng.normal(0, 1, 512)
            r -= (r @ v) * v
            r /= np.linalg.norm(r)
            v = (1 - d) * v + np.sqrt(1 - (1 - d) ** 2) * r
        return v

    bases = []
    for _ in range(4):
        b = rng.normal(0, 1, 512)
        bases.append(b / np.linalg.norm(b))

    def see(reg, cam_name, cam, t, people):
        """people {tid: (floor point, look or None[, sitting])}: those the camera sees."""
        boxes, looks, points = {}, {}, {}
        for tid, spec in people.items():
            got = project(cam, spec[0], len(spec) > 2 and spec[2])
            if got is None:
                continue
            kp, box = got
            boxes[tid], points[tid] = box, overlap.anchor(kp, box, W, H)
            if spec[1] is not None:
                looks[tid] = spec[1]
        return reg.update(cam_name, t, boxes, looks, points)

    def walk(k, phase=0.0, rate=1.0):
        """A floor point of someone walking about the middle of the room, stopping and going."""
        s = 0.35 * (k * 0.25 * rate) + 0.3 * np.sin(0.9 * k * 0.25 * rate + phase)
        return (4.0 + 1.6 * np.sin(s * 1.3 + phase), 3.8 + 1.2 * np.sin(s * 0.8 + 1 + phase))

    def pt_of(cam, at, sit=False):
        kp, box = project(cam, at, sit)
        return overlap.anchor(kp, box, W, H)

    ids, t = identity.Registry(), 0.0
    ids.overlap.p.fit_thread = False         # each fit done before the next frame (the server: a thread)
    for k in range(240):                     # person 0 walks about the room for 60 s, seen by both
        got_p = see(ids, "P", P_CAM, t, {1: (walk(k), look(bases[0]))})
        got_q = see(ids, "Q", Q_CAM, t + 0.01, {1: (walk(k), look(bases[0], 0.05))})
        t += 0.25
    st = ids.overlap.status()["P|Q"]
    ok = check(ok, st["trusted"] and got_p.get(1) is not None and got_p.get(1) == got_q.get(1),
               f"views learned from one person walking about (#{got_p.get(1)} in both): {st}")

    # learned without ids, the cameras seeing part of the room in common: two sitting in each,
    # one walking about seen by both (ids differ, half seen in P), one walking where only P sees
    # and one where only Q sees at the same time (not one person: they do not move alike)
    reg = identity.Registry()
    reg.overlap.p.fit_thread = False
    tw = 0.0
    for k in range(320):
        pp = {31: ((3.2, 3.0), None, True), 32: ((5.2, 4.6), None, True),
              1: (walk(k), look(bases[0], 0.5)), 5: (walk(k, phase=2.0, rate=1.7), None)}
        qq = {41: ((4.4, 2.6), None, True), 42: ((3.0, 5.2), None, True),
              1: (walk(k), look(bases[0])), 6: (walk(k, phase=4.0, rate=0.6), None)}
        see(reg, "P", P_CAM, tw, pp)
        see(reg, "Q", Q_CAM, tw + 0.01, qq)
        tw += 0.25
    st = reg.overlap.status()["P|Q"]
    one = reg.overlap.distance("P", pt_of(P_CAM, (4.2, 3.5)), "Q", pt_of(Q_CAM, (4.2, 3.5)))
    two = reg.overlap.distance("P", pt_of(P_CAM, (4.2, 3.5)), "Q", pt_of(Q_CAM, (3.4, 4.6)))
    good = st["trusted"] and one is not None and one <= 1.0 and two is not None and two > reg.overlap.p.apart_k
    ok = check(ok, good, f"learned from the one moving alike in both pictures, others walking where one "
                         f"camera sees: {st}; one person {one and round(one, 2)} tolerances, two "
                         f"{two and round(two, 1)}")

    # moving alike is no proof: half the samples two people is still a map (far above what the
    # samples shuffled fit by chance; the lab, 2026-12-09: 48% fit), none one person is not
    def mixed(right_share, seed):
        r = np.random.default_rng(seed)
        pm = overlap.PairMap(overlap.Params(), say=lambda m: None)
        for k in range(200):
            at = (r.uniform(2.5, 5.5), r.uniform(2.5, 5.2))
            other = at if r.random() < right_share else (r.uniform(2.5, 5.5), r.uniform(2.5, 5.2))
            ka, kb = project(P_CAM, at), project(Q_CAM, other)
            if ka is None or kb is None:
                continue
            ka = overlap.anchor(ka[0], ka[1], W, H)[3]
            kb = overlap.anchor(kb[0], kb[1], W, H)[3]
            pm.cells.setdefault(overlap._cell(overlap._centre(ka, 0.3), 8), deque(maxlen=40)).append(
                (ka, kb, k * 0.5))
            pm.last_t = k * 0.5
        return pm
    part = mixed(0.5, 1)
    ok = check(ok, part.fit(), f"half the samples one person, the rest two -> a map "
                               f"(fits {part.inliers:.0%}, shuffled {part._chance(part.samples()):.0%})")
    ok = check(ok, not mixed(0.0, 2).fit(), "no sample one person -> no map")

    # samples older than max_age_s before the newest: dropped (a day's samples are another view)
    aged = overlap.PairMap(overlap.Params(), say=lambda m: None)
    day = aged.p.max_age_s + 3600
    for k in range(100):
        at = (2.6 + 0.3 * (k % 10), 2.6 + 0.26 * (k // 10))
        for cam_b, tk in ((Q_MOVED, 0.0), (Q_CAM, day + k)):
            ka, kb = project(P_CAM, at), project(cam_b, at)
            if ka is None or kb is None:
                continue
            ka = overlap.anchor(ka[0], ka[1], W, H)[3]
            kb = overlap.anchor(kb[0], kb[1], W, H)[3]
            aged.cells.setdefault(overlap._cell(overlap._centre(ka, 0.3), 8), deque(maxlen=40)).append(
                (ka, kb, tk))
    aged.last_t = day + 99
    aged.fit()
    left = aged.samples()
    ok = check(ok, left and min(x[2] for x in left) >= day and aged.inliers > 0.9,
               f"samples from {aged.p.max_age_s / 3600:.0f}+ h before the newest dropped: "
               f"{len(left)} left, the map fits {aged.inliers:.0%}")

    # a newcomer, clearly seen in Q (a new id), half seen in P (no look to go by): the id of Q's spot
    spot = (4.4, 4.0)
    for k in range(12):                      # walking in
        wob = (spot[0] + 0.03 * k, spot[1])
        see(ids, "Q", Q_CAM, t + 0.01, {7: (wob, look(bases[1]))})
        got_p = see(ids, "P", P_CAM, t, {8: (wob, None)})
        t += 0.25
    ok = check(ok, got_p.get(8) is not None and got_p[8] == ids.gid("Q", 7),
               f"half seen in P at the spot of #{ids.gid('Q', 7)} in Q -> #{got_p.get(8)}")

    # two people in both; P's two ids swapped (a wrong link): made one id per spot again
    a_at, b_at = (3.4, 3.4), (5.0, 4.6)
    for k in range(12):
        dx = 0.02 * (k % 3)
        see(ids, "P", P_CAM, t, {11: ((a_at[0] + dx, a_at[1]), look(bases[2])),
                                 12: ((b_at[0] + dx, b_at[1]), look(bases[3]))})
        see(ids, "Q", Q_CAM, t + 0.01, {21: ((a_at[0] + dx, a_at[1]), look(bases[2], 0.05)),
                                        22: ((b_at[0] + dx, b_at[1]), look(bases[3], 0.05))})
        t += 0.25
    before = (ids.gid("P", 11), ids.gid("P", 12), ids.gid("Q", 21), ids.gid("Q", 22))
    with ids.lock:                           # the wrong link: P's tracks swap ids
        ta, tb = ids.tracks[("P", 11)], ids.tracks[("P", 12)]
        ta.gid, tb.gid = tb.gid, ta.gid
        ta.assigned = tb.assigned = t
    for k in range(20):
        dx = 0.02 * (k % 3)
        see(ids, "P", P_CAM, t, {11: ((a_at[0] + dx, a_at[1]), None), 12: ((b_at[0] + dx, b_at[1]), None)})
        see(ids, "Q", Q_CAM, t + 0.01, {21: ((a_at[0] + dx, a_at[1]), None), 22: ((b_at[0] + dx, b_at[1]), None)})
        t += 0.25
    after = (ids.gid("P", 11), ids.gid("P", 12), ids.gid("Q", 21), ids.gid("Q", 22))
    good = (before[0] == before[2] and before[1] == before[3] and before[0] != before[1]
            and after[0] == after[2] and after[1] == after[3] and after[0] != after[1])
    ok = check(ok, good, f"two ids swapped in P {before} -> one id per spot again {after}")

    # 2026-12-08 (Camera 1 / Camera 2): X has #B in P and #A in Q, while #B in Q is Y across the desk,
    # seen by Q only (so the map does not find someone at every check). Either track the newer:
    # X goes by #A in both, Y keeps #B
    xs, ys = (4.0, 3.6), (3.0, 5.0)
    fixed = []
    for n, newer in enumerate(("P", "Q")):
        bx, by = rng.normal(0, 1, (2, 512))
        bx, by = bx / np.linalg.norm(bx), by / np.linalg.norm(by)
        px, qx, qy = 50 + 10 * n, 60 + 10 * n, 61 + 10 * n

        def frame(k, looks):
            d = 0.02 * (k % 3)
            see(ids, "P", P_CAM, t, {px: ((xs[0] + d, xs[1]), look(bx) if looks else None)})
            see(ids, "Q", Q_CAM, t + 0.01, {qx: ((xs[0] + d, xs[1]), look(bx, 0.1) if looks else None),
                                            qy: ((ys[0] + d, ys[1]), look(by) if looks else None)})
        for k in range(12):
            frame(k, True)
            t += 0.25
        b_, a_ = ids.gid("P", px), ids.gid("Q", qy)
        with ids.lock:                       # the wrong link
            for key, g in ((("P", px), b_), (("Q", qy), b_), (("Q", qx), a_)):
                ids.tracks[key].gid = g
                ids.tracks[key].assigned = t + (0.1 if key[0] == newer else 0.0)
                ids.people[g].tracks[key[0]] = key[1]
        for k in range(40):
            frame(k, k % 4 == 0)
            t += 0.25
        fixed.append((newer, ids.gid("P", px), ids.gid("Q", qx), ids.gid("Q", qy), a_, b_))
    good = all(x_p == x_q == a_ and y_q == b_ for _, x_p, x_q, y_q, a_, b_ in fixed)
    ok = check(ok, good, "an id on X in P and on Y in Q, X another id in Q, Y seen by Q only -> X one id, "
               "Y keeps its own: " + "; ".join(f"{nw} newer: X #{x_p} / #{x_q}, Y #{y_q}"
                                               for nw, x_p, x_q, y_q, _, _ in fixed))

    # Q moved: people stop being on their lines, the views are learned again (person 0 walks again)
    for k in range(400):
        see(ids, "P", P_CAM, t, {1: (walk(k), look(bases[0]))})
        see(ids, "Q", Q_MOVED, t + 0.01, {1: (walk(k), look(bases[0], 0.05))})
        t += 0.25
    st = ids.overlap.status()["P|Q"]
    d = ids.overlap.distance("P", pt_of(P_CAM, (4.2, 3.5)), "Q", pt_of(Q_MOVED, (4.2, 3.5)))
    d2 = ids.overlap.distance("P", pt_of(P_CAM, (4.2, 3.5)), "Q", pt_of(Q_MOVED, (3.2, 4.6)))
    good = st["trusted"] and d is not None and d <= 1.0 and d2 is not None and d2 > ids.overlap.p.apart_k
    ok = check(ok, good, f"Q moved: learned again ({st}), one person {d and round(d, 2)} tolerances, "
                         f"two {d2 and round(d2, 1)}")
    return ok


def picked_apart_held_at_once(ok):
    """2026-12-08: a box held 95 s in one camera (#5558) and picked 75 s later in the other, which
    had lost it (#5565): one item, one person, when it is the only item in hand in each and the
    two look alike; two items that look different stay two."""
    rng = np.random.default_rng(11)
    base = rng.normal(0, 1, 512)
    base /= np.linalg.norm(base)

    def view(d):                             # one person, seen d away from `base` (another camera)
        r = rng.normal(0, 1, 512)
        r -= (r @ base) * base
        r /= np.linalg.norm(r)
        return (1 - d) * base + np.sqrt(1 - (1 - d) ** 2) * r

    def colours_of(main):
        hs = np.full(72, 0.002, np.float32)
        hs[main] = 1.0
        v = np.full(identity.ITEM_V_BINS, 1.0, np.float32)
        return np.concatenate([hs / hs.sum(), v / v.sum()])
    box = (0, 0, 50, 150)
    for hue_q, alike in ((40, True), (10, False)):
        ids, t = identity.Registry(), 0.0
        for k in range(8):                   # one person, first in P alone (walking in) ...
            got_p = ids.update("P", t, {31: (10 * k, 0, 10 * k + 50, 150)}, {31: view(0.02)})
            ids.update("Q", t, {}, {})
            t += 0.5
        for k in range(8):                   # ... then in Q alone, ~0.29 apart there (as #5558, #5565): two ids
            ids.update("P", t, {}, {})
            got_q = ids.update("Q", t, {41: (10 * k, 0, 10 * k + 50, 150)}, {41: view(0.50)})
            t += 0.5
        ids.update("P", t, {31: box}, {})
        item_p = ids.new_item_id()
        ids.picked("P", "Cam P", item_p, 31, t)
        for _ in range(120):                 # held 60 s in P alone
            ids.update("P", t, {31: box}, {})
            ids.update("Q", t, {41: box}, {})
            ids.item_look("P", item_p, colours_of(40))
            ids.holding("P", t, {item_p: 31}, seen={item_p})
            t += 0.5
        item_q = ids.new_item_id()
        ids.picked("Q", "Cam Q", item_q, 41, t)
        renamed, k = {}, 0
        while k < 12 and not renamed:        # then in hand in both, 6 s at most
            ids.update("P", t, {31: box}, {})
            ids.update("Q", t, {41: box}, {})
            ids.item_look("Q", item_q, colours_of(hue_q))
            ids.holding("P", t, {item_p: 31}, seen={item_p})
            ids.holding("Q", t, {item_q: 41}, seen={item_q})
            renamed.update(ids.renamed("Q"))
            t += 0.5
            k += 1
        two = got_p[31] != got_q[41]
        if alike:
            good = two and renamed == {item_q: item_p} and ids.gid("Q", 41) == ids.gid("P", 31) and k >= 6
            ok = check(ok, good, f"one item held 60 s in P (#{got_p[31]}), picked in Q (#{got_q[41]}), alike: "
                                 f"one item {renamed} after {k * 0.5:.1f} s, one person #{ids.gid('Q', 41)}")
        else:
            good = two and not renamed and ids.gid("Q", 41) != ids.gid("P", 31)
            ok = check(ok, good, f"... the items unlike: two items {sorted(ids.journeys)}, two people "
                                 f"#{ids.gid('P', 31)} #{ids.gid('Q', 41)}")
    return ok


def across_cameras(ok):
    rng = np.random.default_rng(1)

    def look(base):                          # a ReID vector near `base`
        v = base + rng.normal(0, 0.03, base.shape)
        return v / np.linalg.norm(v)
    bases = [b / np.linalg.norm(b) for b in rng.normal(0, 1, (3, 512))]

    def colours_of(main):                    # a made-up item look: most pixels in one hue bin
        hs = np.full(72, 0.002, np.float32)
        hs[main] = 1.0
        v = np.full(identity.ITEM_V_BINS, 1.0, np.float32)
        return np.concatenate([hs / hs.sum(), v / v.sum()])

    def half_seen(base, d=0.35):              # the same person, only partly seen: d away from `base`
        r = rng.normal(0, 1, base.shape)
        r -= (r @ base) * base
        r /= np.linalg.norm(r)
        c = 1.0 - d
        return c * base + np.sqrt(1 - c * c) * r
    ids = identity.Registry()
    t = 0.0
    left, right = (0, 0, 50, 150), (300, 0, 350, 150)
    for _ in range(4):                       # camera A: person 0 (track 1) and person 1 (track 2)
        got_a = ids.update("A", t, {1: left, 2: right}, {1: look(bases[0]), 2: look(bases[1])})
        t += 0.5
    for _ in range(4):                       # camera B: person 0 (track 7), someone new (track 8)
        got_b = ids.update("B", t, {7: left, 8: right}, {7: look(bases[0]), 8: look(bases[2])})
        ids.update("A", t, {1: left, 2: right}, {})
        t += 0.5
    good = got_a[1] != got_a[2] and got_b[7] == got_a[1] and got_b[8] not in (got_a[1], got_a[2])
    ok = check(ok, good, f"one person, two cameras -> one id: A {got_a}, B {got_b}")

    for _ in range(int(ids.p.wait_s / 0.5) + 2):     # in A, a look-alike of person 0 while track 1 is there
        got = ids.update("A", t, {1: left, 2: right, 3: (150, 0, 200, 150)}, {3: look(bases[0])})
        t += 0.5
    ok = check(ok, got[3] not in (None, got_a[1], got_a[2]),
               f"a look-alike while the person is in the picture -> another id: {got}")
    far = bases[1] + 0.45 * rng.normal(0, 1, 512) / np.sqrt(512)     # person 1, a worse look (~0.1 away)
    far /= np.linalg.norm(far)
    t += 1.0                                 # in A, track 2 lost; track 4 starts where it was, one look
    got = ids.update("A", t, {1: left, 3: (150, 0, 200, 150), 4: right}, {4: far})
    ok = check(ok, got[4] == got_a[2], f"a track starting where someone was lost a second ago, alike "
                                       f"-> them at once: {got}")

    item = ids.new_item_id()
    ids.picked("A", "Cam A", item, 1, t)
    guessed = ids.carry_ins("B", "Cam B", t, {7: got_b[7], 8: got_b[8]})     # only the video model's pick
    ids.holding("A", t, {item: 1}, seen={item})                               # A sees the item itself
    ins = ids.carry_ins("B", "Cam B", t, {7: got_b[7], 8: got_b[8]})
    ids.holding("B", t, {item: 7})
    again = ids.carry_ins("B", "Cam B", t, {7: got_b[7]})
    ids.ended("B", item, "placed", t + 1)
    elsewhere = ids.ended_elsewhere("A", [item])
    good = (guessed == [] and ins == [(item, 7, "Cam A")] and again == [] and elsewhere == [(item, "placed", "Cam B")]
            and not ids.journey_open(item))
    ok = check(ok, good, f"picked in A, holder in B -> carried in {ins} once A saw the item itself (not "
                         f"before: {guessed}); put down in B -> ended in A too {elsewhere}")

    # camera C sees only a torso: a new id there; C and A see the same pick -> one person, one item
    for _ in range(4):
        got_c = ids.update("C", t, {9: left}, {9: half_seen(bases[0])})
        ids.update("A", t, {1: left}, {})
        t += 0.5
    t += 4.0
    first = ids.new_item_id()
    ids.picked("A", "Cam A", first, 1, t)
    second = ids.new_item_id()
    same = ids.picked("C", "Cam C", second, 9, t + 0.8)
    before = ids.renamed("C")                # a guessed pick: not yet
    ids.holding("A", t + 1, {first: 1}, seen={first})
    ids.holding("C", t + 1, {second: 9}, seen={second})    # both seen as objects: now
    ren = ids.renamed("C")
    good = (got_c[9] not in (None, got_a[1]) and same == second and before == {}
            and ren == {second: first} and ids.gid("C", 9) == got_a[1])
    ok = check(ok, good, f"a pick seen by two cameras under two ids ({got_a[1]}, {got_c[9]}) -> once both are "
                         f"seen as objects: one person #{ids.gid('C', 9)}, one item {ren}")

    # two items in hand in A already: a pick in C at that moment could be either, not merged
    ids.ended("A", ids.new_item_id(), "placed", t)
    for j in [j for j in ids.journeys.values() if j.state == "held"]:
        ids.ended("A", j.id, "placed", t)
        ids.ended("C", j.id, "placed", t)
    for _ in range(2):
        ids.update("C", t, {9: left, 21: right}, {})
        ids.update("A", t, {1: left, 2: right}, {})
        t += 0.5
    busy = [ids.new_item_id(), ids.new_item_id()]
    ids.picked("A", "Cam A", busy[0], 1, t - 1.5)
    ids.picked("A", "Cam A", busy[1], 2, t - 0.2)
    busy_c = ids.new_item_id()
    got = ids.picked("C", "Cam C", busy_c, 21, t)
    ok = check(ok, got == busy_c, f"a pick in C while two items are in hand in A -> not merged: item {got}")
    for i in busy + [busy_c]:
        for c in ("A", "C"):
            ids.ended(c, i, "placed", t + 1)

    # 2026-11-22: two people in F, one of them (#q) half seen alone in E. #p picks in F, #q in E
    # a moment later: the moment alone must not make #q in E #p (it did: every pick of #q in E
    # then went to #p in F); with the items' looks, unlike -> never joined
    two, t2, rng2 = identity.Registry(), 0.0, np.random.default_rng(7)   # its own draws: the
    # tests after it see the same numbers as before it was added

    def look2(base, d=0.0):
        v = base + rng2.normal(0, 0.03, base.shape)
        v /= np.linalg.norm(v)
        if d:
            r = rng2.normal(0, 1, base.shape)
            r -= (r @ v) * v
            r /= np.linalg.norm(r)
            v = (1.0 - d) * v + np.sqrt(1 - (1.0 - d) ** 2) * r
        return v
    for _ in range(4):
        got_f = two.update("F", t2, {31: left, 32: right}, {31: look2(bases[0]), 32: look2(bases[1])})
        t2 += 0.5
    r = rng2.normal(0, 1, 512)               # E's view: ~0.5 from both, as on 2026-11-22 (0.52, 0.43):
    r -= (r @ bases[0]) * bases[0] + (r @ bases[1]) * bases[1]    # not clearly apart from #p
    seen_e = 0.5 * bases[0] + 0.5 * bases[1] + np.sqrt(0.5) * r / np.linalg.norm(r)
    seen_e /= np.linalg.norm(seen_e)
    for _ in range(8):
        got_e2 = two.update("E", t2, {41: left}, {41: look2(seen_e)})
        two.update("F", t2, {31: left, 32: right}, {})
        t2 += 0.5
    p_item, q_item = two.new_item_id(), two.new_item_id()
    two.picked("F", "Cam F", p_item, 31, t2)
    two.picked("E", "Cam E", q_item, 41, t2 + 0.8)
    for k in range(6):                       # held 3 s at once; looks of the items from the second on
        t2 += 0.5
        two.update("F", t2, {31: left, 32: right}, {})
        two.update("E", t2, {41: left}, {})
        if k:
            two.item_look("F", p_item, colours_of(10))
            two.item_look("E", q_item, colours_of(50))
        two.holding("F", t2, {p_item: 31}, seen={p_item})
        two.holding("E", t2, {q_item: 41}, seen={q_item})
    good = (two.renamed("E") == {} and q_item in two.journeys
            and two.gid("E", 41) not in (None, got_f[31]) and got_f[31] != got_f[32])
    ok = check(ok, good, f"two people in F (#{got_f[31]} picks), one half seen in E (#{got_e2[41]} picks 0.8 s "
                         f"later), the items unlike -> not joined: E #{two.gid('E', 41)}, items "
                         f"{sorted(two.journeys)}")

    # one item in hand in each of P and Q, picked 3 s apart, under two ids: held at once -> one
    for _ in range(4):
        got_p = ids.update("P", t, {31: left}, {31: look(bases[1])})
        got_q = ids.update("Q", t, {41: left}, {41: half_seen(bases[1], 0.4)})
        t += 0.5
    item_p, item_q = ids.new_item_id(), ids.new_item_id()
    ids.picked("P", "Cam P", item_p, 31, t)
    ids.picked("Q", "Cam Q", item_q, 41, t + 4.0)
    t += 4.0
    for _ in range(5):
        ids.update("P", t, {31: left}, {})
        ids.update("Q", t, {41: left}, {})
        ids.holding("P", t, {item_p: 31}, seen={item_p})
        ids.holding("Q", t, {item_q: 41}, seen={item_q})
        t += 0.5
    renamed = ids.renamed("Q")
    good = renamed == {item_q: item_p} and ids.gid("Q", 41) == ids.gid("P", 31) and item_q not in ids.journeys
    ok = check(ok, good, f"one item in hand in P (#{got_p[31]}) and in Q (#{got_q[41]}), held at once -> "
                         f"one item {renamed}, one person #{ids.gid('Q', 41)}")
    ids.ended("P", item_p, "placed", t)

    # a look-alike of person 0 (track 61) seen next to them in A: two people. A half-seen camera E:
    # a new track about as close to both; person 0 is in A right now, the look-alike is not
    twin = half_seen(bases[0], 0.1)
    for _ in range(8):
        got_twin = ids.update("A", t, {1: left, 61: right}, {61: twin})
        t += 0.5
    for _ in range(8):
        got_e = ids.update("E", t, {51: left}, {51: half_seen(bases[0], 0.05)})
        ids.update("A", t, {1: left}, {})
        t += 0.5
    ok = check(ok, got_twin[61] != got_a[1] and got_e[51] == got_a[1],
               f"two look-alikes (#{got_a[1]}, #{got_twin[61]}), a half-seen track as close to both -> "
               f"the one in another camera now: #{got_e[51]}")
    ids.update("E", t + 5, {}, {})

    # an item on its way in A; someone new walks into D holding something, unlike anyone known
    t += 5.0
    ids.update("A", t, {1: left}, {})
    third = ids.new_item_id()
    ids.picked("A", "Cam A", third, 1, t)
    ids.holding("A", t, {third: 1}, seen={third})
    t += 4.0
    ids.ended("A", third, "gone", t)
    for _ in range(4):
        got_d = ids.update("D", t, {11: left}, {11: half_seen(bases[0])})
        t += 0.5
    fourth = ids.new_item_id()
    same = ids.picked("D", "Cam D", fourth, 11, t)
    good = same == third and ids.gid("D", 11) == got_a[1]
    ok = check(ok, good, f"carried out of A, someone new in D holding something (looks half alike: "
                         f"#{got_d[11]}) -> #{ids.gid('D', 11)} with item {same} (was {fourth})")

    # two items in hand in each of R and S: which is which by what they look like
    def colours(main, k=1.0):                # a made-up item look: most pixels in one hue bin
        hs = np.full(72, 0.002, np.float32)
        hs[main] = k
        v = np.full(identity.ITEM_V_BINS, 1.0, np.float32)
        return np.concatenate([hs / hs.sum(), v / v.sum()])
    items_r = [ids.new_item_id(), ids.new_item_id()]
    items_s = [ids.new_item_id(), ids.new_item_id()]
    for k, i in enumerate(items_r):
        ids.picked("R", "Cam R", i, 90 + k, t)
    for k, i in enumerate(items_s):
        ids.picked("S", "Cam S", i, 95 + k, t + 1.0)
    for _ in range(5):
        ids.holding("R", t, {items_r[0]: 90, items_r[1]: 91}, seen=set(items_r))
        ids.holding("S", t, {items_s[0]: 95, items_s[1]: 96}, seen=set(items_s))
        ids.item_look("R", items_r[0], colours(10))
        ids.item_look("R", items_r[1], colours(50))
        ids.item_look("S", items_s[0], colours(50))       # S's first looks like R's second
        ids.item_look("S", items_s[1], colours(10))
        t += 0.5
    for _ in range(5):                       # one merge per look: let both happen
        ids.holding("R", t, {items_r[0]: 90, items_r[1]: 91}, seen=set(items_r))
        ids.holding("S", t, {i: 95 + k for k, i in enumerate(items_s)}, seen=set(items_s))
        t += 0.5
    ren = ids.renamed("S")
    ok = check(ok, ren == {items_s[0]: items_r[1], items_s[1]: items_r[0]},
               f"two items in hand in each of two cameras -> matched by their colours: {ren}")
    for i in items_r:
        for c in ("R", "S"):
            ids.ended(c, i, "placed", t)

    # saved and read back (a restart): the same person is known again in A
    import tempfile
    path = os.path.join(tempfile.mkdtemp(), "identities.npz")
    ids.save(path)
    again = identity.Registry()
    n = again.load(path, t)
    for _ in range(4):
        back = again.update("A", t, {81: left}, {81: look(bases[1])})
        t += 0.5
    item_next = again.new_item_id()
    ok = check(ok, n >= 3 and back[81] == ids.gid("A", 2) and item_next >= ids.next_item,
               f"saved, read back after a restart: {n} people; person 1 back in A -> #{back[81]}; "
               f"the next item id goes on ({item_next})")

    tracker = item_tracker.ItemTracker()     # the camera's side: follow it from the hand, end it
    for k in range(5):
        tracker.update(k / FPS, frame(), [(1, person(), (60, 40, 230, 290))])
    ev = tracker.carry_in(5 / FPS, 1, 41, "Cam A")
    tr = tracker.follow.trails[0] if tracker.follow.trails else None
    snap = tracker.follow.snapshot(W, H)
    end = tracker.finish_elsewhere(6 / FPS, 41, "placed", "Cam B")
    good = (kinds(ev) == ["carried_in"] and tr is not None and tr.item.id == 41 and snap[0]["from"] == "Cam A"
            and kinds(end) == ["placed"] and tr.state == "placed" and tr.item.ended_in == "Cam B")
    ok = check(ok, good, f"carried in from Cam A -> followed as item 41 from the hand ({kinds(ev)}); "
                         f"put down in Cam B -> ended here ({kinds(end)})")
    return ok


def faces_blurred(ok):
    """nvr/privacy: head boxes from the pose keypoints (face seen, seen from behind, no keypoint at all),
    and the blur changes the picture inside them only."""
    from nvr import privacy

    def box(kp, x1=60, y1=40, x2=140, y2=295):
        return {"x1": x1 / W, "y1": y1 / H, "x2": x2 / W, "y2": y2 / H,
                "keypoints": [[x / W, y / H, c] for x, y, c in kp.tolist()]}

    front = privacy.faces_of([box(person(face="front"))], W, H)
    back = person()
    back[:5] = 0                                     # face hidden: shoulders only
    behind = privacy.faces_of([box(back)], W, H)
    none = privacy.faces_of([box(np.zeros((17, 3), np.float32))], W, H)

    def holds(r, x, y):
        return r[0] * W <= x <= r[2] * W and r[1] * H <= y <= r[3] * H

    good = (len(front) == 1 and all(holds(front[0], x, y) for x, y in ((100, 60), (82, 58), (118, 58)))
            and len(behind) == 1 and behind[0][3] * H <= 105 and holds(behind[0], 100, 70)
            and len(none) == 1 and holds(none[0], 100, 50))
    img = frame()
    before = img.copy()
    privacy.blur(img, front)
    x1, y1, x2, y2 = (int(front[0][0] * W), int(front[0][1] * H), int(front[0][2] * W) + 1, int(front[0][3] * H) + 1)
    inside = np.abs(img[y1:y2, x1:x2].astype(int) - before[y1:y2, x1:x2]).mean()
    outside = img.copy()
    outside[y1:y2, x1:x2] = before[y1:y2, x1:x2]
    good = good and inside > 0.5 and np.array_equal(outside, before)
    return check(ok, good, f"head boxes: face seen {front}, from behind {behind}, no keypoint {none}; "
                           f"the blur changes {inside:.1f} levels inside, nothing outside")


def clip_blurred_for_telegram(ok):
    """A clip is written with where the faces are (<clip>.faces.json); the copy for Telegram is blurred
    there and nowhere else, a frame with no faces known is blurred whole; a clip without its faces file
    gives no copy; deleting the clip removes the faces file too."""
    import tempfile

    import cv2

    from nvr import privacy
    from nvr.cameras import encode_segments
    from nvr.store import ClipStore

    face = [0.40, 0.20, 0.60, 0.50]
    frames = []
    for k in range(30):                                # 2 s at 15 fps; the second second: faces not known
        yy, xx = np.mgrid[0:H, 0:W]
        img = np.where(((yy // 6 + xx // 6 + k // 8) % 2)[..., None] == 1, 230, 25).astype(np.uint8).repeat(3, 2)
        img = np.ascontiguousarray(img)                  # a fine checkerboard: a blur shows anywhere
        frames.append((k / FPS, cv2.imencode(".jpg", img)[1].tobytes(), [], [face] if k < 15 else None))
    with tempfile.TemporaryDirectory() as d:
        store = ClipStore(d)
        _, rel = store.new_file("cam", 0)
        path = os.path.join(d, rel)
        encode_segments([(frames, 0.0, 2.0, None)], FPS, path)
        timeline = privacy.load_faces(path)
        copy = privacy.blurred_copy(path, os.path.join(d, "tg.mp4"))

        def read(p):
            cap = cv2.VideoCapture(p)
            out = []
            while True:
                got, img = cap.read()
                if not got:
                    break
                out.append(img.astype(int))
            cap.release()
            return out

        a, b = read(path), read(copy) if copy else []
        n = min(len(a), len(b))
        fx1, fy1, fx2, fy2 = int(0.45 * W), int(0.25 * H), int(0.55 * W), int(0.45 * H)
        face_diff = np.mean([np.abs(a[k][fy1:fy2, fx1:fx2] - b[k][fy1:fy2, fx1:fx2]).mean() for k in range(3, 10)]) if n else 0
        rest_diff = np.mean([np.abs(a[k][200:280, 20:120] - b[k][200:280, 20:120]).mean() for k in range(3, 10)]) if n else 99
        whole_diff = np.mean([np.abs(a[k][200:280, 20:120] - b[k][200:280, 20:120]).mean() for k in range(20, 27)]) if n else 0
        os.remove(privacy.faces_path(path))
        no_faces = privacy.blurred_copy(path, os.path.join(d, "tg2.mp4"))
        privacy.save_faces(path, timeline)
        store.add({"id": "x", "startedAt": 0, "review": "pending", "file": rel})
        store.delete("x")
        left = os.path.exists(path) or os.path.exists(privacy.faces_path(path))
    good = (timeline is not None and timeline[0][1] == [face] and timeline[-1][1] == privacy.WHOLE and n >= 28
            and face_diff > 8 and rest_diff < 4 and whole_diff > 8 and no_faces is None and not left)
    return check(ok, good, f"clip for Telegram: faces file {len(timeline or [])} entries; copy {n} frames, "
                           f"face changed {face_diff:.1f}, elsewhere {rest_diff:.1f}, no faces known -> "
                           f"whole picture {whole_diff:.1f}; no faces file -> {no_faces}; deleted with the clip: {not left}")


def clip_access_log(ok):
    """nvr/privacy.AccessLog: who opened, reviewed, deleted which clip; the same account opening the
    same clip again within a minute is one entry; newest first; kept across a restart."""
    import tempfile

    from nvr import privacy
    with tempfile.TemporaryDirectory() as d:
        log = privacy.AccessLog(d)
        clip = {"id": "c1", "cameraName": "Camera 1", "startedAt": 0}
        t = 1_000_000.0
        log.add("view", clip, "an", now=t)
        log.add("view", clip, "an", now=t + 20)          # again within a minute: not logged
        log.add("view", clip, "binh", now=t + 30)
        log.add("review", clip, "binh", "confirmed", now=t + 40)
        log.add("view", clip, "an", now=t + 200)         # later: logged
        log.add("delete", clip, "", now=t + 300)         # no name sent: "unknown"
        again = privacy.AccessLog(d).recent()
    got = [(e["action"], e["user"]) for e in again]
    good = (got == [("delete", "unknown"), ("view", "an"), ("review", "binh"), ("view", "binh"), ("view", "an")]
            and again[0]["clip"].startswith("Camera 1") and again[2]["detail"] == "confirmed")
    return check(ok, good, f"clip access log, newest first, after a restart: {got}")


if __name__ == "__main__":
    main()
