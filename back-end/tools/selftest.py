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
from tracking import identity, item_tracker  # noqa: E402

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
    ok = across_cameras(ok)
    ok = notifications(ok)
    ok = sensor_device(ok)
    ok = climate_notifications(ok)
    raise SystemExit(0 if ok else 1)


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


if __name__ == "__main__":
    main()
