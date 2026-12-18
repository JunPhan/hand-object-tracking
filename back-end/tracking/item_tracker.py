"""
item_tracker.py — what each person picked up, and where it went.

Per person (one camera's track id):

    a pick (hand_model's Hands23 seeing an object held)
                                -> an item, followed from there (follow)
    held                        -> its way: the held object's place (Hands23),
                                   else its box (item_models), else the hand
    put down                    -> "placed" there (Hands23 sees the hand empty,
                                   the item's box rests, or the hand stood still
                                   where something new lies)
    out of the picture holding it -> "carried out"

A track id lost and found again moments later, dressed the same, is the same
person: their items go with them.
"""

import time
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from pose import skeleton  # Body, person_mask
from tracking import follow
from tracking import knobs
from tracking import palette as pal

STALE_S = 3.0
REJOIN_S = 3.0          # a new track id this soon after one was lost ...
REJOIN_DIST = 0.6       # ... and this close (box heights) is the same person: the items carry over
REJOIN_COLOR = 14.0     # ... and dressed alike (median Lab distance of the clothes, both ways)
EVENTS_KEPT = 10000      # the newest events kept: a server running for days would otherwise grow without end
SAME_HOLD_R = 1.0       # a pick this close (torso lengths) to where an item someone else holds is ...
SAME_HOLD_BOX = 1.0     # ... or this close (its box's longer side; 23/11: a third pick of the jug 117 px off, its box 148) ...
SAME_HOLD_S = 1.0       # ... now or this recently, is that item: the same object cannot be in two
                        # hands at one place. The pose model boxed one arm reaching in from outside
                        # the picture as 2-4 people at once (23/11: one jug, 2-3 items); an arm
                        # alone has no torso to measure (40 px), so the item's size counts too
REPICK_S = 2.0          # a pick by the person who put an item down at most this long before, as
                        # close as SAME_HOLD_R / SAME_HOLD_BOX to where it lies: that item in hand again,
                        # its way goes on ("repick"). 2026-11-25: a bottle let go at Camera 4's edge and
                        # taken again 0.9 s later became a second item (items 44 and 45)


REPICK_UNSEEN_S = 6.0   # ... this long when a rule said "put down" (its box at rest, the hand at rest
                        # then gone) and the hand model never saw the hand empty: it may never have left
                        # the hand. 2026-12-02 15:46: a black can held to a black shirt, its box stuck on
                        # the door frame; the holder crouched, the hand left the box: "put down" there,
                        # taken again 4.7 s later 0.12 W off, one can became items 105 and 106
REPICK_SIZE = 4.0       # ... taken again right there (REPICK_SIZE_R torso lengths), its box this many times
REPICK_SIZE_R = 0.25    # larger or smaller at most: a small thing turned in the fingers is boxed with more
                        # or less hand (2026-11-30 20:03: let go, taken again 0.3 s later 13 px off, its
                        # box 3x the last one: a new number every time). Farther: 2.5 (a plate beside a
                        # flask just let go is another thing, 2026-11-26)
REPICK_SPOT_S = 120.0   # ... and later (while its dot shows), by anyone: a pick where an item lies, of
REPICK_SPOT_D = 0.6     # its size, within this share of SAME_HOLD_R / SAME_HOLD_BOX: that item again.
                        # 2026-11-30 15:35-15:36: a mouse moved about by #1549 became items 591, 593,
                        # 594, 596, 597, 598 (a new number for every grip on it). The distance is to the
                        # nearest of where its dot is, its box, and where it was let go (2026-12-01 02:01:
                        # a mouse let go and taken again 48 px from its dot, a new number each time)
DROP_S = 5.0            # dropped: let go by this person at most this long before, the pick lower in the
DROP_R = 3.0            # picture (it fell: DROP_FALL torso lengths at least) and within DROP_R of where it
DROP_FALL = 0.5         # was let go, of its size when both are known: that item, picked up off the floor
                        # (2026-12-01 02:01:35: a mouse dropped to the floor, its dot stayed in mid-air
                        # where the hand let go, and picked up there it became a new item)


def _iou(a, b):
    """Intersection over union of two boxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _same_size(a, b, apart=2.5):
    """Two object boxes of about one size (areas less than `apart` times apart)?"""
    aa = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return max(aa, ab) / min(aa, ab) < apart


def _one_body(a, b):
    """Two person boxes of one body (one person boxed twice): overlapping a lot
    (IoU >= 0.4), the smaller mostly (>= 85 %) inside the larger."""
    if a is None or b is None:
        return False
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    aa, bb = (a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])
    if aa <= 0 or bb <= 0:
        return False
    return inter / (aa + bb - inter) >= 0.4 and inter / min(aa, bb) >= 0.85


@dataclass
class Item:
    id: int
    tid: int
    hand: str
    t_pick: float
    point: tuple
    certain: bool                 # a model saw the pick
    look: object = None           # Palette of the item, when known (follow checks a put-down spot by it)
    status: str = "taken"         # taken | placed | gone
    evidence: list = field(default_factory=list)   # what saw it: hands23, carried in
    held_side: str | None = None  # the hand that holds it now, when known
    via_hands: bool = False       # the hand model (Hands23) sees it held: its way and put-down come from there
    hold_id: int | None = None    # ... on that hold (hand_model.HoldWatch: one a hand), whose looks are its own
    came_from: str | None = None  # carried into this picture from that camera (identity.Registry)
    t_carry: float | None = None  # ... at this time
    ended_in: str | None = None   # its way ended in that camera (put down there, or carried on)

    @property
    def open(self):
        return self.status == "taken"


@dataclass
class Person:
    tid: int
    first_seen: float
    last_seen: float
    items: list = field(default_factory=list)
    torso: float = 40.0                             # px, last measured (follow scales by it)
    box: tuple = (0, 0, 0, 0)                       # last box
    aliases: list = field(default_factory=list)     # earlier track ids of the same person
    self_look: deque = field(default_factory=lambda: deque(maxlen=10))  # Lab pixels of clothes / arms
    seen_now: bool = False
    tips: dict = field(default_factory=dict)        # side -> deque of (t, x, y), hand tips (follow)
    kp: object = None                               # last keypoints (17 x 3)
    first_box: tuple = None                         # where this track was first seen

    def open_items(self):
        return [i for i in self.items if i.open]


BACK_EDGE = 0.1          # an item carried back into the picture: its holder came in this share of the
                         # picture from an edge ...
BACK_NEAR = 2.0          # ... or this many torso lengths from where it was last seen (lost behind
                         # something, back in sight)
OWN_FACE_R = 0.35        # torso lengths round the face keypoints: the holder's own face
OWN_CHEST = 0.6          # the chest: shoulders down this share of the way to the hips
OWN_HEAD = 0.8           # the head, hair and collar: from the shoulders up this many torso lengths ...
OWN_HEAD_W = 0.15        # ... the shoulders' width and this much more each side
OWN_ARM_R = 0.08         # the forearm and the cuff: this close to the elbow-wrist line, short of the wrist
OWN_ARM_U = 0.85         # ... (this share of the way from the elbow: a thing held by the wrist is not)
OWN_SHARE = 0.6          # an object box this much on them is their own body or clothes
OWN_LATE_S = 60.0        # a hold first seen on its holder's own body is a pick once a look of it is off
                         # them, within this long (an item held up to the face, then lowered): until
                         # 2026-12-08 that hold was dropped for good (a box held to the face of a man
                         # close to the camera, then carried, was never picked)


def _pixels_under(img, pts, draw, pad=4):
    """img's pixels under a mask drawn by draw(mask, offset) around the points pts
    (N, 2) int32, in the frame's row order. Drawn on a crop of the frame around the
    points (pad px more, for line widths) instead of a frame-sized mask: the same
    pixels in the same order, without clearing and scanning the whole frame for
    every person on every frame. Points near or past the border: the whole frame,
    as before (the drawing clipped exactly as it was)."""
    h, w = img.shape[:2]
    x0, y0 = pts.min(axis=0) - pad
    x1, y1 = pts.max(axis=0) + pad + 1
    if x0 >= 0 and y0 >= 0 and x1 <= w and y1 <= h:
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        draw(m, np.int32([x0, y0]))
        return img[y0:y1, x0:x1][m > 0]
    m = np.zeros((h, w), np.uint8)
    draw(m, np.int32([0, 0]))
    return img[m > 0]


def _on_own_body(person, pt, box):
    """Is the object the hand model (or VitTrack) sees held on the holder's own
    body: face, head and hair, collar, chest, forearm and cuff (a hand
    scratching the face, pulling at the shirt or the collar, a box slid onto
    the sleeve)? 2026-11-28 17:31: a man touched his forehead and his shirt:
    items 269-271 put down on him. 2026-12-01 15:03: #1953's items 84 and 86
    boxed on his collar, his hair and his cuff, their ways a tangle over him."""
    kp = person.kp
    if kp is None or knobs.off("ownbody"):
        return False
    kp = np.asarray(kp, np.float32)
    torso = max(person.torso, 1.0)
    good = kp[:, 2] >= 0.3
    pts = [pt] if box is None else [pt, *[(x, y) for x in np.linspace(box[0], box[2], 5)
                                         for y in np.linspace(box[1], box[3], 5)]]
    face = kp[:5][good[:5], :2]
    chest = head = None
    if good[5] and good[6]:
        sh = kp[[5, 6], :2]
        if good[11] and good[12]:
            hip = kp[[11, 12], :2]
        else:                                 # hips hidden (behind the desk): a torso down
            hip = sh + np.float32([0.0, torso])
        low = sh + OWN_CHEST * (hip - sh)
        chest = np.float32([sh[0], sh[1], low[1], low[0]])
        down = (hip - sh).mean(axis=0)
        down = down / max(float(np.hypot(*down)), 1e-3)
        side = (sh[1] - sh[0]) / max(float(np.hypot(*(sh[1] - sh[0]))), 1e-3)
        a, b = sh[0] - OWN_HEAD_W * torso * side, sh[1] + OWN_HEAD_W * torso * side
        up = -OWN_HEAD * torso * down
        head = np.float32([a, b, b + up, a + up])
    arms = [(kp[e, :2], kp[w, :2]) for e, w in ((7, 9), (8, 10)) if good[e] and good[w]]

    def on_arm(p):
        for e, w in arms:
            d = w - e
            n = float(d @ d)
            if n < 1.0:
                continue
            u = float((np.float32(p) - e) @ d) / n
            if 0.0 <= u <= OWN_ARM_U and np.hypot(*(e + u * d - np.float32(p))) <= OWN_ARM_R * torso:
                return True                   # on the forearm, up to the wrist (not the hand past it)
        return False

    def on(p):
        if len(face) and np.hypot(face[:, 0] - p[0], face[:, 1] - p[1]).min() <= OWN_FACE_R * torso:
            return True
        q = (float(p[0]), float(p[1]))
        if chest is not None and cv2.pointPolygonTest(chest, q, False) >= 0:
            return True
        if head is not None and cv2.pointPolygonTest(head, q, False) >= 0:
            return True
        return on_arm(p)

    if not on(pt):
        return False
    return box is None or np.mean([on(p) for p in pts[1:]]) >= OWN_SHARE


class ItemTracker:
    def __init__(self, follow_params=None, vision=None, hands=None, item_ids=None):
        """vision: item_models.Vision, to see the items themselves (None: the hand stands for them).
        hands: hand_model.HandsFeed: the hand model (Hands23) says which hand
        holds an object and where that object is: a pick, the item's way, and
        where the hand let it go. Without it, nothing is ever picked up: pose only.
        item_ids: () -> a new item id (the server's identity.Registry: unique
        across cameras); by default 1, 2, 3... for this tracker."""
        self.hands = hands
        self.ms = {}                # ms per stage of update() since the last look (--debug-timing)
        self.hold = None
        if hands is not None:
            from tracking import hand_model
            self.hold = hand_model.HoldWatch()
        self.follow = follow.Follower(follow_params, vision)
        # an item's box (VitTrack, YOLOE) on its holder's own body is not the item
        self.follow.own_body = lambda person, b: _on_own_body(person, ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), b)
        self.follow.same_body = self._same_clothes
        self.people = {}
        self.alias = {}         # lost track id -> the id the person goes by now
        self.next_item = 1
        self.item_ids = item_ids
        self.events = deque(maxlen=EVENTS_KEPT)   # the newest events (dicts)
        self.blind = None       # uint8 mask of pixels the camera does not see (warp borders), or None
        self.own_holds = {}     # hold id -> when its pick was seen on the holder's own body

    # ------------------------------------------------------------------
    def update(self, t, img_bgr, people, img_full=None):
        """people: [(tid, kp17 (17, 3), box (x1, y1, x2, y2))].
        img_full: the same frame at a higher resolution (img_bgr is then a
        downscaled copy; coordinates stay img_bgr's), for the item models.
        -> events of this frame. self.ms: ms per stage (--debug-timing)."""
        out = []
        ms, t0 = self.ms, time.perf_counter()

        def lap(name):
            nonlocal t0
            t1 = time.perf_counter()
            ms[name] = ms.get(name, 0.0) + (t1 - t0) * 1000
            t0 = t1

        img_lab = pal.lab(img_bgr)
        bodies = {tid: skeleton.Body(kp) for tid, kp, _ in people}
        covered = skeleton.person_mask(img_bgr.shape, [
            (kp, box, bodies[tid].torso if bodies[tid].ok else None) for tid, kp, box in people])
        if self.blind is not None:
            covered = cv2.bitwise_or(covered, self.blind)

        # 1. who is who (a lost track rejoins with its items)
        for p in self.people.values():
            p.seen_now = False
        for tid, kp, box in people:
            if tid in self.people:
                self.people[tid].seen_now = True
        for tid, kp, box in people:
            person = self.people.get(tid)
            if person is None:
                person = self._rejoin(t, tid, kp, box, img_lab, out) or Person(tid, t, t)
                self.people[tid] = person
                person.seen_now = True
            person.last_seen, person.box, person.kp = t, tuple(float(v) for v in box), kp
            if person.first_box is None:
                person.first_box = person.box
            self.follow.tips(t, person, kp)
            if bodies[tid].ok:
                person.torso = float(bodies[tid].torso)
                self._sample_self(person, kp, img_lab)
        lap("people")

        # 2. the hand model: an object held in a hand, where it is, when it is let go
        if self.hands is not None:
            full = img_full if img_full is not None else img_bgr
            if people:                   # nobody there: the GPU has better things to do
                # the whole frame: a crop around the hands, or looking only while a
                # hand moves, both lost put-downs on the lab video (6/6 -> 4/6)
                self.hands.submit(t, full, img_bgr.shape[1] / full.shape[1])
            keyed = [(id(self.people[tid]), kp, bodies[tid].torso if bodies[tid].ok else None, box)
                     for tid, kp, box in people]
            for ev in self.hold.update(t, keyed, self.hands.take()):
                out += self._hold_event(t, ev)
        lap("hands23")

        # 3. items on the move: the hand that holds each, and where it is put down
        seen = {id(self.people[tid]): (kp, bodies[tid].torso if bodies[tid].ok else 40.0, self.people[tid])
                for tid, kp, _ in people}
        for tr, how, point in self.follow.update(t, img_lab, covered, seen, img_bgr, img_full):
            if how == "placed" and not self.follow.is_moved(tr):
                how = "still"                       # put down where it was taken: never on the move
                if tr in self.follow.trails:
                    self.follow.trails.remove(tr)
            out += self._follow_end(t, tr, how)
        for tr, holder, side, tip, box in self.follow.reheld:
            out += self._rehold(t, tr, holder, side, tip, box)
        for tr, old in self.follow.reattached:      # a new track id holds an item of a lost one
            if tr.item in old.items:
                old.items.remove(tr.item)
            if tr.item not in tr.person.items:
                tr.person.items.append(tr.item)
            tr.item.hold_id = None                  # the old one's hold: the new one's next hold takes it
            # Most likely the same person under a new id: what they looked like
            # carries over. Looks the new id learned meanwhile came from a hand
            # holding the item and would hide it.
            new = tr.person
            if old.self_look:
                new.self_look = deque(old.self_look, maxlen=old.self_look.maxlen)
            else:
                new.self_look.clear()
            out.append(self._event(t, "handover", tr.person, item=tr.item.id, was=int(old.tid)))
        lap("follow")

        # 4. people who left
        for person in list(self.people.values()):
            if t - person.last_seen > STALE_S:
                self.follow.person_left(t, person)
                out.append(self._event(t, "left", person, **self.summary(person)))
                del self.people[person.tid]
        self.events += out
        return out

    # ------------------------------------------------------------------
    def _rejoin(self, t, tid, kp, box, img_lab, out):
        """A new track id close to where a person holding items was lost
        moments ago, and dressed the same, is that person (the detector drops
        people who crouch or turn). Two people side by side differ in clothes."""
        if knobs.off("rejoin"):
            return None
        cx, cy, h = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, max(1.0, box[3] - box[1])
        new_px = self._torso_pixels(kp, img_lab)
        best, best_d = None, REJOIN_DIST
        for p in self.people.values():
            if p.seen_now or t - p.last_seen > REJOIN_S or not p.items:
                continue
            px, py = (p.box[0] + p.box[2]) / 2, (p.box[1] + p.box[3]) / 2
            d = np.hypot(cx - px, cy - py) / max(h, p.box[3] - p.box[1])
            if d >= best_d or self._clothes_differ(p, new_px):
                continue
            best, best_d = p, d
        if best is None:
            return None
        old = best.tid
        del self.people[old]
        best.aliases.append(old)
        best.tid = tid
        self.alias[old] = tid
        for k, v in list(self.alias.items()):
            if v == old:
                self.alias[k] = tid
        out.append(self._event(t, "rejoin", best, was=int(old)))
        return best

    def _torso_pixels(self, kp, img_lab, limit=400):
        idx = [5, 6, 12, 11]
        if (kp[idx, 2] < 0.3).any():
            return None
        poly = np.int32(kp[idx, :2])
        px = _pixels_under(img_lab, poly, lambda m, o: cv2.fillPoly(m, [poly - o], 255))
        if len(px) > limit:
            px = px[np.random.default_rng(0).choice(len(px), limit, replace=False)]
        return px if len(px) >= 20 else None

    def _clothes_differ(self, person, new_px):
        """True when both clothes are known and clearly differ. Unknown = no objection."""
        if new_px is None or not person.self_look:
            return False
        old_px = np.concatenate(list(person.self_look))
        old_pal = pal.Palette.of(old_px, k=4, min_share=0.1)
        new_pal = pal.Palette.of(new_px, k=4, min_share=0.1)
        if old_pal is None or new_pal is None:
            return False
        d = max(float(np.median(old_pal.dist(new_px))), float(np.median(new_pal.dist(old_px))))
        return d > REJOIN_COLOR

    def _same_clothes(self, old, new):
        """Dressed alike, both seen? (a handover goes to the same body under a
        new id, never to someone passing in front)"""
        if not old.self_look or not new.self_look:
            return False
        return not self._clothes_differ(old, np.concatenate(list(new.self_look)))

    def _person_of(self, tid):
        return self.people.get(self.alias.get(tid, tid))

    def _sample_self(self, person, kp, img_lab):
        """Clothes and arms, while the hands hold nothing (an item in hand would become "self")."""
        if person.open_items():
            return
        good = kp[:, 2] >= 0.3
        idx = [5, 6, 12, 11]
        poly = np.int32(kp[idx, :2]) if good[idx].all() else None
        arms = [(np.int32(kp[a, :2]), np.int32(kp[b, :2]))
                for a, b in ((5, 7), (6, 8), (7, 9), (8, 10)) if good[a] and good[b]]
        if poly is None and not arms:
            return

        def draw(m, o):
            if poly is not None:
                cv2.fillPoly(m, [poly - o], 255)
            for a, b in arms:
                cv2.line(m, tuple(a - o), tuple(b - o), 255, 3)

        pts = np.concatenate([poly if poly is not None else np.empty((0, 2), np.int32)]
                             + [np.stack(ab) for ab in arms])
        px = _pixels_under(img_lab, pts, draw)
        if len(px) > 400:
            px = px[np.random.default_rng(0).choice(len(px), 400, replace=False)]
        if len(px):
            person.self_look.append(px)

    def _hold_event(self, t, ev):
        """The hand model (hand_model.HoldWatch): a person started holding an
        object (pick), holds it at a place (hold), let it go (put) -> events."""
        person = next((q for q in self.people.values() if id(q) == ev["key"]), None)
        if person is None:
            return []
        pt = ev["point"]
        followed = [it for it in person.open_items()
                    if it.via_hands and (tr := self.follow.trail_of(it)) is not None and tr.active]
        hold = ev.get("hold")
        if ev["kind"] == "pick":
            # an item carried in from another camera, seen in the hand now: that item
            twin = [it for it in person.open_items()
                    if not it.via_hands and it.came_from is not None
                    and (tr := self.follow.trail_of(it)) is not None and tr.active]
            if twin:
                it = max(twin, key=lambda i: i.t_pick)
                it.via_hands, it.hold_id = True, hold
                it.evidence.append("hands23")
                if it.came_from is not None and ev["side"]:
                    it.hand = it.held_side = ev["side"]   # now the hand holding it is known
                self.follow.held_at(it, ev["t"], pt, ev["box"])
                return []
            if _on_own_body(person, pt, ev["box"]):
                print(f"[item] #{person.tid}: a hold on their own body (face, hair, collar, chest, cuff) at "
                      f"({pt[0]:.0f}, {pt[1]:.0f}), not a pick (yet: a look of it off them is)")
                if hold is not None:
                    self.own_holds[hold] = ev["t"]
                return []
            own = self._held_by_self(person, pt, ev["t"], ev["box"])
            if own is not None:
                # what they already hold, seen on another hold (the other hand, a new grip): the
                # same item, not a second one (2026-12-01 15:22: a power bank held by #1998 was
                # items 125 and 138; let go, 138 lay down and 125's box went on with the hand)
                own.hold_id = hold
                self.follow.held_at(own, ev["t"], pt, ev["box"])
                print(f"[item] #{person.tid}: a pick on item {own.id}, which they hold already: the same object")
                return []
            same = self._held_by_twin(person, pt, ev["t"], ev["box"])
            if same is not None:            # the object the other box's hand already holds
                it, tr = same
                old = tr.person
                if it in old.items:
                    old.items.remove(it)
                person.items.append(it)
                it.tid, it.hold_id = person.tid, hold
                tr.person, tr.person_gone, tr.t_gone = person, False, None
                self.follow.held_at(it, ev["t"], pt, ev["box"])
                return [self._event(t, "handover", person, item=it.id, was=int(old.tid))]
            back = self._just_put(person, pt, ev["t"], ev["box"])
            if back is not None:            # the item this person let go of right here a moment ago
                it = back.item
                for p in self.people.values():
                    if it in p.items and p is not person:
                        p.items.remove(it)
                it.status, it.tid, it.via_hands, it.hold_id = "taken", person.tid, True, hold
                if it not in person.items:
                    person.items.append(it)
                self.follow.reopen(t, back, person, ev["side"] or it.hand, pt)
                self.follow.held_at(it, ev["t"], pt, ev["box"])
                return [self._event(t, "repick", person, item=it.id, point=[round(pt[0], 1), round(pt[1], 1)],
                                    at=round(ev["t"], 2), by="hands23", **_put_before(back))]
            it = Item(self._new_id(), person.tid, ev["side"] or "right", ev["t"], tuple(pt), True,
                      evidence=["hands23"], via_hands=True, hold_id=hold)
            person.items.append(it)
            tr = self.follow.start(t, person, it, float("inf"), person.torso)  # the way: the object's places only
            if not ev.get("late"):
                # to tell a touch from a pick, once the hand leaves (a late pick is seen in
                # the hand away from where it was taken: its place is not known)
                self.follow.mark_origin(tr, ev["box"])
            self.follow.held_at(it, ev["t"], pt, ev["box"])
            return [self._event(t, "pick", person, item=it.id, hand=ev["side"],
                                point=[round(pt[0], 1), round(pt[1], 1)], at=round(ev["t"], 2), by="hands23")]
        # hold / put: the item on that hold; one of no hold yet (carried in, handed over
        # by another camera's look) when none is. A hold that is no item (on their own
        # face, or never moved) says nothing of another hand's item
        for h in [h for h, t0 in self.own_holds.items() if ev["t"] - t0 > OWN_LATE_S]:
            del self.own_holds[h]                  # on them all along (a hand at the chin): no item
        if hold is not None and hold in self.own_holds:
            if ev["kind"] == "put":
                del self.own_holds[hold]           # let go on them (a face scratched): no item
                return []
            if ev["kind"] != "hold" or pt is None or _on_own_body(person, pt, ev["box"]):
                return []                          # still on them (an empty look: a flicker, or let go)
            del self.own_holds[hold]
            print(f"[item] #{person.tid}: the hold first seen on their own body is off them at "
                  f"({pt[0]:.0f}, {pt[1]:.0f}): a pick")
            return self._hold_event(t, {**ev, "kind": "pick", "late": True})
        if ev["kind"] == "empty":                   # only that hold's own item: an empty hand says
            followed = [i for i in followed if i.hold_id == hold]   # nothing of another hand's
        mine = ([i for i in followed if i.hold_id == hold] or [i for i in followed if i.hold_id is None]
                if hold is not None else followed)
        if not mine:
            return []
        it = max(mine, key=lambda i: i.t_pick)
        if it.hold_id is None:
            it.hold_id = hold                       # from now on, that hold's
        if ev["kind"] == "empty":                   # the hand that holds it, seen empty
            self.follow.empty_at(it, ev["t"])
            return []
        if ev["kind"] == "hold":
            if pt is not None and _on_own_body(person, pt, ev["box"]):
                return []                           # boxed on their collar, hair, sleeve: not the item
            self.follow.held_at(it, ev["t"], pt, ev["box"])
            return []
        tr = self.follow.trail_of(it)               # put: the way ends where the object was let go
        tr.path = [q for q in tr.path if q[0] <= ev["t"] + 1e-3] or tr.path[:1]
        if not self.follow.is_moved(tr):
            # let go where it was taken, its way never away from there: a hand at rest or
            # moving about (typing, talking), not an item on the move. No item, no number
            self.follow.trails.remove(tr)
            return self._follow_end(t, tr, "still")
        big = self.follow.too_big(ev["box"])
        if pt is None or big:               # a box over much of the picture is not the object
            pt = tr.path[-1][1:]
        elif _on_own_body(person, pt, ev["box"]):
            # let go "on their chest": the hand model's box slid onto the holder (2026-12-01
            # 15:26:53: item 138, a mouse let go on the desk, its dot on the man's chest).
            # Where its box is, or the way's last point off them
            alt = None
            if tr.box is not None:
                bc = ((tr.box[0] + tr.box[2]) / 2, (tr.box[1] + tr.box[3]) / 2)
                if not _on_own_body(person, bc, tr.box):
                    alt = bc
            if alt is None:
                alt = next((q[1:] for q in reversed(tr.path) if not _on_own_body(person, q[1:], None)), None)
            if alt is not None:
                pt, big = alt, True          # (big: the hand model's box is not where it lies)
        # slipped out of the hand and rolled on since (the look is late): it lies where its box went
        rolled = (tr.rolled_t is not None and tr.rolled_t > ev["t"] and tr.box is not None
                  and tr.tracker is not None)
        # ... or fell: its box went on, away from every hand, far from where the hand let it go
        # (2026-12-01: the box followed a falling thing, then the late "let go" put the way and
        # the box back at the hand)
        if not rolled and tr.box is not None and tr.tracker is not None:
            bc = ((tr.box[0] + tr.box[2]) / 2, (tr.box[1] + tr.box[3]) / 2)
            rolled = (np.hypot(bc[0] - pt[0], bc[1] - pt[1]) >= self.follow.p.fall_min * tr.torso
                      and self.follow._hand_at_box(tr.box, tr.torso) is None)
        if rolled:
            tr.path.append((ev["t"], float(pt[0]), float(pt[1])))
            pt = ((tr.box[0] + tr.box[2]) / 2, (tr.box[1] + tr.box[3]) / 2)
            print(f"[item] item {it.id}: let go at {ev['t']:.2f}s and went on (rolled, fell) to "
                  f"({pt[0]:.0f}, {pt[1]:.0f})")
        it.status = "placed"
        self.follow.finish(t, it, "placed", pt)
        if ev["box"] is not None and not big and not rolled:
            tr.box = tuple(ev["box"])
        return [self._event(t, "placed", person, item=it.id, point=[round(pt[0], 1), round(pt[1], 1)],
                            at=round(ev["t"], 2), by="hands23")]

    def _held_by_twin(self, person, pt, t_pick, box):
        """A pick at `pt` (time t_pick, object box `box`) by `person`: is it an
        item someone else holds right there (now, or within SAME_HOLD_S)? Then
        it is that item, not a new one: the same body boxed twice, or the item
        handed over. -> (item, trail) or None."""
        if pt is None:
            return None
        best, best_d = None, 1.0
        for other in self.people.values():
            if other is person:
                continue
            if other.seen_now and not _one_body(person.box, other.box):
                # both in the picture, two bodies: neighbours at desks side by side, each with
                # their own object (2026-11-25: #898's item went to #897 next to them)
                continue
            for it in other.open_items():
                tr = self.follow.trail_of(it)
                if tr is None or not tr.active or not it.via_hands:
                    continue
                places = [(q[1], q[2]) for q in tr.path if q[0] >= t_pick - SAME_HOLD_S]
                sides = [b for b in (box, tr.held[3] if tr.held is not None else None, tr.box) if b is not None]
                if tr.held is not None:
                    places.append(tr.held[1:3])
                    if tr.held[0] >= t_pick - SAME_HOLD_S and tr.held[3] is not None:
                        sides.append(tr.held[3])
                elif tr.path:
                    places.append(tr.path[-1][1:])
                size = max([max(b[2] - b[0], b[3] - b[1]) for b in sides], default=0.0)
                r = max(SAME_HOLD_R * max(person.torso, other.torso), SAME_HOLD_BOX * size, 1.0)
                for x, y in places:
                    d = np.hypot(pt[0] - x, pt[1] - y) / r
                    if d < best_d:
                        best, best_d = (it, tr), d
        if best is not None:
            print(f"[item] a pick by #{person.tid} is item {best[0].id}, held there by #{best[1].person.tid}: "
                  f"the same object (one body boxed twice, or handed over)")
        return best

    def _held_by_self(self, person, pt, t_pick, box):
        """A pick by `person` on an item they hold already (its box now, or the hand
        model's look of it within SAME_HOLD_S, overlapping the new object box by a
        third, or the pick inside it) -> that item, else None."""
        best, best_o = None, 0.0
        for it in person.open_items():
            tr = self.follow.trail_of(it)
            if tr is None or not tr.active:
                continue
            boxes = [b for b in (tr.box, tr.held[3] if tr.held is not None and tr.held[0] >= t_pick - SAME_HOLD_S
                                 else None) if b is not None]
            for b in boxes:
                o = _iou(box, b) if box is not None else 0.0
                inside = b[0] <= pt[0] <= b[2] and b[1] <= pt[1] <= b[3]
                if (o >= 0.3 or inside) and max(o, 0.3 if inside else 0.0) > best_o:
                    best, best_o = it, max(o, 0.3 if inside else 0.0)
        if best is None:
            best = self._unseen_own(person, box)
        return best

    def _unseen_own(self, person, box):
        """An item `person` holds that the hand model has not seen for follow.unseen_s (no
        longer followed: follow._freeze), of the new object's size (x1/4 to x4): a pick by
        them now is that object seen again, the one last seen most recently. Its way stopped
        where it was last seen, so nothing of it is by the hand to tell (2026-12-06 11:00-11:03,
        Camera 1: a man on the phone, each new look of it a new item, 144, 149, 151, 152)."""
        def area(b):
            return max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
        best = None
        for it in person.open_items():
            tr = self.follow.trail_of(it)
            if tr is None or not tr.active or not tr.frozen:
                continue
            if box is not None and tr.held is not None and tr.held[3] is not None:
                if not 0.25 <= area(box) / area(tr.held[3]) <= 4.0:
                    continue
            seen = tr.held[0] if tr.held is not None else -1e9
            if best is None or seen > best[0]:
                best = (seen, it)
        if best is not None:
            print(f"[item] #{person.tid}: a pick, and item {best[1].id} they hold not seen since "
                  f"{best[0]:.1f}s: that object seen again")
        return best[1] if best is not None else None

    def _just_put(self, person, pt, t_pick, box):
        """The trail of an item lying where the new pick is -> that trail, else
        None. Put down by this person at most REPICK_S before t_pick, within
        SAME_HOLD_R torso lengths (or SAME_HOLD_BOX of its box); or by anyone
        at most REPICK_SPOT_S before, of its size, within REPICK_SPOT_D of that."""
        if pt is None:
            return None
        ids = {person.tid, *person.aliases}
        best, best_d = None, 1.0
        for tr in self.follow.trails:
            it = tr.item
            if (tr.state != "placed" or tr.t_end is None or tr.end is None or it.ended_in is not None
                    or not -0.5 <= t_pick - tr.t_end <= REPICK_SPOT_S):
                continue
            just = tr.person.tid in ids and t_pick - tr.t_end <= (REPICK_UNSEEN_S if tr.put_unseen else REPICK_S)
            before = tr.held[3] if tr.held is not None and tr.held[3] is not None else tr.box
            put_at = tr.put_at if tr.put_at is not None else tr.end
            # how near the pick is: the nearest of its dot, where it was let go, its box (0 inside)
            near = [np.hypot(pt[0] - tr.end[0], pt[1] - tr.end[1]), np.hypot(pt[0] - put_at[0], pt[1] - put_at[1])]
            if tr.box is not None:
                near.append(np.hypot(max(tr.box[0] - pt[0], 0.0, pt[0] - tr.box[2]),
                                     max(tr.box[1] - pt[1], 0.0, pt[1] - tr.box[3])))
            near = min(near)
            if self._still_lies(tr):
                # it still lies there in view: a pick away from it is another thing (2026-12-01
                # 02:38:39: item 51 let go by the cup, the hand took the mouse on the pad 1 s later,
                # ~1 torso off, and item 51 was "taken again" while it lay by the cup)
                size = max(tr.box[2] - tr.box[0], tr.box[3] - tr.box[1])
                if near > max(REPICK_SIZE_R * person.torso, 0.5 * size):
                    continue
            # right where it lies: taken again, its box another size as the hand grips it otherwise
            # (2026-12-01 02:19: a mouse lying there, gripped 4 times 19 px off: "still" each time)
            right_there = near <= REPICK_SIZE_R * person.torso
            if box is not None and before is not None and not _same_size(box, before,
                                                                          REPICK_SIZE if right_there else 2.5):
                continue                    # another thing next to it (the hand let go, then a plate)
            mine = tr.person.tid in ids
            dropped = (mine and t_pick - tr.t_end <= DROP_S
                       and pt[1] - put_at[1] >= DROP_FALL * person.torso
                       and np.hypot(pt[0] - put_at[0], pt[1] - put_at[1]) <= DROP_R * person.torso)
            if dropped and (box is None or before is None or _same_size(box, before)):
                d = 0.99                    # it fell there: taken unless a nearer one is
                if d < best_d:
                    best, best_d = tr, d
                continue
            if not just and not (right_there and mine) and (box is None or before is None):
                continue                    # later, or someone else: only when both sizes are known
            sides = [b for b in (box, tr.box) if b is not None]
            size = max([max(b[2] - b[0], b[3] - b[1]) for b in sides], default=0.0)
            r = max(SAME_HOLD_R * person.torso, SAME_HOLD_BOX * size, 1.0)
            d = near / r
            if not just:
                d /= REPICK_SPOT_D          # closer than that, to be the same thing
            if d < best_d:
                best, best_d = tr, d
        return best

    def _still_lies(self, tr):
        """Is the item put down still seen lying in its box (no one over it, new to
        the slow background)?"""
        f = self.follow
        if tr.box is None or f.lab is None or f.covered is None or f.bg_long is None:
            return False
        return f._free_share(tr.box) >= 0.5 and f.novel_frac(tr.box) >= f.p.lies_novel

    def _rehold(self, t, tr, person, side, tip, box):
        """An item said put down is still in `person`'s hand (follow._settle: its box
        went on with the hand, nothing lies where it was let go): taken up again
        ("repick"), VitTrack still on it."""
        it = tr.item
        if tr.active or tr not in self.follow.trails or person is None:
            return []
        for p in self.people.values():
            if it in p.items and p is not person:
                p.items.remove(it)
        it.status, it.tid, it.via_hands, it.hold_id = "taken", person.tid, True, None
        if it not in person.items:
            person.items.append(it)
        vt = tr.tracker
        self.follow.reopen(t, tr, person, side, tip)
        tr.tracker, tr.box = vt, tuple(box)     # the box that went on with the hand goes on
        tr.seen_at = (t, *tip)
        return [self._event(t, "repick", person, item=it.id, point=[round(tip[0], 1), round(tip[1], 1)],
                            at=round(t, 2), by="box", **_put_before(tr))]

    def _follow_end(self, t, tr, how):
        """A followed item reached the end of its way: put down, or out of the picture."""
        it = tr.item
        person = self._person_of(tr.person.tid) or tr.person
        n = len(tr.path)
        if how in ("touched", "still"):             # never taken / never on the move: it is no item
            if it in tr.person.items:
                tr.person.items.remove(it)
            if person is not tr.person and it in person.items:
                person.items.remove(it)
            return [self._event(t, how, person, item=it.id, pickT=round(it.t_pick, 2))]
        if how == "placed":
            it.status = "placed"
            return [self._event(t, "placed", person, item=it.id,
                                point=[round(tr.end[0], 1), round(tr.end[1], 1)],
                                pickT=round(it.t_pick, 2), points=n)]
        it.status = "gone"
        return [self._event(t, "carried_out", person, item=it.id, pickT=round(it.t_pick, 2), points=n)]

    # ------------------------------------------------------------------ across cameras
    def _new_id(self):
        if self.item_ids is not None:
            return self.item_ids()
        self.next_item += 1
        return self.next_item - 1

    def _item(self, item_id):
        for p in self.people.values():
            for it in p.items:
                if it.id == item_id:
                    return it, p
        for tr in self.follow.trails:
            if tr.item.id == item_id:
                return tr.item, tr.person
        return None, None

    def _came_back(self, person, tr):
        """Can `person` be bringing back the item of trail `tr` (carried out of
        this picture)? Only if their track began after its holder was lost here,
        at an edge of the picture or near where the item was last seen. The id
        across cameras (identity) may move to another person in the picture: on
        2026-11-30 18:36 (Camera 3, item 1131) a person was lost by the shelf
        on the left with the item, their id then went to the man sitting in the
        middle all along, and the item jumped across the picture into his hand."""
        lost = tr.t_gone if tr.t_gone is not None else tr.t_end
        if lost is None or person.first_seen < lost - 0.5 or person.first_box is None:
            return False
        b = person.first_box
        h, w = self.follow.lab.shape[:2] if self.follow.lab is not None else (1, 1)
        m = BACK_EDGE * min(w, h)
        if b[0] <= m or b[1] <= m or b[2] >= w - m or b[3] >= h - m:
            return True
        if not tr.path:
            return False
        x, y = tr.path[-1][1:]
        near = BACK_NEAR * max(person.torso, tr.torso, 1.0)
        return (b[0] - near <= x <= b[2] + near) and (b[1] - near <= y <= b[3] + near)

    def carry_in(self, t, tid, item_id, came_from):
        """Person `tid` holds item `item_id`, picked up where another camera
        saw it (identity.Registry): follow it here too, from their hand. Which
        hand is not known until the hand model sees it held: the one held lower
        and farther out (a hand that holds something is rarely at rest)."""
        person = self.people.get(tid)
        if person is None:
            return []
        tips = {side: person.tips[side][-1] for side in ("left", "right")
                if person.tips.get(side) and t - person.tips[side][-1][0] < 0.5}
        if not tips:
            return []                    # no hand in view: try again next frame
        side = max(tips, key=lambda s: tips[s][2]) if len(tips) == 2 else next(iter(tips))
        _, x, y = tips[side]
        back = next((tr for tr in self.follow.trails if tr.item.id == item_id and tr.state == "gone"), None)
        if back is not None and not self._came_back(person, back):
            return []                    # someone here all along: not who carried it off
        if back is not None:             # carried out of this picture and back in: the same way goes on
            it = back.item
            for p in self.people.values():
                if it in p.items and p is not person:
                    p.items.remove(it)
            it.status, it.tid = "taken", person.tid
            if it not in person.items:
                person.items.append(it)
            self.follow.reopen(t, back, person, side, (x, y))
            return [self._event(t, "carried_in", person, item=it.id, back=True,
                                point=[round(x, 1), round(y, 1)])]
        it = Item(item_id, person.tid, side, t, (x, y), True, evidence=["carried in"],
                  came_from=came_from, t_carry=t)
        person.items.append(it)
        self.follow.start(t, person, it, t, person.torso)
        return [self._event(t, "carried_in", person, item=it.id, fromCamera=came_from,
                            point=[round(x, 1), round(y, 1)])]

    def retract(self, item_id):
        """An item carried in that this camera never found: gone from here, no event."""
        it, person = self._item(item_id)
        if it is None:
            return
        tr = self.follow.trail_of(it)
        if tr is not None:
            self.follow.trails.remove(tr)
        if person is not None and it in person.items:
            person.items.remove(it)

    def renumber(self, old_id, new_id):
        """Another camera saw this pick too: the item goes by that camera's id.
        An item already carried in under that id here is this one twice: dropped."""
        it, _ = self._item(old_id)
        if it is None:
            return
        twin, holder = self._item(new_id)
        if twin is not None and twin is not it:
            tr = self.follow.trail_of(twin)
            if tr is not None:
                self.follow.trails.remove(tr)
            if twin in holder.items:
                holder.items.remove(twin)
        it.id = new_id
        for ev in self.events:
            if ev.get("item") == old_id:
                ev["item"] = new_id

    def finish_elsewhere(self, t, item_id, state, camera):
        """Its journey ended in another camera (put down there): the way ends
        here too, where it was last."""
        it, person = self._item(item_id)
        tr = self.follow.trail_of(it) if it is not None else None
        if tr is None or not tr.active:
            return []
        it.status, it.ended_in = state, camera
        self.follow.finish(t, it, state, tr.path[-1][1:] if tr.path else None)
        return [self._event(t, state, person, item=it.id, inCamera=camera)]

    # ------------------------------------------------------------------
    def summary(self, person):
        return {"items": [{"id": i.id, "status": i.status, "certain": i.certain,
                           "evidence": list(i.evidence), "pickT": round(i.t_pick, 2)} for i in person.items]}

    def _event(self, t, kind, person, **kw):
        return {"t": round(t, 2), "type": kind, "trackId": int(person.tid), **kw}


def _put_before(tr):
    """How the put-down a "repick" undoes was decided: the hand model never saw the hand let go (a rule
    said put down), nothing new lay where it was let go, how long ago, by whom."""
    return {"prevUnseen": bool(tr.put_unseen), "prevUnsure": bool(tr.place_unsure),
            "prevT": None if tr.t_end is None else round(tr.t_end, 2), "prevTid": int(tr.person.tid)}
