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
from tracking import palette as pal

STALE_S = 3.0
REJOIN_S = 3.0          # a new track id this soon after one was lost ...
REJOIN_DIST = 0.6       # ... and this close (box heights) is the same person: the items carry over
REJOIN_COLOR = 14.0     # ... and dressed alike (median Lab distance of the clothes, both ways)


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

    def open_items(self):
        return [i for i in self.items if i.open]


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
        self.follow.same_body = self._same_clothes
        self.people = {}
        self.alias = {}         # lost track id -> the id the person goes by now
        self.next_item = 1
        self.item_ids = item_ids
        self.events = []        # every event so far (dicts)
        self.blind = None       # uint8 mask of pixels the camera does not see (warp borders), or None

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
            person.last_seen, person.box = t, tuple(float(v) for v in box)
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
            out += self._follow_end(t, tr, how)
        for tr, old in self.follow.reattached:      # a new track id holds an item of a lost one
            if tr.item in old.items:
                old.items.remove(tr.item)
            if tr.item not in tr.person.items:
                tr.person.items.append(tr.item)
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
        m = np.zeros(img_lab.shape[:2], np.uint8)
        cv2.fillPoly(m, [np.int32(kp[idx, :2])], 255)
        px = img_lab[m > 0]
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
        h, w = img_lab.shape[:2]
        m = np.zeros((h, w), np.uint8)
        good = kp[:, 2] >= 0.3
        idx = [5, 6, 12, 11]
        if good[idx].all():
            cv2.fillPoly(m, [np.int32(kp[idx, :2])], 255)
        for a, b in ((5, 7), (6, 8), (7, 9), (8, 10)):
            if good[a] and good[b]:
                cv2.line(m, tuple(np.int32(kp[a, :2])), tuple(np.int32(kp[b, :2])), 255, 3)
        px = img_lab[m > 0]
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
        if ev["kind"] == "pick":
            # an item carried in from another camera, seen in the hand now: that item
            twin = [it for it in person.open_items()
                    if not it.via_hands and it.came_from is not None
                    and (tr := self.follow.trail_of(it)) is not None and tr.active]
            if twin:
                it = max(twin, key=lambda i: i.t_pick)
                it.via_hands = True
                it.evidence.append("hands23")
                if it.came_from is not None and ev["side"]:
                    it.hand = it.held_side = ev["side"]   # now the hand holding it is known
                self.follow.held_at(it, ev["t"], pt, ev["box"])
                return []
            it = Item(self._new_id(), person.tid, ev["side"] or "right", ev["t"], tuple(pt), True,
                      evidence=["hands23"], via_hands=True)
            person.items.append(it)
            self.follow.start(t, person, it, float("inf"), person.torso)    # the way: the object's places only
            self.follow.held_at(it, ev["t"], pt, ev["box"])
            return [self._event(t, "pick", person, item=it.id, hand=ev["side"],
                                point=[round(pt[0], 1), round(pt[1], 1)], at=round(ev["t"], 2), by="hands23")]
        if not followed:
            return []
        it = max(followed, key=lambda i: i.t_pick)
        if ev["kind"] == "hold":
            self.follow.held_at(it, ev["t"], pt, ev["box"])
            return []
        tr = self.follow.trail_of(it)               # put: the way ends where the object was let go
        tr.path = [q for q in tr.path if q[0] <= ev["t"] + 1e-3] or tr.path[:1]
        if pt is None:
            pt = tr.path[-1][1:]
        it.status = "placed"
        self.follow.finish(t, it, "placed", pt)
        if ev["box"] is not None:
            tr.box = tuple(ev["box"])
        return [self._event(t, "placed", person, item=it.id, point=[round(pt[0], 1), round(pt[1], 1)],
                            at=round(ev["t"], 2), by="hands23")]

    def _follow_end(self, t, tr, how):
        """A followed item reached the end of its way: put down, or out of the picture."""
        it = tr.item
        person = self._person_of(tr.person.tid) or tr.person
        n = len(tr.path)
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
