"""
item_tracker.py — what each person picked up, and where it went.

Per person (one camera's track id):

    a pick (action_model's VideoMAE, or hand_model's Hands23 seeing an
    object held)                -> an item, followed from there (follow)
    held                        -> its way: the held object's place (Hands23),
                                   else its box (item_models), else the hand
    put down                    -> "placed" there (VideoMAE, Hands23, or the
                                   hand standing still where something new lies)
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
PUT_ONLY_BACK_S = 3.0   # a put-down with no pick seen: the item's way is the hand's last this many s
SAME_PICK_S = 3.0       # the action model and the hand model reporting a pick of one person this close
                        # in time: one item
HELD_END_S = 1.0        # a put-down by the action model ends the way at the hand model's last place
                        # for the item, when it is this recent
PUT_DONE_S = 4.0        # a put-down by the action model this soon after the hand model put an item
                        # of the same person down: that one, not an unseen item
SAME_HAND_GAP_S = 1.5   # a pick this long after the same hand's last one, with no put-down seen
                        # between and no item box in that hand, ends the earlier item there


@dataclass
class Item:
    id: int
    tid: int
    hand: str
    t_pick: float
    point: tuple
    certain: bool                 # a model saw the pick (else: inferred from a put-down)
    look: object = None           # Palette of the item, when known (follow checks a put-down spot by it)
    status: str = "taken"         # taken | placed | gone
    evidence: list = field(default_factory=list)   # what saw it: action, hands23, put only
    held_side: str | None = None  # the hand that holds it now, when known
    via_hands: bool = False       # the hand model (Hands23) sees it held: its way and put-down come from there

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
    def __init__(self, follow_params=None, vision=None, actions=None, hands=None):
        """vision: item_models.Vision, to see the items themselves (None: the hand stands for them).
        actions: action_model.ActionWatch: a video model says when a hand picks
        something up and puts it down.
        hands: hand_model.HandsFeed: a hand model (Hands23) says which hand holds
        an object and where that object is; with it, an item's way is the held
        object's place and its put-down is where the hand let it go. The action
        model still catches what it does not see (a hand behind the body).
        With neither, nothing is ever picked up: pose only."""
        self.actions = actions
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

        # 2. the video model: a hand picked something up, or put it down
        if self.actions is not None:
            for ev in self.actions.update(t, img_bgr, people):
                out += self._action_event(t, ev)
        lap("videomae")

        # 3. the hand model: an object held in a hand, where it is, when it is let go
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

        # 4. items on the move: the hand that holds each, and where it is put down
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

        # 5. people who left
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

    def _action_event(self, t, ev):
        """A pick or put-down the video model saw (action_model) -> events."""
        person = self._person_of(ev["tid"])
        if person is None:
            return []
        side, pt = ev["side"], ev["point"]
        info = dict(hand=side, point=[round(pt[0], 1), round(pt[1], 1)], score=ev["score"],
                    label=ev["label"], at=round(ev["t"], 2))
        if ev["kind"] == "pick":
            if any(it.via_hands and abs(it.t_pick - ev["t"]) <= SAME_PICK_S for it in person.open_items()):
                return []                # the hand model saw this pick: that item, already followed
            out = self._put_unseen_put(t, person, ev)
            it = Item(self.next_item, person.tid, side, ev["t"], tuple(pt), True, evidence=["action"])
            self.next_item += 1
            person.items.append(it)
            self.follow.start(t, person, it, ev["t"] - 0.5, person.torso)
            return out + [self._event(t, "pick", person, item=it.id, **info)]
        # put down: what this hand holds (else anything this person holds), the newest
        held = [it for it in person.open_items()
                if (tr := self.follow.trail_of(it)) is not None and tr.active]
        same = [it for it in held if (it.held_side or it.hand) == side] or held
        if not same:
            return self._put_unseen_pick(t, person, ev, info)
        it = max(same, key=lambda i: i.t_pick)
        it.status = "placed"
        tr = self.follow.trail_of(it)
        if tr.held_recent(ev["t"] + HELD_END_S, HELD_END_S * 2):
            pt = tr.held[1:3]            # the object's own place, not the hand's
            info["point"] = [round(pt[0], 1), round(pt[1], 1)]
        self.follow.finish(t, it, "placed", pt)
        return [self._event(t, "placed", person, item=it.id, **info)]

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
            # the action model may have seen this pick already: the same item
            twin = [it for it in person.open_items() if not it.via_hands and abs(it.t_pick - ev["t"]) <= SAME_PICK_S
                    and (tr := self.follow.trail_of(it)) is not None and tr.active]
            if twin:
                it = max(twin, key=lambda i: i.t_pick)
                it.via_hands = True
                it.evidence.append("hands23")
                self.follow.held_at(it, ev["t"], pt, ev["box"])
                return []
            it = Item(self.next_item, person.tid, ev["side"] or "right", ev["t"], tuple(pt), True,
                      evidence=["hands23"], via_hands=True)
            self.next_item += 1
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

    def _put_unseen_put(self, t, person, ev):
        """A pick by a hand that still holds an earlier item the item models do
        not see in it: the model missed that put-down. The earlier item ends
        where the hand was just before this pick, instead of following the hand
        (and drawing its every move) until the person leaves."""
        side, t_put = ev["side"], ev["t"] - 0.5
        out = []
        for it in person.open_items():
            tr = self.follow.trail_of(it)
            if (tr is None or not tr.active or (it.held_side or it.hand) != side or tr.box is not None
                    or tr.held_recent(t, 1.0) or it.t_pick > t_put - SAME_HAND_GAP_S):
                continue
            before = [p for p in tr.path if p[0] <= t_put]
            if not before:
                continue
            tr.path = before
            it.status = "placed"
            self.follow.finish(t, it, "placed", before[-1][1:])
            out.append(self._event(t, "placed", person, item=it.id, hand=side, inferred=True,
                                   point=[round(before[-1][1], 1), round(before[-1][2], 1)],
                                   at=round(before[-1][0], 2)))
        return out

    def _put_unseen_pick(self, t, person, ev, info):
        """A put-down by a hand that was not seen picking anything up (the model
        missed the pick): the item came with that hand, so its way is where the
        hand went in the seconds before, back to the person's last event."""
        side = ev["side"]
        for it in person.items:
            tr = self.follow.trail_of(it)
            if it.via_hands and tr is not None and tr.t_end is not None and t - tr.t_end <= PUT_DONE_S:
                return []                # the hand model already put that one down
        last = max([i.t_pick for i in person.items] + [-1e9])
        t_from = max(ev["t"] - PUT_ONLY_BACK_S, last + 0.5)
        tips = [(tt, x, y) for tt, x, y in person.tips.get(side, ()) if t_from <= tt <= ev["t"]]
        if len(tips) < 3:
            return [self._event(t, "put_nothing", person, **info)]
        it = Item(self.next_item, person.tid, side, tips[0][0], (tips[0][1], tips[0][2]), False,
                  evidence=["action", "put only"])
        self.next_item += 1
        person.items.append(it)
        self.follow.start(t, person, it, t_from, person.torso)
        it.status = "placed"
        self.follow.finish(t, it, "placed", ev["point"])
        return [self._event(t, "pick?", person, item=it.id, hand=side, inferred=True, at=round(tips[0][0], 2)),
                self._event(t, "placed", person, item=it.id, **info)]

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

    # ------------------------------------------------------------------
    def summary(self, person):
        return {"items": [{"id": i.id, "status": i.status, "certain": i.certain,
                           "evidence": list(i.evidence), "pickT": round(i.t_pick, 2)} for i in person.items]}

    def _event(self, t, kind, person, **kw):
        return {"t": round(t, 2), "type": kind, "trackId": int(person.tid), **kw}
