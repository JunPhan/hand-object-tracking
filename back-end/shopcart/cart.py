"""
cart.py — what each person picked up, and where it went.

Per person (one camera's track id):

    a pick (cart_action's VideoMAE, cart_hands' Hands23, or, with
    --no-actions, a reach whose surface spot changed: cart_shelf)
                                -> an item, followed from there (cart_follow)
    every frame, per item       -> is a hand showing its colours? (cart_palette)
        yes                     -> carried
        both hands clearly seen, empty, away from the surface for empty_hold s
                                -> "hands empty": its way ends where it was last held
    put down somewhere          -> "placed" there; on the shelf it came from -> "returned"
    feet in a checkout zone     -> items paid
    out of the picture holding it -> "carried out"
"""

import os
import sys
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, ".."))   # back-end/: sf_body
import sf_body  # noqa: E402  (Body, zones, REACH)

import cart_follow  # noqa: E402
import cart_palette as pal  # noqa: E402
import cart_shelf  # noqa: E402

HANDS = (("left", 7, 9), ("right", 8, 10))   # side, elbow, wrist
LEAVE_ZONE_S = 0.4      # wrist out of the zone (or unseen) this long = the reach is over
STALE_S = 3.0
REJOIN_S = 3.0          # a new track id this soon after one was lost ...
REJOIN_DIST = 0.6       # ... and this close (box heights) is the same person: the cart carries over
REJOIN_COLOR = 14.0     # ... and dressed alike (median Lab distance of the clothes, both ways)
EDGE = 0.01             # a box this close to the frame border (share of the frame): hands may be cut off
PUT_ONLY_BACK_S = 3.0   # a put-down with no pick seen: the item's way is the hand's last this many s
SAME_PICK_S = 3.0       # the action model and the hand model reporting a pick of one person this close
                        # in time: one item
HELD_END_S = 1.0        # a put-down by the action model ends the way at the hand model's last place
                        # for the item, when it is this recent
PUT_DONE_S = 4.0        # a put-down by the action model this soon after the hand model put an item
                        # of the same person down: that one, not an unseen item
SAME_HAND_GAP_S = 1.5  # a pick this long after the same hand's last one, with no put-down seen
                        # between and no item box in that hand, ends the earlier item there
PUT_SEEN_S = 15.0      # a change the shelf watch judges this soon after an item was put down there,
PUT_SEEN_R = 1.5        # ... this close (torso lengths), in its colours, is that put-down, not a take
REACH_PAST_WRIST = (0.3, 0.6)   # shelf spot points past the wrist, in forearm lengths (the hand,
                                # and what it reached for; Camera 3: the box sat at the spot's edge)
REACH_ELBOW = 110.0     # hips hidden: a reach must straighten the arm (elbow at least this open,
                        # degrees); a hand resting on a desk inside a zone bends it (~90)


def content_box(img_bgr, step=4, dark=24):
    """(x0, y0, x1, y1) of the picture inside black bars (letterbox, the black
    border of a stabilizing warp): the frame edge people walk out of."""
    g = img_bgr[::step, ::step].max(axis=2)
    rows = np.flatnonzero((g > dark).mean(axis=1) > 0.05)
    cols = np.flatnonzero((g > dark).mean(axis=0) > 0.05)
    h, w = img_bgr.shape[:2]
    if len(rows) < 2 or len(cols) < 2:
        return 0, 0, w, h
    return cols[0] * step, rows[0] * step, min(w, (cols[-1] + 1) * step), min(h, (rows[-1] + 1) * step)


@dataclass
class Params:
    held_frac: float = 0.10     # share of the hand patch in the item's colours = holding it
    held_margin: float = 0.07   # ... and this much more than the empty hand showed
    hand_radius: float = 0.25   # hand patch radius, in torso lengths
    hand_conf: float = 0.5      # a hand must be this clearly seen to be judged empty
    empty_hold: float = 1.0     # s both hands empty before the item counts as unaccounted
    grace: float = 1.0          # s after the pick before "empty" can be judged


@dataclass
class Item:
    id: int
    tid: int
    hand: str
    t_pick: float
    point: tuple
    certain: bool                 # the shelf showed the change
    look: object = None           # Palette of the item, or None
    behind: object = None         # Palette of the shelf behind it
    status: str = "taken"         # taken | carried | missing | returned | paid | placed
    evidence: list = field(default_factory=list)
    last_held: float | None = None
    empty_since: float | None = None
    held_frames: int = 0
    held_side: str | None = None  # the hand that last showed its colours
    via_hands: bool = False       # the hand model (Hands23) sees it held: its way and put-down come from there

    @property
    def open(self):
        return self.status in ("taken", "carried", "missing")


@dataclass
class Person:
    tid: int
    first_seen: float
    last_seen: float
    items: list = field(default_factory=list)
    reach: dict = field(default_factory=dict)       # side -> (episode key, last time in zone)
    episodes: int = 0
    empty_look: dict = field(default_factory=dict)  # side -> deque of Lab pixels, hand while the cart is empty
    torso: float = 40.0                             # px, last measured (cart_follow scales by it)
    box: tuple = (0, 0, 0, 0)                       # last box
    aliases: list = field(default_factory=list)     # earlier track ids of the same person
    self_look: deque = field(default_factory=lambda: deque(maxlen=10))  # Lab pixels of clothes / arms
    seen_now: bool = False
    last_reach: dict = field(default_factory=dict)         # side -> (x, y) of the last reach
    tips: dict = field(default_factory=dict)               # side -> deque of (t, x, y), hand tips (cart_follow)

    def open_items(self):
        return [i for i in self.items if i.open]


class CartTracker:
    def __init__(self, params=None, shelf_params=None, follow_params=None, vision=None, anywhere=False,
                 actions=None, hands=None):
        """vision: cart_vision.Vision to see the items themselves (None: the hand stands for them).
        anywhere: items lie anywhere (a lab: desks, cabinets, shelves), not only in
        shelf zones: the whole picture is one surface, a reach is an arm out
        anywhere, and something put down anywhere is "placed" (not "returned").
        shelf_px is then ignored.
        actions: cart_action.ActionWatch: a video model says when a hand picks
        something up and puts it down (instead of the reach + shelf-change
        rules, which then do not run).
        hands: cart_hands.HandsFeed: a hand model (Hands23) says which hand holds
        an object and where that object is; with it, an item's way is the held
        object's place and its put-down is where the hand let it go. The action
        model still catches what it does not see (a hand behind the body)."""
        self.p = params or Params()
        self.anywhere = anywhere
        self.actions = actions
        self.hands = hands
        self.hold = None
        if hands is not None:
            import cart_hands
            self.hold = cart_hands.HoldWatch()
        self.shelf = cart_shelf.ShelfWatch(shelf_params)
        self.follow = cart_follow.Follower(follow_params, vision)
        self.follow.same_body = self._same_clothes
        self.provisional = {}   # shelf episode key -> Item followed since its hand left the shelf
        self.people = {}
        self.alias = {}         # lost track id -> the id the person goes by now
        self.next_item = 1
        self.events = []        # every event so far (dicts)
        self.blind = None       # uint8 mask of pixels the camera does not see (warp borders), or None
        self.reach_log = []     # this frame: (tid, side, what) for a wrist at the shelf, see _reaches

    # ------------------------------------------------------------------
    def update(self, t, img_bgr, people, shelf_px, checkout_px=(), img_full=None):
        """people: [(tid, kp17 (17, 3), box (x1, y1, x2, y2))]; shelf_px / checkout_px:
        pixel polygons.
        img_full: the same frame at a higher resolution (img_bgr is then a
        downscaled copy; coordinates stay img_bgr's), for the item models.
        -> events of this frame."""
        out = []
        self.reach_log = []
        if self.anywhere:           # the whole picture is a surface
            h, w = img_bgr.shape[:2]
            shelf_px = [np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)]
        img_lab = pal.lab(img_bgr)
        bodies = {tid: sf_body.Body(kp) for tid, kp, _ in people}
        covered = cart_shelf.person_mask(img_bgr.shape, [
            (kp, box, bodies[tid].torso if bodies[tid].ok else None) for tid, kp, box in people])
        if self.blind is not None:
            covered = cv2.bitwise_or(covered, self.blind)
        body_px = cart_shelf.body_mask(img_bgr.shape, [
            (kp, box, bodies[tid].torso if bodies[tid].ok else None) for tid, kp, box in people])

        # 1. who is who (a lost track rejoins its cart); reaches open and close shelf episodes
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
            if self.actions is None:
                self._reaches(t, person, kp, bodies[tid], shelf_px)
            if bodies[tid].ok:
                person.torso = float(bodies[tid].torso)
                self._sample_self(person, kp, img_lab)

        # 1b. the video model: a hand picked something up, or put it down
        if self.actions is not None:
            for ev in self.actions.update(t, img_bgr, people):
                out += self._action_event(t, ev)

        # 1c. the hand model: an object held in a hand, where it is, when it is let go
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

        # 2. the shelf judges episodes whose hand has left
        if shelf_px and self.actions is None:
            # anywhere only: in shelf zones (UCF-Crime shops) the rules were tuned without it
            for check in self.shelf.update(t, img_lab, shelf_px, covered, body_px if self.anywhere else None):
                out += self._shelf_result(t, check)

        # 3. per person: hands, checkout
        content = content_box(img_bgr)
        for tid, kp, box in people:
            person, body = self.people[tid], bodies[tid]
            if body.ok:
                x0, y0, x1, y1 = content
                mx, my = EDGE * (x1 - x0), EDGE * (y1 - y0)
                at_edge = (box[0] < x0 + mx or box[1] < y0 + my
                           or box[2] > x1 - mx or box[3] > y1 - my)
                self._hands(t, person, kp, body, img_lab, shelf_px, at_edge)
            if checkout_px and self._feet_in(kp, box, checkout_px):
                for it in person.open_items():
                    it.status = "paid"
                    self.follow.finish(t, it, "paid")
                    out.append(self._event(t, "paid", person, item=it.id))
        for person in self.people.values():
            for it in person.open_items():
                out += self._item_events(t, person, it)

        # 4. items on the move: the hand that holds each, and where it is put down
        seen = {id(self.people[tid]): (kp, bodies[tid].torso if bodies[tid].ok else 40.0, self.people[tid])
                for tid, kp, _ in people}
        # where a hand standing still is the shelf's business, not a put-down's
        # (anywhere: nowhere; the shelf watch and the hand's rule both judge it)
        in_shelf = ((lambda pt: sf_body.in_any_zone(pt, shelf_px)) if shelf_px and not self.anywhere
                    else (lambda pt: False))
        for tr, how, point in self.follow.update(t, img_lab, covered, seen, in_shelf, img_bgr, img_full):
            out += self._follow_end(t, tr, how)
        for tr, old in self.follow.reattached:      # a new track id holds an item of a lost one
            if tr.item in old.items:
                old.items.remove(tr.item)
            if tr.item not in tr.person.items:
                tr.person.items.append(tr.item)
            tr.item.empty_since = None
            # Most likely the same person under a new id: what they looked like
            # carries over. Looks the new id learned meanwhile came from a hand
            # holding the item (it had no cart yet) and would hide the item.
            new = tr.person
            if old.self_look or old.empty_look:
                new.self_look = deque(old.self_look, maxlen=old.self_look.maxlen)
                new.empty_look = {k: deque(v, maxlen=v.maxlen) for k, v in old.empty_look.items()}
            else:
                new.self_look.clear()
                new.empty_look = {}
            out.append(self._event(t, "handover", tr.person, item=tr.item.id, was=int(old.tid)))

        # 5. people who left
        for person in list(self.people.values()):
            if t - person.last_seen > STALE_S:
                self.follow.person_left(t, person)
                self.shelf.forget(person.tid)
                out.append(self._event(t, "left", person, **self.summary(person)))
                del self.people[person.tid]
        self.events += out
        return out

    # ------------------------------------------------------------------
    def _rejoin(self, t, tid, kp, box, img_lab, out):
        """A new track id close to where a person with a cart was lost moments
        ago, and dressed the same, is that person (the detector drops people
        who crouch or turn). Two people side by side differ in clothes."""
        cx, cy, h = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, max(1.0, box[3] - box[1])
        new_px = self._torso_pixels(kp, img_lab)
        best, best_d = None, REJOIN_DIST
        for p in self.people.values():
            if p.seen_now or t - p.last_seen > REJOIN_S or not (p.items or p.reach):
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
        for side, (key, last) in list(best.reach.items()):   # its open reaches end here
            self.shelf.end(key, last)
        best.reach = {}
        best.aliases.append(old)
        best.tid = tid
        self.alias[old] = tid
        for k, v in list(self.alias.items()):
            if v == old:
                self.alias[k] = tid
        out.append(self._event(t, "rejoin", best, was=int(old)))
        return best

    def _hands_free(self, person):
        """Surely holding nothing from this store: no item in the cart, not
        reaching, and no reach still waiting for the shelf's verdict."""
        return not (person.reach or person.open_items()
                    or self.shelf.busy({person.tid, *person.aliases}))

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
        """Clothes and arms: colours a hand patch shows without holding anything."""
        if not self._hands_free(person):          # an item in hand would become "self"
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

    def _reaches(self, t, person, kp, body, shelf_px):
        for side, elbow, wrist in HANDS:
            w = kp[wrist]
            seen = w[2] > sf_body.WRIST_CONF
            in_zone = bool(shelf_px) and sf_body.in_any_zone(w[:2], shelf_px)
            close = body.closeness(w[:2]) if body.ok else None
            reaching = seen and in_zone and (close is None or close > sf_body.REACH)
            hips_seen = kp[11, 2] >= sf_body.BODY_CONF and kp[12, 2] >= sf_body.BODY_CONF
            angle = None
            if reaching and not hips_seen:
                # Hips hidden (sitting behind a desk): their place is only a
                # guess, so ask the arm too. Reaching out straightens it; a
                # hand resting on a desk the zone covers is bent.
                angle = sf_body.elbow_angle(kp, elbow - 2, elbow, w[:2])
                reaching = angle is None or angle >= REACH_ELBOW
            if in_zone:     # why a wrist at the shelf does (not) count as a reach (--debug-reach)
                why = [f"conf {w[2]:.2f}" + ("" if seen else f" <= {sf_body.WRIST_CONF}")]
                if close is not None:
                    why.append(f"from hips {close:.2f} torso" + ("" if close > sf_body.REACH
                                                                  else f" <= {sf_body.REACH}"))
                if not hips_seen:
                    why.append("hips hidden" + ("" if angle is None else f", elbow {angle:.0f}deg"
                                                + ("" if angle >= REACH_ELBOW else f" < {REACH_ELBOW:.0f}")))
                self.reach_log.append((person.tid, side, ("REACH " if reaching else "no reach: ") + ", ".join(why)))
            cur = person.reach.get(side)
            if reaching:
                if cur is None:
                    person.episodes += 1
                    key = (person.tid, side, person.episodes)
                    torso = body.torso if body.ok else 40.0
                    self.shelf.begin(key, t, (float(w[0]), float(w[1])), torso)
                    person.reach[side] = (key, t)
                else:
                    self.shelf.extend(cur[0], (float(w[0]), float(w[1])))
                    person.reach[side] = (cur[0], t)
                # the hand goes on past the wrist, and deeper into a cabinet than
                # the wrist is ever seen: the spot reaches along the forearm too
                if kp[elbow, 2] >= sf_body.BODY_CONF:
                    fore = w[:2] - kp[elbow, :2]
                    for k in REACH_PAST_WRIST:
                        self.shelf.extend(person.reach[side][0], tuple(float(v) for v in w[:2] + k * fore))
                person.last_reach[side] = (float(w[0]), float(w[1]))
            elif cur is not None and t - cur[1] > LEAVE_ZONE_S:
                self.shelf.end(cur[0], cur[1])
                del person.reach[side]
                if cur[0] in self.shelf.episodes and person.tid in self.people:
                    # Follow it now; the shelf's verdict (seconds later when a
                    # body hides the spot) keeps or cancels this way.
                    it = Item(self.next_item, person.tid, side, cur[1],
                              person.last_reach.get(side, (0.0, 0.0)), False)
                    self.next_item += 1
                    tr = self.follow.start(t, person, it, cur[1] - 0.2, person.torso)
                    tr.provisional = True
                    self.provisional[cur[0]] = it

    def _action_event(self, t, ev):
        """A pick or put-down the video model saw (cart_action) -> events."""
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
        """The hand model (cart_hands.HoldWatch): a person started holding an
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

    def _just_put(self, t, c):
        """The trail of an item put down (or back) at the spot of check `c` within
        PUT_SEEN_S, whose colours fill the changed pixels now, or None."""
        if not len(c.after):
            return None
        gained_from = pal.Palette.of(c.before) if len(c.before) else None
        for tr in self.follow.trails:
            it = tr.item
            if (tr.state not in ("placed", "returned") or tr.t_end is None or tr.end is None
                    or t - tr.t_end > PUT_SEEN_S or it.look is None):
                continue
            if np.hypot(tr.end[0] - c.point[0], tr.end[1] - c.point[1]) > PUT_SEEN_R * c.torso:
                continue
            if pal.match_frac(c.after, it.look, gained_from) >= 0.35:
                return tr
        return None

    def _shelf_result(self, t, c):
        tid, side, _ = c.key
        person = self._person_of(tid)
        if person is None:      # left before the shelf could be judged
            person = Person(tid, t, t)
        tid = person.tid
        base = dict(hand=side, point=[round(c.point[0], 1), round(c.point[1], 1)],
                    changed=round(c.changed_frac, 3), blob=round(c.blob, 4), reach=[round(c.t_start, 2), round(c.t_end, 2)])
        prov = self.provisional.pop(c.key, None)
        if c.status == "same" or (self.anywhere and c.status == "unknown"):
            # anywhere, every arm out is judged, and a spot that never came back
            # into view (a body stayed in front) says nothing: no unsure item for it
            if prov is not None:
                self.follow.cancel(prov)         # nothing left the shelf: no way to show
            return [self._event(t, "touch", person, **base)]
        if c.status == "changed":
            # Put back? An open item whose colours now fill the changed pixels.
            # Any person's item: a shelf is shared.
            gained = pal.Palette.of(c.after)
            for other in [person] + [p for p in self.people.values() if p is not person]:
                for it in other.open_items():
                    if it.look is None:
                        continue
                    now = pal.match_frac(c.after, it.look, pal.Palette.of(c.before))
                    then = pal.match_frac(c.before, it.look, gained)
                    if now >= 0.35 and now > then + 0.15:
                        # anywhere, an item that shows up where a hand went is put down
                        # there, not back on a shelf
                        kind = "placed" if self.anywhere else "returned"
                        it.status = kind
                        self.follow.finish(t, it, kind, c.point)
                        if prov is not None:
                            self.follow.cancel(prov)
                        return [self._event(t, kind, other, item=it.id, by=tid, **base,
                                            match=round(now, 2))]
        # An item already put down there (the hand's own rule saw it first): the
        # change is that put-down, not something new taken from that spot
        if c.status == "changed":
            put = self._just_put(t, c)
            if put is not None:
                if prov is not None:
                    self.follow.cancel(prov)
                return [self._event(t, "touch", person, **base, put=put.item.id)]
        # "unknown" after a first look that saw a change still knows the colours
        look = pal.Palette.of(c.before) if len(c.before) else None
        behind = pal.Palette.of(c.unchanged_after) if len(c.unchanged_after) else None
        tr = self.follow.trail_of(prov) if prov is not None else None
        if tr is not None:                       # followed since the hand left the shelf: keep that way
            it = prov
            it.certain, it.look, it.behind, it.point = c.status == "changed", look, behind, c.point
            tr.provisional = False
            if it not in tr.person.items:
                tr.person.items.append(it)
        else:
            it = Item(self.next_item, tid, side, c.t_start, c.point, c.status == "changed", look, behind)
            self.next_item += 1
            if tid in self.people:
                person.items.append(it)
                # follow it from when the hand left the shelf
                self.follow.start(t, person, it, c.t_end - 0.2, c.torso)
        kind = "pick" if it.certain else "pick?"
        return [self._event(t, kind, person, item=it.id, **base,
                            colors=None if look is None else np.round(look.centers, 1).tolist())]

    def _hand_pixels(self, img_lab, kp, body, elbow, wrist):
        w = kp[wrist]
        if w[2] < sf_body.WRIST_CONF:
            return None, None
        tip = w[:2] + (0.35 * (w[:2] - kp[elbow, :2]) if kp[elbow, 2] >= 0.3 else 0)
        r = max(3, int(self.p.hand_radius * body.torso))
        h, wd = img_lab.shape[:2]
        x, y = int(tip[0]), int(tip[1])
        x1, y1, x2, y2 = max(0, x - r), max(0, y - r), min(wd, x + r + 1), min(h, y + r + 1)
        if x2 <= x1 or y2 <= y1:
            return None, None
        yy, xx = np.ogrid[y1:y2, x1:x2]
        disk = (xx - x) ** 2 + (yy - y) ** 2 <= r * r
        return img_lab[y1:y2, x1:x2][disk], tip

    def _hands(self, t, person, kp, body, img_lab, shelf_px, at_edge=False):
        items = person.open_items()
        patches = {}
        for side, elbow, wrist in HANDS:
            px, tip = self._hand_pixels(img_lab, kp, body, elbow, wrist)
            if self.anywhere:       # "at the shelf" = this hand is reaching out now
                in_shelf = tip is not None and side in person.reach
            else:
                in_shelf = tip is not None and bool(shelf_px) and sf_body.in_any_zone(tip, shelf_px)
            patches[side] = (px, tip, in_shelf, kp[wrist, 2])
            # what this hand looks like empty: only while it surely is
            if px is not None and not in_shelf and self._hands_free(person):
                person.empty_look.setdefault(side, deque(maxlen=12)).append(px)
        if not any(it.look is not None for it in items):
            return
        # what a hand shows without an item: the empty hand, the clothes, the arms
        own = [px for d in person.empty_look.values() for px in d] + list(person.self_look)
        own_px = np.concatenate(own) if own else None
        own_pal = pal.Palette.of(own_px, k=5, min_share=0.08) if own_px is not None else None
        # a reach the shelf has not judged yet may be the item going back
        pending = self.shelf.busy({person.tid, *person.aliases}) or bool(person.reach)
        for it in items:
            if it.look is None:
                continue
            held_any, all_empty = False, True
            behind = own_pal or it.behind
            base = pal.match_frac(own_px, it.look, behind) if own_px is not None else 0.0
            for side, (px, tip, in_shelf, conf) in patches.items():
                if px is None or in_shelf:
                    all_empty = False
                    continue
                frac = pal.match_frac(px, it.look, behind)
                if frac >= self.p.held_frac and frac >= base + self.p.held_margin:
                    held_any = True
                    it.held_side = side
                if conf < self.p.hand_conf:
                    all_empty = False
            if held_any:
                it.held_frames += 1
                it.last_held, it.empty_since = t, None
                if it.status != "carried" and it.held_frames >= 2:
                    it.status = "carried"
            elif all_empty and not pending and not at_edge and t - it.t_pick > self.p.grace:
                it.held_frames = 0
                if it.empty_since is None:
                    it.empty_since = t
            else:       # a hand hidden, at the shelf, or just after the pick: can't say
                it.empty_since = None

    def _item_events(self, t, person, it):
        if self.follow.pending(it):     # maybe just put down: wait for the spot's verdict
            it.empty_since = None
            return []
        if it.status != "missing" and it.empty_since is not None and t - it.empty_since >= self.p.empty_hold:
            it.status = "missing"
            self.follow.finish(t, it, "lost")      # the way ends where it was last held
            if "hands_empty" not in it.evidence:
                it.evidence.append("hands_empty")
            return [self._event(t, "hands_empty", person, item=it.id,
                                lastHeld=None if it.last_held is None else round(it.last_held, 2))]
        return []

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
        return [self._event(t, "carried_out", person, item=it.id, pickT=round(it.t_pick, 2), points=n)]

    def _feet_in(self, kp, box, zones):
        feet = [kp[i, :2] for i in (15, 16) if kp[i, 2] >= 0.3]
        p = np.mean(feet, axis=0) if feet else np.array([(box[0] + box[2]) / 2, box[3]])
        return sf_body.in_any_zone(p, zones)

    # ------------------------------------------------------------------
    def summary(self, person):
        return {"items": [{"id": i.id, "status": i.status, "certain": i.certain,
                           "evidence": list(i.evidence), "pickT": round(i.t_pick, 2)} for i in person.items]}

    def _event(self, t, kind, person, **kw):
        return {"t": round(t, 2), "type": kind, "trackId": int(person.tid), **kw}
