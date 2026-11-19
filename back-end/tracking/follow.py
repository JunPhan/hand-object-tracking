"""
follow.py — follow an item from the moment it is picked up to where it is
put down, and draw the way it went.

Once a pick is seen (item_tracker.py: Hands23 sees an object held), the item is where
the hand model sees it held (held_at), else where its box is (item_models),
else wherever the hand that took it is: the hand's tip (the wrist pushed a
little past it, along the forearm).

Put down = the hand stays still somewhere for a moment, then goes away, and
the spot it held is different now from what it was before the hand came,
and stays different (an item lying there, not a passing shadow), and, when
the item's colours are known, the new pixels have them:

    hand still >= still_s at a spot      ->  a background crop of the spot is kept
    hand leaves the spot (or vanishes)   ->  the spot is judged once in view:
        changed, and still changed confirm_s later, in the item's colours
                                         ->  "placed": the path ends there
        same / never seen again          ->  forgotten, the item is still followed

A background picture of the whole frame is kept up to date wherever no
person covers it (skeleton.person_mask), so a crop taken while a hand is
over a spot shows the spot as it was before the hand came.

The other end of a path: carried out of the picture with the person ("gone").
While the item is hidden (behind the body, in a bag) it is still followed, by
the hand; but carried out, its way ends where the item itself was last seen
(the hand model saw it, or its box): the hand's last steps to the edge of the
picture, the item unseen, are cut off.

With models (item_models: YOLOE finds the item by the hand, VitTrack follows
it), the path is the item's own box centre, and a
put-down is: the box stops, the hand leaves it, and the pixels in it are
static foreground of a dual background (Porikli et al. 2008: unlike a slow
background, already part of a fast one). The hand-only rule above stays as
the fallback whenever no box is being tracked.

VitTrack is anchored on the hand model: every time Hands23 sees the object in
the hand, the tracker starts again on that box (a tracker left to itself
drifts onto the shelf or the desk behind when the item turns or is hidden).
Between its looks (~4 a second) VitTrack carries the box frame by frame, and
when the hand model loses the item VitTrack goes on from a box that was
right moments ago; YOLOE looks only when neither has it.
"""

import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np

from tracking import palette as pal

HANDS = (("left", 7, 9), ("right", 8, 10))   # side, elbow, wrist
WRIST_CONF = 0.3
TIP_HISTORY = 300           # hand tips kept per side (20 s at 15 fps): the path before the pick was confirmed


@dataclass
class Params:
    alpha: float = 0.03         # scene background update rate per frame (15 fps: ~2 s)
    still_s: float = 0.3        # hand this long within still_r of a spot = it may be putting something down
    still_r: float = 0.2        # torso lengths
    spot_r: float = 0.35        # radius of the spot judged, torso lengths (about an item)
    min_r: int = 6              # px
    hand_gone_s: float = 0.3    # hand unseen this long = it left the spot
    diff: float = 16.0          # Lab distance (L halved) above the scene's own drift = changed pixel
    changed: float = 0.08       # share of the visible spot that must change (an item is a small part of it)
    visible: float = 0.6        # share of the spot that must be in view to judge it
    settle_frames: int = 3
    confirm_s: float = 1.0      # the change must still be there this long after (it lies still)
    confirm_keep: float = 0.6   # share of the changed pixels still changed then
    look_match: float = 0.2     # share of the new pixels in the item's colours (when known)
    timeout: float = 6.0        # s after the hand left; then the spot is forgotten
    step: float = 0.15          # a path point every this many torso lengths of movement
    smooth: int = 5             # the path follows the median of the last this many hand tips
    jump: float = 1.5           # a tip this far (torso lengths) from the median is a pose glitch
    ease: float = 0.5           # then an exponential average: share of the new median per frame
    box_on_hand: float = 0.8    # the box centre is the path only this close to the hand (torso
                                # lengths); farther, the box and the hand disagree: follow the hand
    simplify: float = 0.06      # paths sent are simplified to this tolerance (torso lengths)
    max_points: int = 600       # per path, oldest thinned out
    keep_s: float = 120.0       # an ended item stays drawn this long (where it ended) ...
    path_keep_s: float = 3.0    # ... its way only this long: then just a numbered dot where it lies
    # with models (item_models)
    find_every: float = 1.0     # s between tries to find the item by the hand
    find_async: bool = False    # look for it on a worker thread (the server: YOLOE takes 30-300 ms
                                # and the camera's picture must not wait); offline runs look inline
                                # so a video gives the same result every run
    near_hand: float = 1.5      # torso lengths: a moving box farther from the hand is a tracker gone astray
    lost_frames: int = 3        # misses in a row = the tracker lost the item
    box_still_s: float = 1.0    # the box stays put this long ...
    box_still_r: float = 0.15   # ... within this many torso lengths
    hand_away: float = 0.6      # ... the hand at least this far from it (torso lengths) ...
    hand_away_s: float = 0.4    # ... for this long ...
    static_frac: float = 0.25   # ... and this share of its pixels static foreground: put down
                                # (the most since it stood still: the slow background takes a
                                # lying item in after ~13 s, a hand that stays by it longer
                                # then found nothing new there and the item ended "gone")
    box_rest_s: float = 8.0     # a box still this long is put down even with the hand beside it
                                # (someone sitting at the desk, hand by the item; Hands23, which
                                # would say it is held, does not see it in the hand)
    wrong_frac: float = 0.1     # a still box the hand left, this little of it new there: never the item
    long_alpha: float = 0.005   # dual background: slow (15 fps: ~13 s) ...
    short_alpha: float = 0.15   # ... and fast (~0.5 s)
    gone_wait: float = 6.0      # s a still box is watched after its person left
    reattach_s: float = 5.0     # s a hand may pick up the way of an item whose person was lost
    hidden_motion: float = 0.01 # share of the lost holder's last box moving (vs the fast background):
                                # someone is still there, unseen by the pose model (sitting behind a
                                # high chair back, scored < 0.15 on 2026-11-19), so not carried out ...
    hidden_quiet_s: float = 20.0  # ... until that box has been still this long (sat still 5 s there)
    hidden_max_s: float = 180.0 # ... or this long after they were lost (a fan, a screen in the box)
    reattach_r: float = 1.0     # ... when its tip is this close to the item, torso lengths
    reattach_body: float = 0.8  # ... and its body box this close to where the lost one was (box heights)
    reattach_after: float = 1.5 # ... and the holder unseen this long (a short occlusion keeps its id)
    box_far_s: float = 2.0      # a box this long away from the hand that holds the item is not
                                # the item (a put-down is judged sooner): drop it, look again
    max_speed: float = 5.0      # torso lengths per second an item can move; faster is a jump ...
    jump_frames: int = 5        # ... ignored unless it lasts this many frames (a real relocation)
    held_s: float = 2.5         # a place from the hand model (Hands23, held_at) this recent is the path;
                                # the hand tip, VitTrack and the stillness rule wait meanwhile (it also
                                # covers the wait before a put-down is final, hand_model merge_s)
    held_lag_s: float = 0.5     # meanwhile, the hand model not seeing the item for this long and no box
                                # following it: the hand that holds it is the path


@dataclass
class Spot:
    """A place where the hand holding the item stood still: maybe put down there."""
    t_open: float
    point: tuple                # (x, y) px
    r: int
    box: tuple                  # crop (x0, y0, x1, y1)
    snap: np.ndarray            # background crop (Lab) when the hand stopped there
    valid: np.ndarray           # where that background had been seen
    disk: np.ndarray            # bool, the spot inside the crop
    ring: np.ndarray            # bool, around it (the scene's own drift)
    t_left: float | None = None
    in_view: int = 0
    first: tuple | None = None  # (t, changed mask) of the first look


@dataclass
class Trail:
    item: object                # item_tracker.Item
    person: object              # item_tracker.Person (the same object across a rejoin)
    path: list = field(default_factory=list)   # [(t, x, y)] px
    state: str = "held"         # held | placed | gone
    end: tuple | None = None    # (x, y) px where it ended
    t_end: float | None = None
    still: tuple | None = None  # (t, x, y): where the hand has been still since t
    spot: Spot | None = None    # the spot the hand is at now (not left yet)
    spots: list = field(default_factory=list)  # left spots waiting for a verdict
    last_tip: float = -1e9
    person_gone: bool = False
    t_gone: float | None = None
    t_moved: float | None = None         # while its holder is lost: the last time their spot moved
    recent: deque = field(default_factory=lambda: deque(maxlen=5))   # last hand tips, for the median
    smooth_at: tuple | None = None       # the eased position (x, y)
    jumps: int = 0                       # path points in a row too far to be a move
    far_since: float | None = None       # since when the box has been away from the hand
    # with models (item_models)
    tracker: object = None      # VitTrack on the item
    box: tuple | None = None    # (x1, y1, x2, y2) px, the item's box this frame (or where it ended)
    label: str | None = None    # YOLOE's name for it (prompt-free vocabulary: a hint, often wrong)
    next_find: float = 0.0
    finding: object = None      # (Future, frame it looks at) while YOLOE looks on the worker thread
    misses: int = 0
    box_still: tuple | None = None       # (t, cx, cy): the box has stayed here since t
    still_fg: float = 0.0                # the most static foreground in it since then
    hand_away_since: float | None = None
    torso: float = 40.0
    # with the hand model (hand_model, Hands23): the object seen held in the hand
    held: tuple | None = None   # (t, x, y, box) of its newest look
    held_used: float = -1e9     # the newest look already on the path
    seen_at: tuple | None = None  # (t, x, y): the item itself last seen (Hands23 or its box)

    @property
    def active(self):
        return self.state == "held"

    def held_recent(self, t, within):
        return self.held is not None and t - self.held[0] <= within


def _center(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def hand_tip(kp, side):
    """(x, y) of the hand past the wrist of `side`, or None when unseen."""
    for s, elbow, wrist in HANDS:
        if s != side:
            continue
        w = kp[wrist]
        if w[2] < WRIST_CONF:
            return None
        tip = w[:2] + (0.35 * (w[:2] - kp[elbow, :2]) if kp[elbow, 2] >= WRIST_CONF else 0)
        return float(tip[0]), float(tip[1])
    return None


class Follower:
    """One camera's items on the move: a scene background and a trail per item."""

    def __init__(self, params=None, vision=None):
        self.p = params or Params()
        self.vision = vision        # item_models.Vision, or None: the hand stands for the item
        self.bg = None
        self.valid = None
        self.bg_long = self.bg_short = None
        self.lab = None
        self.trails = []
        self.now = 0.0
        self.reattached = []        # (trail, old person) whose item a new track id now holds, this frame
        self.same_body = None       # (lost person, candidate) -> dressed alike? (item_tracker.py sets it)
        self.ms = {}                # ms in each item model since the last look (--debug-timing)
        self.finder = None          # worker thread for find_async (one per camera)

    # ------------------------------------------------------------------ scene
    def scene(self, img_lab, covered):
        if self.bg is None or self.bg.shape != img_lab.shape:
            self.bg = img_lab.copy()
            self.bg_long, self.bg_short = img_lab.copy(), img_lab.copy()
            self.valid = np.zeros(img_lab.shape[:2], bool)
            for tr in self.trails:      # crops of another frame size mean nothing now
                tr.spot, tr.spots = None, []
                tr.tracker, tr.box = None, None
        seen = covered == 0
        fresh = seen & ~self.valid
        for bg in (self.bg, self.bg_long, self.bg_short):
            bg[fresh] = img_lab[fresh]
        mask = seen.astype(np.uint8)
        cv2.accumulateWeighted(img_lab, self.bg, self.p.alpha, mask=mask)
        cv2.accumulateWeighted(img_lab, self.bg_short, self.p.short_alpha, mask=mask)  # also: moving_frac
        if self.vision is not None:
            cv2.accumulateWeighted(img_lab, self.bg_long, self.p.long_alpha, mask=mask)
        self.valid |= seen
        self.lab = img_lab

    def novel_frac(self, box, scene=None):
        """Share of the box unlike the slow background (seen pixels only): 0
        for something that stood there all along. scene: (lab, bg_long, valid)
        to judge on instead of the current ones (a copy for the worker thread)."""
        lab, bg_long, valid_all = scene or (self.lab, self.bg_long, self.valid)
        h, w = lab.shape[:2]
        x0, y0 = max(0, int(box[0])), max(0, int(box[1]))
        x1, y1 = min(w, int(box[2]) + 1), min(h, int(box[3]) + 1)
        if x1 <= x0 or y1 <= y0:
            return 0.0
        valid = valid_all[y0:y1, x0:x1]
        if valid.sum() < 4:
            return 1.0                   # never seen without someone in front: can't tell, allow
        d = np.linalg.norm(lab[y0:y1, x0:x1] - bg_long[y0:y1, x0:x1], axis=2)
        return float(((d > self.p.diff) & valid).sum() / valid.sum())

    def moving_frac(self, box):
        """Share of the box (grown by a tenth) unlike the fast background (~0.5 s):
        something moving there now, e.g. a person the pose model does not see."""
        h, w = self.lab.shape[:2]
        gx, gy = 0.1 * (box[2] - box[0]), 0.1 * (box[3] - box[1])
        x0, y0 = max(0, int(box[0] - gx)), max(0, int(box[1] - gy))
        x1, y1 = min(w, int(box[2] + gx) + 1), min(h, int(box[3] + gy) + 1)
        if x1 <= x0 or y1 <= y0:
            return 0.0
        d = np.linalg.norm(self.lab[y0:y1, x0:x1] - self.bg_short[y0:y1, x0:x1], axis=2)
        return float((d > self.p.diff).mean())

    def static_frac(self, box, covered):
        """Share of the box (where no one covers it) that is static foreground:
        not the slow background, already the fast one: something new lying still."""
        h, w = covered.shape[:2]
        x0, y0 = max(0, int(box[0])), max(0, int(box[1]))
        x1, y1 = min(w, int(box[2]) + 1), min(h, int(box[3]) + 1)
        if x1 <= x0 or y1 <= y0:
            return 0.0
        cur = self.lab[y0:y1, x0:x1]
        free = (covered[y0:y1, x0:x1] == 0) & self.valid[y0:y1, x0:x1]
        if free.sum() < 4:
            return 0.0
        d_long = np.linalg.norm(cur - self.bg_long[y0:y1, x0:x1], axis=2)
        d_short = np.linalg.norm(cur - self.bg_short[y0:y1, x0:x1], axis=2)
        static = free & (d_long > self.p.diff) & (d_short < 0.75 * self.p.diff)
        return float(static.sum() / free.sum())

    def tips(self, t, person, kp):
        """Every frame, every person: where the hands are (kept so a path can
        start back from before the pick was judged)."""
        for side, _, _ in HANDS:
            tip = hand_tip(kp, side)
            if tip is not None:
                person.tips.setdefault(side, deque(maxlen=TIP_HISTORY)).append((t, *tip))

    # ------------------------------------------------------------------ trails
    def start(self, t, person, item, t_from, torso):
        """A pick was confirmed: follow `item` in `person`'s hand from t_from on."""
        tr = Trail(item, person, path=[(item.t_pick, float(item.point[0]), float(item.point[1]))],
                   recent=deque(maxlen=self.p.smooth))
        for tt, x, y in person.tips.get(item.hand, ()):
            if tt >= t_from:
                self._add(tr, tt, x, y, torso)
        self.trails.append(tr)
        return tr

    def held_at(self, item, t, point, box=None):
        """The hand model saw the item held at `point` (its box `box`) at time t
        (a look may come back a few frames late: t is its frame's)."""
        tr = self.trail_of(item)
        if tr is not None and tr.active and (tr.held is None or t > tr.held[0]):
            tr.held = (t, float(point[0]), float(point[1]), None if box is None else tuple(box))

    def trail_of(self, item):
        for tr in self.trails:
            if tr.item is item:
                return tr
        return None

    def finish(self, t, item, state, point=None):
        tr = self.trail_of(item)
        if tr is None or not tr.active:
            return None
        tr.state, tr.t_end = state, t
        tr.end = tuple(point) if point is not None else (tr.path[-1][1:] if tr.path else None)
        if point is not None:
            tr.path.append((t, float(point[0]), float(point[1])))
        tr.spot, tr.spots = None, []
        tr.tracker = None
        return tr

    def reopen(self, t, tr, person, side, point):
        """An item carried out of the picture is back in it, in `person`'s hand:
        its way goes on from where it was last seen (the same line, the same
        place it was taken from)."""
        tr.state, tr.t_end, tr.end = "held", None, None
        tr.person, tr.person_gone, tr.t_gone, tr.hand_away_since = person, False, None, None
        tr.tracker = tr.box = tr.finding = None
        tr.misses, tr.box_still, tr.still_fg, tr.far_since, tr.jumps = 0, None, 0.0, None, 0
        tr.spot, tr.spots, tr.still = None, [], None
        tr.recent.clear()
        tr.smooth_at, tr.last_tip, tr.next_find = None, t, 0.0
        tr.item.hand, tr.item.held_side = side, None
        tr.path.append((t, float(point[0]), float(point[1])))
        return tr

    def person_left(self, t, person):
        """The person is gone from the picture: what they still carry goes with
        them, unless a spot they just left turns out to hold it."""
        for tr in self.trails:
            if tr.active and tr.person is person:
                tr.person_gone, tr.t_gone, tr.t_moved = True, t, t   # there a moment ago
                if tr.spot is not None:
                    tr.spot.t_left = t
                    tr.spots.append(tr.spot)
                    tr.spot = None

    def update(self, t, img_lab, covered, seen, img_bgr=None, img_full=None):
        """seen: {id(person): (kp, torso px, person)} this frame;
        img_bgr: the same frame in BGR, for the models (item_models); img_full: that
        frame at a higher resolution, where the models crop (coordinates stay img_bgr's).
        -> [(trail, "placed" | "gone", point)] ended this frame."""
        self.now = t
        self.scene(img_lab, covered)
        self.reattached = []
        ended = []
        for tr in self.trails:
            if not tr.active:
                continue
            it = tr.item
            # 1. spots the hand has left: was the item put down there?
            for sp in list(tr.spots):
                verdict = self._judge(t, img_lab, covered, sp, it)
                if verdict == "drop":
                    tr.spots.remove(sp)
                elif verdict is not None:
                    ended.append((tr, "placed", verdict))
                    break
            if ended and ended[-1][0] is tr:
                continue
            got = seen.get(id(tr.person))
            side = getattr(it, "held_side", None) or it.hand
            tip = hand_tip(got[0], side) if got is not None else None
            if tr.held_recent(t, self.p.held_s):
                # the hand model sees it held: its place is the path; put-downs come
                # from the hand model, not from the hand standing still
                if tr.held[0] > tr.held_used:
                    tr.held_used = tr.held[0]
                    self._add(tr, tr.held[0], tr.held[1], tr.held[2], tr.torso)
                    tr.box, tr.tracker, tr.finding = tr.held[3], None, None
                    tr.seen_at = tr.held[:3]
                    if self.vision is not None and img_bgr is not None and tr.held[3] is not None:
                        t0 = time.perf_counter()     # VitTrack starts again on what Hands23 saw
                        tr.tracker, tr.misses = self.vision.tracker(img_bgr, tr.held[3]), 0
                        self._ms("vittrack", t0)
                elif tr.tracker is not None and img_bgr is not None:
                    self._between_looks(t, tr, img_bgr)
                if (tr.tracker is None and tip is not None and t - tr.held[0] > self.p.held_lag_s
                        and tr.held_used == tr.held[0]):
                    # the hand model has not seen it for a moment and no box follows it:
                    # it is in the hand that holds it (a put-down the hand model sees
                    # later cuts the way back to when it was let go)
                    tr.torso = got[1]
                    self._add(tr, t, tip[0], tip[1], got[1])
                tr.last_tip = t
                if tr.spot is not None:
                    self._leave(t, tr)
                tr.spots = []
                continue
            # 2. with models: the item's own box, and a put-down seen on it
            if self.vision is not None and img_bgr is not None:
                where = self._follow_box(t, tr, img_bgr, covered, tip, got[1] if got is not None else tr.torso,
                                         img_full)
                if where is not None:
                    ended.append((tr, "placed", where))
                    continue
            if tr.person_gone:
                # The track id was lost (crouching, turning, walking behind
                # someone): the hand now at the item, whoever it is, holds it.
                where = self._where(tr)
                taker = self._hand_at(where, seen, tr.person) if where is not None else None
                if taker is not None:
                    old = tr.person
                    tr.person, (tr.item.hand, _tip) = taker[0], taker[1:]
                    tr.item.held_side = None
                    tr.person_gone, tr.t_gone, tr.hand_away_since = False, None, None
                    self.reattached.append((tr, old))
                    continue
                # no one there: the way does not go on. A box still kept is only watched
                # for a put-down just before they left (still_box below), never drawn:
                # a tracker left alone drifts onto the shelf behind
                waiting = t - tr.t_gone < self.p.reattach_s
                still_box = tr.box is not None and tr.box_still is not None and t - tr.t_gone < self.p.gone_wait
                last = getattr(tr.person, "box", None)
                if last is not None and self.moving_frac(last) >= self.p.hidden_motion:
                    tr.t_moved = t
                hidden = t - tr.t_moved < self.p.hidden_quiet_s and t - tr.t_gone < self.p.hidden_max_s
                if not tr.spots and not waiting and not still_box and not hidden:
                    ended.append((tr, "gone", None))
                continue
            # 3. the hand that holds it, now
            if got is None:
                # its person is not seen right now (the track id may have just
                # changed): a hand of someone else at the item takes it over
                if t - tr.last_tip > self.p.reattach_after and tr.path:
                    taker = self._hand_at(self._where(tr), seen, tr.person)
                    if taker is not None:
                        old = tr.person
                        tr.person, tr.item.hand, tr.item.held_side = taker[0], taker[1], None
                        tr.last_tip = t
                        self.reattached.append((tr, old))
                continue
            kp, torso = got[0], got[1]
            tr.torso = torso
            if tip is None:
                if tr.spot is not None and t - tr.last_tip > self.p.hand_gone_s:
                    self._leave(t, tr)
                continue
            tr.last_tip = t
            if tr.box is not None:           # the model sees the item: its box is the path ...
                cx, cy = (tr.box[0] + tr.box[2]) / 2, (tr.box[1] + tr.box[3]) / 2
                if np.hypot(cx - tip[0], cy - tip[1]) <= self.p.box_on_hand * torso:
                    self._add(tr, t, cx, cy, torso)
                    # ... but the hand's own put-down rule keeps watching: a tracker
                    # that slid onto the hand letting the item go (the hand covers it
                    # then) moves with the hand and never rests where the item lies
                    self._stillness(t, tr, img_lab, tip, torso)
                    continue
                if tr.box_still is not None and t - tr.box_still[0] >= 0.3:
                    continue                 # the item rests and the hand leaves: the way stops here
                # ... unless it disagrees with the hand: switching between the two zigzags
            self._add(tr, t, tip[0], tip[1], torso)
            self._stillness(t, tr, img_lab, tip, torso)

        for tr, how, point in ended:
            if how == "gone" and self._back_to_seen(tr):
                point = None             # its way ends where it was last seen (the path's end now)
            self.finish(t, tr.item, how, point)
        self.trails = [tr for tr in self.trails if tr.active or t - tr.t_end <= self.p.keep_s]
        return ended

    # ------------------------------------------------------------------ inside
    def _between_looks(self, t, tr, img_bgr):
        """Between two looks of the hand model: VitTrack (started on its last
        box) carries the item's box this frame. A box that left the object the
        hand model saw is dropped until its next look."""
        t0 = time.perf_counter()
        got = self.vision.step(tr.tracker, img_bgr)
        self._ms("vittrack", t0)
        if got is None:
            tr.misses += 1
            if tr.misses >= self.p.lost_frames:
                tr.tracker = None
            return
        box = got[0]
        c = _center(box)
        if np.hypot(c[0] - tr.held[1], c[1] - tr.held[2]) > self.p.near_hand * tr.torso:
            tr.tracker = None            # drifted off the object: wait for the hand model
            return
        tr.box, tr.misses = box, 0
        tr.seen_at = (t, *c)
        self._add(tr, t, c[0], c[1], tr.torso)

    @staticmethod
    def _back_to_seen(tr):
        """Carried out: cut the way back to where the item itself was last seen
        (the rest is the hand walking off with it unseen). -> cut or not."""
        if tr.seen_at is None or not tr.path:
            return False
        ts, x, y = tr.seen_at
        kept = [q for q in tr.path if q[0] <= ts + 1e-6]
        if not kept or kept[-1][1:] != (x, y):
            kept.append((ts, float(x), float(y)))
        tr.path = kept
        return True

    def _where(self, tr):
        """The item's place for a handover: the end of its way, or its box when the
        two agree (a box that wandered off must not hand the item to a stranger)."""
        if not tr.path:
            return None
        end = tr.path[-1][1:]
        if tr.box is not None:
            c = _center(tr.box)
            if np.hypot(c[0] - end[0], c[1] - end[1]) <= self.p.box_on_hand * tr.torso:
                return c
        return end

    def _hand_at(self, where, seen, lost):
        """(person, side, tip) of the hand tip nearest `where` within reattach_r,
        or None. Only a track that appeared around when `lost` (the person who
        held it) was last seen: that is a new id for the same body, not someone
        who stood there all along."""
        best, best_d = None, None
        lx, ly = (lost.box[0] + lost.box[2]) / 2, (lost.box[1] + lost.box[3]) / 2
        for kp, torso, person in seen.values():
            if person is lost or person.first_seen < lost.last_seen - 1.0:
                continue
            px, py = (person.box[0] + person.box[2]) / 2, (person.box[1] + person.box[3]) / 2
            tall = max(1.0, lost.box[3] - lost.box[1], person.box[3] - person.box[1])
            if np.hypot(px - lx, py - ly) / tall > self.p.reattach_body:
                continue                 # someone else, elsewhere: not the same body under a new id
            if self.same_body is not None and not self.same_body(lost, person):
                continue                 # someone passing in front: dressed differently
            for side, _, _ in HANDS:
                tip = hand_tip(kp, side)
                if tip is None:
                    continue
                d = np.hypot(tip[0] - where[0], tip[1] - where[1]) / max(torso, 1.0)
                if d <= self.p.reattach_r and (best_d is None or d < best_d):
                    best, best_d = (person, side, tip), d
        return best

    def _follow_box(self, t, tr, img_bgr, covered, tip, torso, img_full=None):
        """The item's box this frame (tr.box, None when not seen). -> (x, y)
        where it was put down, or None."""
        p, v = self.p, self.vision
        if tr.tracker is None:
            tr.box = None
            found, at = None, img_bgr
            if tr.finding is not None:
                future, at = tr.finding
                if not future.done():
                    return None
                tr.finding = None
                try:
                    found = future.result()
                except Exception as e:  # noqa: BLE001  a failed look is a look that found nothing
                    print(f"[follow] item search failed: {e}")
            elif tip is not None and t >= tr.next_find:
                tr.next_find = t + p.find_every
                if p.find_async:
                    if self.finder is None:
                        self.finder = ThreadPoolExecutor(max_workers=1, thread_name_prefix="item-find")
                    scene = (self.lab, self.bg_long.copy(), self.valid.copy())   # lab is new every frame
                    look = tr.item.look

                    def job(img=img_bgr, full=img_full, tip=tip, torso=torso, scene=scene, look=look):
                        t0 = time.perf_counter()
                        try:
                            return v.find(img, tip, torso, look, scene[0],
                                          lambda b: self.novel_frac(b, scene), full=full)
                        finally:
                            self._ms("yoloe (worker)", t0)
                    tr.finding = (self.finder.submit(job), img_bgr)
                    return None
                t0 = time.perf_counter()
                found = v.find(img_bgr, tip, torso, tr.item.look, self.lab, self.novel_frac, full=img_full)
                self._ms("yoloe", t0)
            if found is not None:
                box, tr.label = found
                # the tracker starts on the frame YOLOE looked at; the next
                # frames carry it to where the item is now
                tr.tracker = v.tracker(at, box)
                tr.box, tr.misses = box, 0
                tr.seen_at = (t, *_center(box))
                tr.box_still, tr.still_fg, tr.hand_away_since = (t, *_center(box)), 0.0, None
                if tr.tracker is None:      # no tracker: a box for this frame only
                    tr.box = None
            return None
        t0 = time.perf_counter()
        got = v.step(tr.tracker, img_bgr)
        self._ms("vittrack", t0)
        if got is not None:
            box = got[0]
            c, prev = _center(box), _center(tr.box) if tr.box is not None else _center(box)
            moving = np.hypot(c[0] - prev[0], c[1] - prev[1]) > 0.5 * p.box_still_r * torso
            far = tip is not None and np.hypot(c[0] - tip[0], c[1] - tip[1]) > p.near_hand * torso
            if moving and far:              # flew off on its own: the tracker went astray
                got = None
        if got is None:
            tr.misses += 1
            if tr.misses >= p.lost_frames:
                tr.tracker, tr.box, tr.next_find = None, None, t
            return None
        tr.box, tr.misses = box, 0
        tr.seen_at = (t, *_center(box))
        c = _center(box)
        if tip is not None and np.hypot(c[0] - tip[0], c[1] - tip[1]) > p.near_hand * torso:
            tr.far_since = tr.far_since or t
            if t - tr.far_since > p.box_far_s:
                # stuck on a monitor, a head, a chair while the hand went on
                tr.tracker, tr.box, tr.label, tr.far_since = None, None, None, None
                tr.next_find = t + p.find_every
                return None
        else:
            tr.far_since = None
        if tr.box_still is None or np.hypot(c[0] - tr.box_still[1], c[1] - tr.box_still[2]) > p.box_still_r * torso:
            tr.box_still, tr.still_fg = (t, *c), 0.0
        still_for = t - tr.box_still[0]
        if still_for >= p.box_still_s:   # new there and lying still (kept: see static_frac)
            tr.still_fg = max(tr.still_fg, self.static_frac(box, covered))
        diag = np.hypot(box[2] - box[0], box[3] - box[1])
        away = (tr.person_gone or (tip is not None and
                                   np.hypot(c[0] - tip[0], c[1] - tip[1]) > max(p.hand_away * torso, 0.75 * diag)))
        tr.hand_away_since = (tr.hand_away_since or t) if away else None
        settled = (still_for >= p.box_still_s and tr.hand_away_since is not None
                   and t - tr.hand_away_since >= p.hand_away_s)
        rested = still_for >= p.box_rest_s
        if tr.person_gone and tr.t_gone - tr.box_still[0] >= p.box_still_s:
            # its person was lost (sitting behind a chair, turned away) while the
            # box lay still: carried out, it would have moved with them. Not
            # "gone": that says the item left every camera
            return c
        if settled and tr.still_fg < p.wrong_frac and self.novel_frac(box) < p.wrong_frac:
            # the hand went on, the box stayed on something that was always
            # there (a desk bottle next to the hand): not the item, look again
            tr.tracker, tr.box, tr.label, tr.next_find = None, None, None, t + p.find_every
            return None
        if (settled or rested) and tr.still_fg >= p.static_frac:
            return c                     # it lies there: the box's centre
        return None

    def _ms(self, name, t0):
        """Add the ms since t0 to self.ms[name] (--debug-timing)."""
        self.ms[name] = self.ms.get(name, 0.0) + (time.perf_counter() - t0) * 1000

    def _add(self, tr, t, x, y, torso):
        """A hand tip -> the path: the median of the last few (a wrist that
        jumps for a frame is the pose model, not the item), a point every step."""
        if len(tr.recent) >= 3:
            mx, my = np.median(np.asarray(tr.recent)[:, :2], axis=0)
            if np.hypot(x - mx, y - my) > self.p.jump * torso:
                tr.recent.append((x, y))   # kept: if the hand really moved, the median follows
                return
        if tr.path:                      # faster than an item can move: a jump, not a way
            lt, lx, ly = tr.path[-1]
            reach = max(1.0, self.p.max_speed * max(0.0, t - lt)) * torso
            if np.hypot(x - lx, y - ly) > reach and tr.jumps < self.p.jump_frames:
                tr.jumps += 1
                return
        tr.jumps = 0
        tr.recent.append((x, y))
        x, y = (float(v) for v in np.median(np.asarray(tr.recent), axis=0))
        if tr.smooth_at is not None:     # ease toward the median: no corners from a jittery wrist
            a = self.p.ease
            x, y = tr.smooth_at[0] + a * (x - tr.smooth_at[0]), tr.smooth_at[1] + a * (y - tr.smooth_at[1])
        tr.smooth_at = (x, y)
        if tr.path and np.hypot(x - tr.path[-1][1], y - tr.path[-1][2]) < max(2.0, self.p.step * torso):
            return
        tr.path.append((t, x, y))
        if len(tr.path) > self.p.max_points:      # thin the older half, keep the start
            old, new = tr.path[1:len(tr.path) // 2], tr.path[len(tr.path) // 2:]
            tr.path = [tr.path[0], *old[::2], *new]

    def _leave(self, t, tr):
        tr.spot.t_left = t
        tr.spots.append(tr.spot)
        tr.spots = tr.spots[-3:]
        tr.spot, tr.still = None, None

    def _stillness(self, t, tr, img_lab, tip, torso):
        if tr.spot is not None:
            if np.hypot(tip[0] - tr.spot.point[0], tip[1] - tr.spot.point[1]) > 1.1 * tr.spot.r:
                self._leave(t, tr)
            else:
                return
        if tr.still is None or np.hypot(tip[0] - tr.still[1], tip[1] - tr.still[2]) > self.p.still_r * torso:
            tr.still = (t, *tip)
            return
        if t - tr.still[0] >= self.p.still_s:
            tr.spot = self._spot(t, (tr.still[1], tr.still[2]), torso)

    def _spot(self, t, point, torso):
        r = max(self.p.min_r, int(self.p.spot_r * torso))
        R = int(1.8 * r)
        h, w = self.bg.shape[:2]
        x, y = int(point[0]), int(point[1])
        x0, y0, x1, y1 = max(0, x - R), max(0, y - R), min(w, x + R + 1), min(h, y + R + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        d2 = (xx - x) ** 2 + (yy - y) ** 2
        return Spot(t, (float(x), float(y)), r, (x0, y0, x1, y1),
                    self.bg[y0:y1, x0:x1].copy(), self.valid[y0:y1, x0:x1].copy(),
                    d2 <= r * r, (d2 > (1.3 * r) ** 2) & (d2 <= R * R))

    def _judge(self, t, img_lab, covered, sp, it):
        """-> None (wait), "drop" (nothing put there), or (x, y) where it lies."""
        p = self.p
        if t - sp.t_left > p.timeout:
            return "drop"
        x0, y0, x1, y1 = sp.box
        cur = img_lab[y0:y1, x0:x1]
        free = covered[y0:y1, x0:x1] == 0
        base = sp.disk & sp.valid
        if base.sum() < 6:
            return "drop"
        vis = base & free
        if vis.sum() < p.visible * base.sum():
            sp.in_view = 0
            return None
        sp.in_view += 1
        if sp.in_view < p.settle_frames:
            return None
        d = np.linalg.norm(cv2.GaussianBlur(cur, (3, 3), 0) - cv2.GaussianBlur(sp.snap, (3, 3), 0), axis=2)
        ring = sp.ring & sp.valid & free
        drift = float(np.median(d[ring])) if ring.sum() > 20 else 0.0
        changed = d - drift > p.diff
        if sp.first is None:
            ch = vis & changed
            if ch.sum() < p.changed * vis.sum():
                return "drop"
            sp.first = (t, ch)
            return None
        t0, ch0 = sp.first
        if t - t0 < p.confirm_s:
            return None
        v2 = ch0 & free
        if v2.sum() < p.visible * ch0.sum():
            return None
        still = v2 & changed
        if still.sum() < max(3, p.confirm_keep * v2.sum()):
            return "drop"           # it went away: a hand, a shadow, a sleeve
        if it.look is not None:
            behind = pal.Palette.of(sp.snap[still])
            if pal.match_frac(cur[still], it.look, behind) < p.look_match:
                return "drop"       # something changed there, but not into this item
        ys, xs = np.nonzero(still)
        return float(x0 + xs.mean()), float(y0 + ys.mean())

    # ------------------------------------------------------------------ out
    def snapshot(self, w, h, max_points=80):
        """Trails for drawing, normalized 0-1: newest path points kept when thinned."""
        out = []
        for tr in self.trails:
            pts = tr.path
            if not tr.active and tr.t_end is not None and self.now - tr.t_end > self.p.path_keep_s:
                pts = []                 # long ended: only where it lies
            if len(pts) > 2:             # drop wiggles smaller than the tolerance (Douglas-Peucker)
                xy = np.float32([[x, y] for _, x, y in pts]).reshape(-1, 1, 2)
                keep = cv2.approxPolyDP(xy, max(1.0, self.p.simplify * tr.torso), False).reshape(-1, 2)
                pts = [(0.0, float(x), float(y)) for x, y in keep]
                if tr.active:            # the item now stays the last point
                    pts.append((0.0, tr.path[-1][1], tr.path[-1][2]))
            if len(pts) > max_points:
                idx = np.linspace(0, len(pts) - 1, max_points).round().astype(int)
                pts = [pts[i] for i in idx]
            out.append({
                "id": int(tr.item.id),
                "trackId": int(tr.person.tid),
                "state": tr.state,
                "certain": bool(tr.item.certain),
                "pickT": round(float(tr.item.t_pick), 2),
                "endT": None if tr.t_end is None else round(float(tr.t_end), 2),
                "path": [[round(float(x) / w, 4), round(float(y) / h, 4)] for _, x, y in pts],
                # float(): boxes and points from the models can be numpy float32, which
                # json cannot write (it froze every browser's picture, server.Viewer)
                "end": None if tr.end is None else [round(float(tr.end[0]) / w, 4), round(float(tr.end[1]) / h, 4)],
                # with models: the item's box (now, or where it ended), and YOLOE's name for it
                "box": None if tr.box is None or (tr.active and tr.person_gone)
                else [round(float(tr.box[0]) / w, 4), round(float(tr.box[1]) / h, 4),
                      round(float(tr.box[2]) / w, 4), round(float(tr.box[3]) / h, 4)],
                "label": tr.label,
                # across cameras (identity): carried into this picture from that camera; its
                # way ended in that camera (put down there while this one still saw it held)
                "from": getattr(tr.item, "came_from", None),
                "endedIn": getattr(tr.item, "ended_in", None),
            })
        return out


def draw(img, items):
    """Followed items (Follower.snapshot, normalized) drawn on a BGR picture:
    a red ring with a cross where it was taken from, the path, the item now (a
    box) or where it ended (a green dot where it was put down, else a filled
    square with how it ended). The same marks as the dashboard's ItemTrails."""
    red, green = (77, 90, 255), (138, 195, 76)      # front-end tokens alarm, placed (BGR)
    h, w = img.shape[:2]
    k = max(1, round(w / 640))
    for it in items:
        pts = np.int32([[x * w, y * h] for x, y in it["path"]])
        if len(pts) == 0:
            if it["end"] is not None and it["state"] != "held":   # long ended: where it lies, its number
                x, y = int(it["end"][0] * w), int(it["end"][1] * h)
                dot = green if it["state"] == "placed" else (230, 230, 230)
                cv2.circle(img, (x, y), 3 * k, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(img, (x, y), 3 * k - 1, dot, -1, cv2.LINE_AA)
                cv2.putText(img, str(it.get("no") or it["id"]), (x + 4 * k, y - 3 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * k,
                            (0, 0, 0), 3 * k, cv2.LINE_AA)
                cv2.putText(img, str(it.get("no") or it["id"]), (x + 4 * k, y - 3 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * k,
                            dot, k, cv2.LINE_AA)
            continue
        held = it["state"] == "held"
        color = (0, 200, 255) if held else (230, 230, 230)
        if len(pts) > 1:                 # thin: the picture matters more than the line
            cv2.polylines(img, [pts], False, (0, 0, 0), k + 2, cv2.LINE_AA)
            cv2.polylines(img, [pts], False, color, k, cv2.LINE_AA)
        sx, sy = (int(v) for v in pts[0])
        r = 6 * k
        cv2.circle(img, (sx, sy), r, (0, 0, 0), k + 2, cv2.LINE_AA)
        cv2.circle(img, (sx, sy), r, red, k, cv2.LINE_AA)
        d = int(r * 0.6)
        cv2.line(img, (sx - d, sy - d), (sx + d, sy + d), red, k, cv2.LINE_AA)
        cv2.line(img, (sx - d, sy + d), (sx + d, sy - d), red, k, cv2.LINE_AA)
        box = it.get("box")
        name = f"item {it.get('no') or it['id']}"   # today's number; no detector guess: often wrong
        if box is not None:
            bx = (int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h))
            cv2.rectangle(img, bx[:2], bx[2:], (0, 0, 0), k + 2)
            cv2.rectangle(img, bx[:2], bx[2:], color, k)
        if held and box is not None:
            label, at = name, (bx[0], bx[1] - 4 * k)
        elif held:
            x, y = int(pts[-1][0]), int(pts[-1][1])
            r = 12 * k
            cv2.rectangle(img, (x - r, y - r), (x + r, y + r), color, k)
            label, at = name, (int(x - r), int(y - r - 4 * k))
        elif it["end"] is not None:
            x, y = int(it["end"][0] * w), int(it["end"][1] * h)
            r = 6 * k
            if it["state"] == "placed":
                cv2.circle(img, (x, y), r, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(img, (x, y), r - k, green, -1, cv2.LINE_AA)
                color = green
                label = f"{name} put down here"
            else:
                cv2.rectangle(img, (x - r, y - r), (x + r, y + r), (0, 0, 0), -1)
                cv2.rectangle(img, (x - r + k, y - r + k), (x + r - k, y + r - k), color, -1)
                label = f"{name} {it['state']}"
            at = (x + r + 3 * k, y + 4 * k)
        else:
            continue
        cv2.putText(img, label, at, cv2.FONT_HERSHEY_SIMPLEX, 0.45 * k, (0, 0, 0), 3 * k, cv2.LINE_AA)
        cv2.putText(img, label, at, cv2.FONT_HERSHEY_SIMPLEX, 0.45 * k, color, k, cv2.LINE_AA)
    return img
