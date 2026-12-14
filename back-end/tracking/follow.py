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

import math
import time
import unicodedata
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np

from tracking import knobs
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
    path_step: float = 0.5      # paths drawn: a new point only once the item went this far (torso lengths)
                                # from the last one drawn, or stopped (path_dwell_s) somewhere new; an
                                # item used on one spot (a mouse, a phone in hand) scribbled over the
                                # picture (2026-12-14). 0: every point, as before
    path_step_cap: float = 0.06 # ... at most this share of the picture height (a torso as tall as the picture)
    path_dwell_s: float = 1.0   # ... stopped: within path_step/2 of a spot this long
    max_points: int = 600       # per path, oldest thinned out
    keep_s: float = 120.0       # an ended item is kept this long (where it ended: taken again there, it is
                                # the same item) ...
    path_keep_s: float = 3.0    # ... its way drawn only this long ...
    show_ended_s: float = 4.0   # ... and the item itself (its dot) this long, or while where it lies is not
                                # final yet (settle_s): then no longer sent. Kept on screen for keep_s, a
                                # busy lab left dozens of numbered dots over the picture (2026-11-30).
                                # Covers a clip's tail (cameras.ITEM_TAIL_S): the clip still shows it lying
    # with models (item_models)
    fresh_way_s: float = 2.0    # taken again this long after it was put down (item_tracker REPICK_SPOT_S):
                                # its way starts again from where it lay
    move_min: float = 1.0       # torso lengths its way must go from where it was taken to be an item on
                                # the move (shown, numbered); put down before that: no item (2026-11-30:
                                # five people typing and talking, a new number every few seconds, each
                                # "picked" and "put down" on the same spot). Was 0.5: a mouse in use
                                # (pushed about, never carried) went that far and was an item
    move_max_frame: float = 0.3 # ... but at most this share of the picture's height: a person close to the
                                # camera has a torso as tall as the picture (2026-12-08, Camera Mobile:
                                # 400-580 px of 540), and a box held up there never went a torso, never
                                # showed, and was dropped as never moved
    settle_reach: float = 0.4   # torso lengths the box may follow it from where it was let go ...
    settle_novel: float = 0.4   # ... and only while this share of the box is new to the slow background
    roll_motion: float = 0.2    # a box moving fast away from every hand is the item rolling / falling
                                # (not a tracker astray) when this share of it is moving now ...
    roll_free: float = 0.5      # ... this share of it no one covers, its size kept (x0.5-2) ...
    roll_max_s: float = 8.0     # ... for at most this long after the hand let it go (2026-12-01: a black
                                # bottle slipped out of the hand and rolled off; the box was dropped as
                                # "astray" and its dot stayed at the hand)
    settle_s: float = 3.0       # after the hand lets go, the box goes on following the item this long;
                                # then where it lies is final (put back, _lies_at, place unsure) and its
                                # picture is named (item_names). Was 0.3 s: the hand was often still over
                                # it and the last look of it a moment before it was let go
    lies_novel: float = 0.15    # an end box with less than this share new (unlike the slow background) is
                                # not on the item: it lies in the new patch nearby (_lies_at) ...
    lies_way: float = 0.3       # ... that the hand's way in the lies_s after the item was last seen came
    lies_s: float = 2.0         # within this many torso lengths of
    lies_roll: float = 2.0      # none by the hand's way: a new still patch of the item's size (lies_size
    lies_size: float = 3.0      # times its box at most, 1/lies_size at least) this many torso lengths from
                                # the end box: it rolled or slid there (2026-11-30 19:50, Camera 3: let go,
                                # it rolled off across the desk, the dot stayed at the hand)
    fall_s: float = 3.0         # let go: a fall out of the hand is watched this long at most (_fall) ...
    fall_start_s: float = 0.8   # ... ending unless something moves off from where it was let go this soon
    fall_speed: float = 12.0    # ... at most this fast (torso lengths a second: a fall, blurred)
    fall_min: float = 0.6       # ... and is a fall once it went this far (torso lengths) ...
    fall_quiet: int = 3         # ... and lies once nothing moves on from where it got, this many frames
    rehold_d: float = 0.5      # let go, the box gone this far (torso lengths) with a hand, nothing new where
                                # it was let go: it is still in that hand (_settle) ...
    rehold_frames: int = 4      # ... that many frames, and nothing new by that place (_lies_near)
    lies_body: float = 0.6     # a new patch with this share of its pixels in the colours of the holder's
                                # clothes / arms is them, not the item
    back_like: float = 0.4     # put back where it was taken from (_put_back): the place now unlike its look
                                # before the pick in at most this share of the pixels unlike its empty look
    back_wait_s: float = 2.0    # the place covered (the hand still there): look again for this long
    look_wait_s: float = 20.0   # its end box covered by people (2026-11-28 18:15: three people round the
                                # desk, dots left on their arms and legs): where it lies is judged, and
                                # its picture named, once the box is in view, at most this long after
    scene_change: float = 0.5   # this share of what no one covers unlike the background ...
    scene_frames: int = 12      # ... this many analysed frames in a row (~1 s): the camera moved, was
                                # turned, or the light changed -> learn the background again (2026-11-26
                                # 20:57, Camera 3 adjusted by hand: old dots on new things, "picks" at the edge)
    scene_min: float = 0.3      # judged only when at least this share of the picture is uncovered
    find_every: float = 1.0     # s between tries to find the item by the hand
    find_near_s: float = 1.0    # this soon after the hand model last saw the item itself, a box found by
    find_near: float = 1.5      # the hand must lie within this many item sizes of where it was seen, and be
                                # of its size (area x1/3 to x3): the hand that let it go may be over another
                                # thing already. 2026-11-26 15:14:06: scissors put down, the hand moved on,
                                # YOLOE boxed an ashtray 105 px off and the scissors were "put down" there
    find_async: bool = False    # look for it on a worker thread (the server: YOLOE takes 30-300 ms
                                # and the camera's picture must not wait); offline runs look inline
                                # so a video gives the same result every run
    near_hand: float = 1.5      # torso lengths: a moving box farther from the hand is a tracker gone astray
    lost_frames: int = 3        # misses in a row = the tracker lost the item
    box_still_s: float = 1.0    # the box stays put this long ...
    box_still_r: float = 0.15   # ... within this many torso lengths
    stuck_s: float = 2.0        # the hand unseen, a box this long still on the plain background: not the item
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
    left_look_s: float = 4.0    # the holder went out of sight: a look of the item by the hand model at most
                                # this long before, where something new now lies still (static_frac, lies_novel),
                                # no one over it, not where it was taken from: put down there before they went
                                # (_left_lying). 2026-12-02 16:16:43 (Camera 3): a can set on the table, the hand
                                # model saw it there, then "held" the empty hand at the edge as the man walked
                                # out: "carried out", the can on the table
    touch: bool = False         # drop picks judged a touch (below). OFF: on 23/11 it dropped 43-60 %
                                # of the picks (real ones too) against ~10 % vanishing before
    touch_after_s: float = 1.0  # a pick is judged a touch once at least this old ...
    touch_left: float = 0.5     # ... the item's place this far outside the spot judged (its box's
                                # longer side, at least half a torso) ...
    touch_visible: float = 0.6  # ... that spot this much in view ...
    touch_grow: float = 0.5     # the spot judged: the box the hand model first saw it in, grown this
                                # much (its sides) all round: it is often seen already lifted, its
                                # box above where it lay (23/11: a phone's box 2/3 above its place)
    touch_change: float = 0.15  # ... and fewer pixels there than this share of the item's own box
                                # changed from before the hand came, by the fast and by the slow
                                # background both: the thing is still there, it was touched, not
                                # taken (23/11: a hand touched the jug and went back; its "item"
                                # rode on the face). Either background changed: taken (an item put
                                # down a moment ago is new to the slow one, not to the fast one)
    touch_s: float = 15.0       # not judged by then (the spot never came into view): a pick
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
    held_box_max: float = 0.2   # a hand model look whose object box is over this share of the picture is
                                # not taken (not one object)
    unseen_s: float = 20.0      # the hand model has not seen the item itself this long (nor since its
                                # trail started): it is no longer followed. Its way goes back to where the
                                # hand model last saw it and stays there, still held, no VitTrack, no YOLOE,
                                # no hand path, no other hand taking it over, until the hand model sees it
                                # again or a put-down / its holder leaving ends it. 0: off (the SSRC
                                # paper's runs). 2026-12-06 10:38, Camera 1, item 113: seen held 2 s, then
                                # 2.5 min of hand and VitTrack only, the box over a drawer, a power strip,
                                # then a seated man's back
    held_lag_s: float = 0.5     # meanwhile, the hand model not seeing the item for this long and no box
                                # following it: the hand that holds it is the path
    empty_wait_s: float = 4.0   # the hand that held it seen empty: on screen it waits where it was last
                                # held this long, while the hand model judges the put-down (~2 s of
                                # looks, then merge_s): before, the way shown went on with the hand those
                                # ~3 s (2026-11-30). Only what is shown: the way itself still follows the
                                # hand (an empty look is also a held object lost in the blur of a quick
                                # move; stopping the way then made real carries "never moved", lab video)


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
    labels: dict = field(default_factory=dict)   # every name YOLOE gave it -> how often (its name in clips)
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
    empty_since: float | None = None  # the hand model saw the hand that holds it empty (since then):
                                # let go, most likely; the way waits where it was last held
    seen_at: tuple | None = None  # (t, x, y): the item itself last seen (Hands23 or its box)
    name: str | None = None       # what it is, from its picture lying where it was put (item_names, CLIP)
    name_due: float | None = None  # when where it lies is final and its picture named (settle_s after the put-down)
    naming: object = None         # the Future while CLIP looks
    origin: tuple | None = None   # (t, region, fast + slow background crops, valid crop, item box area):
                                  # where it was taken from, before the hand came; None once judged
    origin_box: tuple | None = None  # the item's box where it was taken from
    moved: bool = False         # its way left where it was taken from (move_min): before, a hand at
                                # rest or moving about there, not an item on the move: not shown
    settle_from: tuple | None = None  # where it was let go (the box follows it at most settle_reach from there)
    looks: deque = field(default_factory=lambda: deque(maxlen=24))   # (t, box): the hand model's recent looks
    put_unseen: bool = False    # put down by a rule (box at rest, hand at rest then gone), the hand model
                                # never saw the hand let go: may still be in the hand (item_tracker REPICK_UNSEEN_S)
    rolled_t: float | None = None     # when its box last moved on its own, away from the hands (_rolls)
    fall: dict | None = None          # just let go: a fall out of the hand being watched (_fall)
    rehold_n: int = 0                # let go: frames its box has gone on with a hand (_settle)
    put_at: tuple | None = None      # where the hand let it go (kept when its dot moves: _lies_at, rolling)
    roll_box: tuple | None = None    # let go: the box of a frame that looked like rolling, till the next says
    box_hist: deque = field(default_factory=lambda: deque(maxlen=30))  # (t, box) VitTrack gave, to check a late look
    place_unsure: bool = False       # put down, but nothing new lies at its end box nor nearby: where
                                     # it lies is not known (no dot once its way is dropped)
    taken_from: tuple | None = None  # (region, fast + slow crops before, valid, crop once it was gone, area):
                                     # kept from the judgment "taken", to see it put back there (_put_back)
    t_start: float = -1e9            # when this camera started following it
    frozen: bool = False             # not seen by the hand model for unseen_s: not followed (_freeze)

    @property
    def active(self):
        return self.state == "held"

    def held_recent(self, t, within):
        return self.held is not None and t - self.held[0] <= within


def _center(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def _overlap(a, b):
    """Intersection over union of two boxes."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _inside(pt, b):
    return b[0] <= pt[0] <= b[2] and b[1] <= pt[1] <= b[3]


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


FRAMES_KEPT = 8                 # ~1 s of analysed frames (8/s) (a Hands23 look comes back 0.1-0.5 s late)
LOOK_AGREE = 0.5                # a look agrees with VitTrack's box of its moment: centres within this
                                # share of the look's box diagonal


class Follower:
    """One camera's items on the move: a scene background and a trail per item."""

    def __init__(self, params=None, vision=None):
        self.p = knobs.apply(params or Params(), "follow")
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
        self.scene_off = 0          # frames in a row the picture was unlike its background (_moved_scene)
        self.namer = None           # item_names.Namer: what an item put down is (None: no names)
        self.covered = None         # the newest frame's people mask (scene)
        self.hand_pts = []                        # every seen hand tip this frame: (x, y, person, side)
        self.own_body = None                      # (person, box) -> the box is on their own body (item_tracker)
        self.reheld = []                          # (trail, (person, side, tip)): let go too soon, still in
                                                  # that hand (_settle); item_tracker takes it up again
        self.frames = deque(maxlen=FRAMES_KEPT)   # (t, BGR, full BGR or None) of the last frames: a late look of the hand
                                                  # model starts VitTrack on its own frame (_restart_on_look)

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
        if self._moved_scene(img_lab, seen):
            self._new_scene(img_lab, seen)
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
        self.covered = covered

    def _name_items(self, t, img_bgr, img_full):
        """Items put down settle_s ago: where they lie (put back where they were
        taken from, _put_back, or by the hand's way, _lies_at), then their
        picture (the end box, from the full-resolution frame) goes to the namer;
        a name that came back is kept."""
        from tracking.item_names import crop_item
        for tr in self.trails:
            if tr.naming is not None:
                if tr.naming.done():
                    try:
                        got = tr.naming.result()
                    except Exception:  # noqa: BLE001  no name, nothing else
                        got = None
                    tr.naming = None
                    if got is not None:
                        tr.name = got[0]
                    print(f"[names] item {tr.item.id}: " + (f"{got[1]} ({got[2]:.2f})" if got else "no name (not sure)"))
                continue
            if tr.name_due is None or t < tr.name_due or tr.state != "placed":
                continue
            back = self._put_back(tr)
            if back is None and t - tr.t_end < self.p.back_wait_s:
                continue                     # its old place still covered: look again next frame
            box = tr.box if tr.box is not None else (tr.held[3] if tr.held is not None else None)
            if not back and box is not None and self._free_share(box) < 0.5 and t - tr.t_end < self.p.look_wait_s:
                continue                     # people in front of its end box: look once they are not
            tr.name_due, tr.tracker = None, None   # where it lies is final now
            if back and box is not None and _inside(_center(box), back):
                box = tr.box = back          # its box was on it: where it was taken from, confirmed
                tr.end = _center(box)
                if tr.path:
                    tr.path[-1] = (tr.path[-1][0], *tr.end)
            elif back:
                print(f"[follow] item {tr.item.id}: put back where it was taken from "
                      f"{tuple(round(v) for v in back)}"
                      + (f", not at its end box {tuple(round(v) for v in box)}" if box is not None else ""))
                box = tr.box = back
                tr.end = _center(box)
                if tr.path:
                    tr.path[-1] = (tr.path[-1][0], *tr.end)
            if box is None:
                continue                     # followed by the hand only: no picture of the item
            lies = None if back else self._lies_at(tr, box)
            tr.place_unsure = not back and lies is None and self._nothing_new(box)
            if tr.place_unsure:
                print(f"[follow] item {tr.item.id}: nothing new at its end box {tuple(round(v) for v in box)} "
                      f"nor by the hand's way: where it lies is not known")
            if lies is not None:             # the end box was a moment old: the dot goes where it lies
                print(f"[follow] item {tr.item.id}: nothing new in its end box {tuple(round(v) for v in box)}, "
                      f"it lies in the new patch {tuple(round(v) for v in lies)} by the hand's way")
                box = tr.box = lies
                tr.end = _center(lies)
                if tr.path:
                    tr.path[-1] = (tr.path[-1][0], *tr.end)
            if self.namer is None or img_bgr is None:
                continue
            img = img_full if img_full is not None else img_bgr
            k = img.shape[1] / img_bgr.shape[1]
            crop = crop_item(img, [v * k for v in box])
            if crop is not None:
                tr.naming = self.namer.submit(crop)

    def _free_share(self, box):
        """Share of the box no one covers (and seen without anyone before)."""
        if self.lab is None or self.covered is None:
            return 0.0
        h, w = self.lab.shape[:2]
        x0, y0 = max(0, int(box[0])), max(0, int(box[1]))
        x1, y1 = min(w, int(box[2]) + 1), min(h, int(box[3]) + 1)
        if x1 - x0 < 2 or y1 - y0 < 2:
            return 0.0
        return float(((self.covered[y0:y1, x0:x1] == 0) & self.valid[y0:y1, x0:x1]).mean())

    def _nothing_new(self, box):
        """The box in view and as the slow background always had it: no item lies
        there (an end box that slid onto the wall, a chair, a hand)."""
        if self.lab is None or self.covered is None or self.bg_long is None:
            return False
        h, w = self.lab.shape[:2]
        x0, y0 = max(0, int(box[0])), max(0, int(box[1]))
        x1, y1 = min(w, int(box[2]) + 1), min(h, int(box[3]) + 1)
        if x1 - x0 < 2 or y1 - y0 < 2:
            return False
        free = (self.covered[y0:y1, x0:x1] == 0) & self.valid[y0:y1, x0:x1]
        return free.mean() >= 0.5 and self.novel_frac(box) < self.p.lies_novel

    def _lies_at(self, tr, box):
        """Where an item put down lies, when its end box is not on it -> its box, or None.

        The end box is where the item was last seen, and that can be a moment
        before it was let go: 2026-11-27 01:18:45 the hand model saw a pen in
        the hand, the hand took it on 0.9 s down to the desk and let it go there,
        VitTrack lost the thin pen, and the dot (and the picture CLIP named: wall
        and desk) stayed where the pen had been in the air. Seen whole: the end
        box is mostly as the slow background always had it (lies_novel), and
        nearby, by the way the hand went after that look (lies_way), there is a
        new patch: that is the item. None (keep the box) when the box is on
        something new, when people cover it, or when no new patch is clear."""
        if self.lab is None or self.covered is None or self.bg_long is None or tr.state != "placed":
            return None
        p = self.p
        h, w = self.lab.shape[:2]
        bx0, by0 = max(0, int(box[0])), max(0, int(box[1]))
        bx1, by1 = min(w, int(box[2]) + 1), min(h, int(box[3]) + 1)
        if bx1 - bx0 < 2 or by1 - by0 < 2:
            return None
        free_box = (self.covered[by0:by1, bx0:bx1] == 0) & self.valid[by0:by1, bx0:bx1]
        if free_box.mean() < 0.5:
            return None                  # a hand or a body over it: no telling
        if self.novel_frac(box) >= p.lies_novel:
            return None                  # something new in the box: the item is there
        # the hand's way from the look the end box is from to lies_s after it (the
        # hand model's look, when the box is its)
        if tr.held is not None and tr.held[3] is not None and np.allclose(tr.held[3], box, atol=1.0):
            since = tr.held[0]
        else:
            since = tr.seen_at[0] if tr.seen_at is not None else -1e9
        way = np.float32([(x, y) for t, x, y in tr.path if since - 0.5 <= t <= since + p.lies_s])
        if len(way) == 0:
            return None
        bw, bh = bx1 - bx0, by1 - by0
        reach = p.lies_way * tr.torso
        roll = p.lies_roll * tr.torso
        g, gr = int(reach) + 1, int(roll) + 1
        x0 = max(0, min(int(way[:, 0].min()) - g, bx0 - gr))
        y0 = max(0, min(int(way[:, 1].min()) - g, by0 - gr))
        x1 = min(w, max(int(way[:, 0].max()) + g, bx1 + gr))
        y1 = min(h, max(int(way[:, 1].max()) + g, by1 + gr))
        cur = self.lab[y0:y1, x0:x1]
        d_long = np.linalg.norm(cur - self.bg_long[y0:y1, x0:x1], axis=2)
        d_short = np.linalg.norm(cur - self.bg_short[y0:y1, x0:x1], axis=2)
        # new and lying still (static_frac's test): not a hand still moving about
        new = ((d_long > p.diff) & (d_short < 0.75 * p.diff)
               & (self.covered[y0:y1, x0:x1] == 0) & self.valid[y0:y1, x0:x1])
        for other in self.trails:        # items put down there before have their own patches
            if other is tr or other.active or other.box is None:
                continue
            ox0, oy0 = max(0, int(other.box[0]) - x0), max(0, int(other.box[1]) - y0)
            ox1, oy1 = int(other.box[2]) + 1 - x0, int(other.box[3]) + 1 - y0
            if ox1 > 0 and oy1 > 0:
                new[oy0:max(oy0, oy1), ox0:max(ox0, ox1)] = False
        new = cv2.morphologyEx(new.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        new = cv2.morphologyEx(new, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, labels, stats, cent = cv2.connectedComponentsWithStats(new, connectivity=8)
        area_box = bw * bh
        body = self._clothes(tr.person)
        best, best_d = None, None
        for i in range(1, n):
            sx, sy, sw, sh, area = (int(v) for v in stats[i])
            if area < max(12, 0.1 * area_box) or sw * sh > 6 * area_box:
                continue                 # a speck, or far more than one item (a shadow, a moved chair)
            if body is not None and pal.match_frac(cur[labels == i], body) >= p.lies_body:
                # the holder's own sleeve, arm or lap the pose model left uncovered (a camera
                # looking down on someone sitting still: new to the slow background, and still).
                # 2026-12-01 01:35: item 20's dot moved onto the forearm of the man at the desk
                continue
            c = (x0 + sx, y0 + sy, x0 + sx + sw, y0 + sy + sh)
            # how near the hand's way came to the patch (0 inside it)
            dx = np.maximum(np.maximum(c[0] - way[:, 0], way[:, 0] - c[2]), 0)
            dy = np.maximum(np.maximum(c[1] - way[:, 1], way[:, 1] - c[3]), 0)
            near = float(np.hypot(dx, dy).min())
            off = np.hypot(cent[i][0] + x0 - (bx0 + bx1) / 2, cent[i][1] + y0 - (by0 + by1) / 2)
            if near <= reach:
                key = (0, near, off)     # by the hand's way
            elif (off <= roll and area_box / p.lies_size <= sw * sh <= p.lies_size * area_box
                    and area >= 0.3 * area_box):
                key = (1, off, near)     # off the way, its size, near where it was let go: rolled there
            else:
                continue
            if best is None or key < best_d:
                best, best_d = tuple(float(v) for v in c), key
        return best

    @staticmethod
    def _clothes(person):
        """The colours of a person's clothes and arms (item_tracker's self_look), or None."""
        looks = getattr(person, "self_look", None)
        if not looks:
            return None
        return pal.Palette.of(np.concatenate(list(looks)), k=4, min_share=0.1)

    def _moved_scene(self, img_lab, seen):
        """Has the picture changed as a whole (the camera moved or was turned,
        the light switched): most of what no one covers unlike the background,
        scene_frames frames in a row?"""
        p = self.p
        judge = (seen & self.valid)[::2, ::2]
        n = int(judge.sum())
        if n < p.scene_min * judge.size:
            return False                 # mostly covered by people: no telling
        d = np.linalg.norm(img_lab[::2, ::2] - self.bg[::2, ::2], axis=2) > p.diff
        self.scene_off = self.scene_off + 1 if (d & judge).sum() > p.scene_change * n else 0
        return self.scene_off >= p.scene_frames

    def _new_scene(self, img_lab, seen):
        """Learn the background again from this frame; the dots of finished items
        go (their places belong to the old picture); items in hand go on."""
        self.bg = img_lab.copy()
        self.bg_long, self.bg_short = img_lab.copy(), img_lab.copy()
        self.valid = seen.copy()
        self.scene_off = 0
        self.trails = [tr for tr in self.trails if tr.active]
        for tr in self.trails:
            tr.spot, tr.spots, tr.still, tr.origin = None, [], None, None
            tr.tracker, tr.box, tr.box_still, tr.still_fg = None, None, None, 0.0
        print("[follow] the picture changed as a whole (camera moved, or the light): background learned "
              "again, old put-down dots cleared")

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
                   recent=deque(maxlen=self.p.smooth), t_start=t)
        for tt, x, y in person.tips.get(item.hand, ()):
            if tt >= t_from:
                self._add(tr, tt, x, y, torso)
        self.trails.append(tr)
        return tr

    def mark_origin(self, tr, box):
        """Remember the place the item was taken from (`box`, px, grown by
        touch_grow) as the backgrounds saw it before the hand came (they are not
        learned where a person is), to tell a touch from a pick, and to see it
        put back there (_put_back)."""
        if box is None or self.bg is None:
            return
        h, w = self.bg.shape[:2]
        bw, bh = box[2] - box[0], box[3] - box[1]
        g = self.p.touch_grow
        x0, y0 = max(0, int(box[0] - g * bw)), max(0, int(box[1] - g * bh))
        x1, y1 = min(w, int(box[2] + g * bw) + 1), min(h, int(box[3] + g * bh) + 1)
        if x1 - x0 < 3 or y1 - y0 < 3 or bw * bh < 4:
            return
        slow = self.bg_long if self.vision is not None else self.bg
        tr.origin = (self.now, (x0, y0, x1, y1), self.bg[y0:y1, x0:x1].copy(), slow[y0:y1, x0:x1].copy(),
                     self.valid[y0:y1, x0:x1].copy(), float(bw * bh), float(max(bw, bh)))
        tr.origin_box, tr.taken_from = tuple(float(v) for v in box), None

    def _touched(self, t, tr, img_lab, covered):
        """True: the place it was taken from looks as before the hand came, the
        item's place far from there: it was touched, not taken. Judged once."""
        t0, (x0, y0, x1, y1), fast, slow, valid, area, size = tr.origin
        if t - t0 > self.p.touch_s:
            tr.origin = None
            return False
        if t - t0 < self.p.touch_after_s or not tr.path:
            return False
        x, y = tr.path[-1][1:]
        m = self.p.touch_left * max(size, 0.5 * tr.torso)
        if x0 - m <= x <= x1 + m and y0 - m <= y <= y1 + m:
            return False                 # still at the spot (in the hand, or the hand on it)
        free = valid & (covered[y0:y1, x0:x1] == 0)
        if free.sum() < max(4, self.p.touch_visible * free.size):
            return False                 # the spot is covered (by the person): wait
        cur = img_lab[y0:y1, x0:x1]
        changed = ((np.linalg.norm(cur - fast, axis=2) > self.p.diff)
                   | (np.linalg.norm(cur - slow, axis=2) > self.p.diff)) & free
        tr.origin = None
        touched = float(changed.sum()) < self.p.touch_change * area
        if not touched:                  # gone from there: remember both looks of the place
            tr.taken_from = ((x0, y0, x1, y1), fast, slow, valid, cur.copy(), area)
        return touched

    def _put_back(self, tr):
        """True: the item lies again where it was taken from (and its dot is not
        there): the place looks as it did before the hand came, unlike when it
        was gone. 2026-11-28 15:29: a bottle lifted and set back in its place in
        both cameras; VitTrack had slid onto the wall beside it, and the slow
        background, still half learning the empty place, did not see it new
        there (_lies_at). -> its box there; False; None: the place is covered
        (no telling yet)."""
        if tr.taken_from is None or tr.origin_box is None or self.lab is None or self.covered is None:
            return False
        (x0, y0, x1, y1), fast, slow, valid, empty, area = tr.taken_from
        # (its dot may be there already: then this confirms it, and the slow background,
        # which still has it there, does not make it "nothing new", place unsure)
        free = valid & (self.covered[y0:y1, x0:x1] == 0)
        if free.sum() < max(4, self.p.touch_visible * free.size):
            return None
        cur = self.lab[y0:y1, x0:x1]
        diff = self.p.diff
        unlike_before = (np.minimum(np.linalg.norm(cur - fast, axis=2), np.linalg.norm(cur - slow, axis=2))
                         > diff) & free
        unlike_empty = (np.linalg.norm(cur - empty, axis=2) > diff) & free
        n_before, n_empty = float(unlike_before.sum()), float(unlike_empty.sum())
        if n_empty < self.p.touch_change * area or n_before > self.p.back_like * n_empty:
            return False
        # its box: where the place is unlike its empty look (the box the hand model
        # first saw it in may be a little above, already lifted)
        ys, xs = np.nonzero(cv2.morphologyEx(unlike_empty.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)))
        if len(xs) == 0:
            return tr.origin_box
        return (float(x0 + xs.min()), float(y0 + ys.min()), float(x0 + xs.max()), float(y0 + ys.max()))

    def held_at(self, item, t, point, box=None):
        """The hand model saw the item held at `point` (its box `box`) at time t
        (a look may come back a few frames late: t is its frame's)."""
        tr = self.trail_of(item)
        if self.too_big(box):
            # not one object: 2026-11-28 18:57 a bottle set down by a man close to Camera 4,
            # the hand model's box took half the picture, the way and the put-down went
            # with the hand (torso-sized limits let it through: he filled the picture)
            return
        if tr is not None and tr.active and (tr.held is None or t > tr.held[0]):
            tr.held = (t, float(point[0]), float(point[1]), None if box is None else tuple(box))
            if box is not None:
                tr.looks.append((t, tuple(float(v) for v in box)))
            if tr.empty_since is not None and t >= tr.empty_since:
                tr.empty_since = None        # held again: it was a flicker

    def empty_at(self, item, t):
        """The hand model saw the hand that holds `item` empty at time t: the
        item was let go there, most likely. Its way waits (empty_wait_s) instead
        of going on with the hand while the put-down is judged."""
        tr = self.trail_of(item)
        if tr is not None and tr.active and tr.empty_since is None and (tr.held is None or t > tr.held[0]):
            tr.empty_since = t

    def is_moved(self, tr):
        """An item on the move: its way left where it was taken (move_min), it was
        carried in from another camera, or carried out of the picture."""
        return (self.p.move_min <= 0 or tr.moved or getattr(tr.item, "came_from", None) is not None
                or tr.state == "gone")

    def too_big(self, box):
        """A hand model object box over held_box_max of the picture: not one object."""
        if box is None or self.lab is None:
            return False
        h, w = self.lab.shape[:2]
        return (box[2] - box[0]) * (box[3] - box[1]) > self.p.held_box_max * w * h

    def trail_of(self, item):
        for tr in self.trails:
            if tr.item is item:
                return tr
        return None

    def finish(self, t, item, state, point=None, unseen=False):
        tr = self.trail_of(item)
        if tr is None or not tr.active:
            return None
        tr.state, tr.t_end = state, t
        tr.put_unseen = unseen and state == "placed"
        tr.end = tuple(point) if point is not None else (tr.path[-1][1:] if tr.path else None)
        if state == "placed":            # where it lies and what it is: final settle_s later
            tr.name_due = t + self.p.settle_s
            tr.settle_from = tuple(point) if point is not None else tr.end
            tr.put_at = tr.settle_from
            if tr.put_at is not None:    # watched a moment: did it fall out of the hand? (_fall)
                b = tr.box if tr.box is not None else (tr.held[3] if tr.held is not None else None)
                size = (b[2] - b[0], b[3] - b[1]) if b is not None else (0.3 * tr.torso, 0.3 * tr.torso)
                # from the hand model's last look (the "let go" comes 0.1-0.5 s late: it may be falling)
                tl = min(t, tr.held[0]) if tr.held is not None and t - tr.held[0] <= 1.0 else t
                tr.fall = {"t0": t, "tl": tl, "at": tuple(tr.put_at), "v": (0.0, 0.0),
                           "size": size, "moved": 0.0, "quiet": 0, "falling": False}
        if point is not None:
            tr.path.append((t, float(point[0]), float(point[1])))
        tr.spot, tr.spots = None, []
        if state != "placed":
            tr.tracker = None            # put down: the box goes on following it while it settles (_settle)
        return tr

    def _rolls(self, tr, prev, box, torso):
        """The box moved from `prev` to `box` on its own: the item slipped out of
        the hand, rolling or falling (True), not a tracker gone astray? It is away
        from every hand, about its size still, on pixels moving now (a tracker
        astray slides onto what stands still: a wall, a shelf) and not on a person."""
        if prev is None or self.lab is None:
            return False
        if tr.t_end is not None and self.now - tr.t_end > self.p.roll_max_s:
            return False
        c = _center(box)
        if any(np.hypot(c[0] - h[0], c[1] - h[1]) <= self.p.box_on_hand * torso for h in self.hand_pts):
            return False
        a = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
        ap = max(1.0, (prev[2] - prev[0]) * (prev[3] - prev[1]))
        if not 0.5 <= a / ap <= 2.0:
            return False
        return self.moving_frac(box) >= self.p.roll_motion and self._free_share(box) >= self.p.roll_free

    def _fall(self, t, tr, img_bgr, img_full=None):
        """Just let go: did it fall out of the hand? VitTrack loses a falling thing
        (blurred, fast), so this follows what moves: a patch unlike the fast
        background (~0.5 s), no one over it, not the hand, not in the holder's
        clothes colours, setting off from where it was let go and going on from
        frame to frame. Gone fall_min: falling, the box and the dot with it. Then
        nothing moving on where it got for fall_quiet frames: it lies there, in the
        new patch there; VitTrack starts on it and the settle goes on from there.
        -> True while it falls (this frame is the fall's, not _settle's)."""
        f = tr.fall
        if f is None or self.lab is None or self.covered is None or self.bg_short is None:
            return False
        p = self.p
        if t - f["t0"] > p.fall_s or (not f["falling"] and t - f["t0"] > p.fall_start_s):
            tr.fall = None
            return False
        dt = min(0.5, max(1e-3, t - f["tl"]))
        f["tl"] = t
        torso = tr.torso
        sw, sh = f["size"]
        sz = max(sw, sh, 4.0)
        px, py = f["at"][0] + f["v"][0] * dt, f["at"][1] + f["v"][1] * dt
        reach = sz + p.fall_speed * torso * dt + (0.0 if f["falling"] else 0.5 * torso)
        got = self._moving_patch((px, py), reach, sw * sh, torso, tr.person)
        if got is not None:
            c, bb = got
            f["v"] = ((c[0] - f["at"][0]) / dt, (c[1] - f["at"][1]) / dt)
            f["at"], f["quiet"], f["n"] = c, 0, f.get("n", 0) + 1
            put = tr.put_at or c
            f["moved"] = float(np.hypot(c[0] - put[0], c[1] - put[1]))
            down = c[1] - put[1]             # a fall goes down (a screen playing beside it does not)
            if not f["falling"] and f["n"] >= 2 and f["moved"] >= p.fall_min * torso and down >= 0.5 * f["moved"]:
                f["falling"] = True
                tr.tracker, tr.roll_box = None, None
                print(f"[follow] item {tr.item.id}: falling out of the hand, following it")
            if f["falling"]:
                tr.box, tr.end, tr.settle_from = bb, c, c
                tr.path.append((t, float(c[0]), float(c[1])))
                tr.name_due = max(tr.name_due, t + p.settle_s)
                return True
            return False
        f["quiet"] += 1
        if not f["falling"]:
            return False
        if f["quiet"] < p.fall_quiet:
            return True
        # it lies where it got: the new patch there (else the last box of it moving)
        lies = self._new_patch(f["at"], 1.5 * sz, sw * sh)
        box = lies if lies is not None else tr.box
        c = _center(box)
        tr.box, tr.end, tr.settle_from = box, c, c
        if tr.path:
            tr.path.append((t, float(c[0]), float(c[1])))
        tr.name_due = t + p.settle_s
        tr.fall = None
        if self.vision is not None and img_bgr is not None:
            tr.tracker, tr.misses = self._vt_new(img_bgr, img_full, box), 0
        print(f"[follow] item {tr.item.id}: fell and lies at ({c[0]:.0f}, {c[1]:.0f})")
        return True

    def _window(self, at, r):
        h, w = self.lab.shape[:2]
        x0, y0 = max(0, int(at[0] - r)), max(0, int(at[1] - r))
        x1, y1 = min(w, int(at[0] + r) + 1), min(h, int(at[1] + r) + 1)
        return (x0, y0, x1, y1) if x1 - x0 >= 2 and y1 - y0 >= 2 else None

    def _moving_patch(self, at, r, area_box, torso, person):
        """The moving patch (unlike the fast background, no one over it, not a hand,
        not the person's clothes) nearest `at` within r -> (centre, box) or None."""
        win = self._window(at, r)
        if win is None:
            return None
        x0, y0, x1, y1 = win
        cur = self.lab[y0:y1, x0:x1]
        moving = ((np.linalg.norm(cur - self.bg_short[y0:y1, x0:x1], axis=2) > self.p.diff)
                  & (self.covered[y0:y1, x0:x1] == 0) & self.valid[y0:y1, x0:x1])
        moving = cv2.morphologyEx(moving.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, labels, stats, cent = cv2.connectedComponentsWithStats(moving, connectivity=8)
        area_box = max(1.0, area_box)
        body = self._clothes(person)
        best, best_d = None, None
        for i in range(1, n):
            sx, sy, sw, sh, area = (int(v) for v in stats[i])
            if area < max(8, 0.15 * area_box) or sw * sh > 8 * area_box:
                continue
            c = (x0 + float(cent[i][0]), y0 + float(cent[i][1]))
            d = np.hypot(c[0] - at[0], c[1] - at[1])
            if d > r or any(np.hypot(c[0] - h[0], c[1] - h[1]) < 0.25 * torso for h in self.hand_pts):
                continue
            if body is not None and pal.match_frac(cur[labels == i], body) >= self.p.lies_body:
                continue                     # their own arm or sleeve moving
            if best_d is None or d < best_d:
                best, best_d = (c, (float(x0 + sx), float(y0 + sy), float(x0 + sx + sw), float(y0 + sy + sh))), d
        return best

    def _new_patch(self, at, r, area_box):
        """The largest new patch (unlike the slow background, no one over it) within
        r of `at` -> its box, or None."""
        win = self._window(at, r)
        if win is None:
            return None
        x0, y0, x1, y1 = win
        new = ((np.linalg.norm(self.lab[y0:y1, x0:x1] - self.bg_long[y0:y1, x0:x1], axis=2) > self.p.diff)
               & (self.covered[y0:y1, x0:x1] == 0) & self.valid[y0:y1, x0:x1])
        new = cv2.morphologyEx(new.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, _, stats, _ = cv2.connectedComponentsWithStats(new, connectivity=8)
        best = None
        for i in range(1, n):
            sx, sy, sw, sh, area = (int(v) for v in stats[i])
            if area < max(8, 0.15 * max(1.0, area_box)) or sw * sh > 8 * max(1.0, area_box):
                continue
            if best is None or area > best[0]:
                best = (area, (float(x0 + sx), float(y0 + sy), float(x0 + sx + sw), float(y0 + sy + sh)))
        return None if best is None else best[1]

    def _lies_near(self, box, hand_box=None):
        """New pixels (unlike the slow background, no one over them, not in
        hand_box: the box with the hand now) of at least lies_novel of the box's
        area in the box grown by half its size each way: something put down there.
        Just let go, it is not still yet to the fast background: not asked."""
        if self.lab is None or self.covered is None or self.bg_long is None:
            return False
        h, w = self.lab.shape[:2]
        bw, bh = box[2] - box[0], box[3] - box[1]
        g = 0.5 * max(bw, bh)
        x0, y0 = max(0, int(box[0] - g)), max(0, int(box[1] - g))
        x1, y1 = min(w, int(box[2] + g) + 1), min(h, int(box[3] + g) + 1)
        if x1 - x0 < 2 or y1 - y0 < 2:
            return False
        cur = self.lab[y0:y1, x0:x1]
        d_long = np.linalg.norm(cur - self.bg_long[y0:y1, x0:x1], axis=2)
        new = (d_long > self.p.diff) & (self.covered[y0:y1, x0:x1] == 0) & self.valid[y0:y1, x0:x1]
        if hand_box is not None:
            hx0, hy0 = max(0, int(hand_box[0]) - x0), max(0, int(hand_box[1]) - y0)
            hx1, hy1 = int(hand_box[2]) + 1 - x0, int(hand_box[3]) + 1 - y0
            if hx1 > 0 and hy1 > 0:
                new[hy0:max(hy0, hy1), hx0:max(hx0, hx1)] = False
        return float(new.sum()) >= self.p.lies_novel * max(1.0, bw * bh)

    def _on_body(self, tr, box):
        """Is the item's box on its holder's own body (face, hair, collar, chest, cuff)?"""
        return self.own_body is not None and box is not None and bool(self.own_body(tr.person, box))

    def _hand_at_box(self, box, torso):
        """The seen hand at the box (its tip within box_on_hand torso lengths of the
        centre, or inside the box) -> (x, y, person, side), the nearest; or None."""
        c = _center(box)
        best, best_d = None, None
        for h in self.hand_pts:
            d = np.hypot(c[0] - h[0], c[1] - h[1])
            inside = box[0] <= h[0] <= box[2] and box[1] <= h[1] <= box[3]
            if (inside or d <= self.p.box_on_hand * torso) and (best_d is None or d < best_d):
                best, best_d = h, d
        return best

    def _settle(self, t, tr, img_bgr, covered, img_full=None):
        """A moment after the put-down (settle_s): the box keeps following the
        item lying there, its dot with it. The box moving off (with the hand
        going away), lost, or with people over it: kept where it was."""
        if tr.tracker is None or img_bgr is None or self.vision is None:
            return
        t0 = time.perf_counter()
        got = self._vt_step(tr.tracker, img_bgr, img_full)
        self._ms("vittrack", t0)
        if got is None:
            tr.misses += 1
            if tr.misses >= self.p.lost_frames:
                tr.tracker = None
            return
        box = tuple(float(v) for v in got[0])
        tr.misses = 0
        if self._on_body(tr, box):
            tr.tracker = None                # slid onto the one who let it go: kept where it was
            return
        hand = self._hand_at_box(box, tr.torso)
        if hand is not None and tr.box is not None and tr.rolled_t is None:
            c, start = _center(box), tr.settle_from or _center(tr.box)
            off = np.hypot(c[0] - start[0], c[1] - start[1])
            if off > 0.5 * self.p.box_still_r * tr.torso:
                # the box goes off with a hand: the item still in it (the hand model said "let go"
                # too soon: 2026-12-01 01:48, a mouse lying in the palm), or VitTrack slid onto
                # the hand that let it go. Where it was let go says which, once the hand is off it
                if off >= self.p.rehold_d * tr.torso:
                    tr.rehold_n += 1
                    if self._lies_near(tr.box, box):
                        # something new lies by where it was let go: the item, and the box slid onto
                        # the hand (2026-12-01 02:49: item 54 "still in" the hand, its box on the hand,
                        # while the hand model saw the item picked again where it lay)
                        tr.tracker, tr.rehold_n = None, 0
                        return
                    if tr.rehold_n >= self.p.rehold_frames and self._nothing_new(tr.box):
                        print(f"[follow] item {tr.item.id}: nothing where it was let go, its box goes on with "
                              f"#{getattr(hand[2], 'tid', '?')}'s hand: still in it")
                        self.reheld.append((tr, hand[2], hand[3], (hand[0], hand[1]), box))
                        return
                return                       # watching; the box is not where it lies
        tr.rehold_n = 0
        last = tr.roll_box or tr.box
        if last is not None:
            c, prev = _center(box), _center(last)
            if np.hypot(c[0] - prev[0], c[1] - prev[1]) > 0.5 * self.p.box_still_r * tr.torso:
                if not self._rolls(tr, last, box, tr.torso):
                    tr.tracker, tr.roll_box = None, None   # it goes on moving: the hand going away
                    return
                if tr.roll_box is None:
                    tr.roll_box = box    # rolling on its own? a second frame says (one can be the
                    return               # hand's own motion over where the item lay)
                # slipped out of the hand, rolling / falling: the box and its way go with it;
                # where it lies is final settle_s after it stops
                tr.roll_box = box
                if tr.rolled_t is None:
                    print(f"[follow] item {tr.item.id}: rolling away from the hand, following it")
                tr.rolled_t = t
                tr.box, tr.end, tr.settle_from = box, c, c
                tr.path.append((t, float(c[0]), float(c[1])))
                tr.name_due = max(tr.name_due, t + self.p.settle_s)
                return
        tr.roll_box = None
        if self._free_share(box) < 0.5:
            return                       # someone over it now: no telling
        start = tr.settle_from or tr.end or _center(tr.box or box)
        c = _center(box)
        if (np.hypot(c[0] - start[0], c[1] - start[1]) > self.p.settle_reach * tr.torso
                or self.novel_frac(box) < self.p.settle_novel):
            # crept off it a little each frame, onto what was always there (2026-11-28 19:08:
            # a bottle set down, the box 60 px off onto the partition 3 s later)
            tr.tracker = None
            return
        tr.box = box
        tr.end = _center(box)
        if tr.path:
            tr.path[-1] = (tr.path[-1][0], *tr.end)

    def reopen(self, t, tr, person, side, point):
        """An item carried out of the picture is back in it, in `person`'s hand:
        its way goes on from where it was last seen (the same line, the same
        place it was taken from)."""
        tr.rolled_t, tr.roll_box, tr.rehold_n, tr.fall = None, None, 0, None
        if (tr.state == "placed" and tr.t_end is not None and t - tr.t_end > self.p.fresh_way_s
                and point is not None):
            # taken again a while after it was put down: a new way from where it lay
            tr.path = [(t, float(point[0]), float(point[1]))]
            tr.recent.clear()
        tr.state, tr.t_end, tr.end = "held", None, None
        tr.t_start, tr.frozen = t, False    # unseen_s counts from now
        tr.name_due = None                  # named again when put down again
        tr.settle_from = None
        tr.place_unsure = False
        tr.person, tr.person_gone, tr.t_gone, tr.hand_away_since = person, False, None, None
        tr.empty_since = None
        tr.looks.clear()                    # the old looks are where it lay: taken away, new there too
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
        -> [(trail, "placed" | "gone" | "touched", point)] ended this frame
        (touched: it was never taken; its trail is dropped)."""
        self.now = t
        self.hand_pts = [(h[0], h[1], person, s) for kp, _, person in seen.values() for s, _, _ in HANDS
                         if (h := hand_tip(kp, s)) is not None]
        self.reheld = []
        self.scene(img_lab, covered)
        if img_bgr is not None:
            self.frames.append((t, img_bgr, img_full))
        self.reattached = []
        ended = []
        for tr in self.trails:
            if not tr.active:
                continue
            it = tr.item
            # 0. a touch, not a pick: the place it was taken from is as it was
            # (judged with touch off too: a "taken" keeps the place's looks, _put_back)
            if tr.origin is not None and self._touched(t, tr, img_lab, covered) and self.p.touch:
                ended.append((tr, "touched", None))
                continue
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
            frozen = self._freeze(t, tr)
            if tr.held_recent(t, self.p.held_s):
                # the hand model sees it held: its place is the path; put-downs come
                # from the hand model, not from the hand standing still
                if tr.held[0] > tr.held_used:
                    tr.held_used = tr.held[0]
                    if self._look_agrees(tr):
                        # VitTrack was on the object the hand model saw, at that moment: it
                        # goes on (no jump back to the older look, no new start)
                        tr.seen_at = tr.held[:3]
                        if img_bgr is not None:
                            self._between_looks(t, tr, img_bgr, img_full)
                    else:
                        self._restart_on_look(t, tr, img_bgr, img_full)
                elif tr.tracker is not None and img_bgr is not None:
                    self._between_looks(t, tr, img_bgr, img_full)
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
            if self.vision is not None and img_bgr is not None and not frozen:
                where = self._follow_box(t, tr, img_bgr, covered, tip, got[1] if got is not None else tr.torso,
                                         img_full)
                if where is not None:
                    ended.append((tr, "placed", where))
                    continue
            if tr.person_gone:
                # The track id was lost (crouching, turning, walking behind
                # someone): the hand now at the item, whoever it is, holds it.
                where = self._where(tr)
                taker = self._hand_at(where, seen, tr.person) if where is not None and not frozen else None
                if taker is not None:
                    old = tr.person
                    tr.person, (tr.item.hand, _tip) = taker[0], taker[1:]
                    tr.item.held_side = None
                    tr.person_gone, tr.t_gone, tr.hand_away_since = False, None, None
                    self.reattached.append((tr, old))
                    continue
                lying = self._left_lying(tr, covered)
                if lying is not None and not knobs.off("dualbg"):
                    print(f"[follow] item {tr.item.id}: its holder out of sight, it lies where the hand "
                          f"model last saw it ({lying[0]:.0f}, {lying[1]:.0f}): put down, not carried out")
                    ended.append((tr, "placed", lying))
                    continue
                # no one there: the way does not go on. A box still kept is only watched
                # for a put-down just before they left (still_box below), never drawn:
                # a tracker left alone drifts onto the shelf behind
                waiting = t - tr.t_gone < self.p.reattach_s
                still_box = tr.box is not None and tr.box_still is not None and t - tr.t_gone < self.p.gone_wait
                last = getattr(tr.person, "box", None)
                # the motion is theirs only if no one seen now stands there: someone else working
                # at their seat kept the item held 3 min where no one held it (2026-12-14 15:12,
                # Camera 1, item 18040 of #7187, #7175 typing where #7187 had sat)
                if (last is not None and self.moving_frac(last) >= self.p.hidden_motion
                        and not self._seat_taken(last, tr.person, seen)):
                    tr.t_moved = t
                hidden = t - tr.t_moved < self.p.hidden_quiet_s and t - tr.t_gone < self.p.hidden_max_s
                if not tr.spots and not waiting and not still_box and not hidden:
                    ended.append((tr, "gone", None))
                continue
            # 3. the hand that holds it, now
            if got is None:
                # its person is not seen right now (the track id may have just
                # changed): a hand of someone else at the item takes it over
                if t - tr.last_tip > self.p.reattach_after and tr.path and not frozen:
                    taker = self._hand_at(self._where(tr), seen, tr.person)
                    if taker is not None:
                        old = tr.person
                        tr.person, tr.item.hand, tr.item.held_side = taker[0], taker[1], None
                        tr.last_tip = t
                        self.reattached.append((tr, old))
                continue
            kp, torso = got[0], got[1]
            tr.torso = torso
            if frozen:
                continue                     # not followed: the way stays where the hand model last saw it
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

        touched = [tr for tr, how, _ in ended if how == "touched"]
        self.trails = [tr for tr in self.trails if tr not in touched]     # never an item: no trace
        for tr, how, point in ended:
            if how == "touched":
                continue
            if how == "gone" and self._back_to_seen(tr):
                point = None             # its way ends where it was last seen (the path's end now)
            self.finish(t, tr.item, how, point, unseen=True)   # every put-down here is a rule's
        self.trails = [tr for tr in self.trails if tr.active or t - tr.t_end <= self.p.keep_s]
        for tr in self.trails:           # put down a moment ago: the box still on it
            if tr.state == "placed" and tr.name_due is not None and tr.t_end < t:
                if not self._fall(t, tr, img_bgr, img_full):
                    self._settle(t, tr, img_bgr, covered, img_full)
        self._name_items(t, img_bgr, img_full)
        return ended

    # ------------------------------------------------------------------ inside
    def _seat_taken(self, box, person, seen):
        """Someone seen now covers half of `box` (the lost `person`'s last box): the
        motion there is theirs."""
        area = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
        for _, _, other in seen.values():
            b = getattr(other, "box", None)
            if other is person or b is None:
                continue
            w = min(box[2], b[2]) - max(box[0], b[0])
            h = min(box[3], b[3]) - max(box[1], b[1])
            if w > 0 and h > 0 and w * h >= 0.5 * area:
                return True
        return False

    def _freeze(self, t, tr):
        """Not seen by the hand model for unseen_s (nor since this camera started
        following it): no longer followed. Once, as it stops: its way cut back to
        the hand model's last look, the box and the spots dropped. -> frozen now."""
        if self.p.unseen_s <= 0:
            return False
        last = max(tr.held[0] if tr.held is not None else -1e9, tr.t_start)
        if t - last <= self.p.unseen_s:
            tr.frozen = False                # seen again: followed again
            return False
        if not tr.frozen:
            tr.frozen = True
            tr.tracker = tr.box = tr.finding = None
            tr.spots, tr.spot = [], None
            if tr.held is not None and tr.path:
                lt, lx, ly = tr.held[:3]
                kept = [q for q in tr.path if q[0] <= lt + 1e-6] or tr.path[:1]
                if kept[-1][1:] != (lx, ly) and lt >= kept[-1][0]:
                    kept.append((lt, float(lx), float(ly)))
                tr.path = kept
                tr.recent.clear()
                tr.smooth_at = None
            print(f"[follow] item {tr.item.id}: the hand model has not seen it for {t - last:.0f}s: "
                  f"no longer followed, kept where it last saw it")
        return True

    def _between_looks(self, t, tr, img_bgr, img_full=None):
        """Between two looks of the hand model: VitTrack (started on its last
        box) carries the item's box this frame. A box that left the object the
        hand model saw is dropped until its next look."""
        t0 = time.perf_counter()
        got = self._vt_step(tr.tracker, img_bgr, img_full)
        self._ms("vittrack", t0)
        if got is None:
            tr.misses += 1
            if tr.misses >= self.p.lost_frames:
                tr.tracker = None
            return
        box = got[0]
        c = _center(box)
        if self._on_body(tr, box):
            tr.tracker = None            # slid onto their sleeve, collar, hair: wait for the hand model
            return
        if np.hypot(c[0] - tr.held[1], c[1] - tr.held[2]) > self.p.near_hand * tr.torso:
            if self._rolls(tr, tr.box, box, tr.torso):
                tr.rolled_t = t          # slipped out of the hand (the hand model's look is late): with it
            else:
                tr.tracker = None        # drifted off the object: wait for the hand model
                return
        tr.box, tr.misses = box, 0
        tr.box_hist.append((t, tuple(float(v) for v in box)))
        tr.seen_at = (t, *c)
        self._add(tr, t, c[0], c[1], tr.torso)

    def _vt_new(self, img_bgr, img_full, box):
        """VitTrack started on `box` (img_bgr px), on the full-resolution frame
        when there is one: a bottle across the room is ~10 px wide in the 640 px
        frame, too few for VitTrack, which then slid onto the hand (2026-11-28
        18:46, item 475 put back on a desk Camera 3 saw from the door).
        -> (tracker, scale) or None."""
        if knobs.off("vittrack"):
            return None
        img, k = (img_full, img_full.shape[1] / img_bgr.shape[1]) if img_full is not None else (img_bgr, 1.0)
        t = self.vision.tracker(img, [v * k for v in box])
        return None if t is None else (t, k)

    def _vt_step(self, vt, img_bgr, img_full):
        """One frame of a VitTrack from _vt_new -> (box img_bgr px, score) or None."""
        t, k = vt if isinstance(vt, tuple) else (vt, 1.0)
        img = img_full if (k != 1.0 and img_full is not None) else img_bgr
        if abs(img.shape[1] / img_bgr.shape[1] - k) > 1e-3:
            return None                  # the frame size changed under it
        got = self.vision.step(t, img)
        if got is None:
            return None
        return tuple(float(v) / k for v in got[0]), (got[1] if len(got) > 1 else None)

    def _look_agrees(self, tr):
        """Was VitTrack's box, at the moment of the hand model's newest look,
        on the object that look saw?"""
        lt, _, _, lbox = tr.held
        if tr.tracker is None or lbox is None or not tr.box_hist:
            return False
        ht, hbox = min(tr.box_hist, key=lambda e: abs(e[0] - lt))
        if abs(ht - lt) > 0.2:
            return False
        (hx, hy), (lx, ly) = _center(hbox), _center(lbox)
        diag = np.hypot(lbox[2] - lbox[0], lbox[3] - lbox[1])
        return np.hypot(hx - lx, hy - ly) <= LOOK_AGREE * diag

    def _restart_on_look(self, t, tr, img_bgr, img_full=None):
        """The hand model's look (a few frames old) and VitTrack disagree, or
        no VitTrack: the way goes back to the look, and VitTrack starts on the
        look's own frame and catches up to now. It used to start on the newest
        frame with the older box (the item had moved on since): a box off the
        item, a jump back, a way that looped (2026-11-28 18:40, item 440)."""
        lt, lx, ly, lbox = tr.held
        if len(tr.path) > 1 and tr.path[-1][0] > lt:
            # the way VitTrack drew after the look disagrees with it: cut back
            tr.path = [p for p in tr.path if p[0] <= lt] or tr.path[:1]
            tr.recent.clear()
            tr.smooth_at = None
        self._add(tr, lt, lx, ly, tr.torso)
        tr.box, tr.tracker, tr.finding = lbox, None, None
        tr.seen_at = (lt, lx, ly)
        tr.box_hist.clear()
        if self.vision is None or img_bgr is None or lbox is None:
            return
        t0 = time.perf_counter()
        at = min(self.frames, key=lambda f: abs(f[0] - lt)) if self.frames else (t, img_bgr, img_full)
        if abs(at[0] - lt) > 0.15:
            at = (t, img_bgr, img_full)  # its frame is gone: start on the newest (as before)
        tr.tracker, tr.misses = self._vt_new(at[1], at[2], lbox), 0
        tr.box_hist.append((at[0], tuple(float(v) for v in lbox)))
        for ft, img, full in list(self.frames):
            if ft <= at[0] or tr.tracker is None:
                continue
            got = self._vt_step(tr.tracker, img, full)
            if got is None:
                tr.misses += 1
                if tr.misses >= self.p.lost_frames:
                    tr.tracker = None
                continue
            box = tuple(float(v) for v in got[0])
            c = _center(box)
            if np.hypot(c[0] - lx, c[1] - ly) > self.p.near_hand * tr.torso:
                tr.tracker = None        # drifted off the object: wait for the next look
                break
            tr.box, tr.misses = box, 0
            tr.box_hist.append((ft, box))
            tr.seen_at = (ft, *c)
            self._add(tr, ft, c[0], c[1], tr.torso)
        self._ms("vittrack", t0)

    def _left_lying(self, tr, covered):
        """The holder just went out of sight: was the item put down before? A look
        of it by the hand model at most left_look_s before they went, where
        something new now lies still and no one is over it, not where it was taken
        from (taken away, that place is new as well) -> that box's centre, or None."""
        if self.lab is None or covered is None or self.bg_long is None or tr.t_gone is None:
            return None
        for tl, box in reversed(tr.looks):
            if tl < tr.t_gone - self.p.left_look_s:
                break
            if tr.origin_box is not None and _overlap(box, tr.origin_box) >= 0.3:
                continue
            if tr.origin_box is None and tl - tr.item.t_pick < 1.0:
                continue
            if (self._free_share(box) >= 0.5 and self.static_frac(box, covered) >= self.p.static_frac
                    and self.novel_frac(box) >= self.p.lies_novel):
                return _center(box)
        return None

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
            found, at = None, (img_bgr, img_full)
            if tr.finding is not None:
                future, at = tr.finding
                if not future.done():
                    return None
                tr.finding = None
                try:
                    found = future.result()
                except Exception as e:  # noqa: BLE001  a failed look is a look that found nothing
                    print(f"[follow] item search failed: {e}")
            elif tip is not None and t >= tr.next_find and not knobs.off("yoloe"):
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
                    tr.finding = (self.finder.submit(job), (img_bgr, img_full))
                    return None
                t0 = time.perf_counter()
                found = v.find(img_bgr, tip, torso, tr.item.look, self.lab, self.novel_frac, full=img_full)
                self._ms("yoloe", t0)
            if found is not None and (self.not_the_held(tr, found[0], t) or self._on_body(tr, found[0])):
                found = None                 # something else by the hand, or the holder's own body: look again
            if found is not None:
                box, tr.label = found
                tr.labels[tr.label] = tr.labels.get(tr.label, 0) + 1
                # the tracker starts on the frame YOLOE looked at; the next
                # frames carry it to where the item is now
                tr.tracker = self._vt_new(at[0], at[1], box)
                tr.box, tr.misses = box, 0
                tr.seen_at = (t, *_center(box))
                tr.box_still, tr.still_fg, tr.hand_away_since = (t, *_center(box)), 0.0, None
                if tr.tracker is None:      # no tracker: a box for this frame only
                    tr.box = None
            return None
        t0 = time.perf_counter()
        got = self._vt_step(tr.tracker, img_bgr, img_full)
        self._ms("vittrack", t0)
        if got is not None and self._on_body(tr, got[0]):
            got = None                       # slid onto the holder's sleeve, collar, hair
        if got is not None:
            box = got[0]
            c, prev = _center(box), _center(tr.box) if tr.box is not None else _center(box)
            moving = np.hypot(c[0] - prev[0], c[1] - prev[1]) > 0.5 * p.box_still_r * torso
            far = tip is not None and np.hypot(c[0] - tip[0], c[1] - tip[1]) > p.near_hand * torso
            if moving and far:
                if self._rolls(tr, tr.box, box, torso):
                    tr.rolled_t = t          # slipped out of the hand and rolls: the box goes with it
                else:
                    got = None               # flew off on its own: the tracker went astray
        if got is None:
            tr.misses += 1
            if tr.misses >= p.lost_frames:
                tr.tracker, tr.box, tr.next_find = None, None, t
            return None
        tr.box, tr.misses = box, 0
        tr.seen_at = (t, *_center(box))
        c = _center(box)
        rolled = tr.rolled_t is not None and t - tr.rolled_t < p.roll_max_s
        if tip is not None and np.hypot(c[0] - tip[0], c[1] - tip[1]) > p.near_hand * torso and not rolled:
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
        if (tip is None and still_for >= p.stuck_s and tr.still_fg < p.wrong_frac
                and self.novel_frac(box) < p.wrong_frac and self.moving_frac(box) < p.wrong_frac):
            # the hand out of sight, the box standing on what was always there (the
            # edge of a shelf, the wall): not the item. 2026-11-28 18:17: the holder at
            # the picture's edge, the box on a shelf corner 20 s, the dot in mid-air
            print(f"[follow] item {tr.item.id}: its box {tuple(round(v) for v in box)} stood {still_for:.1f}s "
                  f"on the background, the hand unseen: not the item, looking again")
            tr.tracker, tr.box, tr.label, tr.next_find = None, None, None, t + p.find_every
            tr.box_still, tr.still_fg = None, 0.0
            return None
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
        if (settled or rested) and tr.still_fg >= p.static_frac and not knobs.off("dualbg"):
            return c                     # it lies there: the box's centre
        return None

    def not_the_held(self, tr, box, t):
        """A box found by the hand moments after the hand model last saw the
        item (find_near_s): not the item when away from where it was seen, or of
        another size (find_near)."""
        if tr.held is None or tr.held[3] is None or t - tr.held[0] > self.p.find_near_s:
            return False
        hb = tr.held[3]
        size = max(hb[2] - hb[0], hb[3] - hb[1], 1.0)
        (cx, cy), (hx, hy) = _center(box), _center(hb)
        if np.hypot(cx - hx, cy - hy) > self.p.find_near * size:
            return True
        a = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
        ah = max(1.0, (hb[2] - hb[0]) * (hb[3] - hb[1]))
        return not 1 / 3 <= a / ah <= 3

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
        if not tr.moved and tr.path:     # judged on every point, not only those kept (step: close up,
            need = self.p.move_min * torso   # a torso as tall as the picture keeps few)
            if self.lab is not None and self.p.move_max_frame > 0:
                need = min(need, self.p.move_max_frame * self.lab.shape[0])
            if np.hypot(x - tr.path[0][1], y - tr.path[0][2]) > need:
                tr.moved = True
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
        if knobs.off("handstill"):
            return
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
        if not (0 <= x < w and 0 <= y < h):
            # the hand tip (the wrist pushed on along the forearm) out of the picture: no spot.
            # A negative end made bg[0:-4] 356 rows but the disk none (2026-11-26 20:57, a frame lost)
            return None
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
            if (not tr.active and tr.t_end is not None and self.now - tr.t_end > self.p.show_ended_s
                    and tr.name_due is None and tr.naming is None):
                continue                 # ended a while ago, lies where it lies, named: kept (keep_s), not drawn
            pts, box = tr.path, tr.box
            if tr.active and tr.empty_since is not None and self.now - tr.empty_since <= self.p.empty_wait_s:
                # its hand seen empty: shown where it was last held (empty_wait_s)
                pts = [q for q in tr.path if q[0] <= tr.empty_since] or tr.path[:1]
                box = tr.held[3] if tr.held is not None else None
            if not tr.active and tr.t_end is not None and self.now - tr.t_end > self.p.path_keep_s:
                pts = []                 # long ended: only where it lies
            last = pts[-1] if pts else None
            if len(pts) > 2 and self.p.path_step > 0:   # back and forth on one spot: one point
                pts = gate_path(pts, min(self.p.path_step * tr.torso, self.p.path_step_cap * h),
                                self.p.path_dwell_s)
            if len(pts) > 2:             # drop wiggles smaller than the tolerance (Douglas-Peucker)
                xy = np.float32([[x, y] for _, x, y in pts]).reshape(-1, 1, 2)
                keep = cv2.approxPolyDP(xy, max(1.0, self.p.simplify * tr.torso), False).reshape(-1, 2)
                pts = [(0.0, float(x), float(y)) for x, y in keep]
                if tr.active:            # the item now stays the last point
                    pts.append((0.0, last[1], last[2]))
            if len(pts) > max_points:
                idx = np.linspace(0, len(pts) - 1, max_points).round().astype(int)
                pts = [pts[i] for i in idx]
            out.append({
                "id": int(tr.item.id),
                "trackId": int(tr.person.tid),
                "state": tr.state,
                "certain": bool(tr.item.certain),
                "moved": self.is_moved(tr),    # False: not shown, no number yet (move_min)
                "settling": tr.state == "placed" and tr.name_due is not None,   # let go: where it lies not final yet
                "placeUnsure": bool(tr.place_unsure),   # put down where nothing new lies: no dot once its way is dropped
                "pickT": round(float(tr.item.t_pick), 2),
                "endT": None if tr.t_end is None else round(float(tr.t_end), 2),
                "path": [[round(float(x) / w, 4), round(float(y) / h, 4)] for _, x, y in pts],
                # float(): boxes and points from the models can be numpy float32, which
                # json cannot write (it froze every browser's picture, server.Viewer)
                "end": None if tr.end is None else [round(float(tr.end[0]) / w, 4), round(float(tr.end[1]) / h, 4)],
                # with models: the item's box (now, or where it ended), and YOLOE's name for it
                "box": None if box is None or (tr.active and tr.person_gone)
                else [round(float(box[0]) / w, 4), round(float(box[1]) / h, 4),
                      round(float(box[2]) / w, 4), round(float(box[3]) / h, 4)],
                "label": tr.label,
                # the name YOLOE gave it most often (label above is only the newest look's)
                "name": tr.name,           # item_names (CLIP) on its picture lying still; YOLOE's guesses were noise
                # across cameras (identity): carried into this picture from that camera; its
                # way ended in that camera (put down there while this one still saw it held)
                "from": getattr(tr.item, "came_from", None),
                "endedIn": getattr(tr.item, "ended_in", None),
            })
        return out


def gate_path(pts, r, dwell_s):
    """A path [(t, x, y)] as drawn. Its points come only as the item moves (Params.step),
    so a stop is time between points. A point is drawn once the item went r from the
    last one drawn, or where it stayed dwell_s (points within r/2 of the first, the
    next one that long after it; where it was longest) at least r/3 from it: a short move ending in a
    stop is drawn, a hand working on one spot is not. A point within r/2 of one drawn
    before (not where it is) takes that one's place, so going back and forth between two
    spots draws one line, not a scribble. The first and the last point stay."""
    if r <= 0 or len(pts) < 3:
        return pts
    out = [pts[0]]
    cur = (pts[0][1], pts[0][2])
    spot = [pts[0]]                   # the points the item may be staying at

    def put(t, x, y):
        nonlocal cur
        old = [q for q in out if (q[1], q[2]) != cur] or out
        near = min(old, key=lambda q: (q[1] - x) ** 2 + (q[2] - y) ** 2)
        if math.hypot(near[1] - x, near[2] - y) <= r / 2:
            x, y = near[1], near[2]   # back where it was: the same point, the same line
        if (x, y) != cur:
            out.append((t, x, y))
            cur = (x, y)

    def left(t):                      # the item left the spot at t: did it stay there?
        if spot and t - spot[0][0] >= dwell_s:
            # where it was, by how long it was at each point (the time to the next one)
            w = [max(b[0] - a[0], 1e-3) for a, b in zip(spot, spot[1:] + [(t, 0, 0)])]
            x = sum(q[1] * k for q, k in zip(spot, w)) / sum(w)
            y = sum(q[2] * k for q, k in zip(spot, w)) / sum(w)
            if math.hypot(x - cur[0], y - cur[1]) >= r / 3:
                put(spot[-1][0], x, y)

    for t, x, y in pts[1:]:
        if spot and (math.hypot(x - spot[0][1], y - spot[0][2]) > r / 2   # moved off the spot
                     or t - spot[-1][0] >= dwell_s):                      # or stood still, then moved
            left(t)
            spot = []
        if math.hypot(x - cur[0], y - cur[1]) >= r:
            put(t, x, y)
            spot = []
        spot.append((t, x, y))
    if (pts[-1][1], pts[-1][2]) != cur:
        out.append(pts[-1])
    return out


def _ascii(text):
    """Vietnamese -> plain ASCII for cv2.putText ("xanh lá" -> "xanh la", "đỏ" -> "do")."""
    text = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return "".join(c for c in text if not unicodedata.combining(c)).encode("ascii", "ignore").decode()


def draw(img, items, held_labels=True):
    """Followed items (Follower.snapshot, normalized) drawn on a BGR picture:
    a red ring with a cross where it was taken from, the path, the item now (a
    box) or where it ended (a green dot where it was put down, else a filled
    square with how it ended). The same marks as the dashboard's ItemTrails.
    held_labels=False: no text by items in hand (the caller writes its own)."""
    red, green = (77, 90, 255), (138, 195, 76)      # front-end tokens alarm, placed (BGR)
    h, w = img.shape[:2]
    k = max(1, round(w / 640))
    for it in items:
        pts = np.int32([[x * w, y * h] for x, y in it["path"]])
        if len(pts) == 0:
            if it.get("placeUnsure"):
                continue                 # long ended where nothing new lies: no dot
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
        # today's number, and what the models guess it is (cv2 draws ASCII only: "xanh la")
        looks = _ascii(" ".join(x for x in (it.get("name"), it.get("colour")) if x))
        name = f"item {it.get('no') or it['id']}" + (f" {looks}" if looks else "")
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
            if it["state"] == "placed" and it.get("placeUnsure"):
                cv2.circle(img, (x, y), r, (0, 0, 0), k + 2, cv2.LINE_AA)
                cv2.circle(img, (x, y), r - k, green, k, cv2.LINE_AA)
                color = green
                label = f"{name} placed?"   # the state's own name, as on the Monitor (ItemTrails)
            elif it["state"] == "placed":
                cv2.circle(img, (x, y), r, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(img, (x, y), r - k, green, -1, cv2.LINE_AA)
                color = green
                label = f"{name} settling" if it.get("settling") else f"{name} placed"
            else:
                cv2.rectangle(img, (x - r, y - r), (x + r, y + r), (0, 0, 0), -1)
                cv2.rectangle(img, (x - r + k, y - r + k), (x + r - k, y + r - k), color, -1)
                label = f"{name} {it['state']}"
            at = (x + r + 3 * k, y + 4 * k)
        else:
            continue
        if held and not held_labels:
            continue
        cv2.putText(img, label, at, cv2.FONT_HERSHEY_SIMPLEX, 0.45 * k, (0, 0, 0), 3 * k, cv2.LINE_AA)
        cv2.putText(img, label, at, cv2.FONT_HERSHEY_SIMPLEX, 0.45 * k, color, k, cv2.LINE_AA)
    return img
