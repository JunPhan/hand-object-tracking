"""
identity.py — one id per person and one id per item for every camera.

Each camera tracks its people with its own ByteTrack: track ids mean nothing
to another camera, and a person who turns away or is hidden for a moment comes
back under a new one. The Registry, shared by all the cameras of a server,
gives every person one id (gid) whatever camera sees them, and keeps every
item's journey across cameras:

people
    a new track waits for a few looks of the ReID model (reid_model: what the
    person looks like, as a vector), then gets the gid of the person it looks
    like, among those not in this camera's picture right now (they can be in
    another camera's: the lab's cameras overlap), or a new gid. The look is
    compared with what the person looked like in each camera (one mean per
    camera: light and angle differ between cameras). In the lab two people
    are only 0.2-0.3 apart, so looks alone are strict; where the person was
    helps: a track that starts where someone of this camera was lost moments
    ago (the tracker loses people who crouch, turn or pass behind someone) is
    them unless they look clearly different. A camera that sees only part of
    people (a torso over a desk) finds several people about as close; then
    the one in another camera's picture right now is them (the cameras
    overlap), and close ids never seen in one picture together are one
    person seen twice: they are merged (two ids ever seen together never are). A track that the item tracker
    rejoins with a lost one (same place, same clothes) takes its gid.

    Looks fail when a camera sees only part of a person (a camera over a
    desk: a torso and an arm, never a face or legs). What the cameras saw
    happen helps there: two cameras seeing a pick at the same moment by two
    ids never seen together in one picture saw ONE person pick ONE item. The
    two ids become one (the older), and what the person looks like in each
    camera is kept, so next time that camera knows them by their look.
    Likewise someone who comes into a camera's picture already holding
    something, while an item that was carried out of every picture is still
    on its way, is that someone with that item: the id and the item's id go
    on in this camera.

    And items in hand in two cameras at once, picked up within pair_pick_s
    of each other and held together for pair_s, are one item in one hand
    (the lab's cameras overlap): one item, one person. Which with which: by
    what the items look like (the colours of each item's box, kept per
    camera: a black can with a green logo looks so from either side), or,
    with no look yet, only when each camera has one item in hand.

    These are only trusted when they cannot be someone else's: no other pick
    at that moment, one item in hand per camera, and the looks not clearly
    apart (evidence_d). A wrong merge would mix two people's looks for good.

items
    an item's id comes from here, so it is unique across cameras. Its journey
    is held by a gid: while held, every camera that sees that person follows
    it too (carry_ins), from the hand; put down in one camera, it is put down
    in every camera (ended_elsewhere); carried out of every picture, the
    journey waits carry_s for the person to show up in a camera again, then
    ends ("gone"). Only an item some camera has seen itself (the hand model
    saw it in the hand, or the item models found its box) goes to other
    cameras: a pick only the video model guessed stays where it was seen.
    Each person brings at most two items (two hands), and a camera that
    cannot find the item it was handed (declined) is not asked again for
    decline_s.

Saved (save / load, the server: <data-dir>/identities.npz, every minute
and on stop): what each person looks like in each camera, which ids were
seen together, the next person and item ids. A restart or a camera added
later keeps everyone's id; a person unseen for people_keep_s is forgotten.
The file holds what people look like (not pictures, but still about real
people): it lives in data/, never committed.

Thread-safe: each camera calls from its own worker thread.
"""

import json
import os
import threading
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from tracking import knobs


@dataclass
class Params:
    match_d: float = 0.18       # 1 - cosine of mean looks: the same person below this. Lab video
                                # (OSNet-AIN): same person 0.01-0.12, two people 0.20-0.54
    margin: float = 0.04        # ... and the next best person this much farther, else wait
    looks: int = 3              # looks of a new track before deciding who it is ...
    look_gap_s: float = 0.2     # ... this far apart (frames in a row look the same: no new information)
    wait_s: float = 3.0         # decide by then with what there is (>= 1 look); ambiguous: a new person
    every_s: float = 0.5        # a known person is looked at this often (their look per camera)
    near_s: float = 3.0         # a person of this camera lost at most this long ago ...
    near_r: float = 0.8         # ... this close to where the new track starts (box heights) ...
    near_d: float = 0.3         # ... is the new track when its look is at least this close
    bank: int = 40              # looks kept per person and camera
    forget_s: float = 900.0     # a camera's track (and an ended journey) unseen this long is forgotten
    people_keep_s: float = 12 * 3600.0     # a person unseen this long is forgotten (a new id when back)
    saved_looks: int = 20       # looks per person and camera written to the file
    same_pick_s: float = 3.0    # two cameras seeing the same person pick something up this close
                                # in time: one item (the cameras overlap)
    coincide_s: float = 3.0     # two cameras seeing a pick this close in time by two ids never seen
                                # together: one person, one item (the ids are merged)
    together_s: float = 1.0     # two ids seen in one picture within this long are two people
    elsewhere_s: float = 1.0    # a person seen in another camera this recently is "there now"
    arrive_s: float = 10.0      # a track this new to a camera, seen holding something: it may have
                                # brought an item on its way from another camera
    pair_pick_s: float = 5.0    # one item in hand in each of two cameras, picked this close in time ...
    pair_s: float = 1.5         # ... and both held together this long: one item, one person
    pair_late_s: float = 3.0    # picked farther apart than pair_pick_s (one camera kept the item in hand
                                # while the other lost it and picked it again, or saw the pick late):
                                # still one item when the only item in hand in each camera, looking alike
                                # (item_sim, the looks known), held together this long. 2026-12-08: a blue
                                # box held 95 s in Camera 1 (#5558), picked 75 s later in Camera 2 (#5565):
                                # two items, two people
    item_sim: float = 0.55      # ... looking at least this alike (item_similarity), when both looks known
    item_margin: float = 0.1    # ... and clearly more alike than any other pairing of them
    stale_s: float = 20.0       # an item "in hand" in a camera that has not seen the item itself this long
                                # (only the hand followed) is left out of the pairing, and of the count
                                # of items in hand there: 2026-11-25, a guessed book followed by the hand
                                # for 3 min in Camera 4 made a bottle in both cameras two items
    place_s: float = 1.5        # a new track starting where one person of this camera was lost at most
    place_r: float = 0.5        # this long ago, this close (box heights), and nobody else: that person,
                                # with no look needed (a body cut by the picture's edge gives none; their
                                # look, if any, only has to be within evidence_d). 2026-11-25: one person
                                # at Camera 4's edge got a second id, #844 -> #848
    item_sure: float = 0.7      # items this alike outweigh the people's looks (a half-seen body in one
                                # camera looks unlike the whole one in the other)
    evidence_d: float = 0.55    # the rules above never join two people whose looks are this far apart
                                # (another camera's angle and a half-seen body: one person up to ~0.45)
    tie_max: int = 3            # people as close as the best (margin) beyond which a look decides nothing
    again_n: int = 2            # two ids in two cameras picking things up at the same moment (coincide_s)
    again_s: float = 1800.0     # this many times within this long, and clearly more often than either did
                                # with anyone else (half as often at most): one person seen from two sides.
                                # 2026-11-25 16:42, two people at the desk: #994 (Camera 3) and #891
                                # (Camera 4) were one man, each pick seen by both; nothing joined them
    nearest: int = 3            # a look is compared with a person's this many closest looks in a camera
                                # (a person turning away looks unlike their mean, like their own back)
    ghost_s: float = 1.0        # a new track whose box has not moved is not given an id this long ...
    ghost_move: float = 0.05    # ... (moved: its centre or height off the first box by this many box
                                #     heights) ...
    ghost_frames: int = 3       # ... for this many frames in a row (a small box's jitter alone moved a
                                #     figurine on a shelf, 2026-11-22: it got a person's id again)
    ghost_spread: float = 0.04  # ... and after that, still unmoved with looks this alike (1 - cosine to
                                # their mean, median), it is not a person: the pose model scoring a
                                # chair or a lamp (2026-11-21 recording: chair 0.01-0.02 moved, looks
                                # 0.009-0.033; people >= 0.11 moved, >= 0.048 looks). No id, never "in
                                # one picture" with anyone (it had made one person two for good)
    ghost_near_d: float = 0.2   # ... unless it starts where someone of this camera was lost moments
                                # ago and looks this much like them (near_r, near_s): someone sitting
                                # still, tracked again. The chair took a lost person's id at 0.29
    dup_iou: float = 0.4       # two boxes in one picture overlapping this much (IoU) ...
    dup_inside: float = 0.85    # ... the smaller this much inside the larger: the pose model boxed one
                                # person twice (same recording: 0.50-0.65 / 0.89-1.00; a person and
                                # something else <= 0.22 IoU). Not "two people in one picture", and the
                                # person boxed already stays a candidate for the new track
    carry_s: float = 60.0
    decline_s: float = 10.0     # a camera that could not find an item it was handed: not again this soon
    hands: int = 2              # items one person can bring into a picture
    spot_votes: int = 3         # tracking/overlap: a new track at the spot of one person in another camera's
                                # picture this many frames in a row is that person (looks not clearly apart)
    spot_fix_s: float = 2.0     # two ids at one spot in two cameras, or one id at two spots at once, this
                                # long: made one id (merged, or the newer track takes the older one's id)
    spot_apart_s: float = 3.0   # two ids at two spots of two cameras at one moment this long: two people
    debug: bool = False         # print every decision (who a new track is, and how close)       # an item carried out of every picture: its holder has this long to
                                # show up in a camera with it, else its journey ends there


@dataclass
class Person:
    gid: int
    looks: dict = field(default_factory=dict)       # camera -> deque of look vectors
    tracks: dict = field(default_factory=dict)      # camera -> local track id now
    where: dict = field(default_factory=dict)       # camera -> (t, box) last seen there
    last_seen: float = 0.0

    def mean(self, cam):
        v = np.mean(self.looks[cam], axis=0)
        return v / (np.linalg.norm(v) + 1e-9)

    def dist(self, q, cam, k):
        """1 - cosine of look q to this person in a camera: to the mean, or to the
        mean of the k closest single looks when closer (another side of them)."""
        bank = np.asarray(self.looks[cam])
        d_mean = 1.0 - float(q @ self.mean(cam))
        if len(bank) < 2 * k:
            return d_mean
        near = np.sort(1.0 - bank @ q)[:k]
        return min(d_mean, float(near.mean()))


@dataclass
class Track:
    cam: str
    tid: int
    first_seen: float
    last_seen: float
    gid: int | None = None
    looks: list = field(default_factory=list)       # while undecided
    last_look: float = -1e9
    box: tuple | None = None                        # first box seen (x1, y1, x2, y2) px
    now_box: tuple | None = None                    # newest box
    moved: bool = False                            # its box left the first one (ghost_move) ...
    off_frames: int = 0                            # ... for ghost_frames frames in a row (so far)
    said_ghost: bool = False                        # --debug-identity said it is not a person
    assigned: float = 1e18                          # when it got its id (one id, one body: the first keeps it)
    vec: object = None                              # its newest look (one id, one body: who fits the id best)
    pt: tuple | None = None                         # overlap.anchor: (x, y picture heights, good, keypoints)
    spot: int | None = None                         # the person at its spot in another camera ...
    spot_n: int = 0                                 # ... so many frames in a row (spot_votes)
    banned: set = field(default_factory=set)        # ids it had and lost (the spots said wrong): not again
    born: float | None = None                       # when the track started (first_seen is reset when it
                                                    # is decided again; this never is)

    def __post_init__(self):
        if self.born is None:
            self.born = self.first_seen


@dataclass
class Journey:
    id: int
    cam: str                    # the camera that saw the pick
    t_pick: float
    gid: int | None = None      # who holds it (None until their id is decided)
    holder: tuple | None = None  # (camera, local track id) of the newest holder
    state: str = "held"         # held | placed | gone
    cams: dict = field(default_factory=dict)        # camera -> "held" | "placed" | "gone" (its trail there)
    t_end: float | None = None
    left_all: float | None = None  # when the last camera's trail ended "gone"
    ended_in: str | None = None    # camera where it was put down
    seen: bool = False             # some camera saw the item itself (Hands23, or its box)
    seen_cam: dict = field(default_factory=dict)    # camera -> last time it saw the item itself while in
                                                    # hand there (or it came into hand there): stale_s
    looks: dict = field(default_factory=dict)       # camera -> colours of its box there (item_look)
    twin: int | None = None        # another camera's item picked at the same moment: joined once both
                                   # are seen as objects (a guessed pick is not evidence)
    declined: dict = field(default_factory=dict)    # camera -> when it could not find it
    crowd: int = 1                 # people in its camera's picture when it was picked


class Registry:
    def __init__(self, params=None):
        self.p = knobs.apply(params or Params(), "identity")
        self.lock = threading.Lock()
        self.people = {}            # gid -> Person
        self.tracks = {}            # (cam, tid) -> Track
        self.journeys = {}          # item id -> Journey
        self.next_gid = 1
        self.next_item = 1
        self.names = {}             # camera -> its name
        self._pairs = {}            # (item id, item id) -> since when held at once (_pair_up)
        self._coincide = {}         # frozenset of two ids -> times they picked things up at once (_again)
        self._said = {}             # (item id, item id) -> why not joined, last said (--debug-identity)
        self.merged_people = {}     # id -> the id it became (merged), for reading old logs
        self.merged_items = {}      # item id -> the item id it became
        self.together = set()       # frozenset({gid, gid}) ever seen in one picture: two people
        self.renames = {}           # camera -> {old item id: new}, for that camera to apply
        from tracking import overlap as overlap_mod
        self.overlap = None if knobs.off("overlap") else overlap_mod.Overlap()   # spots across cameras
        if self.overlap is not None:
            self.overlap.names = self.names
        self._spot = {}             # what the spots said -> (since, last seen): it must last (_lasting)

    # ------------------------------------------------------------ people
    def wants_look(self, cam, t, tids):
        """Which of this camera's tracks a look (ReID) is wanted for now:
        every frame while undecided, every every_s after. -> {tid: any look
        will do} (True: undecided for wait_s already, a half-hidden look is
        better than none)."""
        with self.lock:
            out = {}
            for tid in tids:
                tr = self.tracks.get((cam, tid))
                gap = self.p.look_gap_s if tr is None or tr.gid is None else self.p.every_s
                if tr is None or t - tr.last_look >= gap:
                    out[tid] = tr is not None and tr.gid is None and t - tr.first_seen > self.p.wait_s
            return out

    def update(self, cam, t, boxes, looks, points=None):
        """One frame of a camera: boxes {tid: (x1, y1, x2, y2) px} seen now,
        looks {tid: vector} that came back from the ReID model (any frame's),
        points {tid: overlap.anchor(...)} (where each stands, for the spot map).
        -> {tid: gid or None}."""
        p = self.p
        tids = list(boxes)
        with self.lock:
            for tid, box in boxes.items():
                tr = self.tracks.get((cam, tid))
                if tr is None:
                    tr = self.tracks[(cam, tid)] = Track(cam, tid, t, t)
                if tr.box is None:
                    tr.box = tuple(map(float, box))
                elif not tr.moved:
                    tr.off_frames = tr.off_frames + 1 if self._moved(tr.box, box) else 0
                    tr.moved = tr.off_frames >= p.ghost_frames
                tr.now_box = tuple(map(float, box))
                tr.last_seen = t
                if points is not None:
                    tr.pt = points.get(tid)
            for tid, v in looks.items():
                tr = self.tracks.get((cam, tid))
                if tr is None:
                    continue
                tr.vec = v
                if tr.gid is None:
                    tr.looks.append(v)
                else:
                    self._learn(self.people[tr.gid], cam, v)
            now = set(tids)
            # undecided tracks, the longest waiting first
            for tr in sorted((self.tracks[(cam, tid)] for tid in tids), key=lambda x: x.first_seen):
                if tr.gid is None and self._maybe_ghost(tr, t):
                    near = self._near(tr, t, now)
                    if not (near and near[0][0] <= p.ghost_near_d):
                        continue             # not moved yet: a person, or a chair the pose model scored
                if tr.gid is None:
                    same = self._near_place(tr, now)
                    if same is not None:     # the track broke, the person did not move: them
                        if p.debug:
                            print(f"[identity] {tr.cam} track {tr.tid}: where #{same.gid} was lost "
                                  f"{tr.first_seen - same.where[tr.cam][0]:.1f}s before, nobody else")
                        self._assign(tr, same, t)
                        continue
                if tr.gid is None:
                    there = self._spot_elsewhere(tr, t, now)
                    if there is not None:    # standing where one person stands in another camera: them
                        print(f"[identity] {self.names.get(cam, cam)} track {tr.tid}: #{there.gid}, "
                              f"at their spot in another camera")
                        self._assign(tr, there, t)
                        continue
                    if tr.spot_n and t - tr.first_seen < 2 * p.wait_s:
                        continue             # someone at its spot in another camera: a few frames more
                if tr.gid is None and not tr.looks and t - tr.first_seen > 3 * p.wait_s:
                    self._assign(tr, self._new_person(), t)     # never a clear look (always half hidden)
                if tr.gid is not None or not tr.looks:
                    continue
                if len(tr.looks) < p.looks and t - tr.first_seen < p.wait_s and not self._near(tr, t, now):
                    continue
                self._decide(tr, t, now)
            self._one_body(cam, t, tids)
            self._places(cam, t, tids)
            here = {}
            for tid in tids:
                tr = self.tracks[(cam, tid)]
                if tr.gid is not None:
                    person = self.people[tr.gid]
                    person.last_seen = t
                    person.tracks[cam] = tid
                    person.where[cam] = (t, tuple(map(float, boxes[tid])))
                    here.setdefault(tr.gid, []).append(boxes[tid])
            gids = sorted(here)
            for i, a in enumerate(gids):
                for b in gids[i + 1:]:
                    # one person boxed twice is not two people in one picture
                    if not any(self._same_box(ba, bb) for ba in here[a] for bb in here[b]):
                        self.together.add(frozenset((a, b)))
            self._forget(t)
            return {tid: self.tracks[(cam, tid)].gid for tid in tids}

    # ------------------------------------------------------------ spots (tracking/overlap)
    def _others_now(self, cam, t):
        """Other cameras' people at this moment, where the spot map can tell:
        {camera: {tid: point}} (overlap.anchor's: keypoints too)."""
        out = {}
        if self.overlap is None:
            return out
        for c, (tc, people) in list(self.overlap.now.items()):
            if c != cam and abs(t - tc) <= self.overlap.p.sync_s and self.overlap.trusted(cam, c):
                out[c] = {tid: pt for tid, (_, pt, _) in people.items()}
        return out

    def _spot_elsewhere(self, tr, t, now):
        """The one person standing at this track's spot in another camera's
        picture, spot_votes frames in a row, not in this picture, looks not
        clearly apart -> Person, or None."""
        if self.overlap is None or tr.pt is None:
            return None
        found = set()
        for c, theirs in self._others_now(tr.cam, t).items():
            k = self.overlap.at_spot(tr.cam, tr.pt, c, theirs)
            o = self.tracks.get((c, k)) if k is not None else None
            if o is None:
                continue
            if o.gid is None:            # someone there, not decided yet: wait for them
                found.add(None)
                continue
            if o.gid not in self.people or o.gid in tr.banned:
                continue
            person = self.people[o.gid]
            if self._other_here(tr, person, now):
                continue
            if tr.looks and person.looks:
                q = np.mean(tr.looks, axis=0)
                q = q / (np.linalg.norm(q) + 1e-9)
                if min(person.dist(q, cc, self.p.nearest) for cc in person.looks) > self.p.evidence_d:
                    continue
            found.add(person.gid)
        if len(found) != 1:
            tr.spot, tr.spot_n = None, 0
            return None
        gid = next(iter(found))          # None: someone not decided yet (spot_n counts the wait)
        if gid == tr.spot and tr.spot_n:
            tr.spot_n += 1
        else:
            tr.spot, tr.spot_n = gid, 1
        if gid is None or tr.spot_n < self.p.spot_votes:
            return None
        return self.people[gid]

    def _elsewhere_apart(self, tr, person, t):
        """Is `person` in another camera's picture right now, at a spot that is
        not this track's?"""
        if self.overlap is None or tr.pt is None:
            return False
        for c, theirs in self._others_now(tr.cam, t).items():
            tid = person.tracks.get(c)
            o = self.tracks.get((c, tid))
            if tid in theirs and o is not None and o.gid == person.gid:
                if self.overlap.apart(tr.cam, tr.pt, c, theirs[tid]):
                    return True
        return False

    def _holders_apart(self, ja, a, jb, b, t):
        """Items in hand in cameras a and b: are their holders at two spots?"""
        if self.overlap is None or ja.holder is None or jb.holder is None:
            return False
        ta, tb = self.tracks.get(ja.holder), self.tracks.get(jb.holder)
        if ta is None or tb is None or ta.pt is None or tb.pt is None or ta.cam == tb.cam:
            return False
        if t - ta.last_seen > 0.5 or t - tb.last_seen > 0.5:
            return False
        return bool(self.overlap.apart(ta.cam, ta.pt, tb.cam, tb.pt))

    def _lasting(self, key, t):
        """How long the spots have said `key`, without a gap of a second."""
        since, last = self._spot.get(key, (t, t))
        if t - last > 1.0:
            since = t
        self._spot[key] = (since, t)
        return t - since

    def _places(self, cam, t, tids):
        """This camera's people against the other cameras' at this moment, by
        the spot map: the map learns from them; one person at one spot under
        two ids becomes one id; one id at two spots is decided again; two ids
        at two spots for a while are two people."""
        ov = self.overlap
        if ov is None:
            return
        mine = {tid: self.tracks[(cam, tid)] for tid in tids
                if self.tracks[(cam, tid)].pt is not None
                and (self.tracks[(cam, tid)].gid is not None or self.tracks[(cam, tid)].moved)}
        for c, theirs in self._others_now(cam, t).items():
            if not ov.confident(cam, c):
                continue                 # the map not checked lately (a camera moving?): undo nothing
            pts = {tid: tr.pt for tid, tr in mine.items()}
            for tid, tr in list(mine.items()):
                # one spot, the one person there in each picture, two ids
                k = ov.at_spot(cam, tr.pt, c, theirs)
                o = self.tracks.get((c, k)) if k is not None else None
                if (o is not None and tr.gid is not None and o.gid is not None and o.gid != tr.gid
                        and ov.at_spot(c, theirs[k], cam, pts) == tid):
                    key = ("one", cam, tid, c, k, tr.gid, o.gid)
                    if self._lasting(key, t) >= self.p.spot_fix_s:
                        self._spot.pop(key, None)
                        self._one_at_spot(tr, o, t)
                if tr.gid is None:
                    continue
                # one id at two spots
                k = self.people[tr.gid].tracks.get(c) if tr.gid in self.people else None
                o = self.tracks.get((c, k))
                if k in theirs and o is not None and o.gid == tr.gid and ov.apart(cam, tr.pt, c, theirs[k]):
                    key = ("two", cam, tid, c, k, tr.gid)
                    if self._lasting(key, t) >= self.p.spot_fix_s:
                        self._spot.pop(key, None)
                        newer = tr if tr.assigned >= o.assigned else o
                        print(f"[identity] #{tr.gid} at two spots at once ({self.names.get(cam, cam)} and "
                              f"{self.names.get(c, c)}): {self.names.get(newer.cam, newer.cam)} track "
                              f"{newer.tid} decided again")
                        self._undecide(newer, t)
                        continue
                # two ids at two spots: two people (never merged)
                for k2, pt in theirs.items():
                    o2 = self.tracks.get((c, k2))
                    if o2 is None or o2.gid is None or o2.gid == tr.gid or not tr.pt[2]:
                        continue
                    pair = frozenset((tr.gid, o2.gid))
                    if pair in self.together or not ov.apart(cam, tr.pt, c, pt):
                        continue
                    if self._lasting(("apart", pair), t) >= self.p.spot_apart_s:
                        self.together.add(pair)
        if len(self._spot) > 500:
            self._spot = {k: v for k, v in self._spot.items() if t - v[1] <= 5.0}
        ov.observe(cam, t, {tid: (tr.gid, tr.pt, bool(tr.pt[2])) for tid, tr in mine.items()})

    def _one_at_spot(self, tr, o, t):
        """Tracks tr and o of two cameras box one person (the same spot) under
        two ids: one id. Never seen together: merged; else the newer track
        takes the older one's id (or, that id on someone in its picture, is
        decided again). The older id on someone else in the newer track's
        picture, the newer id free in the older one's: the older track takes the
        newer id (2026-12-08: #5498 on a man in Camera 1 and on the man across
        the desk in Camera 2, where the first was #5691)."""
        x, y = tr.gid, o.gid
        where = f"{self.names.get(tr.cam, tr.cam)} and {self.names.get(o.cam, o.cam)}"
        if self._could_be_one(x, y, t) and not self._apart_people(x, y):
            keep, drop = min(x, y), max(x, y)
            if self._merge(keep, drop):
                print(f"[identity] #{drop} is #{keep}: one spot in {where}")
                return
        newer, older = (tr, o) if tr.assigned >= o.assigned else (o, tr)
        if older.gid not in self.people or newer.gid not in self.people:
            return
        if not self._worn_by_other(older.gid, newer):
            self._take(newer, older.gid, t, where)
        elif not self._worn_by_other(newer.gid, older):
            self._take(older, newer.gid, t, where)
        else:
            print(f"[identity] {self.names.get(newer.cam, newer.cam)} track {newer.tid} (#{newer.gid}) is at "
                  f"#{older.gid}'s spot in {where}, both ids on someone else: decided again")
            self._undecide(newer, t)

    def _worn_by_other(self, gid, tr):
        """Is id gid on another body in tr's picture now?"""
        tid = self.people[gid].tracks.get(tr.cam)
        other = self.tracks.get((tr.cam, tid)) if tid is not None else None
        return (other is not None and other is not tr and other.gid == gid
                and abs(tr.last_seen - other.last_seen) <= self.p.together_s)

    def _take(self, tr, gid, t, where):
        """Track tr goes by id gid from now on (the spot map says so)."""
        print(f"[identity] {self.names.get(tr.cam, tr.cam)} track {tr.tid}: #{tr.gid} -> #{gid}, "
              f"one spot in {where}")
        for j in self.journeys.values():
            if j.holder == (tr.cam, tr.tid):
                j.gid = gid
        prev = self.people.get(tr.gid)
        if prev is not None and prev.tracks.get(tr.cam) == tr.tid:
            del prev.tracks[tr.cam]
        tr.gid, tr.assigned = gid, t
        self.people[gid].tracks[tr.cam] = tr.tid

    def _undecide(self, tr, t):
        """Back to undecided (its id was wrong): decided again as a new track."""
        for j in self.journeys.values():
            if j.holder == (tr.cam, tr.tid) and j.gid == tr.gid:
                j.gid = None
        prev = self.people.get(tr.gid)
        if prev is not None and prev.tracks.get(tr.cam) == tr.tid:
            del prev.tracks[tr.cam]
        if tr.gid is not None:
            tr.banned.add(tr.gid)
        tr.gid, tr.looks, tr.assigned = None, [], 1e18
        tr.first_seen, tr.last_look = t, -1e9
        tr.spot, tr.spot_n = None, 0
        tr.moved = True                  # a person (it had an id), not a chair

    def _one_body(self, cam, t, tids):
        """One id, one body in a picture: tracks of this frame sharing an id
        that box different bodies (not one person boxed twice) -> the one that
        has had the id longest keeps it; the others are decided again (as new
        tracks: a link, a merge or a place guess gave them the wrong person).
        2026-11-25, Camera 3 + 4: #882 on three people, #878 and #867 on two."""
        by = {}
        for tid in tids:
            tr = self.tracks[(cam, tid)]
            if tr.gid is not None:
                by.setdefault(tr.gid, []).append(tr)
        for gid, trs in by.items():
            if len(trs) < 2:
                continue
            # the one whose look fits the id clearly best keeps it; else the one that had it first
            # (2026-11-25: #903 by a 0.23 look kept it over a 0.01 look, again and again)
            person = self.people.get(gid)
            fit = {}
            if person is not None and cam in person.looks:
                for tr in trs:
                    if tr.vec is not None:
                        v = tr.vec / (np.linalg.norm(tr.vec) + 1e-9)
                        fit[id(tr)] = 1.0 - float(v @ person.mean(cam))
            keep = min(trs, key=lambda x: (x.assigned, x.first_seen))
            if len(fit) == len(trs):
                best = min(trs, key=lambda x: fit[id(x)])
                if best is not keep and fit[id(keep)] - fit[id(best)] >= self.p.margin:
                    keep = best
            for tr in trs:
                if tr is keep or self._same_box(tr.now_box, keep.now_box):
                    continue
                if self.p.debug:
                    print(f"[identity] {self.names.get(cam, cam)} track {tr.tid}: #{gid} is track "
                          f"{keep.tid} in this picture: decided again")
                tr.gid, tr.looks, tr.assigned = None, [], 1e18
                tr.first_seen, tr.last_look = t, -1e9
            if gid in self.people:
                self.people[gid].tracks[cam] = keep.tid

    def _same_box(self, a, b):
        """Two boxes in one picture that are one person boxed twice (dup_iou, dup_inside)?"""
        if a is None or b is None:
            return False
        ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        inter = ix * iy
        aa, bb = (a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])
        if aa <= 0 or bb <= 0:
            return False
        return (inter / (aa + bb - inter) >= self.p.dup_iou
                and inter / min(aa, bb) >= self.p.dup_inside)

    def _other_here(self, tr, person, now):
        """Is `person` someone else in this picture now (a track of theirs here,
        not boxing the same body as tr)?"""
        tid = person.tracks.get(tr.cam)
        if tid is None or tid not in now or tid == tr.tid:
            return False
        theirs = self.tracks.get((tr.cam, tid))
        if theirs is None or theirs.gid != person.gid:
            return False                 # that track goes by another id now
        return not self._same_box(theirs.now_box, tr.now_box)

    def _crowd(self, cam, t):
        """People in a camera's picture now: its tracks seen this moment that are
        people (an id, or a box that has moved; not a chair the pose model scored)."""
        return sum(1 for (c, _), tr in self.tracks.items()
                   if c == cam and t - tr.last_seen <= 0.5 and (tr.gid is not None or tr.moved))

    def _moved(self, first, box):
        """Has a box left the track's first box (ghost_move box heights)?"""
        h = max(1.0, first[3] - first[1])
        dc = np.hypot((box[0] + box[2] - first[0] - first[2]) / 2, (box[1] + box[3] - first[1] - first[3]) / 2)
        return dc > self.p.ghost_move * h or abs((box[3] - box[1]) - h) > self.p.ghost_move * h

    def _maybe_ghost(self, tr, t):
        """An undecided track not to decide now: never moved, and either too new
        to tell or, by now, looking the same in every look (a thing, not a person)."""
        if tr.moved:
            return False
        if t - tr.first_seen < self.p.ghost_s:
            return True
        if len(tr.looks) < 2:
            return True
        q = np.asarray(tr.looks, float)
        q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-9)
        m = q.mean(axis=0)
        m = m / (np.linalg.norm(m) + 1e-9)
        ghost = float(np.median(1.0 - q @ m)) <= self.p.ghost_spread
        if ghost and self.p.debug and not tr.said_ghost:
            tr.said_ghost = True
            print(f"[identity] {tr.cam} track {tr.tid}: not moved, every look alike: "
                  f"no id while it stays put (a thing, or someone very still)")
        return ghost

    def looked(self, cam, t, tids):
        """A look of these tracks was sent to the ReID model now."""
        with self.lock:
            for tid in tids:
                tr = self.tracks.get((cam, tid))
                if tr is not None:
                    tr.last_look = t
                else:
                    self.tracks[(cam, tid)] = Track(cam, tid, t, t, last_look=t)

    def _near(self, tr, t, now):
        """People of this camera lost moments ago where the track started,
        whose look is already close enough -> [(d, person)], or []."""
        if tr.box is None or not tr.looks:
            return []
        q = np.mean(tr.looks, axis=0)
        q = q / (np.linalg.norm(q) + 1e-9)
        cx, cy = (tr.box[0] + tr.box[2]) / 2, (tr.box[1] + tr.box[3]) / 2
        out = []
        for person in self.people.values():
            seen = person.where.get(tr.cam)
            if (seen is None or person.gid in tr.banned or self._other_here(tr, person, now)
                    or t - seen[0] > self.p.near_s):
                continue
            b = seen[1]
            h = max(1.0, b[3] - b[1], tr.box[3] - tr.box[1])
            if np.hypot(cx - (b[0] + b[2]) / 2, cy - (b[1] + b[3]) / 2) > self.p.near_r * h:
                continue
            if tr.cam not in person.looks:
                continue
            d = 1.0 - float(q @ person.mean(tr.cam))
            if d < self.p.near_d:
                out.append((d, person))
        return sorted(out, key=lambda x: x[0])

    def _near_place(self, tr, now):
        """The one person of this camera lost at most place_s before the track
        started, within place_r box heights of its first box, not in the
        picture now, and not clearly unlike its looks (evidence_d) -> Person;
        None when nobody or several fit."""
        if tr.box is None:
            return None
        cx, cy = (tr.box[0] + tr.box[2]) / 2, (tr.box[1] + tr.box[3]) / 2
        fit = []
        for person in self.people.values():
            seen = person.where.get(tr.cam)
            if seen is None or person.gid in tr.banned or self._other_here(tr, person, now):
                continue
            if not 0.0 <= tr.first_seen - seen[0] <= self.p.place_s:
                continue
            b = seen[1]
            h = max(1.0, b[3] - b[1], tr.box[3] - tr.box[1])
            ratio = (tr.box[3] - tr.box[1]) / max(1.0, b[3] - b[1])
            if (np.hypot(cx - (b[0] + b[2]) / 2, cy - (b[1] + b[3]) / 2) <= self.p.place_r * h
                    and 0.75 <= ratio <= 1.33):
                fit.append(person)
        if len(fit) != 1:
            return None
        person = fit[0]
        b = person.where[tr.cam][1]
        for tid in now:                          # someone else standing over that place now (walking
            o = self.tracks.get((tr.cam, tid))   # past in front): the new track may be them
            if o is not None and o is not tr and o.now_box is not None and _iou(o.now_box, b) > 0.3:
                return None
        if tr.looks and tr.cam in person.looks:
            q = np.mean(tr.looks, axis=0)
            q = q / (np.linalg.norm(q) + 1e-9)
            if 1.0 - float(q @ person.mean(tr.cam)) > self.p.evidence_d:
                return None
        return person

    def _learn(self, person, cam, v):
        person.looks.setdefault(cam, deque(maxlen=self.p.bank)).append(v)

    def _decide(self, tr, t, now):
        """Who an undecided track is: the closest person not in this camera's
        picture now, when close and clearly closer than the next; else, while
        it may still become clear, wait; else a new person."""
        near = self._near(tr, t, now)
        if len(near) == 1 or (len(near) > 1 and near[1][0] - near[0][0] >= self.p.margin):
            if self.p.debug:
                print(f"[identity] {tr.cam} track {tr.tid}: where #{near[0][1].gid} was lost, look {near[0][0]:.2f}")
            self._assign(tr, near[0][1], t)
            return
        q = np.mean(tr.looks, axis=0)
        q = q / (np.linalg.norm(q) + 1e-9)
        dists = []
        for person in self.people.values():
            if self._other_here(tr, person, now) or person.gid in tr.banned:
                continue                 # in this picture already: someone else (or wrong before)
            if not person.looks:
                continue                 # never seen clearly: nothing to compare with
            if self._elsewhere_apart(tr, person, t):
                continue                 # in another camera right now, at another spot: someone else
            d = min(person.dist(q, c, self.p.nearest) for c in person.looks)
            dists.append((d, person))
        dists.sort(key=lambda x: x[0])
        best = dists[0] if dists else None
        second = dists[1][0] if len(dists) > 1 else 9.0
        if self.p.debug:
            print(f"[identity] {tr.cam} track {tr.tid} ({len(tr.looks)} looks, {t - tr.first_seen:.1f}s): "
                  + (", ".join(f"#{q.gid} {d:.2f}" for d, q in dists[:4]) or "nobody to compare"))
        if best is not None and best[0] < self.p.match_d and second - best[0] >= self.p.margin:
            self._assign(tr, best[1], t)
            return
        if best is not None and best[0] < self.p.match_d:
            tied = [p for d, p in dists if d < self.p.match_d and d - best[0] < self.p.margin]
            # the cameras overlap: the one in another camera's picture right now
            there = [p for p in tied if any(c != tr.cam and t - w[0] <= self.p.elsewhere_s
                                            for c, w in p.where.items())]
            # among a few look-alikes only: when the look ties ten people it says nothing, and
            # "the one in the other camera" was just whoever stood there (2026-11-25: one of
            # ten -> #897, a stranger; then "#925 and #897 seen together")
            if len(there) == 1 and len(tied) <= self.p.tie_max:
                if self.p.debug:
                    print(f"[identity] {tr.cam} track {tr.tid}: #{there[0].gid}, the one of "
                          f"{[p.gid for p in tied]} in another camera now")
                self._assign(tr, there[0], t)
                return
            if len(tied) == 1:           # the only one under the threshold, the next just above it
                self._assign(tr, tied[0], t)
                return
            # one person under several ids: never together, alike -> one id (a few only, as above)
            if len(tied) <= self.p.tie_max and self._one_person(tied, t):
                keep = min(p.gid for p in tied)
                for p in tied:
                    if p.gid != keep:
                        self._merge(keep, p.gid)
                print(f"[identity] #{', #'.join(str(p.gid) for p in tied if p.gid != keep)} is #{keep}: "
                      f"alike in {self.names.get(tr.cam, tr.cam)}, never seen together")
                self._assign(tr, self.people[keep], t)
                return
            if t - tr.first_seen < self.p.wait_s:
                return                   # two people look alike: more looks
        self._assign(tr, self._new_person(), t)

    def _one_person(self, people, t):
        """Are these ids one person seen several times: no two ever in one
        picture, each alike to the others?"""
        for i, a in enumerate(people):
            for b in people[i + 1:]:
                if not self._could_be_one(a.gid, b.gid, t) or self._apart_people(a.gid, b.gid, self.p.match_d):
                    return False
        return True

    def _new_person(self):
        person = Person(self.next_gid)
        self.next_gid += 1
        self.people[person.gid] = person
        return person

    def _assign(self, tr, person, t):
        tr.gid = person.gid
        tr.assigned = t
        for v in tr.looks:
            self._learn(person, tr.cam, v)
        tr.looks = []
        person.tracks[tr.cam] = tr.tid
        person.last_seen = t
        # an item journey waiting for its holder's id
        for j in self.journeys.values():
            if j.gid is None and j.holder == (tr.cam, tr.tid):
                j.gid = person.gid

    def link(self, cam, tid, old_tid):
        """The item tracker took track `tid` for lost track `old_tid` (same
        place and clothes, or the hand now holding its item): the same person."""
        with self.lock:
            old = self.tracks.get((cam, old_tid))
            tr = self.tracks.get((cam, tid))
            if old is None or old.gid is None or tr is None or tr.gid == old.gid:
                return
            if (tr.last_seen - old.last_seen <= self.p.together_s
                    and not self._same_box(old.now_box, tr.now_box)):
                # the old track is still in the picture, another body: an item handed
                # over between two people (desks side by side), not one person
                if self.p.debug:
                    print(f"[identity] {self.names.get(cam, cam)} track {tid} not linked to #{old.gid}: "
                          f"track {old_tid} is still there")
                return
            both = old.last_seen - tr.born
            if both > self.p.together_s and not self._same_box(old.now_box, tr.now_box):
                # both tracks in the picture at once for a while, two bodies: the old one
                # lost just now (half out of the picture), the new one a neighbour whose hand
                # reached the item. Not one person (2026-12-14 14:47, Camera 2: the man at the
                # edge lost, #7125 went to the man beside him in a white T-shirt, while
                # Camera 1 still showed #7125 on the first)
                print(f"[identity] {self.names.get(cam, cam)} track {tid} (#{tr.gid}) not linked to "
                      f"#{old.gid}: both tracks were in the picture together for {both:.0f}s")
                return
            if tr.gid is not None:
                # decided apart already (the ReID model said someone else): the tracker's
                # rejoin is the stronger evidence for the same picture, moments apart
                for j in self.journeys.values():
                    if j.gid == tr.gid and j.holder == (cam, tid):
                        j.gid = old.gid
            person = self.people[old.gid]
            for v in tr.looks:
                self._learn(person, cam, v)
            tr.gid, tr.looks, tr.assigned = old.gid, [], old.assigned
            person.tracks[cam] = tid

    def _join(self, j, tr, gid, cam, t, why):
        """This camera's pick is journey j going on here: one person, one item -> j's id."""
        if j.gid is None and gid is not None:
            j.gid = gid
        elif j.gid is not None and gid is None and tr is not None:
            self._assign(tr, self.people[j.gid], t)
            print(f"[identity] {self.names.get(cam, cam)}: track {tr.tid} is #{j.gid} ({why})")
        elif j.gid is not None and gid is not None:
            keep, drop = min(j.gid, gid), max(j.gid, gid)
            if self._merge(keep, drop):
                print(f"[identity] #{drop} is #{keep}: {self.names.get(cam, cam)} and "
                      f"{self.names.get(j.cam, j.cam)} ({why})")
        j.cams[cam] = "held"
        j.left_all = None
        return j.id

    def _likeliest(self, journeys, tr, gid):
        """Of journeys whose holder may be this track, the one: first the holder
        (the only one, or the one that looks clearly most like the track), then
        of their items the one carried out of a picture last (it is the one
        that came along), else the newest."""
        holders = {j.gid for j in journeys if j.gid in self.people}
        if not holders:
            return None
        if len(holders) > 1:
            looks = list(tr.looks) + (list(self.people[gid].looks.get(tr.cam, ())) if gid in self.people else [])
            if not looks:
                return None
            q = np.mean(looks, axis=0)
            q = q / (np.linalg.norm(q) + 1e-9)
            scored = sorted((min((1.0 - float(q @ self.people[h].mean(c)) for c in self.people[h].looks),
                                 default=9.0), h) for h in holders)
            if scored[1][0] - scored[0][0] < self.p.margin:
                return None          # two people it could be: rather a new item than the wrong one
            holders = {scored[0][1]}
        mine = [j for j in journeys if j.gid in holders]
        return max(mine, key=lambda j: (j.left_all is not None, j.left_all or 0.0, j.t_pick))

    def _held_in(self, cam, besides=None):
        """Items seen in hand (the item itself, not only a guessed pick) in a
        camera's picture now, other than `besides`."""
        return sum(1 for j in self.journeys.values()
                   if j.state == "held" and j.cams.get(cam) == "held" and j.seen and j is not besides)

    def _apart(self, tr, gid, other):
        """Do this track (and its id) and person `other` look clearly like two people?
        Not known (no looks to compare): no."""
        po = self.people.get(other)
        looks = list(tr.looks)
        if gid in self.people:
            for dq in self.people[gid].looks.values():
                looks += list(dq)
        if po is None or not po.looks or not looks:
            return False
        q = np.mean(looks, axis=0)
        q = q / (np.linalg.norm(q) + 1e-9)
        return min(po.dist(q, c, self.p.nearest) for c in po.looks) > self.p.evidence_d

    def _apart_people(self, a, b, limit=None):
        """Do persons a and b look clearly like two people (any cameras):
        farther apart than limit (default evidence_d)?"""
        pa, pb = self.people.get(a), self.people.get(b)
        if pa is None or pb is None or not pa.looks or not pb.looks:
            return False
        limit = self.p.evidence_d if limit is None else limit
        d = 9.0
        for c, dq in pa.looks.items():        # camera by camera: one camera's light and angle at a time
            q = np.mean(dq, axis=0)
            q = q / (np.linalg.norm(q) + 1e-9)
            d = min(d, min(pb.dist(q, c2, self.p.nearest) for c2 in pb.looks))
        return d > limit

    def _could_be_one(self, a, b, t):
        """Could ids a and b be one person: never both in one picture lately?
        (None: not decided yet, could be anyone.)"""
        if a is None or b is None:
            return True
        if frozenset((a, b)) in self.together:
            return False
        pa, pb = self.people.get(a), self.people.get(b)
        if pa is None or pb is None:
            return False
        for cam, (ta, _) in pa.where.items():
            tb = pb.where.get(cam)
            if tb is not None and t - ta <= self.p.together_s and t - tb[0] <= self.p.together_s:
                return False
        return True

    def _merge(self, keep, drop):
        """Ids keep and drop are one person: drop goes, its looks per camera,
        tracks and items go to keep. Never two ids seen in one picture (the
        evidence for the merge may be old by now) -> False, nothing merged."""
        if keep == drop or keep not in self.people or drop not in self.people:
            return False
        now = max(self.people[keep].last_seen, self.people[drop].last_seen)
        if not self._could_be_one(keep, drop, now):
            if self.p.debug:
                print(f"[identity] #{drop} not merged into #{keep}: seen in one picture")
            return False
        pk, pd = self.people[keep], self.people.pop(drop)
        self.merged_people[drop] = keep
        for cam, looks in pd.looks.items():
            pk.looks.setdefault(cam, deque(maxlen=self.p.bank)).extend(looks)
        for cam, tid in pd.tracks.items():
            if cam not in pk.where or pd.where.get(cam, (0,))[0] >= pk.where[cam][0]:
                pk.tracks[cam] = tid
                if cam in pd.where:
                    pk.where[cam] = pd.where[cam]
        pk.last_seen = max(pk.last_seen, pd.last_seen)
        for tr in self.tracks.values():
            if tr.gid == drop:
                tr.gid = keep
        for j in self.journeys.values():
            if j.gid == drop:
                j.gid = keep
        self.together = {frozenset(keep if g == drop else g for g in pair) for pair in self.together}
        self.together = {pair for pair in self.together if len(pair) == 2}
        return True

    def final_person(self, gid):
        """The id a person goes by now (after merges), for an id from earlier."""
        seen = set()
        while gid in self.merged_people and gid not in seen:
            seen.add(gid)
            gid = self.merged_people[gid]
        return gid

    def final_item(self, item_id):
        seen = set()
        while item_id in self.merged_items and item_id not in seen:
            seen.add(item_id)
            item_id = self.merged_items[item_id]
        return item_id

    def gid(self, cam, tid):
        with self.lock:
            tr = self.tracks.get((cam, tid))
            return None if tr is None else tr.gid

    def _forget(self, t):
        for key in [k for k, tr in self.tracks.items() if t - tr.last_seen > self.p.forget_s]:
            del self.tracks[key]
        for gid in [g for g, q in self.people.items() if t - q.last_seen > self.p.people_keep_s]:
            del self.people[gid]
        for jid in [i for i, j in self.journeys.items()
                    if j.state != "held" and t - (j.t_end or t) > self.p.forget_s]:
            del self.journeys[jid]

    # ------------------------------------------------------------ items
    def new_item_id(self):
        with self.lock:
            self.next_item += 1
            return self.next_item - 1

    # ------------------------------------------------------------ the file
    def save(self, path):
        """Write the people (looks per camera), who was seen together and the
        next ids to `path` (.npz), atomically."""
        with self.lock:
            arrays, people = {}, []
            for g, q in self.people.items():
                cams = []
                for k, (cam, looks) in enumerate(q.looks.items()):
                    if looks:
                        arrays[f"p{g}_{k}"] = np.asarray(list(looks)[-self.p.saved_looks:], np.float16)
                        cams.append(cam)
                people.append({"gid": g, "lastSeen": q.last_seen, "cams": cams})
            meta = {"nextGid": self.next_gid, "nextItem": self.next_item, "people": people,
                    "together": [sorted(p) for p in self.together if all(g in self.people for g in p)],
                    "names": self.names}
        if self.overlap is not None:     # the spot map's samples: learned again after a restart otherwise
            ov, meta["overlap"] = self.overlap.arrays()
            arrays.update(ov)
        arrays["meta"] = np.frombuffer(json.dumps(meta).encode("utf-8"), np.uint8)
        part = path + ".part.npz"
        np.savez_compressed(part, **arrays)
        os.replace(part, path)

    def load(self, path, now):
        """Read what save() wrote (nothing there: a fresh start). -> people loaded."""
        if not os.path.isfile(path):
            return 0
        with np.load(path) as z, self.lock:
            meta = json.loads(bytes(z["meta"]).decode("utf-8"))
            self.next_gid = max(self.next_gid, int(meta["nextGid"]))
            self.next_item = max(self.next_item, int(meta["nextItem"]))
            self.names.update(meta.get("names", {}))
            for row in meta["people"]:
                if now - row["lastSeen"] > self.p.people_keep_s:
                    continue
                q = Person(int(row["gid"]), last_seen=float(row["lastSeen"]))
                for k, cam in enumerate(row["cams"]):
                    q.looks[cam] = deque((v.astype(np.float32) for v in z[f"p{q.gid}_{k}"]), maxlen=self.p.bank)
                self.people[q.gid] = q
            self.together = {frozenset(p) for p in meta.get("together", [])
                             if all(g in self.people for g in p) and len(p) == 2}
            if self.overlap is not None and meta.get("overlap"):
                self.overlap.restore(z, meta["overlap"])
            return len(self.people)

    def picked(self, cam, name, item_id, tid, t):
        """A camera saw a pick: the start of a journey. -> the id the item goes
        by: another camera's, when that camera saw the same person pick
        something up at the same time (the cameras overlap: one item)."""
        with self.lock:
            self.names[cam] = name
            tr = self.tracks.get((cam, tid))
            gid = None if tr is None else tr.gid
            if tr is not None and gid is None and not tr.moved:
                # a chair does not pick things up: someone standing very still (2026-11-28
                # 17:54, a man standing behind the desk took an item as "#None"); decided
                # at the next frame, and the journey takes the id then (_assign)
                tr.moved = True
            if gid is not None:
                gid = self._again(gid, cam, t)
            if gid is not None:
                for j in self.journeys.values():
                    if (j.gid == gid and j.state == "held" and j.cam != cam and j.cams.get(cam) != "held"
                            and abs(j.t_pick - t) <= self.p.same_pick_s):
                        j.cams[cam] = "held"
                        j.left_all = None
                        return j.id
            twin = None
            if tr is not None:
                open_ = [j for j in self.journeys.values()
                         if j.state == "held" and j.cams.get(cam) != "held"
                         and (gid is None or j.gid != gid)
                         and self._could_be_one(j.gid, gid, t) and not self._apart(tr, gid, j.gid)]
                # the same pick seen by another camera, under another id: one person, one item,
                # once both are seen as objects (holding: _join_twins)
                at_once = [j for j in self.journeys.values()
                           if j.state == "held" and j.cam != cam and j.cams.get(cam) != "held"
                           and abs(j.t_pick - t) <= self.p.coincide_s]
                twins = [j for j in at_once if (gid is None or j.gid != gid) and self._could_be_one(j.gid, gid, t)]
                if len(twins) == 1:
                    twin = twins[0].id
                if self.p.debug and at_once:
                    why = ("a twin, joined once both are seen" if twin is not None
                           else "several picks at once elsewhere" if len(twins) > 1
                           else "the holders were seen together")
                    print(f"[identity] {name} item {item_id} (#{gid}) picked as "
                          f"{', '.join(f'{self.names.get(j.cam, j.cam)} item {j.id} (#{j.gid})' for j in at_once)}"
                          f": {why}")
                # someone new here, holding something: an item carried out of every picture
                if t - tr.first_seen <= self.p.arrive_s:
                    came = [j for j in open_ if j.gid is not None and j.seen and j.left_all is not None
                            and t - j.left_all <= self.p.carry_s]
                    j = self._likeliest(came, tr, gid)
                    if j is not None:
                        return self._join(j, tr, gid, cam, t, "the item came along")
            j = Journey(item_id, cam, t, gid=gid, holder=(cam, tid), twin=twin, crowd=self._crowd(cam, t))
            j.cams[cam] = "held"
            self.journeys[item_id] = j
            return item_id

    def _again(self, gid, cam, t):
        """Picks by `gid` here and by someone else in another camera at the same
        moment, counted per pair of ids; a pair that keeps doing it (again_n
        within again_s, clearly more than with anyone else, never in one
        picture, looks not clearly apart) is one person -> the id to use."""
        for j in self.journeys.values():
            if (j.cam != cam and j.gid is not None and j.gid != gid
                    and abs(j.t_pick - t) <= self.p.coincide_s):
                self._coincide.setdefault(frozenset((gid, j.gid)), []).append(t)
        for k in list(self._coincide):
            self._coincide[k] = [x for x in self._coincide[k] if t - x <= self.p.again_s]
            if not self._coincide[k]:
                del self._coincide[k]
        for pair, when in sorted(self._coincide.items(), key=lambda kv: -len(kv[1])):
            if gid not in pair or len(when) < self.p.again_n:
                continue
            other = next(iter(pair - {gid}))
            rivals = [len(w) for p, w in self._coincide.items() if p != pair and (gid in p or other in p)]
            if rivals and 2 * max(rivals) > len(when):
                continue                 # two people who often pick things up together: no telling
            if not self._could_be_one(gid, other, t):
                continue
            if self._apart_people(gid, other) and len(when) < self.p.again_n + 1:
                continue                 # two views unlike (a half-seen body): one coincidence more
            keep, drop = min(gid, other), max(gid, other)
            if self._merge(keep, drop):
                print(f"[identity] #{drop} is #{keep}: picked things up at the same moment "
                      f"{len(when)} times in two cameras")
                self._coincide = {frozenset(keep if g == drop else g for g in p): w
                                  for p, w in self._coincide.items() if p != pair}
                return keep
        return gid

    def _join_twins(self, t):
        """Picks two cameras saw at the same moment (picked: twin), now both
        seen as objects: one item, one person - unless the people look clearly
        apart and the items do not clearly look alike."""
        for j in list(self.journeys.values()):
            if j.twin is None or j.id not in self.journeys:
                continue
            tw = self.journeys.get(j.twin)
            if tw is None or tw.state != "held" or j.state != "held":
                j.twin = None
                continue
            if not (j.seen and tw.seen):
                continue
            ca = next((c for c, s in j.cams.items() if s == "held"), j.cam)
            if self._holders_apart(j, ca, tw, tw.cam, t):
                if self.p.debug:
                    print(f"[identity] item {j.id} (#{j.gid}) and item {tw.id} (#{tw.gid}) picked at once, "
                          f"but at two spots (overlap)")
                j.twin = None
                continue
            sim = self._item_sim(j, tw)
            if (j.gid is not None and tw.gid is not None and j.gid != tw.gid
                    and self._apart_people(j.gid, tw.gid) and (sim is None or sim < self.p.item_sure)):
                if self.p.debug:
                    print(f"[identity] item {j.id} (#{j.gid}) and item {tw.id} (#{tw.gid}) picked at once, "
                          f"but the people look apart" + (f" and the items only {sim:.2f} alike" if sim else ""))
                j.twin = None
                continue
            if max(j.crowd, tw.crowd) > 1 and (sim is None or sim < self.p.item_sim):
                # someone else in one of the pictures may have made the other pick:
                # the moment alone says nothing, the items must look alike
                if sim is None:
                    continue             # no look of the items yet: wait for one
                if self.p.debug:
                    print(f"[identity] item {j.id} (#{j.gid}) and item {tw.id} (#{tw.gid}) picked at once, "
                          f"but {max(j.crowd, tw.crowd)} people in one picture and the items only {sim:.2f} alike")
                j.twin = None
                continue
            a = next((c for c, s in j.cams.items() if s == "held"), j.cam)
            j.twin = None
            self._join_items(tw, j, tw.cam, a, -1.0 if sim is None else sim, "picked at the same moment", t)
            return

    def holding(self, cam, t, held, seen=(), seen_now=None):
        """This camera's items in hand now: {item id: local track id of the
        holder}; seen: the ids of those it has seen itself (Hands23, or a box);
        seen_now: of those, the ones it sees this moment (default: seen)."""
        seen_now = seen if seen_now is None else seen_now
        with self.lock:
            for item_id, tid in held.items():
                j = self.journeys.get(item_id)
                if j is None or j.state != "held":
                    continue
                if item_id in seen:
                    j.seen = True
                if item_id in seen_now or j.cams.get(cam) != "held":
                    j.seen_cam[cam] = t          # seen now, or just come into hand here
                j.cams[cam] = "held"
                j.left_all = None
                tr = self.tracks.get((cam, tid))
                if tr is not None and tr.gid is not None:
                    j.gid, j.holder = tr.gid, (cam, tid)
            for c, js in self.held_by_cam().items():      # an item seen held in this camera no more
                for j in js:
                    if c == cam and j.id not in held:
                        j.cams[cam] = "ended"
            self._join_twins(t)
            self._pair_up(t)

    def held_by_cam(self):
        out = {}
        for j in self.journeys.values():
            if j.state == "held":
                for c, s in j.cams.items():
                    if s == "held":
                        out.setdefault(c, []).append(j)
        return out

    def _pair_up(self, t):
        """Items in hand in two cameras at once that are one item: picked up
        close in time, held together for pair_s, by people who may be one,
        and either looking alike (item_look: colours of the item's box) or,
        without looks, the only item in hand in each camera. An item whose
        camera has only followed the hand for stale_s is neither a candidate
        nor counted (a guess must not stop a real pair)."""
        held = {c: [j for j in js if t - j.seen_cam.get(c, t) <= self.p.stale_s]
                for c, js in self.held_by_cam().items()}
        cands = []
        for a, ja_all in held.items():
            for b, jb_all in held.items():
                if a >= b:
                    continue
                single = len(ja_all) == 1 and len(jb_all) == 1
                for ja in ja_all:
                    for jb in jb_all:
                        if ja is jb or ja.cams.get(b) == "held" or jb.cams.get(a) == "held":
                            continue
                        if not (ja.seen and jb.seen):
                            continue
                        late = abs(ja.t_pick - jb.t_pick) > self.p.pair_pick_s
                        sim = self._item_sim(ja, jb)
                        if late and not (single and sim is not None and sim >= self.p.item_sim):
                            self._say(ja, jb, a, b, "picked apart: " + (   # only one alike item in each
                                "several items in hand" if not single else "no look of them yet"
                                if sim is None else f"they look different ({sim:.2f})"))
                            continue
                        why = None
                        if not (ja.gid is None or jb.gid is None or ja.gid == jb.gid):
                            if not self._could_be_one(ja.gid, jb.gid, t):
                                why = "the holders were seen together"
                            elif self._apart_people(ja.gid, jb.gid) and (sim is None or sim < self.p.item_sure):
                                why = "the holders look apart"
                        if why is None and self._holders_apart(ja, a, jb, b, t):
                            why = "held at two spots (overlap)"
                        if why is None and sim is None and not single:
                            why = "several items in hand, no look of them yet"
                        if why is None and sim is None and max(ja.crowd, jb.crowd) > 1:
                            why = "several people in one picture, no look of the items yet"
                        if why is None and sim is not None and sim < self.p.item_sim:
                            why = f"they look different ({sim:.2f})"
                        if why is not None:
                            self._say(ja, jb, a, b, why)
                            continue
                        cands.append((-1.0 if sim is None else sim, a, b, ja, jb, late))
        cands.sort(key=lambda c: -c[0])
        used, live = set(), set()
        for sim, a, b, ja, jb, late in cands:
            if ja.id in used or jb.id in used:
                continue
            # the best match of both, clearly (else: two alike items, wait)
            rivals = [c[0] for c in cands if c[0] >= 0 and (c[3] in (ja, jb) or c[4] in (ja, jb))
                      and (c[3], c[4]) != (ja, jb)]
            if sim >= 0 and rivals and sim - max(rivals) < self.p.item_margin:
                continue
            used |= {ja.id, jb.id}
            key = (min(ja.id, jb.id), max(ja.id, jb.id))
            live.add(key)
            since = self._pairs.setdefault(key, t)
            if t - since < (self.p.pair_late_s if late else self.p.pair_s):
                continue
            self._join_items(ja, jb, a, b, sim, "held at once, picked apart" if late else "held at once", t)
            return                       # the journeys changed: the rest next frame
        for key in [k for k in self._pairs if k not in live]:
            del self._pairs[key]

    def _say(self, ja, jb, a, b, why):
        """--debug-identity: why two items in hand at once are not joined (once per reason)."""
        if not self.p.debug:
            return
        key = (min(ja.id, jb.id), max(ja.id, jb.id))
        if self._said.get(key) != why:
            self._said[key] = why
            print(f"[identity] item {ja.id} ({self.names.get(a, a)}, #{ja.gid}) and item {jb.id} "
                  f"({self.names.get(b, b)}, #{jb.gid}) in hand at once, not joined: {why}")

    def _join_items(self, ja, jb, a, b, sim, how, t):
        keep, drop = (ja, jb) if ja.id < jb.id else (jb, ja)
        drop_cams = [c for c, s in drop.cams.items() if s == "held"]
        why = (f"{how}, alike {sim:.2f}" if sim >= 0 else
               f"{how}, the only item in hand in each" if how == "held at once" else how)
        if drop.gid is None and keep.gid is not None and drop.holder is not None:
            tr = self.tracks.get(drop.holder)
            if tr is not None and tr.gid is None:
                self._assign(tr, self.people[keep.gid], t)
        if keep.gid is not None and drop.gid is not None and keep.gid != drop.gid:
            g_keep, g_drop = min(keep.gid, drop.gid), max(keep.gid, drop.gid)
            if self._merge(g_keep, g_drop):          # (never two people seen in one picture)
                keep.gid = g_keep
                print(f"[identity] #{g_drop} is #{g_keep}: they hold one item in "
                      f"{self.names.get(a, a)} and {self.names.get(b, b)}")
        elif keep.gid is None:
            keep.gid = drop.gid
        for c in drop_cams:
            keep.cams[c] = "held"
            self.renames.setdefault(c, {})[drop.id] = keep.id
        for c, look in drop.looks.items():
            keep.looks.setdefault(c, look)
        keep.t_pick = min(keep.t_pick, drop.t_pick)
        del self.journeys[drop.id]
        self.merged_items[drop.id] = keep.id
        print(f"[identity] item {drop.id} is item {keep.id}: {self.names.get(a, a)} and "
              f"{self.names.get(b, b)} ({why})")

    # ------------------------------------------------------------ what an item looks like
    def item_look(self, cam, item_id, look):
        """The colours of the item's box in this camera (following.item_look)."""
        with self.lock:
            j = self.journeys.get(item_id)
            if j is not None:
                j.looks[cam] = look

    def _item_sim(self, ja, jb):
        """How alike two items look (best over their cameras), 0-1; None without looks."""
        best = None
        for ca, la in ja.looks.items():
            for cb, lb in jb.looks.items():
                if ca != cb:
                    s = item_similarity(la, lb)
                    best = s if best is None else max(best, s)
        return best

    def renamed(self, cam):
        """Items of this camera that go by another id now -> {old: new} (once)."""
        with self.lock:
            return self.renames.pop(cam, {})

    def ended(self, cam, item_id, how, t):
        """A camera's trail of the item ended: "placed" ends the journey;
        "gone" (out of this picture) ends it only if no camera follows it and
        its holder does not show up again within carry_s."""
        with self.lock:
            j = self.journeys.get(item_id)
            if j is None or j.state != "held":
                return
            j.cams[cam] = how
            if how == "placed":
                j.state, j.t_end, j.ended_in = "placed", t, cam
            elif not any(s == "held" for s in j.cams.values()):
                j.left_all = t

    def reopen(self, cam, item_id, t):
        """The item put down in this camera moments ago is in hand again (the
        same person, at the same spot): its journey goes on."""
        with self.lock:
            j = self.journeys.get(item_id)
            if j is None or j.state != "placed" or j.ended_in != cam:
                return
            j.state, j.t_end, j.ended_in, j.left_all = "held", None, None, None
            j.cams[cam] = "held"
            j.seen_cam[cam] = t

    def carry_ins(self, cam, name, t, gids):
        """Journeys held by someone this camera sees now ({tid: gid}) that it
        does not follow yet -> [(item id, tid, came from camera name)]. Asked
        every frame until the camera follows it (holding)."""
        with self.lock:
            self.names[cam] = name
            out = []
            by_gid = {g: tid for tid, g in gids.items() if g is not None}
            here = {}                    # gid -> items already in their hands in this picture
            for j in self.journeys.values():
                if j.state == "held" and j.cams.get(cam) == "held":
                    here[j.gid] = here.get(j.gid, 0) + 1
            for j in sorted(self.journeys.values(), key=lambda j: -j.t_pick):     # newest first
                if (j.state != "held" or not j.seen or j.gid not in by_gid or j.cams.get(cam) == "held"
                        or t - j.declined.get(cam, -1e9) < self.p.decline_s
                        or here.get(j.gid, 0) >= self.p.hands):
                    continue
                here[j.gid] = here.get(j.gid, 0) + 1
                came = [self.names.get(c, c) for c, s in j.cams.items() if c != cam]
                out.append((j.id, by_gid[j.gid], came[-1] if came else None))
            return out

    def retract(self, item_id):
        """The item was never there (a guessed pick no camera saw as an object)."""
        with self.lock:
            self.journeys.pop(item_id, None)
            for ren in self.renames.values():
                ren.pop(item_id, None)

    def touched(self, cam, item_id, t):
        """This camera saw the pick was a touch: the thing never left its place.
        Its journey ends "touched"; the other cameras drop it (ended_elsewhere)."""
        with self.lock:
            j = self.journeys.get(item_id)
            if j is not None and j.state == "held":
                j.state, j.t_end, j.ended_in = "touched", t, cam

    def still(self, cam, item_id, t):
        """This camera saw it let go where it was taken, never on the move: no
        item here. Dropped everywhere ("touched") unless another camera still
        has it in hand (it may see it move: the views differ)."""
        with self.lock:
            j = self.journeys.get(item_id)
            if j is None or j.state != "held":
                return
            j.cams[cam] = "still"
            if not any(s == "held" for c, s in j.cams.items() if c != cam):
                j.state, j.t_end, j.ended_in = "touched", t, cam

    def decline(self, cam, item_id, t):
        """This camera could not find the item it was handed (carry_ins)."""
        with self.lock:
            j = self.journeys.get(item_id)
            if j is not None:
                j.declined[cam] = t
                if j.cams.get(cam) == "held":
                    j.cams[cam] = "declined"
                if j.state == "held" and not any(s == "held" for s in j.cams.values()) and j.left_all is None:
                    j.left_all = t

    def ended_elsewhere(self, cam, item_ids):
        """Of this camera's items in hand, those whose journey ended in
        another camera -> [(item id, state, camera name)]."""
        with self.lock:
            out = []
            for i in item_ids:
                j = self.journeys.get(i)
                if j is not None and j.state != "held" and j.ended_in != cam:
                    out.append((i, j.state, self.names.get(j.ended_in, j.ended_in)))
            return out

    def tick(self, t):
        """Journeys out of every picture for carry_s end "gone"."""
        with self.lock:
            for j in self.journeys.values():
                if j.state == "held" and j.left_all is not None and t - j.left_all > self.p.carry_s:
                    j.state, j.t_end = "gone", t

    def journey_open(self, item_id, besides=()):
        """Still on its way: held in a camera other than `besides`, or out of
        every picture with its holder yet to show up?"""
        with self.lock:
            j = self.journeys.get(item_id)
            if j is None or j.state != "held":
                return False
            return j.left_all is not None or any(s == "held" and c not in besides for c, s in j.cams.items())

    def journey(self, item_id):
        with self.lock:
            j = self.journeys.get(item_id)
            return None if j is None else {"gid": j.gid, "state": j.state, "cams": dict(j.cams)}


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def item_similarity(a, b):
    """Two item looks (following.item_look: hue x saturation, then value
    histograms, each summing to 1) -> 0-1, the histograms' overlap; brightness
    counts less (cameras expose differently)."""
    n = len(a) - ITEM_V_BINS
    hs = float(np.minimum(a[:n], b[:n]).sum())
    v = float(np.minimum(a[n:], b[n:]).sum())
    return 0.7 * hs + 0.3 * v


ITEM_V_BINS = 8

_shared = None
_shared_lock = threading.Lock()


def shared():
    global _shared
    with _shared_lock:
        if _shared is None:
            _shared = Registry()
        return _shared
