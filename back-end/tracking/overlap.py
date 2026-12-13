"""
overlap.py — which person in one camera's picture is which in another's,
learned from the cameras themselves (nobody clicks points by hand), for any
room and any two cameras that see a part of it in common.

Their looks (ReID) do not tell people apart across two cameras well
(2026-12-08: one man 0.19-0.29 apart in the two views, two men 0.14), and one
wrong link between cameras stayed all day (#5498 was a man in a white T-shirt
in Camera 2 and the man in a grey jacket beside him in Camera 1). Where they
are does: two people a desk apart are far apart in both pictures.

What is learned, per pair of cameras: the two views' epipolar geometry (the
fundamental matrix F). A point of one picture is a line in the other: the
same body point, seen by the other camera, is on that line, whatever its
height (sitting, standing, a raised hand) and whatever the room. A person is
their body's keypoints (nose, shoulders, hips, knees...: COCO's 17, both
pictures name them alike): one person in two pictures has every keypoint on
its line; someone else misses most of them. 2026-12-09: the first map (one
point to one point, a homography) was wrong in the lab: people sit and stand,
and its samples (one person at the back desks) put the whole of Camera 1 on
one strip of Camera 2.

Samples: two cameras' frames at one moment (learn_sync_s), and two people
moving alike: over move_w_s, how fast each walks in its picture, the two
series correlated at least move_corr, and clearly better than any other
pairing of either (move_margin). Someone walking in Camera 1 where Camera 2
does not see while someone else walks in Camera 2 is two people: they do not
start, stop and turn together. (2026-12-09: "the one walking in each picture"
was two people four times out of five: the cameras overlap in part.) Never by
the ids: 2026-12-08 the first map learned from "the same id in both" was the
very wrong link it is meant to undo. A sample: the keypoints seen in both
pictures (min_kp_learn at least).

A fit (cv2.findFundamentalMat, RANSAC over the keypoints, then each sample
judged by its keypoints' median distance to their lines) is used when it fits
most samples (min_inliers), or far more than chance (chance_k times what a
fit gets of the samples shuffled, no one person in a pair; min_inlier_n
samples at least): moving alike is not proof, a few samples stay two people.
Its samples must spread over both pictures (min_cells cells of each). The
map speaks only near where its samples were (covered): the overlap.

A camera moved: the newest checks find people on their lines far less often
than usual (moved_frac of the last moved_n). The old samples are dropped and
the map learned again. Samples older than max_age_s are dropped too.

Used by tracking/identity: a new track takes the id of the person at its
spot in another camera; a look-alike elsewhere in another camera right now is
not them; ids at one spot in two cameras are made one, and an id at two
spots at once is decided again.

A person here (a "point", from anchor()): (x, y, good, keypoints) with x, y
the middle of the shoulders in picture heights (x / h, y / h) and keypoints
17 x (x, y, score) in picture heights too.
"""

import threading
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from tracking import knobs

L_SHOULDER, R_SHOULDER = 5, 6
NOSE, L_EAR, R_EAR = 0, 3, 4
N_KP = 17
SCALE = 1000.0              # picture heights -> the units the fits work in (well conditioned)


@dataclass
class Params:
    kp_conf: float = 0.3        # a keypoint this sure is seen
    sync_s: float = 0.35        # two cameras' frames this close in time: one moment (to decide; a camera
                                # analysed at 3 fps when busy: 0.33 s between frames)
    learn_sync_s: float = 0.15  # ... this close to learn from
    every_s: float = 0.5        # one learning look per camera pair this often at most
    # moving alike (one person in both pictures, to learn from)
    move_w_s: float = 2.0       # over this long ...
    move_step_s: float = 0.2    # ... (speeds compared at this step) ...
    move_min: float = 0.06      # ... each moved this far at least (picture heights) ...
    move_corr: float = 0.6      # ... their speeds correlated this much ...
    move_margin: float = 0.2    # ... and this much more than any other pairing of either
    min_kp_learn: int = 6       # keypoints seen in both pictures, to learn from
    min_kp: int = 4             # ... to compare two people by
    refit_every: int = 5        # new samples between fits ...
    fit_max: int = 300          # ... over this many of them at most (a fit of 2000: 5 s)
    fit_thread: bool = True     # ... in a thread of their own (the cameras do not wait)
    debug: bool = False
    grid: int = 8               # cells across (and down) the first picture ...
    per_cell: int = 40          # ... holding at most this many samples each (the newest)
    min_fit: int = 30           # samples before a fit ...
    min_cells: int = 4          # ... over this many cells of each picture, 2 samples in each
    ransac_d: float = 0.02      # a keypoint this far from its line (picture heights) fits; a sample fits
                                # when its keypoints' median does (2026-12-09, 10 min of the lab: one
                                # person 0.011-0.015 off; 0.03 fit 22% of the samples shuffled, 0.02 11%)
    min_inliers: float = 0.6    # the map is trusted when it fits this share of the samples, or ...
    chance_k: float = 2.0       # ... at least this times the share it fits of the samples shuffled ...
    min_inlier_n: int = 25      # ... and this many samples at least (2026-12-09, 10 min of the lab:
                                # 98 samples, 48% fit, shuffled 11%; trusted after 2.5 min)
    max_age_s: float = 12 * 3600    # samples older than this (before the newest): dropped (the cameras
                                    # are moved now and then; a day's samples are another view)
    tol_k: float = 3.0          # tolerance: this many times the fitting samples' median distance ...
    tol_min: float = 0.02       # ... at least this (picture heights)
    apart_k: float = 3.0        # farther than this many tolerances: surely not one person
    margin_k: float = 2.0       # the next person at least this many times farther: the one at the spot
    # Checks: a person's keypoints against the other picture's people: is anyone on their lines?
    # (Any id: wrong ids do not make a camera moved.) Some people are seen by one camera only
    # (behind a partition, at the edge of the overlap), so a sound map does not find someone every
    # time: each check is weighed against the pair's usual share found (2026-12-08: a man seen by
    # Camera 2 only kept the newest 5 checks under 4 found, and no id was ever fixed).
    usual_n: int = 300          # the usual share found: a running mean over about this many checks
    min_usual: float = 0.25     # a map finding someone less often than this is not used (and learned again)
    moved_n: int = 60           # the newest checks ...
    moved_frac: float = 0.3     # ... finding someone less than this times as often as usual: a camera moved
    healthy_n: int = 10         # of the newest this many checks ...
    healthy_frac: float = 0.5   # ... at least this times the usual share found: the map is used (else wait)
    sure_frac: float = 0.6      # ... at least this times the usual: sure enough to undo an id


def anchor(kp, box, w, h, conf=0.3):
    """A person, in picture heights: (x, y, good, keypoints). x, y: the middle
    of the shoulders; one shoulder; the head; else a fifth down the box. good:
    from both shoulders. keypoints: 17 x (x / h, y / h, score), or None.
    kp: 17 x (x, y, score) px; box: (x1, y1, x2, y2) px."""
    kps = None
    if kp is not None and len(kp) >= N_KP:
        kp = np.asarray(kp, float)
        kps = np.column_stack([kp[:N_KP, 0] / h, kp[:N_KP, 1] / h, kp[:N_KP, 2]])
    if kp is not None and len(kp) >= 7:
        kp = np.asarray(kp, float)
        ls, rs = kp[L_SHOULDER], kp[R_SHOULDER]
        if ls[2] >= conf and rs[2] >= conf:
            return (ls[0] + rs[0]) / 2 / h, (ls[1] + rs[1]) / 2 / h, True, kps
        for s in (ls, rs):
            if s[2] >= conf:
                return s[0] / h, s[1] / h, False, kps
        head = [kp[i] for i in (NOSE, L_EAR, R_EAR) if kp[i][2] >= conf]
        if head:
            x, y = np.mean([p[0] for p in head]), np.mean([p[1] for p in head])
            bh = box[3] - box[1]
            return x / h, (y + 0.12 * bh) / h, False, kps
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2 / h, (y1 + 0.2 * (y2 - y1)) / h, False, kps


def _kps(pt):
    """A person's keypoints (17 x 3), or None."""
    if pt is None or len(pt) < 4 or pt[3] is None:
        return None
    k = np.asarray(pt[3], float)
    return k if k.shape == (N_KP, 3) else None


def _common(ka, kb, conf):
    """The keypoints seen in both: (a's n x 2, b's n x 2)."""
    m = (ka[:, 2] >= conf) & (kb[:, 2] >= conf)
    return ka[m, :2], kb[m, :2]


def _epi(F, a, b):
    """Each pair's distance to the other's line, both ways, averaged (picture heights).
    a, b: n x 2 (picture heights); F maps a's points to lines in b's picture."""
    ha = np.hstack([a * SCALE, np.ones((len(a), 1))])
    hb = np.hstack([b * SCALE, np.ones((len(b), 1))])
    lb, la = ha @ F.T, hb @ F
    num = np.abs(np.sum(lb * hb, axis=1))
    d = num / (np.hypot(lb[:, 0], lb[:, 1]) + 1e-12) + num / (np.hypot(la[:, 0], la[:, 1]) + 1e-12)
    return d / 2 / SCALE


def _cell(pt, n):
    """The cell of a point (picture heights; pictures up to 2 wide) in an n x n grid."""
    x, y = float(pt[0]), float(pt[1])
    return min(n - 1, max(0, int(x / 2.0 * n))), min(n - 1, max(0, int(y * n)))


def _centre(k, conf):
    seen = k[k[:, 2] >= conf]
    return seen[:, :2].mean(axis=0) if len(seen) else None


class PairMap:
    """Camera a's picture and camera b's (a < b): F maps a's points to lines in b's."""

    def __init__(self, p, say=print, lock=None):
        self.p = p
        self.say = say
        self.lock = lock or threading.RLock()     # the Overlap's: a fit in its thread sets the map under it
        self.fitting = False        # a fit running in its thread
        self.cells = {}             # (i, j) of a's grid -> deque of (ka, kb, t), keypoints 17 x 3
        self.new = 0                # samples since the last fit
        self.F = None               # 3 x 3
        self.tol = None             # picture heights
        self.inliers = 0.0          # share of the samples the map fits
        self.n = 0                  # samples at the fit
        self.recent = deque(maxlen=p.moved_n)    # did the newest checks find someone?
        self.checks = 0             # checks since the map was learned
        self.usual = None           # the share of checks finding someone, usually
        self.cover = ({}, {})       # cell -> fitting samples there, in a's picture and in b's
        self.moves = 0              # times the map was dropped (a camera moved)
        self.last_t = -1e9
        self.last_check = -1e9

    @property
    def H(self):                    # (the old name: is there a map)
        return self.F

    def add(self, ka, kb, t):
        p = self.p
        if self.F is not None and self.healthy():
            d = self.dist(ka, kb)
            if d is not None and d > p.apart_k * self.tol:
                return                   # the map is sound and says these are two people
        ca = _centre(ka, p.kp_conf)
        if ca is None:
            return
        self.cells.setdefault(_cell(ca, p.grid), deque(maxlen=p.per_cell)).append((ka, kb, t))
        self.new += 1
        self.last_t = max(self.last_t, t)
        if self.new >= p.refit_every:
            self.refit()

    def dist(self, ka, kb):
        """Two people's keypoints (a's, b's): the median distance to their lines,
        picture heights; None: too few seen in both, or no map."""
        if self.F is None:
            return None
        a, b = _common(ka, kb, self.p.kp_conf)
        if len(a) < self.p.min_kp:
            return None
        return float(np.median(_epi(self.F, a, b)))

    def covered(self, pt, side):
        """Has the map seen people near this point (side 0: a's picture, 1: b's)?
        Outside what it learned it says nothing: 2 fitting samples in its cell
        and the cells around it."""
        i, j = _cell(pt, self.p.grid)
        cover = self.cover[side]
        return sum(cover.get((i + di, j + dj), 0) for di in (-1, 0, 1) for dj in (-1, 0, 1)) >= 2

    def check(self, found):
        """A person's keypoints, against the other picture: someone on their lines (found)?"""
        p = self.p
        found = bool(found)
        self.recent.append(found)
        self.checks += 1
        if self.usual is None:
            self.usual = float(found)
        else:
            self.usual += max(1.0 / self.checks, 1.0 / p.usual_n) * (found - self.usual)
        if len(self.recent) == p.moved_n:
            share = sum(self.recent) / p.moved_n
            if share < p.moved_frac * self.usual:
                self._moved(f"of the newest {p.moved_n} people, {share:.0%} were on their lines in the "
                            f"other picture, usually {self.usual:.0%} (a camera moved?)")
            elif self.checks >= p.usual_n and self.usual < p.min_usual:
                self._moved(f"only {self.usual:.0%} of the people are on their lines in the other "
                            f"picture (a wrong map?)")

    def _share(self):
        """Of the newest healthy_n checks, the share found, against the usual (1: as usual)."""
        last = list(self.recent)[-self.p.healthy_n:]
        if not last or not self.usual:
            return 0.0
        return sum(last) / len(last) / self.usual

    def healthy(self):
        """Not checked enough yet, or the newest checks find people about as often as usual."""
        if self.checks < self.p.healthy_n:
            return True
        return self.usual >= self.p.min_usual and self._share() >= self.p.healthy_frac

    def confident(self):
        """Checked enough, and the newest checks find people as often as usual: sure enough to
        undo an id (not while a camera is being moved)."""
        return (self.checks >= self.p.healthy_n and self.usual >= self.p.min_usual
                and self._share() >= self.p.sure_frac)

    def _moved(self, why):
        """People are no longer on their lines: learn again, from nothing."""
        self.cells = {}
        self.F = self.tol = None
        self.inliers, self.n, self.new = 0.0, 0, 0
        self.recent.clear()
        self.checks, self.usual = 0, None
        self.cover = ({}, {})
        self.moves += 1
        self.say(f"{why}: learning again")

    def samples(self):
        return [x for dq in self.cells.values() for x in dq]

    def _drop_old(self):
        old = self.last_t - self.p.max_age_s
        for c in list(self.cells):
            keep = [x for x in self.cells[c] if x[2] >= old]
            if len(keep) == len(self.cells[c]):
                continue
            if keep:
                self.cells[c] = deque(keep, maxlen=self.p.per_cell)
            else:
                del self.cells[c]

    def _fit_pairs(self, pairs):
        """pairs [(a n x 2, b n x 2)] -> (F, each pair's median distance) or (None, None)."""
        a = np.vstack([x[0] for x in pairs]) * SCALE
        b = np.vstack([x[1] for x in pairs]) * SCALE
        if len(a) < 8:
            return None, None
        F, _ = cv2.findFundamentalMat(a, b, cv2.FM_RANSAC, self.p.ransac_d * SCALE, 0.999, 2000)
        if F is None or F.shape[0] < 3:
            return None, None
        F = F[:3]
        med = np.array([np.median(_epi(F, x, y)) for x, y in pairs])
        fit = med <= self.p.ransac_d
        if fit.sum() >= 8:                       # refined on the samples it fits
            a2 = np.vstack([x[0] for x, k in zip(pairs, fit) if k]) * SCALE
            b2 = np.vstack([x[1] for x, k in zip(pairs, fit) if k]) * SCALE
            F2, _ = cv2.findFundamentalMat(a2, b2, cv2.FM_LMEDS)
            if F2 is not None and F2.shape[0] >= 3:
                med2 = np.array([np.median(_epi(F2[:3], x, y)) for x, y in pairs])
                if (med2 <= self.p.ransac_d).sum() >= fit.sum():
                    F, med = F2[:3], med2
        return F, med

    def _chance(self, samples, tries=3):
        """The share a fit gets of the samples shuffled (no one person in a pair)."""
        rng = np.random.default_rng(len(samples))
        best = 0.0
        for _ in range(tries):
            perm = rng.permutation(len(samples))
            pairs = []
            for i, k in enumerate(perm):
                if i == k:
                    continue
                a, b = _common(samples[i][0], samples[k][1], self.p.kp_conf)
                if len(a) >= self.p.min_kp:
                    pairs.append((a, b))
            if len(pairs) < 8:
                continue
            _, med = self._fit_pairs(pairs)
            if med is not None:
                best = max(best, float((med <= self.p.ransac_d).mean()))
        return best

    def refit(self):
        """A fit with the newest samples: in a thread of its own (fit_thread; a fit takes up to a
        few tenths of a second, the cameras do not wait), or now."""
        self.new = 0
        if not self.p.fit_thread:
            self.fit()
            return
        if self.fitting:
            return
        self.fitting = True
        self._drop_old()
        s, moves = self.samples(), self.moves

        def run():
            try:
                got = self._solve(s)
                with self.lock:
                    if self.moves == moves:  # not learning again from nothing meanwhile
                        self._use(got)
            finally:
                self.fitting = False
        threading.Thread(target=run, daemon=True, name="overlap-fit").start()

    def fit(self):
        """A fit with the samples, now. -> the map is used."""
        self.new = 0
        self._drop_old()
        return self._use(self._solve(self.samples()))

    def _solve(self, s):
        """The fit of samples s (touches nothing of self but reads) -> what _use takes."""
        p = self.p
        if len(s) > p.fit_max:                   # the newest of each cell first, evenly
            idx = np.random.default_rng(len(s)).choice(len(s), p.fit_max, replace=False)
            s = [s[i] for i in sorted(idx)]
        pairs = [_common(ka, kb, p.kp_conf) for ka, kb, _ in s]
        cen = [(_centre(ka, p.kp_conf), _centre(kb, p.kp_conf)) for ka, kb, _ in s]

        def filled(rows):
            out = []
            for side in (0, 1):
                cv = {}
                for c in rows:
                    k = _cell(c[side], p.grid)
                    cv[k] = cv.get(k, 0) + 1
                out.append(cv)
            return out, min(sum(1 for n in cv.values() if n >= 2) for cv in out)
        _, cells = filled(cen)
        if len(s) < p.min_fit or cells < p.min_cells:
            return {"few": f"samples over only {cells} cells of one picture now"}
        F, med = self._fit_pairs(pairs)
        if F is None:
            return {}
        fit = med <= p.ransac_d
        share = float(fit.mean())
        got = {"F": F, "share": share, "n": len(s), "cells": cells}
        cover, cells_in = filled([c for c, k in zip(cen, fit) if k])
        if cells_in < p.min_cells:
            got["why"] = f"the samples it fits are over only {cells_in} cells"
        elif share < p.min_inliers:
            chance = self._chance(s)
            if fit.sum() < p.min_inlier_n or share < p.chance_k * chance:
                got["why"] = f"the map fits only {share:.0%} of {len(s)} samples (shuffled: {chance:.0%})"
        got["off"] = float(np.median(med[fit])) if fit.any() else None
        got["cover"] = tuple(cover)
        return got

    def _use(self, got):
        p = self.p
        if "few" in got:
            if self.F is not None:
                self.say(f"{got['few']}: map not used")
                self.F = self.tol = None
            return False
        if "F" not in got:
            return False
        if "why" in got:
            if self.F is not None or p.debug:
                self.say(f"{got['why']}: not used till it fits again")
            self.F = self.tol = None
            self.inliers, self.n = got["share"], got["n"]
            return False
        if self.F is None:
            self.say(f"map learned: fits {got['share']:.0%} of {got['n']} samples over {got['cells']} cells, "
                     f"{got['off']:.3f} picture heights off their lines")
        self.F = got["F"]
        self.tol = max(p.tol_min, p.tol_k * got["off"])
        self.inliers, self.n = got["share"], got["n"]
        self.cover = got["cover"]
        return True


class Overlap:
    """Every pair of cameras' map, and what each camera sees now."""

    def __init__(self, params=None):
        self.p = knobs.apply(params or Params(), "overlap")
        self.lock = threading.RLock()
        self.pairs = {}             # (a, b), a < b -> PairMap
        self.names = {}             # camera -> its name (identity.Registry's), for what it prints
        self.now = {}               # camera -> (t, {key: (gid, point, good)})
        self.trails = {}            # camera -> {key: deque of (t, x, y)}: how each moves

    def _pair(self, a, b):
        key = (a, b) if a < b else (b, a)
        pm = self.pairs.get(key)
        if pm is None:
            def say(m, x=key[0], y=key[1]):
                print(f"[overlap] {self.names.get(x, x)} <-> {self.names.get(y, y)}: {m}")
            pm = self.pairs[key] = PairMap(self.p, say, self.lock)
        return pm, a < b

    def _speeds(self, cam, key, t):
        """How fast `key` moved in its picture over move_w_s up to t (move_step_s
        steps), or None: not seen all along, or it hardly moved."""
        p = self.p
        tr = self.trails.get(cam, {}).get(key)
        if not tr or len(tr) < 6 or tr[0][0] > t - p.move_w_s + 0.3 or tr[-1][0] < t - 0.3:
            return None
        st, sx, sy = np.array(tr, float).T
        g = np.arange(t - p.move_w_s, t + 1e-6, p.move_step_s)
        x, y = np.interp(g, st, sx), np.interp(g, st, sy)
        if np.hypot(x.max() - x.min(), y.max() - y.min()) < p.move_min:
            return None
        v = np.hypot(np.diff(x), np.diff(y))
        return v if v.std() > 1e-4 else None

    def _alike(self, cam, t, other, t2, mine, theirs):
        """Pairs (my key, their key) moving alike (move_corr, clearly the best of
        both: move_margin)."""
        p = self.p
        sa = {k: v for k in mine if (v := self._speeds(cam, k, t)) is not None}
        sb = {k: v for k in theirs if (v := self._speeds(other, k, t2)) is not None}
        corr = {}
        for ka, va in sa.items():
            for kb, vb in sb.items():
                n = min(len(va), len(vb))
                corr[(ka, kb)] = float(np.corrcoef(va[:n], vb[:n])[0, 1])
        out = []
        for (ka, kb), c in corr.items():
            if not c >= p.move_corr:
                continue
            rivals = [v for (x, y), v in corr.items() if (x == ka) != (y == kb)]
            if rivals and max(rivals) > c - p.move_margin:
                continue
            out.append((ka, kb))
        return out

    def observe(self, cam, t, people, walking=()):
        """One frame of a camera: people {key: (gid or None, point, good)}
        (point: anchor()'s); checks the maps with it and learns from it, with
        the other cameras' frames of this moment. (walking: no longer used.)"""
        p = self.p
        with self.lock:
            self.now[cam] = (t, dict(people))
            trails = self.trails.setdefault(cam, {})
            for k, (_, pt, _) in people.items():
                trails.setdefault(k, deque(maxlen=40)).append((t, float(pt[0]), float(pt[1])))
            for k in [k for k, dq in trails.items() if t - dq[-1][0] > 5.0]:
                del trails[k]
            for other, (t2, theirs) in self.now.items():
                if other == cam or abs(t - t2) > p.sync_s:
                    continue
                pm, fwd = self._pair(cam, other)
                side = 0 if fwd else 1
                if pm.F is not None and t - pm.last_check >= p.every_s:
                    pm.last_check = t        # is the map still right? (anyone on the lines)
                    for g, pt, good in people.values():
                        k1 = _kps(pt)
                        if k1 is None or not pm.covered(pt[:2], side):
                            continue
                        ds = [d for _, q, _ in theirs.values() if (k2 := _kps(q)) is not None
                              and (d := pm.dist(*((k1, k2) if fwd else (k2, k1)))) is not None]
                        if not ds:
                            continue
                        pm.check(min(ds) <= p.apart_k * pm.tol)
                        if pm.F is None:
                            break
                if abs(t - t2) > p.learn_sync_s or t - pm.last_t < p.every_s:
                    continue
                for ka, kb in self._alike(cam, t, other, t2, people, theirs):
                    k1, k2 = _kps(people[ka][1]), _kps(theirs[kb][1])
                    if k1 is None or k2 is None:
                        continue
                    if int(((k1[:, 2] >= p.kp_conf) & (k2[:, 2] >= p.kp_conf)).sum()) < p.min_kp_learn:
                        continue
                    pm.add(k1, k2, t) if fwd else pm.add(k2, k1, t)

    def trusted(self, a, b):
        """A map, and the newest checks still fit it (a camera moved: not
        trusted till it is learned again)."""
        with self.lock:
            pm = self.pairs.get((a, b) if a < b else (b, a))
            return pm is not None and pm.F is not None and pm.healthy()

    def confident(self, a, b):
        with self.lock:
            pm = self.pairs.get((a, b) if a < b else (b, a))
            return pm is not None and pm.F is not None and pm.confident()

    def covered(self, a, pt, b):
        with self.lock:
            pm = self.pairs.get((a, b) if a < b else (b, a))
            return pm is not None and pm.covered(pt[:2], 0 if a < b else 1)

    def distance(self, a, pa, b, pb):
        """Two people (camera a's, camera b's): how far their keypoints are from
        their lines, in tolerances (1: the map's usual error) -> float, or None
        (no map, a spot where it never saw anyone, too few keypoints seen)."""
        with self.lock:
            pm = self.pairs.get((a, b) if a < b else (b, a))
            if pm is None or pm.F is None or not pm.healthy() or not pm.covered(pa[:2], 0 if a < b else 1):
                return None
            ka, kb = _kps(pa), _kps(pb)
            if ka is None or kb is None:
                return None
            d = pm.dist(ka, kb) if a < b else pm.dist(kb, ka)
            return None if d is None else d / pm.tol

    def apart(self, a, pa, b, pb):
        """Surely two people (their keypoints off each other's lines)? None: no
        map to tell, or a spot where it never saw anyone."""
        if not self.covered(b, pb, a):
            return None
        d = self.distance(a, pa, b, pb)
        return None if d is None else d > self.p.apart_k

    def at_spot(self, a, pa, b, candidates):
        """Of camera b's people {key: point}, the one a's person is: within one
        tolerance and the next clearly farther (margin_k) -> key, or None."""
        if not candidates:
            return None
        ds = sorted((d, k) for k, pt in candidates.items() if (d := self.distance(a, pa, b, pt)) is not None)
        if not ds or ds[0][0] > 1.0:
            return None
        if len(ds) > 1 and ds[1][0] < self.p.margin_k * max(ds[0][0], 0.25):
            return None
        return ds[0][1]

    def status(self):
        """Per pair: samples, cells filled, trusted, share fit, tolerance, times reset."""
        with self.lock:
            return {f"{a}|{b}": {"samples": sum(len(d) for d in pm.cells.values()),
                                 "cells": sum(1 for d in pm.cells.values() if d),
                                 "trusted": pm.F is not None, "fit": round(pm.inliers, 2),
                                 "tol": None if pm.tol is None else round(pm.tol, 3), "moves": pm.moves,
                                 "found": None if pm.usual is None else round(pm.usual, 2)}
                    for (a, b), pm in self.pairs.items()}

    # ------------------------------------------------------------ the file (with identities.npz)
    VERSION = 3                 # 3: keypoints, epipolar (before: one point per person, a homography)

    def arrays(self):
        """{name: array} to save: each pair's samples (keypoints of a and b, time)."""
        out = {}
        with self.lock:
            for k, ((a, b), pm) in enumerate(self.pairs.items()):
                s = pm.samples()
                if s:
                    out[f"ovk{k}"] = np.array([np.concatenate([x[0].ravel(), x[1].ravel()]) for x in s],
                                              np.float32)
                    out[f"ovt{k}"] = np.array([x[2] for x in s], np.float64)
        return out, {"version": self.VERSION, "pairs": [[a, b] for (a, b) in self.pairs]}

    def restore(self, z, saved):
        if not isinstance(saved, dict) or saved.get("version") != self.VERSION:
            print("[overlap] saved samples of an older kind: dropped, learning again")
            return
        with self.lock:
            for k, (a, b) in enumerate(saved["pairs"]):
                if f"ovk{k}" not in z:
                    continue
                pm, _ = self._pair(a, b)
                for row, t in zip(z[f"ovk{k}"], z[f"ovt{k}"]):
                    row = row.astype(float)
                    ka, kb = row[:N_KP * 3].reshape(N_KP, 3), row[N_KP * 3:].reshape(N_KP, 3)
                    ca = _centre(ka, self.p.kp_conf)
                    if ca is None:
                        continue
                    pm.cells.setdefault(_cell(ca, pm.p.grid), deque(maxlen=pm.p.per_cell)).append(
                        (ka, kb, float(t)))
                    pm.last_t = max(pm.last_t, float(t))
                pm.fit()
