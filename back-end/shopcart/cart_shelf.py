"""
cart_shelf.py — did the shelf change where the hand went in?

The camera sees the shelf most of the time. A background picture of every
shelf zone is kept up to date wherever no person covers it (people are masked
by their skeleton, not their box, so the shelf beside a body still updates).

A reach (a hand in a shelf zone, arm out) opens an episode: the background as
it was just before is kept. When the hand comes out and the spot is in view
again, the spot now is compared with the spot before:

    changed  enough pixels differ, or one item-sized patch of them does:
             something was taken, or put there
    same     the shelf looks the same: touched, looked, put back what was taken
    unknown  the spot never came back into view in time (a body in front)

The pixels that changed are returned both as they were before and as they are
now, so the caller can tell a take (the item's colours were before) from a
put-back (the item's colours are there now).
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

# COCO-17 limbs drawn into the "a person covers this" mask
LIMBS = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (11, 12), (5, 11), (6, 12),
         (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]
TORSO_POLY = [5, 6, 12, 11]
KP_CONF = 0.3


@dataclass
class Params:
    alpha: float = 0.08        # background update rate per frame (15 fps: ~1 s)
    diff: float = 16.0         # Lab distance (L halved) above the scene's own drift = changed pixel ...
    ssim: float = 0.6          # ... or its picture changed: local structure (SSIM of lightness, 7x7)
    ssim_diff: float = 2.5     # below this, and a colour change above this. An item close to its
                               # background's colour (Camera 3: a beige box on a light glass shelf
                               # changed its spot by Lab 5-10, never 16) still takes its print and
                               # edges with it: SSIM there 0.37, on the untouched shelf 0.99 (p5 0.77).
                               # Measured there: the box's spot 0.026 torso² changed, untouched spots 0
    changed: float = 0.12      # share of the spot's pixels that must change for "changed" ...
    blob: float = 0.02         # ... or one connected patch of changed pixels this big, in torso
                               # lengths² (~0.14 torso a side): a small item, or a reach that swept
                               # along the shelf (the spot is every wrist position, grown, so a whole
                               # item can be well under `changed` of it)
    visible: float = 0.6       # share of the spot that must be in view to judge
    settle_frames: int = 3     # ... for this many frames in a row
    timeout: float = 8.0       # s after the hand left; then "unknown"
    confirm_s: float = 0.8     # a change must still be there this long after (a passing sleeve is not)
    confirm_keep: float = 0.6  # share of the changed pixels still changed at the confirm look
    radius: float = 0.45       # spot radius, in torso lengths (an item is about a hand)
    body_left: float = 0.15    # a spot with less than this share outside bodies: a reach into a body
    min_radius: int = 5        # px


@dataclass
class Check:
    key: tuple                 # (track id, hand side, episode number)
    t_start: float
    t_end: float
    t_judged: float
    point: tuple               # (x, y) px, centre of the spot
    status: str                # changed | same | unknown
    changed_frac: float = 0.0
    blob: float = 0.0          # biggest connected changed patch, torso lengths²
    before: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))
    after: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))
    unchanged_after: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.float32))
    torso: float = 40.0        # px, of the person who reached



def _ssim(a, b, win=7):
    """Local structural similarity of two lightness images (Lab L, any scale):
    1 = the same picture there, low = edges / print / texture changed."""
    a, b = a.astype(np.float32), b.astype(np.float32)
    rng = max(1.0, float(max(a.max(), b.max())))
    c1, c2 = (0.01 * rng) ** 2, (0.03 * rng) ** 2
    k = (win, win)
    ma, mb = cv2.blur(a, k), cv2.blur(b, k)
    va, vb = cv2.blur(a * a, k) - ma * ma, cv2.blur(b * b, k) - mb * mb
    cov = cv2.blur(a * b, k) - ma * mb
    return ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))


@dataclass
class _Episode:
    t_start: float
    bg: np.ndarray             # background copy at the start
    valid: np.ndarray          # where that background had ever been seen
    points: list
    torso: float
    t_end: float | None = None
    in_view: int = 0
    first: tuple | None = None # (t, changed mask, Check) of the first look, awaiting confirmation
    bodies: np.ndarray | None = None  # where a body (not its arms) has been since the episode began


def person_mask(shape, people):
    """uint8 mask of everything people cover: limbs, torso, head, hands.
    people: [(kp17 (17, 3), box (x1, y1, x2, y2), torso px or None)]."""
    h, w = shape[:2]
    mask = np.zeros((h, w), np.uint8)
    for kp, box, torso in people:
        good = kp[:, 2] >= KP_CONF
        if good.sum() < 5 or not torso:
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
            continue
        # clothes are wider than bones: thick limbs, a torso grown by a third
        th = max(3, int(0.5 * torso))
        pts = kp[:, :2].astype(np.int32)
        for a, b in LIMBS:
            if good[a] and good[b]:
                cv2.line(mask, tuple(pts[a]), tuple(pts[b]), 255, th)
        if good[TORSO_POLY].all():
            poly = kp[TORSO_POLY, :2]
            c = poly.mean(axis=0)
            cv2.fillPoly(mask, [np.int32(c + 1.35 * (poly - c))], 255)
        head = [i for i in range(5) if good[i]]
        if head:
            c = pts[head].mean(axis=0).astype(int)
            cv2.circle(mask, tuple(c), max(3, int(0.45 * torso)), 255, -1)
        for wrist, elbow in ((9, 7), (10, 8)):   # the hand reaches past the wrist
            if good[wrist]:
                tip = kp[wrist, :2] + (0.4 * (kp[wrist, :2] - kp[elbow, :2]) if good[elbow] else 0)
                cv2.line(mask, tuple(pts[wrist]), tuple(np.int32(tip)), 255, th)
                cv2.circle(mask, tuple(np.int32(tip)), max(3, int(0.25 * torso)), 255, -1)
        # lower legs are often lost behind counters; the box still says "someone is there"
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        if not (good[15] or good[16]):
            cv2.rectangle(mask, (x1, int((y1 + y2) / 2)), (x2, y2), 255, -1)
    return cv2.dilate(mask, np.ones((7, 7), np.uint8))


def body_mask(shape, people):
    """bool mask of people's bodies without their arms: torso, head, legs.
    A change there is a person who moved or left (someone who stood still long
    enough to sink into the background), not an item; items are where hands go.
    people: [(kp17 (17, 3), box (x1, y1, x2, y2), torso px or None)]."""
    h, w = shape[:2]
    mask = np.zeros((h, w), np.uint8)
    for kp, box, torso in people:
        good = kp[:, 2] >= KP_CONF
        if good.sum() < 5 or not torso:
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
            continue
        pts = kp[:, :2].astype(np.int32)
        if good[TORSO_POLY].all():
            poly = kp[TORSO_POLY, :2]
            c = poly.mean(axis=0)
            cv2.fillPoly(mask, [np.int32(c + 1.15 * (poly - c))], 255)
        head = [i for i in range(5) if good[i]]
        if head:
            cv2.circle(mask, tuple(pts[head].mean(axis=0).astype(int)), max(3, int(0.45 * torso)), 255, -1)
        th = max(3, int(0.35 * torso))
        for a, b in ((11, 13), (13, 15), (12, 14), (14, 16), (11, 12)):
            if good[a] and good[b]:
                cv2.line(mask, tuple(pts[a]), tuple(pts[b]), 255, th)
    return mask > 0


class ShelfWatch:
    """One camera's shelf zones: background + reach episodes."""

    def __init__(self, params=None):
        self.p = params or Params()
        self.bg = None             # float32 Lab
        self.valid = None          # bool: pixel of a zone seen at least once
        self.zone_mask = None
        self._zones_key = None
        self.episodes = {}         # key -> _Episode

    def _zones(self, shape, zones_px):
        key = (shape[:2], tuple(z.tobytes() for z in zones_px))
        if key != self._zones_key:
            self._zones_key = key
            m = np.zeros(shape[:2], np.uint8)
            for z in zones_px:
                cv2.fillPoly(m, [np.round(z).astype(np.int32)], 255)
            self.zone_mask = m > 0
            self.bg = None

    def update(self, t, img_lab, zones_px, covered, bodies=None):
        """Per frame: update the background where the shelf is in view, and
        judge every episode whose hand has left -> [Check, ...] finished now.
        bodies: body_mask() of this frame; no change there counts."""
        self._zones(img_lab.shape, zones_px)
        self._bodies_on = bodies is not None
        if bodies is not None:
            for ep in self.episodes.values():
                if ep.bodies is not None and ep.bodies.shape == bodies.shape:
                    ep.bodies |= bodies
        if self.bg is None:
            self.bg = img_lab.copy()
            self.valid = np.zeros(img_lab.shape[:2], bool)
        seen = self.zone_mask & (covered == 0)
        a = self.p.alpha
        fresh = seen & ~self.valid
        self.bg[fresh] = img_lab[fresh]
        old = seen & self.valid
        self.bg[old] = (1 - a) * self.bg[old] + a * img_lab[old]
        self.valid |= seen

        done = []
        for key, ep in list(self.episodes.items()):
            if ep.t_end is None:
                continue
            check = self._judge(key, ep, t, img_lab, seen)
            if check is not None:
                done.append(check)
                del self.episodes[key]
        return done

    # --- episodes ---------------------------------------------------------
    def begin(self, key, t, point, torso):
        if self.bg is None:
            return
        self.episodes[key] = _Episode(t, self.bg.copy(), self.valid.copy(), [point], torso,
                                      bodies=np.zeros(self.bg.shape[:2], bool)
                                      if getattr(self, "_bodies_on", False) else None)

    def extend(self, key, point):
        ep = self.episodes.get(key)
        if ep is not None and ep.t_end is None:
            # points past the wrist can fall outside the picture (a webcam close to
            # the person): keep them on it, or the spot's centre lands off-frame
            h, w = ep.bg.shape[:2]
            ep.points.append((min(max(float(point[0]), 0.0), w - 1.0), min(max(float(point[1]), 0.0), h - 1.0)))

    def end(self, key, t):
        ep = self.episodes.get(key)
        if ep is not None and ep.t_end is None:
            ep.t_end = t

    def open_keys(self):
        return [k for k, e in self.episodes.items() if e.t_end is None]

    def busy(self, tids):
        """Has any of these track ids a reach not judged yet? (Their hand may hold an item.)"""
        return any(k[0] in tids for k in self.episodes)

    def forget(self, tid):
        """A person left mid-reach: judge what is open as if the hand came out now."""
        for key, ep in self.episodes.items():
            if key[0] == tid and ep.t_end is None:
                ep.t_end = ep.t_start

    def _spot(self, ep, shape):
        # the deepest point of the reach: the one farthest into the zone is
        # where the item was; the mean of all points lies on the way in
        pts = np.asarray(ep.points, np.float32)
        c = np.median(pts, axis=0)
        r = max(self.p.min_radius, int(self.p.radius * ep.torso))
        m = np.zeros(shape[:2], np.uint8)
        for p in pts:
            cv2.circle(m, (int(p[0]), int(p[1])), r, 255, -1)
        return (float(c[0]), float(c[1])), (m > 0) & self.zone_mask

    def _diff(self, ep, img_lab, seen, spot):
        d = np.linalg.norm(cv2.GaussianBlur(img_lab, (3, 3), 0) - cv2.GaussianBlur(ep.bg, (3, 3), 0), axis=2)
        # the scene's own drift (exposure, compression) over the rest of the zones
        rest = self.zone_mask & seen & ep.valid & ~spot
        drift = float(np.median(d[rest])) if rest.sum() > 50 else 0.0
        changed = d - drift > self.p.diff
        ys, xs = np.nonzero(spot)
        if len(xs):                      # structure, only around the spot (cheap)
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            s = _ssim(img_lab[y0:y1, x0:x1, 0], ep.bg[y0:y1, x0:x1, 0])
            changed[y0:y1, x0:x1] |= (s < self.p.ssim) & (d[y0:y1, x0:x1] - drift > self.p.ssim_diff)
        return changed

    @staticmethod
    def _blob(changed, torso):
        """Changed pixels with the specks opened away, and the biggest connected
        patch of them: (opened mask, patch mask or None, its area in torso lengths²)."""
        ys, xs = np.nonzero(changed)
        if len(xs) == 0:
            return changed, None, 0.0
        y0, x0 = ys.min(), xs.min()
        crop = changed[y0:ys.max() + 1, x0:xs.max() + 1].astype(np.uint8)
        crop = cv2.morphologyEx(crop, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        opened = np.zeros_like(changed)
        opened[y0:ys.max() + 1, x0:xs.max() + 1] = crop > 0
        n, lab, stats, _ = cv2.connectedComponentsWithStats(crop, connectivity=8)
        if n <= 1:
            return opened, None, 0.0
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = np.zeros_like(changed)
        mask[y0:ys.max() + 1, x0:xs.max() + 1] = lab == i
        return opened, mask, float(stats[i, cv2.CC_STAT_AREA]) / max(1.0, torso * torso)

    def _judge(self, key, ep, t, img_lab, seen):
        point, spot = self._spot(ep, img_lab.shape)
        if ep.bodies is not None:       # where bodies were, a change is people, not items
            whole = int(spot.sum())
            spot = spot & ~ep.bodies
            if ep.first is None and whole and spot.sum() < self.p.body_left * whole:
                # the hand went into a body (its own, someone else's), not to a
                # surface: nothing was taken from there
                return Check(key, ep.t_start, ep.t_end, t, point, "same", torso=ep.torso)
        base = spot & ep.valid
        if ep.first is not None:
            return self._confirm(ep, t, img_lab, seen, spot)
        if t - ep.t_end > self.p.timeout or base.sum() < 4:
            return Check(key, ep.t_start, ep.t_end, t, point, "unknown", torso=ep.torso)
        vis = base & seen
        if vis.sum() < self.p.visible * base.sum():
            ep.in_view = 0
            return None
        ep.in_view += 1
        if ep.in_view < self.p.settle_frames:
            return None

        changed = vis & self._diff(ep, img_lab, seen, spot)
        frac = float(changed.sum() / max(1, vis.sum()))
        opened, blob, blob_area = self._blob(changed, ep.torso)
        by_frac, by_blob = frac >= self.p.changed, blob_area >= self.p.blob
        # the item's pixels: all that changed (specks opened away: they come and
        # go, and would fail the confirm look though the item is still gone), or,
        # when only a patch is big enough, that patch
        item = (opened if opened.any() else changed) if by_frac or blob is None else blob
        check = Check(key, ep.t_start, ep.t_end, t, point, "changed" if by_frac or by_blob else "same",
                      frac, blob_area, before=ep.bg[item], after=img_lab[item],
                      unchanged_after=img_lab[vis & ~item], torso=ep.torso)
        if check.status == "same":
            return check
        ep.first = (t, item, check)
        return None

    def _confirm(self, ep, t, img_lab, seen, spot):
        t0, changed, check = ep.first
        if t - t0 < self.p.confirm_s:
            return None
        vis = changed & seen
        if vis.sum() < self.p.visible * changed.sum():
            if t - t0 > self.p.timeout:     # never seen again: a change nobody could confirm
                check.status, check.t_judged = "unknown", t
                return check
            return None
        still = vis & self._diff(ep, img_lab, seen, spot)
        check.t_judged = t
        if still.sum() < self.p.confirm_keep * vis.sum():
            check.status = "same"            # it went away: a sleeve, a shadow, a body
        return check
