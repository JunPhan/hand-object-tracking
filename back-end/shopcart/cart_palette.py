"""
cart_palette.py — what an item looks like, as a few colours.

At CCTV resolution an item in a hand is a handful of pixels: too few to say
what it is, enough to say what colour it is. When the shelf shows that
something was taken, the pixels that disappeared are the item; a hand whose
patch is full of those colours (and not of the hand's own, empty colours) is
carrying it.

Colours are CIE Lab with L halved: lighting changes move L far more than a/b,
and a dark red box should still match itself under a shadow.
"""

import cv2
import numpy as np

L_WEIGHT = 0.5      # L is scaled by this before any distance
MIN_PIXELS = 12     # fewer item pixels than this: no palette, the item has no look


def lab(img_bgr):
    """BGR uint8 -> float32 Lab (L 0-100 * L_WEIGHT, a/b about -127..127)."""
    out = cv2.cvtColor(img_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    out[..., 0] *= L_WEIGHT
    return out


class Palette:
    """Up to k colour centres, each covering at least min_share of the pixels."""

    def __init__(self, centers):
        self.centers = np.asarray(centers, np.float32).reshape(-1, 3)

    @classmethod
    def of(cls, pixels, k=3, min_share=0.15):
        """(N, 3) Lab pixels -> Palette, or None if there are too few."""
        px = np.asarray(pixels, np.float32).reshape(-1, 3)
        if len(px) < MIN_PIXELS:
            return None
        k = min(k, len(px) // MIN_PIXELS) or 1
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
        _, labels, centers = cv2.kmeans(px, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
        share = np.bincount(labels.ravel(), minlength=k) / len(px)
        keep = centers[share >= min_share]
        return cls(keep if len(keep) else centers[[int(np.argmax(share))]])

    def dist(self, pixels):
        """(N, 3) -> (N,) distance of each pixel to the nearest centre."""
        px = np.asarray(pixels, np.float32).reshape(-1, 1, 3)
        return np.min(np.linalg.norm(px - self.centers[None], axis=2), axis=1)


def match_frac(pixels, item, behind=None, tol=12.0, margin=3.0):
    """Share of `pixels` that look like `item`: within tol of an item colour,
    and (when `behind` is given) closer to the item than to `behind` by margin.
    `behind` is what the item could be confused with: the shelf behind it, the
    empty hand, the shirt."""
    px = np.asarray(pixels, np.float32).reshape(-1, 3)
    if item is None or len(px) == 0:
        return 0.0
    d_item = item.dist(px)
    ok = d_item < tol
    if behind is not None:
        ok &= d_item + margin < behind.dist(px)
    return float(ok.mean())
