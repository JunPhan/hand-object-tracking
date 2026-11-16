"""
sf_body.py — where a person's body is, from their 17 pose keypoints.

Shared geometry for the item following (shopcart): the torso length that
scales every distance (so a rule holds at any distance from the camera), the
hips and waist a hand is judged against, the elbow angle, and whether a point
is inside a zone. Pure geometry on keypoints: no GPU.
"""

import math

import cv2
import numpy as np

L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW = 5, 6, 7, 8
L_WRIST, R_WRIST, L_HIP, R_HIP = 9, 10, 11, 12
WRIST_CONF = 0.3           # a wrist this sure is seen
BODY_CONF = 0.3            # shoulders, hips and elbows must be at least this sure
TORSO_PER_SHOULDER = 1.5   # torso length / shoulder width, to estimate missing hips
REACH = 0.5                # an arm out: the wrist at least this far from waist / hips (torso lengths)


def in_any_zone(point, zones_px):
    x, y = float(point[0]), float(point[1])
    return any(cv2.pointPolygonTest(poly, (x, y), False) >= 0 for poly in zones_px)


class Body:
    """Where a person's waist and hips are in this frame, and how big they are.
    With the hips out of view (a desk webcam cut at the waist) the body is
    estimated from the shoulders."""

    def __init__(self, kp):
        self.ok = False
        ls, rs = kp[L_SHOULDER], kp[R_SHOULDER]
        if ls[2] < BODY_CONF or rs[2] < BODY_CONF:
            return
        sc = (ls[:2] + rs[:2]) / 2
        lh, rh = kp[L_HIP], kp[R_HIP]
        if lh[2] >= BODY_CONF and rh[2] >= BODY_CONF:
            hips = [lh[:2], rh[:2]]
            hc = (lh[:2] + rh[:2]) / 2
        else:  # hips out of view: straight below the shoulders, a bit narrower
            half = (ls[:2] - rs[:2]) / 2
            torso = TORSO_PER_SHOULDER * np.linalg.norm(ls[:2] - rs[:2])
            hc = sc + np.array([0.0, torso])
            hips = [hc + 0.6 * half, hc - 0.6 * half]
        self.torso = float(np.linalg.norm(hc - sc))
        if self.torso < 1.0:
            return
        waist = sc + 0.75 * (hc - sc)
        self.points = np.array([hips[0], hips[1], hc, waist], np.float32)
        self.ok = True

    def closeness(self, p):
        """Distance from p to the nearest of hips / hip centre / waist, in torso lengths."""
        return float(np.min(np.linalg.norm(self.points - np.asarray(p, np.float32), axis=1))) / self.torso


def elbow_angle(kp, shoulder, elbow, wrist_xy):
    """Degrees at the elbow, or None when the arm isn't seen well enough."""
    if kp[shoulder, 2] < BODY_CONF or kp[elbow, 2] < BODY_CONF:
        return None
    a = kp[shoulder, :2] - kp[elbow, :2]
    b = np.asarray(wrist_xy, np.float32) - kp[elbow, :2]
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-6 or nb < 1e-6:
        return None
    return math.degrees(math.acos(float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))))
