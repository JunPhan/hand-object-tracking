"""
skeleton.py — where a person's body is, from their 17 pose keypoints.

Shared geometry for the item following (tracking): the torso length that
scales every distance (so a rule holds at any distance from the camera), and
the mask of everything a person covers (the background behind them is not
seen there). Pure geometry on keypoints: no GPU.
"""

import cv2
import numpy as np

L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW = 5, 6, 7, 8
L_WRIST, R_WRIST, L_HIP, R_HIP = 9, 10, 11, 12
WRIST_CONF = 0.3           # a wrist this sure is seen
BODY_CONF = 0.3            # shoulders, hips and elbows must be at least this sure
TORSO_PER_SHOULDER = 1.5   # torso length / shoulder width, to estimate missing hips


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




# COCO-17 limbs drawn into the "a person covers this" mask
LIMBS = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (11, 12), (5, 11), (6, 12),
         (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]
TORSO_POLY = [5, 6, 12, 11]
KP_CONF = 0.3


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
