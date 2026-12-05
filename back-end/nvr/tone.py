"""
tone.py — a camera's picture tone, set by hand per camera (the Cameras page):
brightness, contrast, saturation, warmth (blue <-> amber) and tint (green <->
magenta), each -100..100, 0 = as the camera sends it.

Applied to every frame as it is read (cameras.StreamSource), so the Monitor,
the clips and the analysis (the colour words of items, item_colour) all see the
same picture. Why: two cameras of one room disagree on colour (white balance,
a window's daylight on one side), and an item called "xanh dương" in one was
"xám" in the other.

Cost: one 3-channel lookup table (cv2.LUT) for brightness, contrast, warmth and
tint; saturation, when not 0, one more blend with the grey picture. ~2-6 ms a
1080p frame on the CPU.

auto_balance(frame) suggests warmth and tint from the picture itself (grey
world over its near-neutral, lit pixels): what a white wall would need to look
white.
"""

import cv2
import numpy as np

KEYS = ("brightness", "contrast", "saturation", "warmth", "tint")
LIMIT = 100


def clean_tone(raw):
    """A tone from a browser's form -> {key: int -100..100} (missing: 0), or None
    for all zero (as the camera sends it)."""
    if not isinstance(raw, dict):
        return None
    out = {}
    for k in KEYS:
        try:
            v = int(round(float(raw.get(k) or 0)))
        except (TypeError, ValueError):
            v = 0
        out[k] = max(-LIMIT, min(LIMIT, v))
    return out if any(out.values()) else None


class Tone:
    """A tone ready to apply to BGR uint8 frames."""

    def __init__(self, tone):
        t = clean_tone(tone) or {}
        self.tone = t
        self.identity = not t
        b, c = t.get("brightness", 0) / 100.0, t.get("contrast", 0) / 100.0
        warm, tint = t.get("warmth", 0) / 100.0, t.get("tint", 0) / 100.0
        self.sat = 1.0 + t.get("saturation", 0) / 100.0       # 0 (grey) .. 2
        x = np.arange(256, dtype=np.float32)
        gain = 2.0 ** (c * 1.0)                               # contrast: x0.5 .. x2 about mid grey
        base = (x - 128.0) * gain + 128.0 + b * 80.0          # brightness: +-80 levels
        # warmth: red up, blue down (and the other way); tint: green down = magenta
        mult = {0: 1.0 - 0.25 * warm, 1: 1.0 - 0.20 * tint, 2: 1.0 + 0.25 * warm}   # B, G, R
        lut = np.stack([np.clip(base * mult[ch], 0, 255) for ch in (0, 1, 2)], axis=1)
        self.lut = lut.astype(np.uint8).reshape(256, 1, 3)

    def apply(self, frame):
        if self.identity or frame is None:
            return frame
        out = cv2.LUT(frame, self.lut)
        if abs(self.sat - 1.0) > 1e-3:
            grey = cv2.cvtColor(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            out = cv2.addWeighted(out, self.sat, grey, 1.0 - self.sat, 0.0)
        return out


def auto_balance(frame):
    """Warmth and tint that make the picture's near-neutral, lit pixels grey
    (grey world) -> {"warmth": int, "tint": int}, or None when there are too few."""
    if frame is None:
        return None
    small = cv2.resize(frame, (320, round(320 * frame.shape[0] / frame.shape[1])), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    a, b = lab[..., 1] - 128.0, lab[..., 2] - 128.0
    lit = (lab[..., 0] > 70) & (lab[..., 0] < 245) & (np.hypot(a, b) < 25)
    if lit.sum() < 200:
        return None
    px = small[lit].astype(np.float32)
    mb, mg, mr = (float(px[:, i].mean()) for i in range(3))
    grey = (mb + mg + mr) / 3.0
    # Tone's gains: B x (1 - 0.25 w), R x (1 + 0.25 w), G x (1 - 0.20 t)
    w = ((grey / max(mr, 1.0)) - (grey / max(mb, 1.0))) / 0.5     # R up and B down together
    t = (1.0 - grey / max(mg, 1.0)) / 0.20
    return {"warmth": int(max(-LIMIT, min(LIMIT, round(w * 100)))),
            "tint": int(max(-LIMIT, min(LIMIT, round(t * 100))))}
