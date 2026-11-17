"""
item_models.py — models that see the item itself, for follow.

follow alone puts the item at the tip of the hand that took it. With
these models the item gets its own box, and the path is the item's:

    1. hand holds an item, where is it?   the pick (action_model / hand_model)
       says WHEN; when the hand model gives no box, YOLOE (prompt-free, Wang
       et al. 2025, 4585 classes, no training, no text encoder) finds object
       boxes and masks in a crop around the hand; the one nearest the hand
       tip, item-sized (and in the item's colours when known), is the item,
       and its own mask gives the tight box
    2. refine the box                     SAM 2.1 tiny (Ravi et al. 2024),
       only when YOLOE's mask is missing or implausible, and when an item is
       put down (there is no YOLOE detection then, only the tracked box)
    3. follow it frame by frame           VitTrack (OpenCV zoo, 2023): a
       ~0.7 MB ONNX tracker, ~5 ms per frame on the CPU, with a confidence
       score; a box that wanders from the hand while moving is dropped
    4. put down and lying still           follow: the box stops, the
       hand leaves it, and the pixels there are "static foreground" of a
       dual background (Porikli et al. 2008: different from a slow
       background, already part of a fast one); SAM gives where it lies

Resolution: the tracker works on a small copy of the frame (following: 640 px
wide), where a bottle in a hand is a few dozen pixels. find() and segment()
take the full frame too (`full=`) and crop THAT, so YOLOE and SAM see the
item at the camera's resolution; boxes come back in the small frame's
coordinates. VitTrack stays on the small frame (it runs every frame, on
the CPU).

SAM costs ~150 ms on a laptop RTX 4050, so it runs only when needed, never
per frame. Every part is optional: a model that cannot be loaded is reported
once and follow falls back to the hand.

Weights live in back-end/model/ (ultralytics downloads its two there by name;
the tracker is fetched from the OpenCV zoo and checked against its SHA-256).
For a demo without internet, fetch them ahead of time:

    python -m tracking.item_models --fetch      (from back-end/)
"""

import hashlib
import os
import threading
import urllib.request
from dataclasses import dataclass

import cv2
import numpy as np

from tracking import palette as pal

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.abspath(os.path.join(HERE, "..", "model"))
DETECTOR = "yoloe-11s-seg-pf.pt"
SEGMENTER = "sam2.1_t.pt"
TRACKER = "vittrack.onnx"
TRACKER_URL = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
               "object_tracking_vittrack/object_tracking_vittrack_2023sep.onnx")
TRACKER_SHA256 = "2990f0b7cd44d92afa48cd97db6de7be113fc1d9594fddb74e2725c10478e91d"
POSE = "yolov8n-pose.pt"        # not used here; --fetch gets it too, so a fresh model/ is complete


@dataclass
class Params:
    det_conf: float = 0.05      # YOLOE confidence floor (prompt-free scores are low)
    crop: float = 1.4           # half-size of the crop searched around the hand, torso lengths
    near: float = 0.9           # an item's centre at most this far from the hand tip, torso lengths
    min_size: float = 0.06      # item box side, torso lengths
    max_size: float = 0.8       # bigger is a person, a desk, a cabinet
    look_weight: float = 0.6    # how much the item's colours (when known) count in choosing the box
    novel: float = 0.3          # share of the box unlike the slow background: an item that came
                                # with the hand, not a bottle that stood on the desk all along
    track_score: float = 0.3    # VitTrack score below this = lost for this frame
    mask_fill: float = 0.15     # a mask must cover at least this share of its box ...
    mask_grow: float = 2.5      # ... and at most this many times the box area (else: shelf / person)


def box_xyxy(b):
    return tuple(float(v) for v in b)


def center(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch_checked(url, path, sha256):
    """Download `url` to `path` (atomically: a broken download never leaves a
    file behind) and check its SHA-256. Raises on a mismatch."""
    part = path + ".part"
    try:
        urllib.request.urlretrieve(url, part)
        got = _sha256(part)
        if got != sha256:
            raise ValueError(f"{os.path.basename(path)}: SHA-256 {got} is not the expected {sha256}")
        os.replace(part, path)
    finally:
        if os.path.exists(part):
            os.remove(part)


def _mask_box(mask, box_area, p):
    """bool mask (crop px) -> (tight box, centre) in crop px, or None when the
    mask is empty or not plausibly the boxed thing."""
    area = int(mask.sum())
    if area < 6 or area < p.mask_fill * box_area or area > p.mask_grow * box_area:
        return None
    ys, xs = np.nonzero(mask)
    return ((float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)),
            (float(xs.mean()), float(ys.mean())))


class Vision:
    """The three models, loaded on first use and shared by every camera.
    Each ultralytics model has its own lock (a predictor is not thread-safe),
    so one camera's SAM does not hold up another camera's YOLOE."""

    def __init__(self, model_dir=MODEL_DIR, device="cuda:0", params=None):
        self.dir, self.device = os.path.abspath(model_dir), device
        self.p = params or Params()
        self.load_lock = threading.Lock()
        self.det_lock = threading.Lock()
        self.sam_lock = threading.Lock()
        self.det = self.sam = None
        self.track_path = None
        self._loaded = False
        self.quantize = 16 if str(device).startswith("cuda") else None
        self.stats = {"find": 0, "yoloe_mask": 0, "sam": 0}   # how often each path ran

    # ------------------------------------------------------------------ load
    def _load(self):
        if self._loaded:
            return
        with self.load_lock:
            if self._loaded:
                return
            try:
                self._load_models()
            finally:
                self._loaded = True     # tried once; what failed stays off (reported above)

    def _load_models(self):
        # Absolute paths: ultralytics downloads a missing known asset to exactly
        # that path. (No os.chdir: it would move every other thread of the
        # server, too, while the models load.)
        os.makedirs(self.dir, exist_ok=True)
        from ultralytics import SAM, YOLOE
        try:
            self.det = YOLOE(os.path.join(self.dir, DETECTOR))
        except Exception as e:  # noqa: BLE001 - a missing model must not stop the tracker
            print(f"[vision] no item detector ({DETECTOR}): {e}")
        try:
            self.sam = SAM(os.path.join(self.dir, SEGMENTER))
        except Exception as e:  # noqa: BLE001
            print(f"[vision] no segmenter ({SEGMENTER}): {e}")
        path = os.path.join(self.dir, TRACKER)
        try:
            # OpenCV 5's new DNN engine warns "Targets are not supported" on every
            # VitTrack it makes (it runs on the CPU, as meant): keep the log readable
            cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
        except AttributeError:
            pass
        try:
            if os.path.isfile(path) and _sha256(path) != TRACKER_SHA256:
                print(f"[vision] {TRACKER} does not match its SHA-256, downloading it again")
                os.remove(path)
            if not os.path.isfile(path):
                print(f"[vision] downloading {TRACKER} from the OpenCV zoo")
                _fetch_checked(TRACKER_URL, path, TRACKER_SHA256)
            p = cv2.TrackerVit_Params()
            p.net = path
            cv2.TrackerVit_create(p)    # loads now, so a broken file shows here
            self.track_path = path
        except Exception as e:  # noqa: BLE001
            print(f"[vision] no tracker ({TRACKER}): {e}")
        # warm up: the first SAM call costs ~1.3 s (CUDA kernels), not ~150 ms;
        # pay it here, not on a camera's first put-down
        dummy = np.zeros((128, 128, 3), np.uint8)
        try:
            if self.det is not None:
                self.det.predict(dummy, verbose=False, quantize=self.quantize, device=self.device)
            if self.sam is not None:
                self.sam.predict(dummy, bboxes=[[32, 32, 96, 96]], verbose=False,
                                 quantize=self.quantize, device=self.device)
        except Exception as e:  # noqa: BLE001
            print(f"[vision] warm-up failed: {e}")
        print(f"[vision] {self.dir}: detector {'on' if self.det else 'off'}, "
              f"segmenter {'on' if self.sam else 'off'}, tracker {'on' if self.track_path else 'off'}")

    def ready(self):
        self._load()
        return self.det is not None or self.sam is not None

    # ------------------------------------------------------------------ frames
    @staticmethod
    def _source(img, full):
        """(k, src): the image the models crop, and its pixels per `img` pixel."""
        if full is None or full.shape[1] <= img.shape[1]:
            return 1.0, img
        return full.shape[1] / img.shape[1], full

    # ------------------------------------------------------------------ find
    def find(self, img, tip, torso, look=None, img_lab=None, novel=None, full=None):
        """The item in the hand at `tip`: (box xyxy, label) or None, in `img`'s
        pixels. full: the same frame at a higher resolution, where the model looks.
        novel(box) -> share of the box that is new there (follow's slow background)."""
        self._load()
        if self.det is None:
            return None
        p = self.p
        k, src = self._source(img, full)
        h, w = src.shape[:2]
        half = max(48, int(p.crop * torso * k))
        tx, ty = tip[0] * k, tip[1] * k
        x0, y0 = max(0, int(tx) - half), max(0, int(ty) - half)
        x1, y1 = min(w, int(tx) + half), min(h, int(ty) + half)
        if x1 - x0 < 16 or y1 - y0 < 16:
            return None
        self.stats["find"] += 1
        with self.det_lock:
            r = self.det.predict(src[y0:y1, x0:x1], conf=p.det_conf, verbose=False, retina_masks=True,
                                 quantize=self.quantize, device=self.device)[0]
        best, best_s, best_i = None, 0.0, -1
        for i, ((bx1, by1, bx2, by2), conf, cls) in enumerate(zip(
                r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy())):
            box = ((bx1 + x0) / k, (by1 + y0) / k, (bx2 + x0) / k, (by2 + y0) / k)   # img px
            bw, bh = box[2] - box[0], box[3] - box[1]
            if min(bw, bh) < p.min_size * torso or max(bw, bh) > p.max_size * torso:
                continue
            cx, cy = center(box)
            d = np.hypot(cx - tip[0], cy - tip[1]) / torso
            if d > p.near:
                continue
            if novel is not None and novel(box) < p.novel:
                continue                 # part of the scene: it was there before the hand came
            s = float(conf) * (1 - d / p.near)
            if look is not None and img_lab is not None:
                px = img_lab[int(box[1]):int(box[3]), int(box[0]):int(box[2])].reshape(-1, 3)
                s += p.look_weight * pal.match_frac(px, look)
            if s > best_s:
                best, best_s, best_i = (box, self.det.names[int(cls)]), s, i
        if best is None:
            return None
        # YOLOE-seg already segmented it: its mask gives the tight box. SAM only
        # when that mask is missing or not plausibly the item.
        if r.masks is not None and best_i < len(r.masks.data):
            m = r.masks.data[best_i].cpu().numpy() > 0.5
            b = r.boxes.xyxy[best_i].cpu().numpy()
            got = _mask_box(m, (b[2] - b[0]) * (b[3] - b[1]), p) if m.shape == (y1 - y0, x1 - x0) else None
            if got is not None:
                self.stats["yoloe_mask"] += 1
                (mx0, my0, mx1, my1), _ = got
                return ((mx0 + x0) / k, (my0 + y0) / k, (mx1 + x0) / k, (my1 + y0) / k), best[1]
        refined = self.segment(img, best[0], full=full)
        return (refined[0] if refined else best[0]), best[1]

    def segment(self, img, box, full=None):
        """SAM 2 from a box -> (tight box xyxy, (cx, cy) of the mask) or None,
        in `img`'s pixels; SAM looks at `full` when given."""
        self._load()
        if self.sam is None:
            return None
        k, src = self._source(img, full)
        h, w = src.shape[:2]
        sb = [v * k for v in box]                      # the box in src px
        bw, bh = sb[2] - sb[0], sb[3] - sb[1]
        pad = max(24, int(max(bw, bh)))
        x0, y0 = max(0, int(sb[0]) - pad), max(0, int(sb[1]) - pad)
        x1, y1 = min(w, int(sb[2]) + pad), min(h, int(sb[3]) + pad)
        local = [sb[0] - x0, sb[1] - y0, sb[2] - x0, sb[3] - y0]
        self.stats["sam"] += 1
        with self.sam_lock:
            r = self.sam.predict(src[y0:y1, x0:x1], bboxes=[local], verbose=False,
                                 quantize=self.quantize, device=self.device)[0]
        if r.masks is None or not len(r.masks.data):
            return None
        m = r.masks.data[0].cpu().numpy() > 0.5
        area = int(m.sum())
        if area < 6 or area > self.p.mask_grow * bw * bh:      # nothing, or the shelf / the person behind it
            return None
        ys, xs = np.nonzero(m)
        tight = ((xs.min() + x0) / k, (ys.min() + y0) / k, (xs.max() + x0 + 1) / k, (ys.max() + y0 + 1) / k)
        return tuple(float(v) for v in tight), (float((xs.mean() + x0) / k), float((ys.mean() + y0) / k))

    # ------------------------------------------------------------------ track
    def tracker(self, img, box):
        """A VitTrack started on `box`, or None."""
        self._load()
        if self.track_path is None:
            return None
        x, y = int(box[0]), int(box[1])
        bw, bh = max(4, int(box[2] - box[0])), max(4, int(box[3] - box[1]))
        p = cv2.TrackerVit_Params()
        p.net = self.track_path
        t = cv2.TrackerVit_create(p)
        t.init(img, (x, y, bw, bh))
        return t

    def step(self, tracker, img):
        """-> (box xyxy px, score) or None when the tracker lost it."""
        ok, (x, y, bw, bh) = tracker.update(img)
        score = float(tracker.getTrackingScore())
        if not ok or score < self.p.track_score or bw <= 0 or bh <= 0:
            return None
        return (float(x), float(y), float(x + bw), float(y + bh)), score


_shared = {}
_shared_lock = threading.Lock()


def shared(model_dir=MODEL_DIR, device="cuda:0"):
    """One Vision per (folder, device) in this process."""
    key = (os.path.abspath(model_dir), str(device))
    with _shared_lock:
        if key not in _shared:
            _shared[key] = Vision(model_dir, device)
        return _shared[key]


def fetch(model_dir=MODEL_DIR):
    """Download every weight file the server needs into model_dir (for a
    machine that will run without internet). -> True when all are there."""
    from ultralytics import YOLO
    v = Vision(model_dir, device="cpu")
    v._load()
    try:
        YOLO(os.path.join(v.dir, POSE))
    except Exception as e:  # noqa: BLE001
        print(f"[vision] no pose model ({POSE}): {e}")
    missing = [n for n in (POSE, DETECTOR, SEGMENTER, TRACKER) if not os.path.isfile(os.path.join(v.dir, n))]
    print("[vision] all weights present" if not missing else f"[vision] missing: {', '.join(missing)}")
    return not missing


if __name__ == "__main__":
    import argparse
    import sys

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--fetch", action="store_true", help="download every weight file into --model-dir")
    ap.add_argument("--model-dir", default=MODEL_DIR)
    a = ap.parse_args()
    if not a.fetch:
        ap.print_help()
        sys.exit(0)
    sys.exit(0 if fetch(a.model_dir) else 1)
