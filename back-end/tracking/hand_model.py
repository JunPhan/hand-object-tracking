"""Hands23 (Cheng, Shan et al., "Towards a richer 2D understanding of hands at
scale", NeurIPS 2023): one picture -> every hand's box, side, contact state
and the object it touches or holds (box, "held" or only "touched").

The code and weights live outside this repo (back-end/third_party, not
committed):

    third_party/hands23_detector/                      github.com/EvaCheng-cty/hands23_detector
    third_party/hands23_detector/model_weights/model_hands23.pth
    detectron2, built into the venv from third_party/detectron2

The weights are opened with torch.load(weights_only=True) first: tensors
only, no pickled code, whatever the file holds.
"""
import os
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "third_party", "hands23_detector")
WEIGHTS = os.path.join(ROOT, "model_weights", "model_hands23.pth")

CONTACT = ("none", "other person", "self", "object", "object to object")
TOUCH = ("tool touched", "tool held", "tool used", "container touched", "container held",
         "neither touched", "neither held")
HOLDING = {1, 2, 4, 6}       # TOUCH indices where the object is in the hand, not only touched


@dataclass
class Hand:
    box: tuple              # x1, y1, x2, y2 px
    side: str               # "left" | "right" (the person's own)
    score: float
    contact: str            # one of CONTACT
    obj_box: tuple = None   # the object in contact, if any
    obj_score: float = 0.0
    touch: str = None       # one of TOUCH
    held: bool = False      # the object is held (not only touched)

    @property
    def center(self):
        return (self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2


class HandsModel:
    """Loaded on first use; one at a time (a lock), fp16 on a GPU."""

    def __init__(self, device="cuda:0", min_size=480, hand_thresh=0.7, obj_thresh=0.5,
                 root=ROOT, weights=WEIGHTS):
        self.device, self.min_size = device, min_size
        self.hand_thresh, self.obj_thresh = hand_thresh, obj_thresh
        self.root, self.weights = os.path.abspath(root), weights
        self.pred, self.error = None, None
        self.lock = threading.Lock()

    def ready(self):
        with self.lock:
            if self.pred is None and self.error is None:
                try:
                    self._load()
                except Exception as e:  # missing code, detectron2 or weights: the caller goes on without
                    self.error = f"{type(e).__name__}: {e}"
                    print(f"[hands] Hands23 off: {self.error}")
            return self.pred is not None

    def _load(self):
        if not os.path.exists(self.weights):
            raise FileNotFoundError(f"no weights at {self.weights}")
        if self.root not in sys.path:
            sys.path.insert(0, self.root)
        from detectron2.checkpoint import DetectionCheckpointer
        from detectron2.config import get_cfg
        from detectron2.engine import DefaultPredictor
        from hodetector.data import register_ho_pascal_voc  # noqa: F401  (registers the dataset names)
        from hodetector.modeling import roi_heads  # noqa: F401           (registers the ROI heads)

        state = torch.load(self.weights, map_location="cpu", weights_only=True)
        cfg = get_cfg()
        cfg.merge_from_file(os.path.join(self.root, "faster_rcnn_X_101_32x8d_FPN_3x_Hands23.yaml"))
        cfg.MODEL.WEIGHTS = ""
        cfg.HAND, cfg.FIRSTOBJ, cfg.SECONDOBJ = self.hand_thresh, self.obj_thresh, 0.3
        cfg.HAND_RELA, cfg.OBJ_RELA = 0.3, 0.7
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = min(self.hand_thresh, self.obj_thresh, 0.3)
        cfg.INPUT.MIN_SIZE_TEST = self.min_size
        cfg.MODEL.DEVICE = "cuda" if self.device.startswith("cuda") else "cpu"
        cfg.freeze()
        pred = DefaultPredictor(cfg)
        DetectionCheckpointer(pred.model)._load_model({"model": state.get("model", state)})
        self.fp16 = cfg.MODEL.DEVICE == "cuda"
        self.stream = None
        if self.fp16:
            lo, _ = torch.cuda.Stream.priority_range()
            self.stream = torch.cuda.Stream(device=self.device, priority=lo)
        self.pred = pred
        print(f"[hands] Hands23 on ({os.path.basename(self.weights)}, min side {self.min_size}, "
              f"{'fp16' if self.fp16 else 'fp32'})")

    def detect(self, img_bgr):
        """-> [Hand]"""
        if not self.ready():
            return []
        with self.lock, torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=self.fp16):
            if self.stream is None:
                ins = self.pred(img_bgr)["instances"].to("cpu")
            else:                    # the lowest priority: every camera's pose model goes first
                with torch.cuda.stream(self.stream):
                    ins = self.pred(img_bgr)["instances"].to("cpu")
                self.stream.synchronize()
        boxes = ins.pred_boxes.tensor.float().numpy()
        cls, scores = ins.pred_classes.numpy(), ins.scores.float().numpy()
        dz = ins.pred_dz.float().numpy()
        out = []
        for i in np.nonzero(cls == 0)[0]:
            h = Hand(tuple(float(v) for v in boxes[i]), "right" if dz[i, 5] == 1 else "left",
                     float(scores[i]), CONTACT[int(dz[i, 8])] if 0 <= dz[i, 8] < len(CONTACT) else "none")
            j = int(dz[i, 4])
            if 0 <= j < len(boxes):
                t = int(dz[j, 7])
                h.obj_box, h.obj_score = tuple(float(v) for v in boxes[j]), float(scores[j])
                h.touch = TOUCH[t] if 0 <= t < len(TOUCH) else None
                h.held = t in HOLDING
            out.append(h)
        return out


_shared = {}


def shared(device="cuda:0"):
    if device not in _shared:
        _shared[device] = HandsModel(device)
    return _shared[device]


def _place(b, s, ox, oy):
    """A box in a crop's pixels -> the caller's coordinates."""
    return ((b[0] + ox) * s, (b[1] + oy) * s, (b[2] + ox) * s, (b[3] + oy) * s)


class HandsFeed:
    """One camera's frames -> Hands23 results, at most `rate` a second.

    Live (sync=False): a thread of its own runs the model on the newest frame
    handed in, so the camera's own loop never waits ~150 ms for it; results
    come back a frame or two later, stamped with their frame's time. Offline
    (sync=True): the model runs inline, so a video gives the same results
    every run. Cameras share the model (and its lock): with several, each
    gets fewer looks a second."""

    def __init__(self, model, rate=4.0, sync=False):
        self.m, self.rate, self.sync = model, rate, sync
        self.last_t = -1e9
        self.done = deque()             # (t, scale, offset, [Hand]) not yet taken
        self.cond = threading.Condition()
        self.frame = None               # (t, img, scale, offset): the newest one handed in, not yet looked at
        self.stop = False
        if not sync:
            threading.Thread(target=self._run, daemon=True, name="hands23").start()

    def submit(self, t, img, scale=1.0, offset=(0, 0)):
        """A picture (BGR) at time t: a frame, or a crop of one whose top-left
        corner is at `offset` in the frame's pixels; scale: the frame's pixels
        -> the caller's coordinates."""
        if t - self.last_t < 1.0 / self.rate:
            return
        self.last_t = t
        if self.sync:
            self.done.append((t, scale, offset, self.m.detect(img)))
            return
        with self.cond:
            self.frame = (t, img, scale, offset)
            self.cond.notify()

    def take(self):
        """-> [(t, [Hand] in the caller's coordinates)] that came back since the last call."""
        out = []
        while self.done:
            t, s, (ox, oy), hands = self.done.popleft()
            for h in hands:
                h.box = _place(h.box, s, ox, oy)
                if h.obj_box is not None:
                    h.obj_box = _place(h.obj_box, s, ox, oy)
            out.append((t, hands))
        return out

    def _run(self):
        while not self.stop:
            with self.cond:
                self.cond.wait_for(lambda: self.frame is not None or self.stop)
                if self.stop:
                    return
                (t, img, s, off), self.frame = self.frame, None
            try:
                hands = self.m.detect(img)
            except Exception as e:  # never kill the thread over one bad frame
                print(f"[hands] Hands23 failed on a frame: {e}")
                time.sleep(0.5)
                continue
            self.done.append((t, s, off, hands))

    def close(self):
        with self.cond:
            self.stop = True
            self.cond.notify()


@dataclass
class Params:
    win_s: float = 2.0          # the "holding" share is taken over this long
    hold_on: float = 0.5        # share of looks with an object held, to start holding
    hold_off: float = 0.2       # ... at or under which holding ends
    obj_score: float = 0.3      # a held object this sure counts
    hand_r: float = 0.8         # a hand box this close (torso lengths) to a wrist belongs to that person ...
    box_margin: float = 0.5     # ... else to the person whose box, grown this much (torso lengths), holds it
    merge_s: float = 1.5        # holding that ends and starts again this soon ...
    merge_r: float = 2.5        # ... this close (torso lengths) to where it ended: one hold (it flickered;
                                #     the hand may move the object meanwhile)
    history_s: float = 4.0      # poses kept this long, to match late results to the people of their frame


@dataclass
class _Hold:
    looks: deque = field(default_factory=deque)   # (t, held point or None, side or None, box)
    on: bool = False
    last: tuple = None          # (t, point, box) of the newest held object
    off_at: tuple = None        # (t judged off, point, t last held): the put-down waits merge_s


class HoldWatch:
    """Hands23 looks -> when a person starts and stops holding an object, and
    where that object is meanwhile.

    A look counts as "holding" when a hand of that person has an object it
    holds (not only touches). Over win_s, the share of such looks starts
    holding (>= hold_on) and ends it (<= hold_off). An end waits merge_s:
    holding judged on again that soon, near where it ended, is the same hold
    (the model flickers, a body covers the hand a moment). Both judgements lag
    the looks by about the same (the window), so the wait compares them.

    Events {"kind": "pick" | "hold" | "put", "key", "side", "t", "point", "box"}:
    pick at the start (the object's first place: where it was taken from),
    hold for every look while held (where the object is), put at the end
    (where it was let go). `key` is the caller's person key."""

    def __init__(self, params=None):
        self.p = params or Params()
        self.poses = deque()            # (t, [(key, kp, torso, box)])
        self.state = {}                 # key -> _Hold

    def update(self, t, people, results):
        """people: [(key, kp17, torso px or None, box)] this frame; results: HandsFeed.take()."""
        p = self.p
        self.poses.append((t, people))
        while self.poses and self.poses[0][0] < t - p.history_s:
            self.poses.popleft()
        events = []
        for rt, hands in results:
            frame_people = min(self.poses, key=lambda e: abs(e[0] - rt))[1] if self.poses else []
            torsos = {key: torso for key, _, torso, _ in frame_people}
            # A person counts as "not holding" in this look only when one of their
            # hands is seen without an object. No hand of theirs seen at all (the
            # body hides it, the object with it) says nothing: an item carried
            # out of sight is still held, not put down.
            seen = {}
            for h in hands:
                who = self._owner(h, frame_people)
                if who is None:
                    continue
                key, side = who
                seen.setdefault(key, None)
                if not (h.held and h.obj_score >= p.obj_score and h.obj_box is not None):
                    continue
                b = h.obj_box
                if seen.get(key) is None or h.obj_score > seen[key][3]:
                    seen[key] = (((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), side, b, h.obj_score)
            for key, got in seen.items():
                if key in torsos:
                    events += self._look(rt, key, got, torsos.get(key))
        for key, st in self.state.items():          # put-downs that waited long enough
            if st.off_at is not None and not st.on and t - st.off_at[0] > p.merge_s:
                events.append(self._put(key, st))
        return events

    def _owner(self, h, people):
        """(key, side) of the person whose wrist is nearest the hand box; when no
        wrist is close (the pose model often loses a wrist the body hides, or
        puts it on the wrong arm), the person whose box holds the hand, with the
        side Hands23 gives. None: no one's."""
        cx, cy = h.center
        best, best_d = None, None
        for key, kp, torso, _ in people:
            for side, wrist in (("left", 9), ("right", 10)):
                if kp[wrist, 2] < 0.2:
                    continue
                d = np.hypot(kp[wrist, 0] - cx, kp[wrist, 1] - cy) / max(torso or 40.0, 1.0)
                if d <= self.p.hand_r and (best_d is None or d < best_d):
                    best, best_d = (key, side), d
        if best is not None:
            return best
        for key, kp, torso, box in people:
            m = self.p.box_margin * (torso or 0.25 * (box[3] - box[1]))
            if box[0] - m <= cx <= box[2] + m and box[1] - m <= cy <= box[3] + m:
                d = np.hypot(cx - (box[0] + box[2]) / 2, cy - (box[1] + box[3]) / 2)
                if best_d is None or d < best_d:
                    best, best_d = (key, h.side), d
        return best

    def _look(self, t, key, got, torso):
        p = self.p
        st = self.state.setdefault(key, _Hold())
        pt, side, box = (got[0], got[1], got[2]) if got else (None, None, None)
        st.looks.append((t, pt, side, box))
        while st.looks and st.looks[0][0] < t - p.win_s:
            st.looks.popleft()
        if pt is not None:
            st.last = (t, pt, box)
        share = sum(1 for x in st.looks if x[1] is not None) / len(st.looks)
        out = []
        if not st.on and share >= p.hold_on and len(st.looks) >= 2:
            st.on = True
            near = (st.off_at is not None and t - st.off_at[0] <= p.merge_s
                    and st.off_at[1] is not None and pt is not None
                    and np.hypot(pt[0] - st.off_at[1][0], pt[1] - st.off_at[1][1]) <= p.merge_r * (torso or 40.0))
            if near:                          # it flickered: the same hold goes on
                st.off_at = None
            else:
                if st.off_at is not None:     # a new hold elsewhere: the last one ended for good
                    out.append(self._put(key, st))
                held = [x for x in st.looks if x[1] is not None]
                sides = [x[2] for x in held]
                first = held[0]
                out.append({"kind": "pick", "key": key, "side": max(set(sides), key=sides.count),
                            "t": first[0], "point": first[1], "box": first[3]})
                out += [{"kind": "hold", "key": key, "side": x[2], "t": x[0], "point": x[1], "box": x[3]}
                        for x in held[1:]]
                return out
        elif st.on and share <= p.hold_off:
            st.on = False
            st.off_at = (t, self._settled(st), st.last[0]) if st.last else (t, None, t)
        if st.on and pt is not None:
            out.append({"kind": "hold", "key": key, "side": side, "t": t, "point": pt, "box": box})
        return out

    @staticmethod
    def _settled(st):
        """Where the object is as the hold ends: the median of its last 3 places."""
        pts = [x[1] for x in st.looks if x[1] is not None][-3:] or [st.last[1]]
        return tuple(float(v) for v in np.median(np.array(pts), axis=0))

    def _put(self, key, st):
        _, pt, t = st.off_at
        st.off_at = None
        return {"kind": "put", "key": key, "side": None, "t": t, "point": pt,
                "box": st.last[2] if st.last else None}
