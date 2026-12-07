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
import concurrent.futures
import os
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch

from tracking import knobs

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "third_party", "hands23_detector")
WEIGHTS = os.path.join(ROOT, "model_weights", "model_hands23.pth")

CONTACT = ("none", "other person", "self", "object", "object to object")
TOUCH = ("tool touched", "tool held", "tool used", "container touched", "container held",
         "neither touched", "neither held")
# the GPU budget (Hands23 is the costliest model, ~150 ms a look): --set hand_model.LOOKS_PER_S=2
# halves its GPU time (a pick / put-down seen up to 1/rate s later); MIN_SIZE: the picture's
# short side it looks at (smaller: cheaper, small far hands missed)
LOOKS_PER_S = 4.0
MIN_SIZE = 480
# several cameras: one thread runs the model for all of them (_Batcher), each camera's frame
# resized on the CPU as it is handed in, while the GPU still works on the look before; before
# 2026-12-05 each camera had a thread of its own queueing for the model, the resize inside
# the lock. tools/hands_bench.py (2026-12-05, 2 cameras, RTX 4050 Laptop, docs/bao-cao/_nguon/
# hands23_batch.md): the same results, the same looks a second; handed in -> result p95
# 154 -> 130-141 ms with the hand model alone on the GPU, 371-471 -> 216-222 ms with the
# server's other models on it too (there the queue for the GPU is longer).
# MAX_BATCH > 1: frames waiting together go through the backbone in one batch, after waiting
# up to BATCH_WAIT_MS for the other cameras' (while one waits, another camera hands in its
# frame up to half a look early, so the cameras fall into step). On that GPU a batch of two
# took about as long as two looks (150 vs 160 ms alone; 205 vs 2 x 103 ms with the server on
# it): little gain, and the first camera waits for the second; it may pay on a larger GPU. BATCH = False: one frame a look, oldest first.
BATCH = True
BATCH_WAIT_MS = 0.0
MAX_BATCH = 1
# the frame shrunk to MIN_SIZE with OpenCV (INTER_AREA, ~8 ms for 1080p) instead of detectron2's
# PIL bilinear (~24 ms). Off: on 40 frame pairs of the lab (2026-12-05) it changed what 4 of 80
# looks said (hand count / side / contact / held), and the paper's numbers come from PIL. Live,
# the PIL resize runs anyway while the GPU is busy with the batch before (_Batcher), not after
FAST_RESIZE = False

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

    def __init__(self, device="cuda:0", min_size=None, hand_thresh=0.7, obj_thresh=0.5,
                 root=ROOT, weights=WEIGHTS):
        self.device, self.min_size = device, MIN_SIZE if min_size is None else min_size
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

    def prep(self, img_bgr):
        """A BGR frame -> the model's input, resized as DefaultPredictor does (on the CPU,
        outside the lock: the GPU is not kept waiting while a frame is resized)."""
        img = img_bgr[:, :, ::-1] if self.pred.input_format == "RGB" else img_bgr
        h, w = img.shape[:2]
        tf = self.pred.aug.get_transform(img)
        if FAST_RESIZE and hasattr(tf, "new_h") and (tf.new_h, tf.new_w) != (h, w):
            im = cv2.resize(img, (tf.new_w, tf.new_h), interpolation=cv2.INTER_AREA)
        else:
            im = tf.apply_image(img)
        return {"image": torch.as_tensor(np.ascontiguousarray(im.astype("float32").transpose(2, 0, 1))),
                "height": h, "width": w}

    def detect(self, img_bgr):
        """-> [Hand]"""
        return self.detect_many([img_bgr])[0]

    def detect_many(self, imgs, stats=None, inputs=None):
        """[BGR frame] -> [[Hand]] per frame. The backbone and the region proposals run on
        all the frames at once (one batch); the Hands23 heads, which take one picture at a
        time, run per frame on that frame's share of the features. stats (a dict), if
        given, gets prep_ms (resizing, CPU) and gpu_ms (the model, the lock held).
        inputs: prep() of each frame, done already (then imgs is not looked at)."""
        n = len(inputs) if inputs is not None else len(imgs)
        if not n or not self.ready():
            return [[] for _ in range(n)]
        t0 = time.perf_counter()
        if inputs is None:
            inputs = [self.prep(im) for im in imgs]
        t1 = time.perf_counter()
        with self.lock, torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=self.fp16):
            if self.stream is None:
                found = self._infer(inputs)
            else:                    # the lowest priority: every camera's pose model goes first
                with torch.cuda.stream(self.stream):
                    found = self._infer(inputs)
                self.stream.synchronize()
        t2 = time.perf_counter()
        if stats is not None:
            stats["prep_ms"] = round((t1 - t0) * 1000, 1)
            stats["gpu_ms"] = round((t2 - t1) * 1000, 1)
        return [self._hands(ins) for ins in found]

    def _infer(self, inputs):
        """GeneralizedRCNN.inference, the backbone batched, the ROI heads per picture
        (hodetector's take pred_instances[0] only). -> [Instances on the CPU]."""
        m = self.pred.model
        if len(inputs) == 1:         # exactly what DefaultPredictor ran
            return [m(inputs)[0]["instances"].to("cpu")]
        images = m.preprocess_image(inputs)
        features = m.backbone(images.tensor)
        proposals, _ = m.proposal_generator(images, features, None)
        out = []
        for i, inp in enumerate(inputs):
            f_i = {k: v[i:i + 1] for k, v in features.items()}
            res, _ = m.roi_heads(images, f_i, [proposals[i]], None)
            out.append(m._postprocess(res, [inp], [images.image_sizes[i]])[0]["instances"].to("cpu"))
        return out

    @staticmethod
    def _hands(ins):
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


class _Batcher:
    """One thread per model that looks at every camera's newest frame together.

    A frame handed in waits until every camera that sent one lately has one
    waiting too, or BATCH_WAIT_MS, then all of them go through the model in
    one batch. Results go back to each camera's HandsFeed."""

    ACTIVE_S = 1.0               # a camera that sent a frame this recently is waited for

    def __init__(self, model):
        self.m = model
        self.cond = threading.Condition()
        self.waiting = {}        # HandsFeed -> (t, prep future, scale, offset, handed-in perf time)
        self.last_seen = {}      # HandsFeed -> perf time of its last frame
        # the resize (CPU, ~24 ms a 1080p frame, PIL lets go of the GIL) starts as the frame is
        # handed in: it is done while the batch waits or the look before runs on the GPU
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=MAX_BATCH, thread_name_prefix="hands23-prep")
        threading.Thread(target=self._run, daemon=True, name="hands23").start()

    def _prep(self, img):
        t0 = time.perf_counter()
        return self.m.prep(img), (time.perf_counter() - t0) * 1000

    def put(self, feed, item):
        now = time.perf_counter()
        t, img, s, off = item
        job = self.pool.submit(self._prep, img) if self.m.pred is not None else None
        with self.cond:
            self.waiting[feed] = (t, (job, img), s, off, now)
            self.last_seen[feed] = now
            self.cond.notify()

    def gathering(self, feed):
        """Another camera's frame waits for a batch now."""
        with self.cond:
            return any(f is not feed for f in self.waiting)

    def drop(self, feed):
        with self.cond:
            self.waiting.pop(feed, None)
            self.last_seen.pop(feed, None)

    def _take(self):
        """Blocks; -> [(feed, (t, img, s, off, handed_in))] to look at now."""
        with self.cond:
            self.cond.wait_for(lambda: self.waiting)
            first = min(v[4] for v in self.waiting.values())
            now = time.perf_counter()
            for f in [f for f, t in self.last_seen.items() if now - t > 60 and f not in self.waiting]:
                del self.last_seen[f]       # a camera gone (a session ended): forgotten
            while True:
                now = time.perf_counter()
                active = [f for f, t in self.last_seen.items() if now - t < max(self.ACTIVE_S, 2.0 / max(f.rate, 0.1))]
                if (not BATCH or MAX_BATCH <= 1 or len(self.waiting) >= min(len(active), MAX_BATCH)
                        or now - first >= BATCH_WAIT_MS / 1000):
                    break
                self.cond.wait(timeout=BATCH_WAIT_MS / 1000 - (now - first))
            order = sorted(self.waiting.items(), key=lambda kv: kv[1][4])
            take = order[:max(1, MAX_BATCH)] if BATCH else order[:1]
            for f, _ in take:
                del self.waiting[f]
            return take

    def _run(self):
        from nvr import timing_log       # --timing-log: each look, per camera
        while True:
            take = self._take()
            picked = time.perf_counter()
            stats = {}
            try:
                jobs = [v[1] for _, v in take]
                if all(job is not None for job, _ in jobs):
                    ready = [job.result() for job, _ in jobs]
                    t_ready = time.perf_counter()
                    found = self.m.detect_many(None, stats, inputs=[r[0] for r in ready])
                    stats["prep_ms"] = round(max(r[1] for r in ready), 1)        # its own thread, overlapped
                    stats["prep_wait_ms"] = round((t_ready - picked) * 1000, 1)  # ... the part not overlapped
                else:                   # the model not loaded yet when handed in
                    found = self.m.detect_many([img for _, img in jobs], stats)
            except Exception as e:      # never kill the thread over one bad frame
                print(f"[hands] Hands23 failed on a frame: {e}")
                time.sleep(0.5)
                continue
            done = time.perf_counter()
            wall = time.time()
            for (feed, (t, _, s, off, handed)), hands in zip(take, found):
                feed.done.append((t, s, off, hands))
                if timing_log.enabled():
                    timing_log.write({"kind": "hands23", "camera": feed.name, "wall": round(wall, 3),
                                      "ms": round((done - handed) * 1000, 1),          # handed in -> result
                                      "frame_age_ms": round((wall - t) * 1000, 1),
                                      "wait_ms": round((picked - handed) * 1000, 1),   # waiting for the batch
                                      "batch": len(take), **stats})


_batchers = {}
_batchers_lock = threading.Lock()


def _batcher(model):
    with _batchers_lock:
        if id(model) not in _batchers:
            _batchers[id(model)] = _Batcher(model)
        return _batchers[id(model)]


def _overlap(a, b):
    """The share of the smaller box inside the larger."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / small if small > 0 else 0.0


def _place(b, s, ox, oy):
    """A box in a crop's pixels -> the caller's coordinates."""
    return ((b[0] + ox) * s, (b[1] + oy) * s, (b[2] + ox) * s, (b[3] + oy) * s)


class HandsFeed:
    """One camera's frames -> Hands23 results, at most `rate` a second.

    Live (sync=False): the model's own thread (_Batcher) runs it on the newest
    frame handed in, so the camera's own loop never waits ~150 ms for it;
    results come back a frame or two later, stamped with their frame's time.
    Cameras share that thread: their frames go through the model together, in
    one batch (BATCH). Offline (sync=True): the model runs inline, so a video
    gives the same results every run."""

    def __init__(self, model, rate=None, sync=False, name=""):
        self.m, self.sync, self.name = model, sync, name
        self.rate = LOOKS_PER_S if rate is None else rate
        self.last_t = -1e9
        self.done = deque()             # (t, scale, offset, [Hand]) not yet taken
        self.batcher = None if sync else _batcher(model)

    def submit(self, t, img, scale=1.0, offset=(0, 0)):
        """A picture (BGR) at time t: a frame, or a crop of one whose top-left
        corner is at `offset` in the frame's pixels; scale: the frame's pixels
        -> the caller's coordinates."""
        gap = t - self.last_t
        if gap < 1.0 / self.rate and not (self.batcher is not None and BATCH and MAX_BATCH > 1
                                          and gap >= 0.5 / self.rate
                                          and self.batcher.gathering(self)):
            return
        self.last_t = t
        if self.sync:
            self.done.append((t, scale, offset, self.m.detect(img)))
            return
        self.batcher.put(self, (t, img, scale, offset))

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

    def close(self):
        if self.batcher is not None:
            self.batcher.drop(self)


@dataclass
class Params:
    win_s: float = 2.0          # the "holding" share is taken over this long
    hold_on: float = 0.5        # share of looks with an object held, to start holding
    hold_off: float = 0.2       # ... at or under which holding ends
    min_held: int = 2           # ... and at least this many looks of it with an object held. With 1 (until
                                # 2026-12-06, the SSRC paper's runs), one look the model wrongly saw an
                                # object in the hand, then any look, was a pick (the window starts at that
                                # look: share 1/2). Live on 2026-12-05/06 Hands23 looked ~1.2 times a second
                                # a camera (CPU-bound), such a hold lasted ~2.5-4 s and its way followed the
                                # empty hand far enough to show. Offline (tools/out/min_held): V14 picks
                                # reported 9 -> 7, puts 8 -> 6, none of the true ones lost; V21 a pick at
                                # 4 s (held 30 s) and an item that never moved (95-100 s) gone
    obj_score: float = 0.3      # a held object this sure counts
    hand_r: float = 0.8         # a hand box this close (torso lengths) to a wrist belongs to that person ...
    box_margin: float = 0.5     # ... else to the person whose box, grown this much (torso lengths), holds it
    merge_s: float = 1.5        # holding that ends and starts again this soon ...
    merge_r: float = 2.5        # ... this close (torso lengths) to where it ended: one hold (it flickered;
                                #     the hand may move the object meanwhile)
    history_s: float = 4.0      # poses kept this long, to match late results to the people of their frame
    switch_area: float = 2.5    # a held object's box this many times larger or smaller than the last one,
                                # moved over half its size: another thing (2026-11-26 16:35: glasses put
                                # down, the hand on a bag next to them; a flask put down, the hand on a
                                # plate: both "put down" on the second thing)
    switch_inside: float = 0.3  # ... or the smaller box less than this share inside the larger: beside it
    switch_looks: int = 2       # ... in this many looks in a row (the same other thing each time): one look
    switch_near: float = 1.0    # ... and the other box this close (torso lengths) to the last one: a thing
                                # let go and the hand on the one beside it. Farther, the hand carried it
                                # and the hand model boxed it otherwise (2026-12-02 15:07: one can, boxed
                                # with the shirt, then alone, while carried: "put down" in mid-air three
                                # times, items 84, 85, 86)
                                # boxed with more or less hand (a small thing in the fingers: 3x, 5x, once
                                # 87x the area) let go of it at once and made a new item, 0.2 s later in
                                # the same hand (2026-11-30 20:19-20:24, Camera 3: a way in many pieces)
    obj_reach: float = 1.0      # a held object's box at most this many hand sizes from the hand box ...
    obj_max: float = 1.5        # ... and its longer side at most this many torso lengths: else the model
                                # paired the hand with something else, and the look says nothing (not an
                                # empty hand). 2026-11-26 16:09: a toy on a shelf far above the hand, then
                                # a box over half the picture, were "the object in hand"


@dataclass
class _Hold:
    hid: int = 0                # this hold's number (events carry it: which item it is)
    looks: deque = field(default_factory=deque)   # (t, held point or None, side or None, box)
    on: bool = False
    last: tuple = None          # (t, point, box) of the newest held object
    off_at: tuple = None        # (t judged off, point, t last held): the put-down waits merge_s
    side: str = None            # the hand that holds it (the newest held look's)
    ended_at: float = -1e9      # the last held look of its last hold (put): a new hold's looks are after it
    other: tuple = None         # (looks, box): another thing seen in the hand that many looks in a row

    def alive(self):
        """On, ending, or forming (an object seen in its window)."""
        return self.on or self.off_at is not None or any(x[1] is not None for x in self.looks)


class HoldWatch:
    """Hands23 looks -> when a person starts and stops holding an object, and
    where that object is meanwhile.

    A look counts as "holding" when a hand of that person has an object it
    holds (not only touches). Over win_s, the share of such looks starts
    holding (>= hold_on) and ends it (<= hold_off). An end waits merge_s:
    holding judged on again that soon, near where it ended, is the same hold
    (the model flickers, a body covers the hand a moment). Both judgements lag
    the looks by about the same (the window), so the wait compares them.

    A person has up to two holds at once, one a hand: each object seen in a
    look goes on the hold whose object was nearest (one object, one hold: a
    lone object always goes on, however far it moved). With one hold for both
    hands, a hand resting on something (the mouse, a toy on the desk) and the
    other taking an object up made one hold whose places jumped between the
    two: its pick on the resting hand, its way to the carried object
    (2026-11-30, Camera 3). Two holds: the resting one never moves and is
    dropped (follow.move_min), the carried one is the item, taken where it was.

    Events {"kind": "pick" | "hold" | "put", "key", "hold", "side", "t",
    "point", "box"}: pick at the start (the object's first place: where it
    was taken from), hold for every look while held (where the object is), put
    at the end (where it was let go). `key` is the caller's person key, `hold`
    the hold's number."""

    def __init__(self, params=None):
        self.p = knobs.apply(params or Params(), "hands")
        self.poses = deque()            # (t, [(key, kp, torso, box)])
        self.state = {}                 # key -> [_Hold], at most two
        self.next_hid = 1

    def _new_hold(self, key):
        st = _Hold(hid=self.next_hid)
        self.next_hid += 1
        self.state.setdefault(key, []).append(st)
        return st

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
            seen, empty = {}, {}
            for h in hands:
                who = self._owner(h, frame_people)
                if who is None:
                    continue
                key, side = who
                held = h.held and h.obj_score >= p.obj_score and h.obj_box is not None
                if held and not self._in_hand(h, torsos.get(key)):
                    continue                 # an object that cannot be in this hand: no information
                seen.setdefault(key, [])
                if not held:
                    empty.setdefault(key, set()).add(side)
                    continue
                b = h.obj_box
                seen[key].append((((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), side, b, h.obj_score))
            for key, got in seen.items():
                if key in torsos:
                    events += self._looks(rt, key, got, torsos.get(key), empty.get(key, set()))
        for key, holds in self.state.items():       # put-downs that waited long enough
            for st in holds:
                if st.off_at is not None and not st.on and t - st.off_at[0] > p.merge_s:
                    events.append(self._put(key, st))
        for key in list(self.state):
            self.state[key] = [st for st in self.state[key] if st.alive()]
            if not self.state[key]:
                del self.state[key]
        return events

    def _looks(self, t, key, got, torso, empty=frozenset()):
        """One look at a person: the objects their hands hold (`got`, maybe none)
        -> each on its hold; a hold whose object is not among them sees an empty
        hand (`empty`: the sides of the hands seen holding nothing)."""
        objs = []                       # one object held in both hands is one object
        for g in sorted(got, key=lambda g: -g[3]):
            if not any(_overlap(g[2], o[2]) >= 0.5 for o in objs):
                objs.append(g)
        objs = objs[:2]
        holds = [st for st in self.state.get(key, []) if st.alive()]
        pairs = sorted(((np.hypot(o[0][0] - st.last[1][0], o[0][1] - st.last[1][1])
                         if st.last is not None else 1e9, i, j)
                        for i, o in enumerate(objs) for j, st in enumerate(holds)))
        on_hold, used_o, used_h = {}, set(), set()
        for _, i, j in pairs:           # nearest first: an object stays on its hold
            if i not in used_o and j not in used_h:
                on_hold[j] = objs[i]
                used_o.add(i)
                used_h.add(j)
        out = []
        for j, st in enumerate(holds):
            out += self._look(t, key, on_hold.get(j), torso, st, empty=st.side in empty)
        for i, o in enumerate(objs):
            if i not in used_o:         # a second object, in the other hand: a hold of its own
                out += self._look(t, key, o, torso, self._new_hold(key))
        return out

    def _in_hand(self, h, torso):
        """Can h.obj_box be the object this hand holds: next to the hand box
        (obj_reach hand sizes) and not larger than a body part (obj_max torsos)?"""
        hb, ob = h.box, h.obj_box
        hand = max(hb[2] - hb[0], hb[3] - hb[1], 1.0)
        gap_x = max(0.0, ob[0] - hb[2], hb[0] - ob[2])
        gap_y = max(0.0, ob[1] - hb[3], hb[1] - ob[3])
        if np.hypot(gap_x, gap_y) > self.p.obj_reach * hand:
            return False
        return not torso or max(ob[2] - ob[0], ob[3] - ob[1]) <= self.p.obj_max * torso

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

    def _look(self, t, key, got, torso, st=None, empty=False):
        """One look at one hold (st; none given: the person's first, or a new one).
        empty: no object for it, and the hand that held it seen holding nothing."""
        p = self.p
        if st is None:
            st = (self.state.get(key) or [None])[0] or self._new_hold(key)
        pt, side, box = (got[0], got[1], got[2]) if got else (None, None, None)
        switched = []
        if (st.on and box is not None and st.last is not None and self._other_object(st.last[2], box)
                and self._beside(st.last[2], box, torso)):
            n = st.other[0] + 1 if st.other is not None and not self._other_object(st.other[1], box) else 1
            st.other = (n, box)
            if n < p.switch_looks:
                return []                     # once: maybe the same thing boxed otherwise; wait a look
        else:
            st.other = None
        if st.other is not None:
            # the hand holds another thing now: the last one was let go where it was last
            # seen, at once (no merge wait: not a flicker of the same object)
            st.other = None
            st.on = False
            st.off_at = (t, self._settled(st), st.last[0])
            switched.append(self._put(key, st))
            st.looks.clear()
            st.last = None
        st.looks.append((t, pt, side, box))
        while st.looks and st.looks[0][0] < t - p.win_s:
            st.looks.popleft()
        out = switched
        if pt is not None:
            st.last = (t, pt, box)
            st.side = side or st.side
        elif empty and st.on:
            # the hand that holds it, seen empty: told at once, the way stops going on with the
            # hand. Whether it was let go is still the share's (win_s, merge_s): letting go after
            # 3 empty looks in a row split carries the hand model lost in the blur of a quick
            # move (lab video 2026-11-14, 145 s: a toy waved about "put down" in mid-air)
            out.append({"kind": "empty", "key": key, "hold": st.hid, "side": st.side, "t": t,
                        "point": None, "box": None})
        share = sum(1 for x in st.looks if x[1] is not None) / len(st.looks)
        if (not st.on and share >= p.hold_on and len(st.looks) >= 2
                and sum(1 for x in st.looks if x[1] is not None) >= p.min_held):
            st.on = True
            near = (st.off_at is not None and t - st.off_at[0] <= p.merge_s
                    and st.off_at[1] is not None and pt is not None
                    and np.hypot(pt[0] - st.off_at[1][0], pt[1] - st.off_at[1][1]) <= p.merge_r * (torso or 40.0))
            if near:                          # it flickered: the same hold goes on
                st.off_at = None
            else:
                if st.off_at is not None:     # a new hold elsewhere: the last one ended for good
                    out.append(self._put(key, st))
                # its own looks only: the window still holds some of the hold just put down,
                # and a pick dated before that put-down is no repick of it (a new number)
                held = ([x for x in st.looks if x[1] is not None and x[0] > st.ended_at]
                        or [x for x in st.looks if x[1] is not None][-1:])
                sides = [x[2] for x in held]
                first = held[0]
                out.append({"kind": "pick", "key": key, "hold": st.hid, "side": max(set(sides), key=sides.count),
                            "t": first[0], "point": first[1], "box": first[3]})
                out += [{"kind": "hold", "key": key, "hold": st.hid, "side": x[2], "t": x[0], "point": x[1], "box": x[3]}
                        for x in held[1:]]
                return out
        elif st.on and share <= p.hold_off:
            st.on = False
            st.off_at = (t, self._settled(st), st.last[0]) if st.last else (t, None, t)
        if st.on and pt is not None:
            out.append({"kind": "hold", "key": key, "hold": st.hid, "side": side, "t": t, "point": pt, "box": box})
        return out

    def _other_object(self, a, b):
        """Are two held-object boxes of one hold two different things: sizes
        apart (switch_area times or more), and the centre moved more than half
        the larger one or the smaller box mostly outside the larger
        (switch_inside)? (A carried object keeps its size roughly; a part of it
        seen is inside where it was.)"""
        if a is None or b is None:
            return False
        aa = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
        ab = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
        if max(aa, ab) / min(aa, ab) < self.p.switch_area:
            return False
        size = max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1])
        if np.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2) > 0.5 * size:
            return True
        # the small one mostly outside the big one: beside it, not a part of it.
        # 2026-11-27 01:38:23: a flask put down (box 96 x 214 px), the hand on the
        # steel mug next to it (42 x 93); centres 75 px apart, under half the flask:
        # the flask was "put down" between the two, in the mug's box
        ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        return ix * iy < self.p.switch_inside * min(aa, ab)

    def _beside(self, a, b, torso):
        """Is box b near enough box a (switch_near torso lengths, centres) to be
        a thing beside it, not the same thing carried on and boxed otherwise?"""
        if a is None or b is None:
            return False
        if not torso:
            # no body to measure (an arm reaching in, a close view: lab video 2026-11-21,
            # a flask put down and the teddy by it taken, 300 px on): as before, another thing
            return True
        d = np.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2)
        return d <= self.p.switch_near * torso

    @staticmethod
    def _settled(st):
        """Where the object is as the hold ends: the median of its last 3 places."""
        pts = [x[1] for x in st.looks if x[1] is not None][-3:] or [st.last[1]]
        return tuple(float(v) for v in np.median(np.array(pts), axis=0))

    def _put(self, key, st):
        _, pt, t = st.off_at
        st.off_at = None
        st.ended_at = t
        return {"kind": "put", "key": key, "hold": st.hid, "side": None, "t": t, "point": pt,
                "box": st.last[2] if st.last else None}
