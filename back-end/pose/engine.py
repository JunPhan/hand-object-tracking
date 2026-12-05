"""
engine.py — the pose model on one GPU for many cameras.

One inference thread owns the GPU. Each round it takes the newest frame of
every source that has one waiting (server-read cameras, test connections),
runs YOLOv8-pose on all of them in ONE batch and tracks each source with its
own ByteTrack (track ids never mix between cameras). What the people do with
their hands is following's business (tracking/: Hands23, the item
models), run per camera after this.

Batching keeps pose cheap on a laptop GPU (RTX 4050, measured with four frames;
the server runs two cameras, see --max-cameras, because Hands23 runs out first):
    YOLO, 4 frames:        53 ms one by one  ->  19 ms batched
"""

import threading
import time
from concurrent.futures import Future

import numpy as np
import torch

STALE_TRACK_SECONDS = 3          # forget a person unseen this long
DUP_IOU = 0.4                    # two person boxes overlapping this much (IoU) ...
DUP_INSIDE = 0.85                # ... the smaller this much inside the larger: one person boxed twice
                                 # (whole body, upper body, body + chair). Measured 2026-11-23: one
                                 # person 0.50-0.65 / 0.89-1.00, two people <= 0.22 IoU. The NMS of the
                                 # model keeps them (IoU < 0.7); each became a track of its own and
                                 # one person showed 5-6 boxes and ids (2026-11-25 15:14, Camera 3)


def _same_skeleton(ka, kb, h):
    """Do two detections' keypoints (17, 3) lie on one body: their joints seen
    in both (conf >= 0.5, at least 3) within a fifth of the box height?
    Too few joints in common: no evidence against it."""
    both = (ka[:, 2] >= 0.5) & (kb[:, 2] >= 0.5)
    if both.sum() < 3:
        return True
    d = np.hypot(*(ka[both, :2] - kb[both, :2]).T)
    return float(np.median(d)) <= 0.2 * h


def one_box_per_body(xyxy, conf, kps=None):
    """Indices of the detections to keep: of boxes that are one body boxed
    twice (DUP_IOU, DUP_INSIDE, and their joints in the same places when
    kps (N, 17, 3) is given: someone sitting behind another, boxed inside
    them, has their head and shoulders elsewhere), the most confident only."""
    keep = []
    for i in np.argsort(-conf):
        a = xyxy[i]
        aa = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
        dup = False
        for j in keep:
            b = xyxy[j]
            ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
            iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
            inter = ix * iy
            bb = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
            if aa <= 0 or bb <= 0:
                continue
            if (inter / (aa + bb - inter) >= DUP_IOU and inter / min(aa, bb) >= DUP_INSIDE
                    and (kps is None or _same_skeleton(kps[i], kps[j], min(a[3] - a[1], b[3] - b[1])))):
                dup = True
                break
        if not dup:
            keep.append(int(i))
    return sorted(keep)

cfg = None      # the server's parsed args; set by load()
models = None   # Models; set by load()
engine = None   # the one Engine every source submits to; set by load()


class Models:
    """Loaded once: the pose model and the tracker config."""

    def __init__(self, a):
        from ultralytics import YOLO
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.utils import YAML, IterableSimpleNamespace
        from ultralytics.utils.checks import check_yaml

        self.device = a.device
        self.pose = YOLO(a.yolo_weights, task="pose")    # .pt, or a TensorRT .engine (--pose-trt)
        self._stream = None          # high-priority CUDA stream for the pose model (see detect)
        self._tracker_cls = BYTETracker
        self._tracker_cfg = IterableSimpleNamespace(**YAML.load(check_yaml("bytetrack.yaml")))

    def new_tracker(self):
        return self._tracker_cls(args=self._tracker_cfg)

    def detect(self, images):
        # The pose model runs on a high-priority CUDA stream: the item and hand
        # models (hand_model' Hands23 above all, ~150 ms a look) share the GPU on
        # streams of their own, and without priority every camera's pose round
        # waited behind them.
        if self._stream is None and torch.cuda.is_available() and str(cfg.device).startswith("cuda"):
            lo, hi = torch.cuda.Stream.priority_range()
            self._stream = torch.cuda.Stream(device=cfg.device, priority=hi)
        if self._stream is None:
            return self.pose.predict(images, conf=cfg.conf, quantize=cfg.quantize, verbose=False)
        with torch.cuda.stream(self._stream):
            out = self.pose.predict(images, conf=cfg.conf, quantize=cfg.quantize, verbose=False)
        self._stream.synchronize()
        return out


def load(a):
    """Build the model, warm up CUDA, start the inference thread."""
    global cfg, models, engine
    cfg = a
    models = Models(a)
    models.detect([np.zeros((480, 640, 3), np.uint8)])
    engine = Engine(a.batch_wait_ms / 1000)
    return engine


# ===========================================================================
# per-source state: one camera's people
# ===========================================================================
class Session:
    def __init__(self, sid):
        self.sid = sid
        self.tracker = models.new_tracker()  # own ByteTrack: ids never mix between cameras
        self.following = None                # following.SessionItems, made on first use
        self.last_seen = {}                  # track id -> frame time (s)
        self.frame_wh = None

    def observe(self, t, img, res):
        """Tracking for one frame -> [(tid, box, conf, kp17)]."""
        h, w = img.shape[:2]
        self.frame_wh = (w, h)
        det = res.boxes.cpu().numpy()
        kps = None
        if res.keypoints is not None and res.keypoints.conf is not None and len(det) > 1:
            kps = np.concatenate([res.keypoints.xy.cpu().numpy(), res.keypoints.conf.cpu().numpy()[..., None]], axis=-1)
        keep = one_box_per_body(det.xyxy, det.conf, kps) if len(det) > 1 else list(range(len(det)))
        if len(keep) < len(det):
            det = det[keep]
        tracks = self.tracker.update(det, img)   # also ages tracks on empty frames
        visible = []
        if len(tracks) and res.keypoints is not None:
            idx = np.asarray(keep)[tracks[:, -1].astype(int)]   # back to the model's detection order
            kxy = res.keypoints.xy.cpu().numpy()[idx]
            kconf = (res.keypoints.conf.cpu().numpy()[idx] if res.keypoints.conf is not None
                     else np.ones(kxy.shape[:2]))
            for i, row in enumerate(tracks):
                tid = int(row[4])
                kp17 = np.concatenate([kxy[i], kconf[i][:, None]], axis=-1)  # (17, 3)
                self.last_seen[tid] = t
                visible.append((tid, row[:4], float(row[5]), kp17))
        for tid in [k for k, seen in self.last_seen.items() if seen < t - STALE_TRACK_SECONDS]:
            self.last_seen.pop(tid, None)
        return visible

    def summarize(self, t, visible):
        """This frame's people: boxes for the dashboard (normalized 0-1), and in
        pixels for the item following (following), which adds "items"."""
        return {"boxes": self.boxes(visible),
                "people": [(tid, kp17, box) for tid, box, _, kp17 in visible]}

    def boxes(self, visible):
        w, h = self.frame_wh
        scale = np.array([w, h], np.float32)
        out = []
        for tid, (x1, y1, x2, y2), c, kp17 in visible:
            kp = np.concatenate([kp17[:, :2] / scale, kp17[:, 2:]], axis=-1)
            out.append({
                "x1": round(float(x1) / w, 4), "y1": round(float(y1) / h, 4),
                "x2": round(float(x2) / w, 4), "y2": round(float(y2) / h, 4),
                "conf": round(c, 3),
                "trackId": int(tid),
                "keypoints": np.round(kp, 3).tolist(),
            })
        return out


# ===========================================================================
# the GPU: one thread, one batch per round
# ===========================================================================
class Engine:
    def __init__(self, batch_wait_s):
        self.batch_wait_s = batch_wait_s
        self.cond = threading.Condition()
        self.waiting = {}            # Session -> (t, img, Future); one frame per source
        self.rounds = 0
        self.frames = 0
        threading.Thread(target=self._run, daemon=True, name="gpu").start()

    def submit(self, session, t, img):
        """Queue a frame for the next round -> concurrent Future of the frame's
        output dict (None if a newer frame of the same source replaced it)."""
        fut = Future()
        with self.cond:
            old = self.waiting.get(session)
            if old is not None:
                old[2].set_result(None)
            self.waiting[session] = (t, img, fut)
            self.cond.notify()
        return fut

    def _run(self):
        while True:
            with self.cond:
                self.cond.wait_for(lambda: self.waiting)
            # Let the other sources' frames join this round.
            if self.batch_wait_s:
                time.sleep(self.batch_wait_s)
            with self.cond:
                batch, self.waiting = list(self.waiting.items()), {}
            try:
                outs = self._round(batch)
            except Exception as e:  # never kill the GPU thread
                for _, (_, _, fut) in batch:
                    if not fut.done():
                        fut.set_exception(e)
                continue
            for (_, (_, _, fut)), out in zip(batch, outs):
                if not fut.done():
                    fut.set_result(out)

    def _round(self, batch):
        results = models.detect([img for _, (_, img, _) in batch])
        visibles = [s.observe(t, img, res) for (s, (t, img, _)), res in zip(batch, results)]
        self.rounds += 1
        self.frames += len(batch)
        return [s.summarize(t, vis) for (s, (t, _, _)), vis in zip(batch, visibles)]
