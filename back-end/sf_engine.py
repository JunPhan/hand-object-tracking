"""
sf_engine.py — the pose model on one GPU for many cameras.

One inference thread owns the GPU. Each round it takes the newest frame of
every source that has one waiting (server-read cameras, test connections),
runs YOLOv8-pose on all of them in ONE batch and tracks each source with its
own ByteTrack (track ids never mix between cameras). What the people do with
their hands is sf_cart's business (shopcart/: VideoMAE, Hands23, the item
models), run per camera after this.

Batching is what makes four cameras fit on a laptop GPU (RTX 4050, measured):
    YOLO, 4 frames:        53 ms one by one  ->  19 ms batched
"""

import threading
import time
from concurrent.futures import Future

import numpy as np
import torch

STALE_TRACK_SECONDS = 3          # forget a person unseen this long

cfg = None      # the server's parsed args; set by load()
models = None   # Models; set by load()
engine = None   # the one Engine every source submits to; set by load()


def parse_zones(raw):
    """[[[x, y], ...], ...] in 0-1 -> list of (N, 2) float32 arrays."""
    zones = []
    for poly in raw or []:
        pts = np.clip(np.asarray(poly, dtype=np.float32).reshape(-1, 2), 0.0, 1.0)
        if len(pts) < 3:
            raise ValueError("a zone needs at least 3 points")
        zones.append(pts)
    return zones


class Models:
    """Loaded once: the pose model and the tracker config."""

    def __init__(self, a):
        from ultralytics import YOLO
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.utils import YAML, IterableSimpleNamespace
        from ultralytics.utils.checks import check_yaml

        self.device = a.device
        self.pose = YOLO(a.yolo_weights)
        self._stream = None          # high-priority CUDA stream for the pose model (see detect)
        self._tracker_cls = BYTETracker
        self._tracker_cfg = IterableSimpleNamespace(**YAML.load(check_yaml("bytetrack.yaml")))

    def new_tracker(self):
        return self._tracker_cls(args=self._tracker_cfg)

    def detect(self, images):
        # The pose model runs on a high-priority CUDA stream: the item and hand
        # models (cart_hands' Hands23 above all, ~150 ms a look) share the GPU on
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
        self.zones = []                      # normalized surface polygons (--surfaces zones); replaced whole
        self.checkout = []                   # checkout floor polygons (sf_cart): items paid there
        self.cart = None                     # sf_cart.SessionCart, made on first use
        self.last_seen = {}                  # track id -> frame time (s)
        self.frame_wh = None

    def observe(self, t, img, res):
        """Tracking for one frame -> [(tid, box, conf, kp17)]."""
        h, w = img.shape[:2]
        self.frame_wh = (w, h)
        det = res.boxes.cpu().numpy()
        tracks = self.tracker.update(det, img)   # also ages tracks on empty frames
        visible = []
        if len(tracks) and res.keypoints is not None:
            idx = tracks[:, -1].astype(int)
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
        pixels for the cart (sf_cart), which adds "items" (and "cart" per box)."""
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
