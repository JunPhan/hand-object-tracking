"""
action_model.py — WHEN a hand picks something up or puts it down, from a video
model, not from hand-written rules.

VideoMAE (Tong et al., NeurIPS 2022), fine-tuned on Something-Something v2
(174 hand-object actions, MCG-NJU/videomae-base-finetuned-ssv2 on HuggingFace),
looks at 2 s of video (16 frames) cropped around ONE hand (its tip, from the
pose model, the crop following where that hand went in those 2 s) and says
which action it saw. The scores of its classes are summed into two:

    PICK  "Picking [something] up", "Taking [something] from [somewhere]",
          "Taking [something] out of [something]", "Taking [one of many ...]",
          "Lifting [something] up completely without letting it drop down",
          "Pulling [something] out of [something]"
    PUT   every "Putting ...", "Dropping [something] onto / next to ...",
          "Laying [something] on the table ..."

Every STEP_S each visible hand of each person gets a window; a score at or
above its threshold that is the peak of its run is an event: (pick | put, track
id, hand, time = middle of the window, point = where the hand tip was then).
The same kind of event of the same hand is merged within MERGE_S.

Measured on a lab recording (Camera 3, 1280x720, 3 min: typing, then 7 picks
and 7 put-downs of a bowl and a figure): crops around each hand with a margin
of 0.5 torso and at least 1.0 torso a side, on 640 px frames, found 7 of the
14 events with none false at 0.3, and the 90 s of typing peaked at 0.20.
In the item tracker (one event per person, track ids stitched): typing and resting
peaked at PICK 0.13, PUT 0.29, hence the two thresholds. A
crop of the whole picture found almost nothing (scores ~0.1).

The model runs on the GPU in fp16, ~35 ms a window, shared by every camera.
"""

import threading
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

MODEL = "MCG-NJU/videomae-base-finetuned-ssv2"
HANDS = (("left", 7, 9), ("right", 8, 10))   # side, elbow, wrist (COCO-17)
PICK_PREFIX = ("Picking [something] up", "Taking [something] from", "Taking [something] out of",
               "Taking [one of many", "Lifting [something] up completely without",
               "Pulling [something] out of")
PUT_PREFIX = ("Putting", "Dropping [something] onto", "Dropping [something] next to",
              "Laying [something] on the table")


@dataclass
class Params:
    win_s: float = 2.0          # seconds of video one judgement looks at
    step_s: float = 0.5         # a judgement every this often, per hand
    frames: int = 16            # what the model was trained with
    margin: float = 0.5         # crop: the hand's path, grown this many torso lengths ...
    min_side: float = 1.0       # ... and at least this many torso lengths a side
    pick_threshold: float = 0.2  # PICK score that makes an event (typing / resting peaked at 0.13)
    put_threshold: float = 0.3   # PUT score that makes an event (resting peaked at 0.29)
    rejoin_s: float = 1.5       # a new track id where one was lost this recently ...
    rejoin_dist: float = 0.5    # ... this close (box heights) is the same person: its hands' past carries over
    merge_s: float = 2.5        # the same event of the same hand within this is one
    same_spot: float = 1.5      # ... and of any track this close (the larger torso length): one
                                #     body the tracker saw twice (two ids, two boxes on one person)
    wrist_conf: float = 0.3
    seen_share: float = 0.5     # the hand must be seen in this share of the window's frames


class ActionModel:
    """VideoMAE-SSv2, loaded on first use, shared by every camera (calls serialized)."""

    def __init__(self, device="cuda:0"):
        self.device = device
        self.lock = threading.Lock()
        self.model = self.proc = None
        self.pick = self.put = None
        self.failed = None

    def _load(self):
        if self.model is not None or self.failed:
            return
        try:
            import torch
            from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor
            self.proc = VideoMAEImageProcessor.from_pretrained(MODEL)
            model = VideoMAEForVideoClassification.from_pretrained(MODEL).to(self.device).eval()
            self.half = str(self.device).startswith("cuda")
            self.model = model.half() if self.half else model
            labels = model.config.id2label
            self.pick = [i for i, l in labels.items() if l.startswith(PICK_PREFIX)]
            self.put = [i for i, l in labels.items() if l.startswith(PUT_PREFIX)]
            self.labels = labels
            self.torch = torch
            self.mean = torch.tensor(self.proc.image_mean, device=self.device).view(1, 1, 3, 1, 1)
            self.std = torch.tensor(self.proc.image_std, device=self.device).view(1, 1, 3, 1, 1)
            print(f"[action] {MODEL}: {len(self.pick)} pick classes, {len(self.put)} put classes")
        except Exception as e:  # noqa: BLE001 - without the model nothing is picked up, the server goes on
            self.failed = str(e)
            print(f"[action] no action model ({MODEL}): {e}")

    def ready(self):
        self._load()
        return self.model is not None

    def scores(self, clips):
        """[[16 RGB 224x224 frames], ...] -> [(pick, put, top label), ...]"""
        self._load()
        if self.model is None or not clips:
            return []
        torch = self.torch
        with self.lock, torch.no_grad():
            # the processor's rescale + normalize, done on the GPU: on the CPU (numpy,
            # per frame) it took ~100 ms of a ~150 ms call and held the camera's loop
            x = torch.from_numpy(np.stack([np.stack(c) for c in clips])).to(self.device)   # N,T,H,W,3 uint8
            x = x.permute(0, 1, 4, 2, 3).float().div_(255.0)                                 # N,T,3,H,W
            x = (x - self.mean) / self.std
            p = self.model(pixel_values=x.half() if self.half else x).logits.float().softmax(-1).cpu().numpy()
        return [(float(q[self.pick].sum()), float(q[self.put].sum()), self.labels[int(q.argmax())]) for q in p]


_shared = {}


def shared(device="cuda:0"):
    key = str(device)
    if key not in _shared:
        _shared[key] = ActionModel(device)
    return _shared[key]


def hand_tips(kp, wrist_conf=0.3):
    """{side: (x, y)} of the hands seen: the wrist pushed 0.4 forearm past it."""
    out = {}
    for side, elbow, wrist in HANDS:
        w = kp[wrist]
        if w[2] < wrist_conf:
            continue
        tip = w[:2] + (0.4 * (w[:2] - kp[elbow, :2]) if kp[elbow, 2] >= wrist_conf else 0)
        out[side] = (float(tip[0]), float(tip[1]))
    return out


def torso_of(kp, conf=0.3):
    if kp[5, 2] >= conf and kp[6, 2] >= conf:
        return 1.5 * float(np.hypot(*(kp[5, :2] - kp[6, :2])))   # shoulder width -> torso length
    if kp[5, 2] >= conf and kp[11, 2] >= conf:
        return float(np.hypot(*(kp[5, :2] - kp[11, :2])))
    if kp[6, 2] >= conf and kp[12, 2] >= conf:
        return float(np.hypot(*(kp[6, :2] - kp[12, :2])))
    return None


class ActionWatch:
    """One camera: the last win_s of frames and of every hand's tip; every
    step_s a judgement per hand; events at the peaks."""

    def __init__(self, model, params=None, sync=True):
        """sync=False (the server): the model runs on a thread of its own and
        its judgements come back on a later update, so the camera's loop never
        waits for it; sync=True (offline): inline, the same result every run."""
        self.m = model
        self.p = params or Params()
        self.sync = sync
        self.cond = threading.Condition()
        self.job = None                 # (jobs, clips) handed to the thread, not yet taken
        self.done = deque()             # (jobs, results) back from it
        if not sync:
            threading.Thread(target=self._run, daemon=True, name="videomae").start()
        self.frames = deque()           # (t, img)
        self.tips = {}                  # tid -> deque of (t, {side: tip}, torso)
        self.last_run = -1e9
        self.cand = {}                  # (tid, side, kind) -> (score, t, point, label)
        self.cool = {}                  # (tid, kind) -> time before which no new event of that person
        self.trace = deque(maxlen=20000)  # (t, tid, side, pick, put, label) of every judgement
        self.boxes = {}                 # tid -> (t, box) last seen
        self.last = {}                  # (tid, side) -> (pick, put, label) of the latest judgement
        self.recent = deque(maxlen=50)  # (t, kind, point, torso) of the events given out

    def update(self, t, img, people):
        """img: the frame (BGR); people: [(tid, kp17, box)] in its pixels.
        -> [{"kind": "pick"|"put", "tid", "side", "t", "point", "score", "label"}]"""
        p = self.p
        events = []
        while self.done:                # judgements the thread finished since the last frame
            jobs, results = self.done.popleft()
            events += self._apply(jobs, results)
        self.frames.append((t, img))
        while self.frames and self.frames[0][0] < t - p.win_s - 0.2:
            self.frames.popleft()
        now = {tid for tid, _, _ in people}
        for tid, kp, box in people:
            if tid not in self.tips:
                self._rejoin(t, tid, box, now)
            self.boxes[tid] = (t, tuple(float(v) for v in box))
            d = self.tips.setdefault(tid, deque())
            d.append((t, hand_tips(kp, p.wrist_conf), torso_of(kp)))
            while d and d[0][0] < t - p.win_s - 0.2:
                d.popleft()
        for tid in [k for k, d in self.tips.items() if not d or d[-1][0] < t - p.win_s]:
            del self.tips[tid]
        for tid in [k for k, (tl, _) in self.boxes.items() if tl < t - 10]:
            del self.boxes[tid]
        if t - self.last_run < p.step_s or self.frames[-1][0] - self.frames[0][0] < 0.8 * p.win_s:
            return events
        self.last_run = t
        return events + self._judge(t)

    def _run(self):
        while True:
            with self.cond:
                self.cond.wait_for(lambda: self.job is not None)
                (jobs, clips), self.job = self.job, None
            try:
                results = self.m.scores(clips)
            except Exception as e:  # never kill the thread over one window
                print(f"[action] scoring failed: {e}")
                continue
            self.done.append((jobs, results))

    def _rejoin(self, t, tid, box, now):
        """The tracker gave a person a new id (half out of the picture, turned):
        the hands' last seconds go with them, or a 2 s window is cut in two."""
        p = self.p
        cx, cy, h = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2, max(1.0, box[3] - box[1])
        best, best_d = None, p.rejoin_dist
        for old, (tl, ob) in self.boxes.items():
            if old in now or old not in self.tips or t - tl > p.rejoin_s:
                continue
            d = np.hypot(cx - (ob[0] + ob[2]) / 2, cy - (ob[1] + ob[3]) / 2) / max(h, ob[3] - ob[1])
            if d < best_d:
                best, best_d = old, d
        if best is None:
            return
        self.tips[tid] = self.tips.pop(best)
        for table in (self.cand, self.cool):
            for k in [k for k in table if k[0] == best]:
                table[(tid, *k[1:])] = table.pop(k)

    def _judge(self, t):
        p = self.p
        t0 = t - p.win_s
        fr = [f for f in self.frames if f[0] >= t0]
        if len(fr) < p.frames // 2:
            return []
        idx = np.linspace(0, len(fr) - 1, p.frames).round().astype(int)
        jobs, clips = [], []
        for tid, d in self.tips.items():
            torsos = [x[2] for x in d if x[2]]
            if not torsos:
                continue
            torso = float(np.median(torsos))
            for side, _, _ in HANDS:
                seen = [(tt, tips[side]) for tt, tips, _ in d if tt >= t0 and side in tips]
                if len(seen) < p.seen_share * max(1, sum(1 for x in d if x[0] >= t0)):
                    continue
                clip = self._clip(fr, idx, np.array([pt for _, pt in seen]), torso)
                if clip is None:
                    continue
                mid = min(seen, key=lambda s: abs(s[0] - (t0 + p.win_s / 2)))[1]
                jobs.append((tid, side, t0 + p.win_s / 2, mid, torso))
                clips.append(clip)
        if not clips:                   # no hand to judge: candidates at their peak end now
            return self._apply([], [])
        if not self.sync:               # the thread scores it; a window still waiting is dropped
            with self.cond:
                self.job = (jobs, clips)
                self.cond.notify()
            return []
        return self._apply(jobs, self.m.scores(clips))

    def _apply(self, jobs, results):
        """Judgements of one window -> events at the peaks."""
        p = self.p
        events = []

        torso_of_ev = {}

        def near(c, te, pt, torso):
            return (abs(te - c[1]) < p.merge_s
                    and np.hypot(pt[0] - c[2][0], pt[1] - c[2][1]) < p.same_spot * max(c[4], torso))

        def emit(key, c):
            # one event per person: both hands' crops often show the same action;
            # and one per spot: a body the tracker saw twice gives each id the event
            tid, kind = key[0], key[2]
            if c[1] < self.cool.get((tid, kind), -1e9):
                return
            if any(k == kind and near(c, te, pt, to) for te, k, pt, to in self.recent):
                return
            same = [e for e in events
                    if e["kind"] == kind and (e["tid"] == tid or near(c, e["t"], e["point"], torso_of_ev[id(e)]))]
            if same and max(e["score"] for e in same) >= c[0]:
                return
            for e in same:
                events.remove(e)
            events.append({"kind": kind, "tid": tid, "side": key[1], "t": c[1], "point": c[2],
                           "score": round(c[0], 3), "label": c[3]})
            torso_of_ev[id(events[-1])] = c[4]
            self.cool[(tid, kind)] = c[1] + p.merge_s

        judged = set()
        for (tid, side, tm, point, torso), (pick, put, label) in zip(jobs, results):
            self.last[(tid, side)] = (pick, put, label)
            self.trace.append((round(tm, 2), tid, side, round(pick, 3), round(put, 3), label))
            for kind, s in (("pick", pick), ("put", put)):
                key = (tid, side, kind)
                judged.add(key)
                c = self.cand.get(key)
                thr = p.pick_threshold if kind == "pick" else p.put_threshold
                if s >= thr and (c is None or s > c[0]):
                    self.cand[key] = (s, tm, point, label, torso)
                elif c is not None:              # past the peak: the event
                    del self.cand[key]
                    emit(key, c)
        for key in [k for k in self.cand if k not in judged]:   # the hand went out of sight at its peak
            emit(key, self.cand.pop(key))
        self.recent.extend((e["t"], e["kind"], e["point"], torso_of_ev[id(e)]) for e in events)
        return events

    def _clip(self, fr, idx, pts, torso):
        p = self.p
        h, w = fr[0][1].shape[:2]
        x0, y0 = pts.min(0) - p.margin * torso
        x1, y1 = pts.max(0) + p.margin * torso
        side = min(max(x1 - x0, y1 - y0, p.min_side * torso), h, w)
        if side < 16:
            return None
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        x0 = int(np.clip(cx - side / 2, 0, w - side))
        y0 = int(np.clip(cy - side / 2, 0, h - side))
        s = int(side)
        return [cv2.cvtColor(cv2.resize(fr[i][1][y0:y0 + s, x0:x0 + s], (224, 224), interpolation=cv2.INTER_AREA),
                             cv2.COLOR_BGR2RGB) for i in idx]
