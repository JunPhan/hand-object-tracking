"""
cart_video.py — run the cart tracker on a video file, offline.

Same loop as the server for one camera (YOLOv8-pose + ByteTrack at --fps)
with the item following on top, the models run inline so a video gives the
same result every run.

    python cart_video.py VIDEO --actions --anywhere                 (as the server runs)
    python cart_video.py VIDEO --zones zones.json --out out --start 10 --end 60

Writes out/<video>.cart.mp4 (annotated) and out/<video>.events.jsonl, and
prints the events and a summary per person.
"""

import argparse
import json
import os
import sys
from collections import deque

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
BACK_END = os.path.abspath(os.path.join(HERE, ".."))   # back-end/: the server, model/, data/
sys.path.append(BACK_END)
import sf_engine  # noqa: E402

import cart  # noqa: E402
import cart_follow  # noqa: E402

STATUS_COLOR = {"taken": (0, 200, 255), "carried": (0, 220, 0), "missing": (0, 0, 255),
                "returned": (200, 200, 200), "paid": (255, 160, 0), "placed": (230, 230, 230)}


def engine_args(a):
    return argparse.Namespace(device=a.device, conf=a.conf,
                              yolo_weights=os.path.join(BACK_END, "model", "yolov8n-pose.pt"),
                              quantize=16 if a.device.startswith("cuda") else None)


def load_zones(path, video):
    if not path or not os.path.exists(path):
        return [], []
    with open(path, encoding="utf-8") as f:
        z = json.load(f).get(os.path.basename(video), {})
    return sf_engine.parse_zones(z.get("shelf")), sf_engine.parse_zones(z.get("checkout"))


class Stabilizer:
    """Warps every frame onto the first one, for a camera that moves (handheld,
    a mount that sways). The shelf comparison needs a still picture: without
    this, a drift of a few pixels changes every shelf pixel. ORB features +
    a RANSAC homography; people are moving, the shelves are the stable part."""

    def __init__(self, width=640, min_inliers=40):
        self.orb = cv2.ORB_create(3000)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.width, self.min_inliers = width, min_inliers
        self.ref = None
        self.H = np.eye(3)
        self.blind = None
        self.lost = 0           # frames in a row that could not be aligned

    def _feat(self, img):
        s = self.width / img.shape[1]
        g = cv2.cvtColor(cv2.resize(img, None, fx=s, fy=s), cv2.COLOR_BGR2GRAY)
        kp, des = self.orb.detectAndCompute(g, None)
        return np.float32([k.pt for k in kp]) / s if kp else np.zeros((0, 2), np.float32), des

    def __call__(self, img):
        """-> (frame warped onto the reference, aligned ok)."""
        pts, des = self._feat(img)
        if self.ref is None:
            self.ref = (pts, des)
            return img, True
        ok = False
        if des is not None and self.ref[1] is not None and len(des) > 10:
            m = self.bf.match(des, self.ref[1])
            if len(m) >= self.min_inliers:
                src = pts[[x.queryIdx for x in m]]
                dst = self.ref[0][[x.trainIdx for x in m]]
                H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
                if H is not None and inl.sum() >= self.min_inliers:
                    self.H, ok = H, True
        self.lost = 0 if ok else self.lost + 1
        h, w = img.shape[:2]
        out = cv2.warpPerspective(img, self.H, (w, h))
        # what the camera does not see now: the black border of the warp, a bit grown
        seen = cv2.warpPerspective(np.full((h, w), 255, np.uint8), self.H, (w, h))
        self.blind = cv2.dilate(255 - seen, np.ones((9, 9), np.uint8))
        return out, ok


class Runner:
    """One camera's loop, frame by frame: pose + ByteTrack, then the item following."""

    def __init__(self, a, shelf, checkout):
        if sf_engine.cfg is None:
            sf_engine.cfg = engine_args(a)
            sf_engine.models = sf_engine.Models(sf_engine.cfg)
        self.models = sf_engine.models
        self.a, self.shelf, self.checkout = a, shelf, checkout
        self.bt = self.models.new_tracker()
        vision = None
        if getattr(a, "item_models", True):      # YOLOE + SAM 2 + VitTrack see the item itself
            import cart_vision
            vision = cart_vision.shared(device=sf_engine.cfg.device)
        actions = None
        if getattr(a, "actions", False):         # VideoMAE-SSv2 says when a hand picks / puts down
            import cart_action
            actions = cart_action.ActionWatch(cart_action.shared(sf_engine.cfg.device))
        hands = None
        if actions is not None:                  # Hands23 (cart_hands), inline: the same result every run
            import cart_hands
            model = cart_hands.shared(sf_engine.cfg.device)
            if model.ready():
                hands = cart_hands.HandsFeed(model, sync=True)
        self.carts = cart.CartTracker(vision=vision, anywhere=getattr(a, "anywhere", False),
                                      actions=actions, hands=hands)
        self.n = 0
        self.shelf_px = self.checkout_px = None
        self.stab = Stabilizer() if getattr(a, "stabilize", False) else None

    def step(self, t, img):
        """-> (people [(tid, kp17, box)], events of this frame). With --stabilize
        the frame is first warped onto the first frame; the caller should show
        self.frame (the warped one), where the zones and keypoints live."""
        if self.stab is not None:
            img, _ = self.stab(img)
            self.carts.blind = self.stab.blind
        self.frame = img
        H, W = img.shape[:2]
        if self.shelf_px is None:
            self.shelf_px = [z * np.array([W, H], np.float32) for z in self.shelf]
            self.checkout_px = [z * np.array([W, H], np.float32) for z in self.checkout]
        self.n += 1
        res = self.models.detect([img])[0]
        tracks = self.bt.update(res.boxes.cpu().numpy(), img)
        people = []
        if len(tracks) and res.keypoints is not None:
            sel = tracks[:, -1].astype(int)
            kxy = res.keypoints.xy.cpu().numpy()[sel]
            kc = res.keypoints.conf.cpu().numpy()[sel] if res.keypoints.conf is not None else np.ones(kxy.shape[:2])
            for i, row in enumerate(tracks):
                people.append((int(row[4]), np.concatenate([kxy[i], kc[i][:, None]], -1), row[:4].astype(float)))

        events = self.carts.update(t, img, people, self.shelf_px, self.checkout_px)
        return people, events

    def finish(self, t):
        """People still in frame at the end -> their 'end' events."""
        out = []
        for p in list(self.carts.people.values()):
            ev = self.carts._event(t, "end", p, **self.carts.summary(p))
            self.carts.events.append(ev)
            out.append(ev)
        return out


def draw(img, people, tracker, shelf_px, checkout_px, recent, scale):
    vis = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR) if scale != 1 else img.copy()
    S = lambda p: (int(p[0] * scale), int(p[1] * scale))  # noqa: E731
    over = vis.copy()
    for z in shelf_px:
        cv2.fillPoly(over, [np.int32(z * scale)], (0, 120, 0))
    for z in checkout_px:
        cv2.fillPoly(over, [np.int32(z * scale)], (120, 60, 0))
    vis = cv2.addWeighted(over, 0.25, vis, 0.75, 0)
    h, w = img.shape[:2]
    cart_follow.draw(vis, tracker.follow.snapshot(w, h))   # items on the move and where they ended
    for tid, kp, box in people:
        p = tracker.people.get(tid)
        color = (0, 220, 255) if p is not None and p.open_items() else (220, 220, 220)
        cv2.rectangle(vis, S(box[:2]), S(box[2:]), color, 2)
        for i in (9, 10):
            if kp[i, 2] > 0.3:
                cv2.circle(vis, S(kp[i]), 4, (255, 0, 255), -1)
        if p is None:
            continue
        tags = " ".join(f"{i.id}:{i.status[:4]}" for i in p.items)
        label = f"#{tid}" + (f" [{tags}]" if tags else "")
        cv2.putText(vis, label, (S(box[:2])[0], max(12, S(box[:2])[1] - 4)), 0, 0.45, (0, 0, 0), 3)
        cv2.putText(vis, label, (S(box[:2])[0], max(12, S(box[:2])[1] - 4)), 0, 0.45, color, 1)
        for it in p.items:
            cv2.circle(vis, S(it.point), 7, STATUS_COLOR.get(it.status, (255, 255, 255)), 2)
            cv2.putText(vis, str(it.id), S((it.point[0] + 5, it.point[1] - 5)), 0, 0.4, (255, 255, 255), 1)
    y = vis.shape[0] - 8
    for ev in reversed(recent):
        txt = f"{ev['t']:6.1f}s #{ev['trackId']} {ev['type']}" + (f" item{ev['item']}" if "item" in ev else "")
        cv2.putText(vis, txt, (6, y), 0, 0.45, (0, 0, 0), 3)
        cv2.putText(vis, txt, (6, y), 0, 0.45, (255, 255, 255), 1)
        y -= 16
    return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--zones", default=os.path.join(HERE, "zones.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    ap.add_argument("--fps", type=float, default=15)
    ap.add_argument("--start", type=float, default=0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-item-models", dest="item_models", action="store_false",
                    help="follow items by the hand only (no YOLOE / SAM 2 / VitTrack)")
    ap.add_argument("--actions", action="store_true",
                    help="the action model (VideoMAE-SSv2, cart_action) and the hand model (Hands23, "
                         "cart_hands) say when a hand picks something up or puts it down, instead of the "
                         "reach + surface-change rules (as the server runs by default)")
    ap.add_argument("--anywhere", action="store_true",
                    help="items lie anywhere (no shelf zones needed), as the server's --surfaces anywhere")
    ap.add_argument("--stabilize", action="store_true",
                    help="camera moves (handheld): align every frame to the first; zones are in the first frame")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--quiet", action="store_true", help="print only the summary")
    a = ap.parse_args()

    shelf, checkout = load_zones(a.zones, a.video)
    if not shelf and not a.anywhere:
        print(f"no shelf zones for {os.path.basename(a.video)} in {a.zones}: nothing can be picked")

    cap = cv2.VideoCapture(a.video)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25
    W, H = int(cap.get(3)), int(cap.get(4))
    step = max(1, round(src_fps / a.fps))
    scale = 2 if W < 500 else 1
    shelf_px = [z * np.array([W, H], np.float32) for z in shelf]
    checkout_px = [z * np.array([W, H], np.float32) for z in checkout]

    os.makedirs(a.out, exist_ok=True)
    base = os.path.splitext(os.path.basename(a.video))[0]
    writer = None
    if not a.no_video:
        writer = cv2.VideoWriter(os.path.join(a.out, base + ".cart.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                 src_fps / step, (W * scale, H * scale))
    log = open(os.path.join(a.out, base + ".events.jsonl"), "w", encoding="utf-8")

    run = Runner(a, shelf, checkout)
    carts = run.carts
    recent = deque(maxlen=6)
    if a.start:
        cap.set(cv2.CAP_PROP_POS_MSEC, a.start * 1000)
    idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
    n = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        idx += 1
        t = idx / src_fps
        if a.end is not None and t > a.end:
            break
        if idx % step:
            continue
        n += 1
        people, events = run.step(t, img)
        for ev in events:
            log.write(json.dumps(ev) + "\n")
            recent.append(ev)
            if not a.quiet:
                print(json.dumps(ev))
        if writer is not None:
            writer.write(draw(run.frame, people, carts, shelf_px, checkout_px, list(recent), scale))

    for ev in run.finish(idx / src_fps):             # still in frame at the end
        log.write(json.dumps(ev) + "\n")
    log.close()
    if carts.actions is not None:                    # every judgement of the action model, for tuning
        with open(os.path.join(a.out, base + ".actions.jsonl"), "w", encoding="utf-8") as f:
            for row in carts.actions.trace:
                f.write(json.dumps(row) + "\n")
    if writer is not None:
        writer.release()

    print(f"\n== {base}: {n} frames at {src_fps / step:.1f} fps")
    finals = [e for e in carts.events if e["type"] in ("left", "end")]
    for e in finals:
        if e["items"]:
            print(f"  #{e['trackId']:<4} items: "
                  + ", ".join(f"{i['id']}={i['status']}{'' if i['certain'] else '?'}"
                              f"{'+' + '+'.join(i['evidence']) if i['evidence'] else ''}" for i in e["items"]))


if __name__ == "__main__":
    main()
