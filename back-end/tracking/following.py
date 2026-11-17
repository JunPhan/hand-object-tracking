"""
following.py — the item following (tracking/) on the server.

Per camera, one item_tracker.ItemTracker keeps track of what each person
picked up and where it went (tracking/README.md has the models and the numbers
behind them). Here it runs next to the engine, never on the GPU thread: the
engine hands back people in pixels (engine.Session.summarize), and apply()
feeds them to the camera's tracker on a copy of the frame at most WORK_WIDTH
wide (background and colour work, CPU; the action, hand and item models look
at the full frame). It then adds

    out["items"]: every item picked up, followed (tracking/follow): its way
        while held, and where it ended (put down, carried out of the
        picture), normalized 0-1; ended items stay --item-keep s. The camera
        cuts a clip of each item's way (cameras).
"""

import cv2
import numpy as np

from pose import engine

WORK_WIDTH = 640           # the tracker works on frames this wide at most

_tracker = None            # the tracking/item_tracker module, once load() ran


def load():
    """Import tracking/item_tracker. Raises ImportError with a message meant
    for the person starting the server."""
    global _tracker
    from tracking import item_tracker
    _tracker = item_tracker


def preload_vision():
    """Load and warm up the item models (tracking/item_models) now, at start,
    instead of stalling the first pick of the day by ~1.5 s."""
    from tracking import item_models
    cfg = engine.cfg
    item_models.shared(getattr(cfg, "model_dir", item_models.MODEL_DIR), cfg.device).ready()


def preload_actions():
    """Load and warm up the action model (tracking/action_model, VideoMAE-SSv2) now."""
    from tracking import action_model
    m = action_model.shared(engine.cfg.device)
    if m.ready():
        m.scores([[np.zeros((224, 224, 3), np.uint8)] * 16])


def preload_hands():
    """Load and warm up the hand model (tracking/hand_model, Hands23) now. Without
    its code, detectron2 or weights it says why and the cameras go on without it."""
    from tracking import hand_model
    m = hand_model.shared(engine.cfg.device)
    if m.ready():
        m.detect(np.zeros((480, 640, 3), np.uint8))


def enabled():
    return _tracker is not None


def draw_items(img, items):
    """Followed items (out["items"]) drawn on a picture, e.g. a clip frame."""
    return _tracker.follow.draw(img, items) if _tracker is not None else img


def apply(sess, t, img, out):
    """The item following for one analysed frame of `sess`; adds out["items"]
    (see the module docstring). Call off the event loop: it costs CPU."""
    if sess.following is None:
        sess.following = SessionItems()
    sess.following.step(sess, t, img, out)
    return out


class SessionItems:
    def __init__(self):
        cfg = engine.cfg
        follow = _tracker.follow.Params(keep_s=getattr(cfg, "item_keep", 120.0), find_async=True)
        vision = None
        if getattr(cfg, "item_models", True):    # YOLOE + SAM 2 + VitTrack (tracking/item_models)
            from tracking import item_models
            vision = item_models.shared(getattr(cfg, "model_dir", item_models.MODEL_DIR), cfg.device)
        actions = None                           # VideoMAE-SSv2: when a hand picks up / puts down
        from tracking import action_model
        model = action_model.shared(cfg.device)
        if model.ready():
            actions = action_model.ActionWatch(model, sync=False)   # its own thread: the camera never waits
        hands = None                             # Hands23: the object held in a hand, where it is
        from tracking import hand_model
        model = hand_model.shared(cfg.device)
        if model.ready():
            hands = hand_model.HandsFeed(model)
        self.tracker = _tracker.ItemTracker(follow_params=follow, vision=vision, actions=actions, hands=hands)

    def step(self, sess, t, img, out):
        h, w = img.shape[:2]
        s = min(1.0, WORK_WIDTH / w)
        small = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
        sh, sw = small.shape[:2]
        k = np.array([s, s, 1.0], np.float32)
        people = [(tid, kp * k, np.asarray(box, np.float64) * s) for tid, kp, box in out["people"]]
        # the models look at the full frame (a crop around the hand of a
        # WORK_WIDTH frame is too few pixels for a bottle); the rest works on `small`
        events = self.tracker.update(t, small, people, img_full=img)
        for ev in events:
            if ev["type"] in ("pick", "pick?", "placed", "carried_out"):
                where = f" at ({ev['point'][0] / sw:.2f}, {ev['point'][1] / sh:.2f})" if "point" in ev else ""
                print(f"[item] {sess.sid}: #{ev['trackId']} item {ev.get('item')} {ev['type']}{where}")
        out["items"] = self.tracker.follow.snapshot(sw, sh)
        if getattr(engine.cfg, "debug_timing", False):
            # ms per stage of this step, and how busy the picture is
            ms = {**self.tracker.ms, **{f"follow.{k}": v for k, v in self.tracker.follow.ms.items()}}
            ms["people n"] = len(people)
            ms["held n"] = sum(1 for tr in self.tracker.follow.trails if tr.active)
            out["timing"] = ms
        self.tracker.ms.clear()
        self.tracker.follow.ms.clear()
