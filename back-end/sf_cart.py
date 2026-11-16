"""
sf_cart.py — the item following (shopcart/) on the server.

Per camera, one cart.CartTracker keeps track of what each person picked up
and where it went (shopcart/README.md has the rules and the numbers behind
them). Here it runs next to the engine, never on the GPU thread: the engine
hands back people in pixels (sf_engine.Session.summarize), and apply() feeds
them to the camera's tracker on a copy of the frame at most WORK_WIDTH wide
(colour and surface comparisons, CPU; the item and hand models look at the
full frame). It then adds

    out["items"]: every item picked up, followed (shopcart/cart_follow): its
        way in the hand that holds it, and where it ended (put down, put back,
        paid, carried out of the picture), normalized 0-1; ended items stay
        --item-keep s. The camera cuts a clip of each item's way (sf_cameras).

Checkout zones (Session.checkout) mark items as paid.
"""

import os
import sys

import cv2
import numpy as np

import sf_engine

WORK_WIDTH = 640           # the cart works on frames this wide at most

_cart = None               # the shopcart cart module, once load() ran


def load(cart_dir):
    """Import the shopcart cart module from cart_dir. Raises ImportError with a
    message meant for the person starting the server."""
    global _cart
    cart_dir = os.path.abspath(cart_dir)
    if not os.path.isfile(os.path.join(cart_dir, "cart.py")):
        raise ImportError(f"no cart.py in {cart_dir} (point --cart-dir at the shopcart folder)")
    if cart_dir not in sys.path:
        sys.path.append(cart_dir)
    import cart
    _cart = cart
    return cart_dir


def preload_vision():
    """Load and warm up the item models (shopcart/cart_vision) now, at start,
    instead of stalling the first pick of the day by ~1.5 s."""
    import cart_vision
    cfg = sf_engine.cfg
    cart_vision.shared(getattr(cfg, "model_dir", cart_vision.MODEL_DIR), cfg.device).ready()


def preload_actions():
    """Load and warm up the action model (shopcart/cart_action, VideoMAE-SSv2) now."""
    import cart_action
    m = cart_action.shared(sf_engine.cfg.device)
    if m.ready():
        m.scores([[np.zeros((224, 224, 3), np.uint8)] * 16])


def preload_hands():
    """Load and warm up the hand model (shopcart/cart_hands, Hands23) now. Without
    its code, detectron2 or weights it says why and the cameras go on without it."""
    import cart_hands
    m = cart_hands.shared(sf_engine.cfg.device)
    if m.ready():
        m.detect(np.zeros((480, 640, 3), np.uint8))


def enabled():
    return _cart is not None


def draw_items(img, items):
    """Followed items (out["items"]) drawn on a picture, e.g. a clip frame."""
    return _cart.cart_follow.draw(img, items) if _cart is not None else img


def apply(sess, t, img, out):
    """The cart for one analysed frame of `sess`; adds out["items"] (see the
    module docstring). Call off the event loop: it costs CPU."""
    if sess.cart is None:
        sess.cart = SessionCart()
    sess.cart.step(sess, t, img, out)
    return out


class SessionCart:
    def __init__(self):
        cfg = sf_engine.cfg
        follow = _cart.cart_follow.Params(keep_s=getattr(cfg, "item_keep", 120.0))
        vision = None
        if getattr(cfg, "item_models", True):    # YOLOE + SAM 2 + VitTrack (shopcart/cart_vision)
            import cart_vision
            vision = cart_vision.shared(getattr(cfg, "model_dir", cart_vision.MODEL_DIR), cfg.device)
        self.anywhere = getattr(cfg, "surfaces", "zones") == "anywhere"
        actions = None
        if getattr(cfg, "actions", False):       # VideoMAE-SSv2: when a hand picks up / puts down
            import cart_action
            model = cart_action.shared(cfg.device)
            if model.ready():
                actions = cart_action.ActionWatch(model, sync=False)   # its own thread: the camera never waits
        hands = None
        if actions is not None:                  # Hands23: the object held in a hand, where it is
            import cart_hands
            model = cart_hands.shared(cfg.device)
            if model.ready():
                hands = cart_hands.HandsFeed(model)
        self.tracker = _cart.CartTracker(follow_params=follow, vision=vision, anywhere=self.anywhere,
                                         actions=actions, hands=hands)
        self._key, self._px = None, ([], [])

    def _log_reaches(self, sess, t):
        """--debug-reach: a wrist in a shelf zone, and whether (and why not) it
        counts as a reach; one line per person and hand when that changes, or
        every 2 s while it lasts."""
        last = self.__dict__.setdefault("_reach_last", {})
        for tid, side, what in self.tracker.reach_log:
            key, verdict = (tid, side), what.split(":")[0].split(" ")[0]
            prev = last.get(key)
            if prev is None or prev[1] != verdict or t - prev[0] >= 2.0:
                last[key] = (t, verdict)
                print(f"[reach] {sess.sid}: #{tid} {side} wrist in shelf zone: {what}")

    def _zones_px(self, sess, w, h):
        shelf, checkout = sess.zones, sess.checkout     # read once: they may be swapped meanwhile
        key = (id(shelf), id(checkout), w, h)
        if self._key != key:
            scale = np.array([w, h], np.float32)
            self._key = key
            self._px = ([z * scale for z in shelf], [z * scale for z in checkout])
        return self._px

    def step(self, sess, t, img, out):
        h, w = img.shape[:2]
        s = min(1.0, WORK_WIDTH / w)
        small = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
        sh, sw = small.shape[:2]
        k = np.array([s, s, 1.0], np.float32)
        people = [(tid, kp * k, np.asarray(box, np.float64) * s) for tid, kp, box in out["people"]]
        shelf_px, checkout_px = self._zones_px(sess, sw, sh)
        # the item models look at the full frame (a crop around the hand of a
        # WORK_WIDTH frame is too few pixels for a bottle); the rest works on `small`
        events = self.tracker.update(t, small, people, shelf_px, checkout_px, img_full=img)
        if getattr(sf_engine.cfg, "debug_reach", False):
            self._log_reaches(sess, t)
        for ev in events:
            if ev["type"] in ("pick", "pick?", "touch", "placed", "returned", "carried_out", "hands_empty"):
                where = f" at ({ev['point'][0] / sw:.2f}, {ev['point'][1] / sh:.2f})" if "point" in ev else ""
                # what the surface watch saw (changed share of the spot, biggest changed patch
                # in torso lengths²): the numbers to tune cart_shelf by when a take is missed
                shelf = (f" shelf changed {ev['changed']:.3f} blob {ev['blob']:.4f}"
                         if ev["type"] in ("pick", "pick?", "touch") and "blob" in ev else "")
                print(f"[item] {sess.sid}: #{ev['trackId']} item {ev.get('item')} {ev['type']}{where}{shelf}")
        out["items"] = self.tracker.follow.snapshot(sw, sh, skip_provisional=self.anywhere)
