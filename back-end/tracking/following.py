"""
following.py — the item following (tracking/) on the server.

Per camera, one item_tracker.ItemTracker keeps track of what each person
picked up and where it went (tracking/README.md has the models and the numbers
behind them). Here it runs next to the engine, never on the GPU thread: the
engine hands back people in pixels (engine.Session.summarize), and apply()
feeds them to the camera's tracker on a copy of the frame at most WORK_WIDTH
wide (background and colour work, CPU; the hand and item models look at the
full frame). It then adds

    out["items"]: every item picked up, followed (tracking/follow): its way
        while held, and where it ended (put down, carried out of the
        picture), normalized 0-1; ended items stay --item-keep s. The camera
        cuts a clip of each item's way (cameras).

Where each item in hand is, every analysed frame, goes to
<data-dir>/positions/<day>.csv (nvr/positions; unless --no-log-positions).

Across the server's cameras (tracking/identity, unless --no-cross-camera),
"trackId" in out["boxes"] and out["items"] is the person's id on every camera
(None while the ReID model is still looking at a new person), an item's id is
unique across cameras, and an item carried from one camera's picture into
another's is followed there too, under the same id ("from": the camera it came
from).
"""

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from pose import engine

WORK_WIDTH = 640           # the tracker works on frames this wide at most

_tracker = None            # the tracking/item_tracker module, once load() ran
_reid_pool = None          # one thread runs the ReID model for every camera
LOOK_MIN_H = 0.12          # a person's box at least this share of the frame height for a look (ReID) ...
LOOK_MAX_COVER = 0.3       # ... at most this share of it covered by someone else's box ...
LOOK_EDGE = 4              # ... and not cut by the left / right edge (px): half a person looks like someone else
ITEM_LOOK_EVERY_S = 0.3    # how often the colours of an item's box are taken (identity.item_similarity)
CONFIRM_S = 3.0            # an item carried in from another camera must be seen here (Hands23 or its box)
                           # within this long, else it was never there: dropped without a word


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


def preload_hands():
    """Load and warm up the hand model (tracking/hand_model, Hands23) now. Without
    its code, detectron2 or weights it says why and the cameras go on without it."""
    from tracking import hand_model
    m = hand_model.shared(engine.cfg.device)
    if m.ready():
        m.detect(np.zeros((480, 640, 3), np.uint8))


def item_look(img, box):
    """The colours of an item's box: an 18 x 4 hue x saturation histogram
    and an 8-bin value one, each summing to 1 (identity.item_similarity);
    None for a box of too few pixels."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if (x2 - x1) * (y2 - y1) < 64:
        return None
    hsv = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    hs = cv2.calcHist([hsv], [0, 1], None, [18, 4], [0, 180, 0, 256]).ravel()
    v = cv2.calcHist([hsv], [2], None, [8], [0, 256]).ravel()
    return np.concatenate([hs / max(hs.sum(), 1.0), v / max(v.sum(), 1.0)]).astype(np.float32)


def preload_reid():
    """Load and warm up the ReID model (tracking/reid_model, OSNet-AIN) now."""
    from tracking import reid_model
    reid_model.shared(engine.cfg.device, variant=getattr(engine.cfg, "reid_model", reid_model.DEFAULT)).ready()


def enabled():
    return _tracker is not None


def identities_file():
    return os.path.join(engine.cfg.data_dir, "identities.npz")


def load_identities():
    """The people the server knew before its last stop (tracking/identity)."""
    if not across_cameras():
        return
    from tracking import identity
    try:
        n = identity.shared().load(identities_file(), time.time())
        print(f"[identity] {n} people remembered from {identities_file()}")
    except Exception as e:  # noqa: BLE001  a broken file: start afresh, keep it for a look
        print(f"[identity] could not read {identities_file()} ({e}); starting with nobody known")


class DayNumbers:
    """What people read for an item: Món 1, 2, 3... in the order items were
    first picked up today (the id underneath stays the one across cameras and
    days). Every camera asks the same table; kept in <data>/day_numbers.json
    so a restart in the day goes on counting. An item still on its way at
    midnight keeps yesterday's number."""

    CARRY_S = 15 * 60                    # numbers of items asked for this lately survive midnight

    def __init__(self):
        self.lock = threading.Lock()
        self.path = None
        self.day, self.next, self.nos = "", 1, {}     # item id -> [number, last asked (s)]

    def _load(self):
        data_dir = getattr(engine.cfg, "data_dir", None)
        # the server has a data dir; an offline run (tools/run_video) counts in memory only:
        # it must not take today's numbers from the lab
        self.path = os.path.join(data_dir, "day_numbers.json") if data_dir else ""
        if not self.path:
            return
        try:
            with open(self.path, encoding="utf-8") as f:
                d = json.load(f)
            self.day, self.next = d["day"], int(d["next"])
            self.nos = {int(k): [int(v), 0.0] for k, v in d["numbers"].items()}
        except (OSError, ValueError, KeyError):
            pass

    def _save(self):
        if not self.path:
            return
        tmp = f"{self.path}.tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"day": self.day, "next": self.next,
                           "numbers": {str(k): v[0] for k, v in self.nos.items()}}, f)
            os.replace(tmp, self.path)
        except OSError as e:
            print(f"[items] day numbers not saved: {e}")

    def of(self, item_id):
        """The item's number today (given on first ask), or None for no item."""
        if item_id is None:
            return None
        with self.lock:
            if self.path is None:
                self._load()
            now, today = time.time(), time.strftime("%Y-%m-%d")
            if today != self.day:            # midnight: count again, keep what is still on its way
                self.day, self.next = today, 1
                self.nos = {k: v for k, v in self.nos.items() if now - v[1] < self.CARRY_S}
            got = self.nos.get(item_id)
            if got is None:
                got = self.nos[item_id] = [self.next, now]
                self.next += 1
                self._save()
            got[1] = now
            return got[0]


day_numbers = DayNumbers()


def day_no(item_id):
    return day_numbers.of(item_id)


def save_identities():
    if not across_cameras():
        return
    from tracking import identity
    try:
        identity.shared().save(identities_file())
    except Exception as e:  # noqa: BLE001  never let saving stop the cameras
        print(f"[identity] could not save {identities_file()}: {e}")


def across_cameras():
    """Ids across cameras (tracking/identity) on?"""
    return _tracker is not None and getattr(engine.cfg, "cross_camera", True)


def journey_open(item_id, besides=()):
    """Is the item still on its way, in some camera's picture (other than
    `besides`) or out of every picture and about to show up in one?"""
    if not across_cameras():
        return False
    from tracking import identity
    return identity.shared().journey_open(item_id, besides)


def draw_items(img, items):
    """Followed items (out["items"]) drawn on a picture, e.g. a clip frame."""
    return _tracker.follow.draw(img, items) if _tracker is not None else img


def apply(sess, t, img, out, camera=None):
    """The item following for one analysed frame of `sess`; adds out["items"]
    (see the module docstring). camera: {"id", "name"} of a camera the server
    runs (ids across cameras); None for a test stream (ids of its own). Call
    off the event loop: it costs CPU."""
    if sess.following is None:
        sess.following = SessionItems(camera)
    sess.following.step(sess, t, img, out, camera)
    return out


class SessionItems:
    def __init__(self, camera=None):
        cfg = engine.cfg
        self.cam = camera["id"] if camera else None
        self.ids = None                          # identity.Registry, shared by the cameras
        self.reid = None
        if self.cam is not None and getattr(cfg, "cross_camera", True):
            from tracking import identity, reid_model
            self.ids = identity.shared()
            self.ids.p.debug = self.ids.p.debug or getattr(cfg, "debug_identity", False)
            model = reid_model.shared(cfg.device, variant=getattr(cfg, "reid_model", reid_model.DEFAULT))
            self.reid = model if model.ready() else None
        self.looks = {}                          # tid -> look (ReID vector) back from the model
        self.look_job = None                     # the camera's look being computed (one at a time)
        follow = _tracker.follow.Params(keep_s=getattr(cfg, "item_keep", 120.0),
                                        path_keep_s=getattr(cfg, "item_path_keep", 3.0), find_async=True)
        vision = None
        if getattr(cfg, "item_models", True):    # YOLOE + VitTrack (tracking/item_models)
            from tracking import item_models
            vision = item_models.shared(getattr(cfg, "model_dir", item_models.MODEL_DIR), cfg.device)
        hands = None                             # Hands23: the object held in a hand, where it is
        from tracking import hand_model
        model = hand_model.shared(cfg.device)
        if model.ready():
            hands = hand_model.HandsFeed(model)
        self.tracker = _tracker.ItemTracker(follow_params=follow, vision=vision, hands=hands,
                                            item_ids=self.ids.new_item_id if self.ids else None)
        self.item_looks = {}                     # item id -> (t, look): colours of its box here
        self.positions = None                    # nvr/positions.PositionLog (cameras the server runs)
        if self.cam is not None and getattr(cfg, "log_positions", True):
            from nvr import positions
            self.positions = positions.shared(getattr(cfg, "data_dir", "data"))
        self.logged_end = set()                  # items whose end row is written

    def step(self, sess, t, img, out, camera=None):
        h, w = img.shape[:2]
        s = min(1.0, WORK_WIDTH / w)
        small = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
        sh, sw = small.shape[:2]
        k = np.array([s, s, 1.0], np.float32)
        people = [(tid, kp * k, np.asarray(box, np.float64) * s) for tid, kp, box in out["people"]]
        # the models look at the full frame (a crop around the hand of a
        # WORK_WIDTH frame is too few pixels for a bottle); the rest works on `small`
        gids = None
        if self.ids is not None:
            self._look(t, img, out["people"])
            gids = self.ids.update(self.cam, t, {tid: box for tid, _, box in out["people"]}, self.looks)
            self.looks = {}
        events = self.tracker.update(t, small, people, img_full=img)
        if self.ids is not None:
            events = self._across(t, camera["name"] if camera else self.cam, events, gids, small)
        for ev in events:
            if ev["type"] in ("pick", "pick?", "placed", "carried_out", "carried_in"):
                where = f" at ({ev['point'][0] / sw:.2f}, {ev['point'][1] / sh:.2f})" if "point" in ev else ""
                how = (f" from {ev['fromCamera']}" if ev.get("fromCamera")
                       else f" in {ev['inCamera']}" if ev.get("inCamera") else "")
                print(f"[item] {sess.sid}: #{self._gid(ev['trackId'])} item {ev.get('item')} "
                      f"{ev['type']}{how}{where}")
        out["items"] = self.tracker.follow.snapshot(sw, sh)
        # this frame's item events, person ids as on every camera (tools/run_cameras writes them)
        out["events"] = [{"t": ev["t"], "type": ev["type"], "item": ev.get("item"), "no": day_no(ev.get("item")),
                          "person": self._gid(ev["trackId"]), "fromCamera": ev.get("fromCamera"),
                          "x": None if "point" not in ev else round(ev["point"][0] / sw, 4),
                          "y": None if "point" not in ev else round(ev["point"][1] / sh, 4)}
                         for ev in events if ev["type"] in ("pick", "pick?", "placed", "carried_out", "carried_in")]
        if self.positions is not None:
            self._log_positions(t, camera, sw, sh)
        for it in out["items"]:                  # Món 1, 2, 3... today (day_no)
            it["no"] = day_no(it["id"])
        if self.ids is not None:                 # the person's id on every camera
            for it in out["items"]:
                it["trackId"] = self._gid(it["trackId"])
            for b in out["boxes"]:
                b["trackId"] = gids.get(b["trackId"])
        if getattr(engine.cfg, "debug_timing", False):
            # ms per stage of this step, and how busy the picture is
            ms = {**self.tracker.ms, **{f"follow.{k}": v for k, v in self.tracker.follow.ms.items()}}
            ms["people n"] = len(people)
            ms["held n"] = sum(1 for tr in self.tracker.follow.trails if tr.active)
            out["timing"] = ms
        self.tracker.ms.clear()
        self.tracker.follow.ms.clear()

    def _log_positions(self, t, camera, sw, sh):
        """A row per item in hand (and one when its way ends) -> nvr/positions."""
        p = self.tracker.follow.p
        name = camera["name"] if camera else self.cam
        rows = []
        for tr in self.tracker.follow.trails:
            it = tr.item
            if not tr.path or (not tr.active and it.id in self.logged_end):
                continue
            if tr.active:
                self.logged_end.discard(it.id)          # back in the picture: it will end again
                x, y = tr.path[-1][1:]
                if tr.held_recent(t, p.held_s):
                    src = "hands23"
                elif tr.box is not None:
                    src = "box"
                else:
                    src = "hand"
            else:
                x, y = tr.end if tr.end is not None else tr.path[-1][1:]
                src = "box" if tr.box is not None else "hand"
                self.logged_end.add(it.id)
            box = tr.box if tr.box is not None else (tr.held[3] if tr.held is not None and tr.active
                                                     and tr.held_recent(t, p.held_s) else None)
            row = {"time_ms": int(round(t * 1000)), "camera_id": self.cam, "camera": name,
                         "item": it.id, "person": self._gid(tr.person.tid),
                         "x": round(x / sw, 4), "y": round(y / sh, 4),
                         "box_x1": None if box is None else round(box[0] / sw, 4),
                         "box_y1": None if box is None else round(box[1] / sh, 4),
                         "box_x2": None if box is None else round(box[2] / sw, 4),
                         "box_y2": None if box is None else round(box[3] / sh, 4),
                         "source": src, "state": tr.state}
            rows.append(row)
        if len(self.logged_end) > 5000:          # ended trails leave after --item-keep: forget old ids
            self.logged_end &= {tr.item.id for tr in self.tracker.follow.trails}
        self.positions.write(rows)

    # ------------------------------------------------------------ across cameras
    def _gid(self, tid):
        return self.ids.gid(self.cam, tid) if self.ids is not None else tid

    def _look(self, t, img, people):
        """Looks (ReID) of this frame's people the registry wants, on the ReID
        thread; what came back since the last frame goes into self.looks."""
        global _reid_pool
        job = self.look_job
        if job is not None:
            if not job.done():
                return
            self.look_job = None
            try:
                self.looks.update(job.result())
            except Exception as e:  # noqa: BLE001  a failed look is no look
                print(f"[reid] {e}")
        if self.reid is None or not people:
            return
        H, W = img.shape[:2]
        want = self.ids.wants_look(self.cam, t, [tid for tid, _, _ in people])
        boxes = [(tid, np.asarray(box, np.float64)) for tid, _, box in people]
        tids, crops = [], []
        for tid, b in boxes:
            if tid not in want:
                continue
            x1, y1, x2, y2 = b
            loose = want[tid]            # long undecided: a worse look beats none
            if y2 - y1 < LOOK_MIN_H * H * (0.5 if loose else 1) or (
                    not loose and (x1 < LOOK_EDGE or x2 > W - LOOK_EDGE)):
                continue
            area = (x2 - x1) * (y2 - y1)
            cover = max([max(0.0, min(x2, o[2]) - max(x1, o[0])) * max(0.0, min(y2, o[3]) - max(y1, o[1]))
                         for u, o in boxes if u != tid] + [0.0])
            if cover > LOOK_MAX_COVER * area * (2 if loose else 1):
                continue                 # someone in front: the look would be half theirs
            crop = img[max(0, int(y1)):int(y2), max(0, int(x1)):int(x2)]
            if crop.size:
                tids.append(tid)
                crops.append(self.reid.prepare(crop))
        if not crops:
            return
        self.ids.looked(self.cam, t, tids)
        if _reid_pool is None:
            _reid_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="reid")
        reid = self.reid
        self.look_job = _reid_pool.submit(lambda: dict(zip(tids, reid.embed(crops))))

    def _across(self, t, name, events, gids, small):
        """This camera's part in the items' journeys across cameras
        (identity.Registry) -> the events, with what it added."""
        ids, tracker = self.ids, self.tracker
        for old, new in ids.renamed(self.cam).items():      # one item seen by two cameras: one id
            tracker.renumber(old, new)
        for ev in events:
            kind = ev["type"]
            if kind in ("rejoin", "handover"):       # the item tracker: the same person, a new track id
                ids.link(self.cam, ev["trackId"], ev["was"])
            elif kind in ("pick", "pick?"):
                it, _ = tracker._item(ev["item"])  # when the hand took it, not when a model said so
                same = ids.picked(self.cam, name, ev["item"], ev["trackId"], it.t_pick if it is not None else t)
                if same != ev["item"]:               # another camera saw this pick: its id
                    tracker.renumber(ev["item"], same)
            elif kind == "placed" and not ev.get("inCamera"):
                ids.ended(self.cam, ev["item"], "placed", t)
            elif kind == "carried_out":
                ids.ended(self.cam, ev["item"], "gone", t)
        held = [tr for tr in tracker.follow.trails if tr.active]
        for item_id, state, where in ids.ended_elsewhere(self.cam, [tr.item.id for tr in held]):
            events += tracker.finish_elsewhere(t, item_id, state, where)
        for item_id, tid, came_from in ids.carry_ins(self.cam, name, t, gids):
            events += tracker.carry_in(t, tid, item_id, came_from)
        active = [tr for tr in tracker.follow.trails if tr.active]
        seen = {tr.item.id for tr in active if tr.item.via_hands or tr.box is not None or tr.held is not None}
        for tr in active:                            # carried in, never seen here: it was not there
            it = tr.item
            if it.came_from is not None and it.id not in seen and t - it.t_carry > CONFIRM_S:
                tracker.retract(it.id)
                ids.decline(self.cam, it.id, t)
        for tr in active:                            # what each item looks like here
            box = tr.box if tr.box is not None else (tr.held[3] if tr.held is not None and t - tr.held[0] < 0.5
                                                     else None)
            last = self.item_looks.get(tr.item.id)
            if box is None or (last is not None and t - last[0] < ITEM_LOOK_EVERY_S):
                continue
            look = item_look(small, box)
            if look is None:
                continue
            if last is not None and len(last[1]) == len(look):
                look = 0.7 * last[1] + 0.3 * look     # steady: one bad box does not change it
            self.item_looks[tr.item.id] = (t, look)
            ids.item_look(self.cam, tr.item.id, look)
        ids.holding(self.cam, t, {tr.item.id: tr.person.tid for tr in tracker.follow.trails if tr.active}, seen)
        ids.tick(t)
        return events
