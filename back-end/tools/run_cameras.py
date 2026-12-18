"""
run_cameras.py — the server's cameras, offline: several recordings of the same
moments (one per camera) through the server's own code (engine, following,
identity, clips and the ClipJoiner), to check the ids across cameras and the
journey clips before trusting them live.

    python tools/record_camera.py "Camera 1" "Camera 2" --seconds 180
    python tools/run_cameras.py data/recordings/<id1>_<time>.mp4 data/recordings/<id2>_<time>.mp4

The recordings are put on one clock by the start time record_camera.py saved
next to each (<video>.json), else by the time in the file name
(<id>_YYYYmmdd_HHMMSS), else they all start together; --offset shifts them
by hand (seconds, one per video). --split VIDEO cuts one video into two
overlapping views instead (left and right --split-share of the picture): a
quick check, though one person seen from one place is not two cameras.

Prints who each camera sees ("#id" the same on every camera, "#?" while being
decided, with --debug-identity every decision and how close the looks were),
the item events, and the clips. The clips go to tools/out/cameras_<time>/
(clips.json, clips/...; real people: tools/out/ is git-ignored), with
events.csv: every item event (seconds from the start, camera, type, item,
person), ids as they ended up after every merge, for tools/score.py to
compare with what really happened. --video OUT.mp4 also writes the cameras
side by side, each person's box and id drawn (one colour per id, the same
in every camera: one person, one colour; grey: no id), and the items.
Server options go after "--", e.g. -- --no-item-models.
"""

import argparse
import asyncio
import csv
import json
import os
import re
import sys
import time
from collections import deque

import av
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BACK_END = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, BACK_END)
import server  # noqa: E402
from nvr import cameras as cams  # noqa: E402
from nvr.store import ClipStore  # noqa: E402
from pose import engine  # noqa: E402
from tracking import following, identity  # noqa: E402


class Hub:
    """What a CameraWorker needs of the server's Hub: the clip store and the joiner."""

    def __init__(self, out_dir):
        self.clips = ClipStore(out_dir)
        self.workers = {}
        self.joiner = cams.ClipJoiner(self)

    def publish_status(self, *a):
        pass

    def on_item_events(self, *a):
        pass

    def clip_saved(self, clip):
        print(f"[clip] {clip['durationMs'] / 1000:.1f}s "
              + (" → ".join(p["cameraName"] for p in clip["parts"]) if clip.get("parts") else clip["cameraName"])
              + f": {clip['description']}", flush=True)


def worker(hub, cid, name):
    """A CameraWorker without its camera reader and loop: run() is below."""
    w = object.__new__(cams.CameraWorker)
    w.hub, w.camera, w.id = hub, {"id": cid, "name": name, "url": ""}, cid
    w.session = engine.Session(f"cam-{cid}")
    w.ring, w.clip, w.last_clip_end, w.finishing = deque(), None, 0.0, set()
    w.status = {"state": "live", "error": None, "fps": 0.0, "width": None, "height": None,
                "recording": False, "lastFrameAt": None}
    hub.workers[cid] = w
    return w


class Video:
    """One camera's recording, read on the shared clock."""

    def __init__(self, path, start, crop=None):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise SystemExit(f"cannot open {path}")
        self.start, self.crop = start, crop
        self.frame, self.t, self.done = None, None, False

    def at(self, t):
        """The newest frame at clock time t (None before the video starts or after it ends)."""
        while not self.done and (self.t is None or self.t < t):
            ok, frame = self.cap.read()
            if not ok:
                self.done, self.frame = True, None
                break
            self.t = self.start + self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            self.frame = frame
        if self.frame is None or self.t is None or self.t > t + 0.5:
            return None
        if self.crop is not None:
            w = self.frame.shape[1]
            return self.frame[:, int(w * self.crop[0]):int(w * self.crop[1])]
        return self.frame


PANEL_W, PANEL_H = 960, 540


def id_colour(gid):
    """One colour per person id, the same in every camera (BGR)."""
    hue = (gid * 47) % 180
    return tuple(int(c) for c in cv2.cvtColor(np.uint8([[[hue, 200, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])


FONT = "C:/Windows/Fonts/arialbd.ttf"
AMBER, ALARM = (255, 176, 32), (255, 90, 77)          # front-end tokens amber, alarm (RGB)
_font = None


def monitor_labels(img, items):
    """--monitor-labels: the Live Monitor's line by each item in hand, Vietnamese
    included ("item 672 · #3992 · đen · from Camera 2", its colour swatch), and
    "item 672 came in here" / "item 672 taken" by where it came from."""
    from PIL import Image, ImageDraw, ImageFont
    global _font
    if _font is None:
        _font = ImageFont.truetype(FONT, 15)
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)

    def tag(x, y, text, bg, swatch=None):
        right = x + 4 + d.textlength(text, font=_font) + (18 if swatch else 4)
        if right > PANEL_W:                      # kept inside the picture, like the Monitor's
            x, right = x - (right - PANEL_W), PANEL_W
        x = max(0, x)
        d.rectangle((x, y, right, y + 20), fill=bg)
        d.text((x + 4, y + 2), text, font=_font, fill=(0, 0, 0))
        if swatch:
            d.rectangle((right - 14, y + 5, right - 4, y + 15), fill=swatch, outline=(0, 0, 0))

    for it in items:
        if it["state"] != "held" or not it.get("moved", True) or not it["path"]:
            continue
        name = f"item {it.get('no') or it['id']}"
        who = f"#{it['trackId']}" if it.get("trackId") is not None else "#…"
        looks = " ".join(x for x in (it.get("name"), it.get("colour")) if x)
        line = f"{name} · {who}" + (f" · {looks}" if looks else "") + (f" · from {it['from']}" if it.get("from") else "") \
            + ("" if it.get("certain", True) else " · unsure")
        if it.get("box"):
            x, y = it["box"][0] * PANEL_W, it["box"][1] * PANEL_H
        else:
            x, y = it["path"][-1][0] * PANEL_W - 12, it["path"][-1][1] * PANEL_H - 12
        tag(int(x), max(0, int(y) - 22), line, AMBER, it.get("swatch"))
        sx, sy = it["path"][0][0] * PANEL_W, it["path"][0][1] * PANEL_H
        tag(int(sx) + 10, int(sy) - 10, f"{name} came in here" if it.get("from") else f"{name} taken", ALARM)
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def draw_panel(frame, out, name, t, labels=False):
    """A camera's frame for --video: its items (as clips draw them), each person's
    box and id (one colour per id across cameras; grey: no id yet, or none).
    labels: the Live Monitor's line by each item in hand (monitor_labels)."""
    img = cv2.resize(frame, (PANEL_W, PANEL_H), interpolation=cv2.INTER_AREA)
    if out.get("items"):
        img = following.draw_items(img, out["items"], held_labels=not labels)
    for b in out.get("boxes") or ():
        p1 = (int(b["x1"] * PANEL_W), int(b["y1"] * PANEL_H))
        p2 = (int(b["x2"] * PANEL_W), int(b["y2"] * PANEL_H))
        gid = b["trackId"]
        col = (150, 150, 150) if gid is None else id_colour(gid)
        cv2.rectangle(img, p1, p2, col, 3 if gid is not None else 1)
        label = f"#{gid}" if gid is not None else "no id"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(img, (p1[0], max(0, p1[1] - th - 10)), (p1[0] + tw + 8, max(th + 10, p1[1])), col, -1)
        cv2.putText(img, label, (p1[0] + 4, max(th + 4, p1[1] - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 0, 0), 2, cv2.LINE_AA)
    if labels and out.get("items"):
        img = monitor_labels(img, out["items"])     # over the people's boxes, as on the Monitor
    cv2.rectangle(img, (0, 0), (PANEL_W, 34), (0, 0, 0), -1)
    cv2.putText(img, f"{name}   {t:6.1f}s", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return img


class SideBySide:
    """--video: every camera's latest drawn frame side by side, one picture per step, H.264."""

    def __init__(self, path, n, fps):
        self.container = av.open(path, mode="w")
        self.stream = self.container.add_stream("libx264", rate=round(fps))
        self.stream.width, self.stream.height, self.stream.pix_fmt = PANEL_W * n, PANEL_H, "yuv420p"
        self.stream.options = {"crf": "26", "preset": "veryfast"}
        self.panels = [np.zeros((PANEL_H, PANEL_W, 3), np.uint8) for _ in range(n)]

    def write(self):
        frame = av.VideoFrame.from_ndarray(np.hstack(self.panels), format="bgr24")
        for packet in self.stream.encode(frame):
            self.container.mux(packet)

    def close(self):
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()


def start_of(path):
    """When a recording started (epoch s): its .json from record_camera.py, else its file name."""
    side = os.path.splitext(path)[0] + ".json"
    if os.path.isfile(side):
        with open(side, encoding="utf-8") as f:
            return float(json.load(f)["startedAt"])
    m = re.search(r"(\d{8}_\d{6})", os.path.basename(path))
    if m:
        return time.mktime(time.strptime(m.group(1), "%Y%m%d_%H%M%S"))
    return None


async def run(a, videos, names):
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(a.out, f"cameras_{stamp}")
    hub = Hub(out_dir)
    workers = [worker(hub, f"cam{k + 1}", name) for k, name in enumerate(names)]
    t0 = min(v.start for v in videos) + a.skip
    t_end = t0 + a.seconds if a.seconds else None
    step, t, seen = 1.0 / engine.cfg.camera_fps, t0, {}
    events = []
    video = SideBySide(a.video, len(workers), engine.cfg.camera_fps) if a.video else None
    while not all(v.done for v in videos) and (t_end is None or t < t_end):
        for k, (w, v) in enumerate(zip(workers, videos)):
            frame = v.at(t)
            if frame is None:
                continue
            out = await asyncio.wrap_future(engine.engine.submit(w.session, t, frame))
            if out is None:
                continue
            if following.enabled():
                await asyncio.to_thread(following.apply, w.session, t, frame, out, w.camera)
            if video is not None:
                video.panels[k] = draw_panel(frame, out, w.camera["name"], t - t0, a.monitor_labels)
            jpeg = cams.display_jpeg(frame)
            w._feed(t, jpeg, out.get("items") or [])      # offline: every frame is analysed
            w._track_clip(t, out.get("items") or [])
            events += [{**ev, "camera": w.camera["name"]} for ev in out.get("eval_events", out.get("events")) or ()]
            who = sorted(f"#{b['trackId']}" if b["trackId"] is not None else "#?" for b in out["boxes"])
            if seen.get(w.id) != who:
                seen[w.id] = who
                print(f"{t - t0:7.1f}s {w.camera['name']}: {' '.join(who) or '-'}", flush=True)
        if video is not None:
            video.write()
        await asyncio.sleep(0)            # the joiner's tick
        t += step
    if video is not None:
        video.close()
        print(f"video: {a.video}")
    for w in workers:
        if w.clip:
            w._finish_clip()
    await hub.joiner.flush()
    ids = identity.shared()
    os.makedirs(out_dir, exist_ok=True)          # no clip made (a short or quiet video): not there yet
    with open(os.path.join(out_dir, "events.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "camera", "type", "item", "person", "x", "y", "info"])
        for ev in events:
            person = ids.final_person(ev["person"]) if ev["person"] is not None else None
            w.writerow([round(ev["t"] - t0, 2), ev["camera"], ev["type"], ids.final_item(ev["item"]),
                        "" if person is None else person, "" if ev["x"] is None else ev["x"],
                        "" if ev["y"] is None else ev["y"], ev.get("info") or ""])
    print(f"clips and events.csv: {out_dir}")


def main():
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("videos", nargs="*", help="one recording per camera")
    ap.add_argument("--split", help="one video cut into two overlapping views instead")
    ap.add_argument("--split-share", type=float, default=0.65, help="share of the width each view gets")
    ap.add_argument("--offset", type=float, nargs="*", help="seconds added to each video's start")
    ap.add_argument("--names", nargs="*", help="camera names (default Cam 1, Cam 2, ...)")
    ap.add_argument("--skip", type=float, default=0, help="start this many seconds into the shared clock")
    ap.add_argument("--seconds", type=float, default=None, help="stop after this many seconds")
    ap.add_argument("--debug-identity", action="store_true", help="print every id decision")
    ap.add_argument("--video", help="also write the cameras side by side to this .mp4: each person's box "
                                    "and id (one colour per id, the same in every camera), the items")
    ap.add_argument("--monitor-labels", action="store_true",
                    help="--video: the Live Monitor's line by each item in hand "
                         "(\"item 672 · #3992 · đen · from Camera 2\") instead of the clips' short one")
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    a = ap.parse_args(argv)
    if a.split:
        s = a.split_share
        videos = [Video(a.split, 0.0, (0.0, s)), Video(a.split, 0.0, (1 - s, 1.0))]
    elif a.videos:
        starts = [start_of(p) for p in a.videos]
        if any(s is None for s in starts):
            print("a recording has no start time: all start together (use --offset)")
            starts = [0.0] * len(a.videos)
        videos = [Video(p, s) for p, s in zip(a.videos, starts)]
    else:
        ap.error("give the recordings, or --split VIDEO")
    for v, off in zip(videos, a.offset or []):
        v.start += off
    names = a.names or [f"Cam {k + 1}" for k in range(len(videos))]
    for v, name in zip(videos, names):
        print(f"{name}: starts at +{v.start - min(x.start for x in videos):.1f}s")

    cfg = server.parse_args(extra)
    cfg.data_dir = a.out
    server.load_models(cfg)
    if a.debug_identity:
        identity.shared().p.debug = True
    asyncio.run(run(a, videos, names))


if __name__ == "__main__":
    main()
