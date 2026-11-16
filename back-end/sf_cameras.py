"""
sf_cameras.py — cameras the server watches by itself, around the clock.

Each enabled camera gets a CameraWorker:
    StreamSource thread   reads RTSP/HTTP (or a USB webcam on this machine),
                          keeping only the newest frame, reconnecting on drops
    run()                 caps the rate (--camera-fps), hands frames to the
                          shared GPU engine (sf_engine), fans the picture and
                          its people out to whoever watches, keeps ~10 s of
                          JPEG in a ring buffer
    cart                  the item following (sf_cart) on each analysed
                          frame, off the event loop
    clips                 an item's way (sf_cart's followed items): from a
                          moment before it was picked up until a moment after
                          it was put down (put back, paid, carried out), the
                          path drawn on the video; items moved meanwhile join
                          the clip. At most --clip-max-seconds. A sensor clip
                          is --clip-seconds long. Clips never repeat footage.
                          Written as H.264 MP4.
"""

import asyncio
import os
import re
import threading
import time
from collections import defaultdict, deque

import av
import cv2
import numpy as np

import sf_cart
import sf_engine
from sf_store import USB_PATTERN, public_clip, redact

DISPLAY_MAX_WIDTH = 960          # frames sent for display and kept for clips; the models use the original
DISPLAY_JPEG_QUALITY = 80
STATUS_FPS_EVERY_S = 2.0         # how often an fps-only status change goes out
STALL_SECONDS = 4.0              # no frame this long while live -> "reconnecting"
SENSOR_PREROLL_S = 3.0           # a sensor clip starts this long before the trigger
RING_KEEP_S = 10.0               # pre-roll on hand: sensor clips, and an item clip reaching back to the pick
QUIET_S = 4.0                    # a clip ends once nothing has happened in it for this long ...
CLIP_TAIL_S = 1.0                # ... and keeps this much after the last thing that did
ITEM_PREROLL_S = 1.0             # an item clip starts this long before the item was picked up
ITEM_TAIL_S = 2.0                # ... and runs this long after it was put down
ITEM_STATE_VI = {"placed": "đặt lại", "returned": "trả lên kệ", "paid": "thanh toán",
                 "gone": "mang ra khỏi hình", "lost": "không thấy đặt xuống"}


def mmss(ms):
    s = int(ms // 1000)
    return f"{s // 60}:{s % 60:02d}"
def display_jpeg(frame):
    h, w = frame.shape[:2]
    if w > DISPLAY_MAX_WIDTH:
        frame = cv2.resize(frame, (DISPLAY_MAX_WIDTH, round(h * DISPLAY_MAX_WIDTH / w)),
                           interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, DISPLAY_JPEG_QUALITY])[1].tobytes()


def list_usb_cameras():
    """Names of the cameras this machine offers, in the order usb:N opens them
    (DirectShow on Windows). Only lists; no camera is switched on."""
    if os.name != "nt":
        return []
    import av.logging
    previous = av.logging.get_level()
    av.logging.set_level(av.logging.INFO)
    try:
        with av.logging.Capture() as logs:
            try:
                av.open("video=dummy", format="dshow", options={"list_devices": "true"})
            except Exception:
                pass  # listing ends with an "error": nothing was opened
    finally:
        av.logging.set_level(previous)
    text = "".join(msg for _, name, msg in logs if name == "dshow")
    return re.findall(r'"([^"]+)"\s*\(video\)', text)


def describe(url):
    """Camera address for logs and messages: USB number, or the URL without its password."""
    m = USB_PATTERN.match(url or "")
    return f"USB camera {m.group(1)}" if m else f"camera stream {redact(url)}"


class StreamSource:
    """Reads a camera on its own thread, keeping only the newest frame: the
    demo's cap.read() loop, without the backlog a slower consumer would build.
    Reconnects by itself when the camera drops."""

    def __init__(self, url):
        self.url = url
        self.running = True
        self.cond = threading.Condition()
        self.frame, self.t, self.seq = None, 0.0, 0
        self.error = None
        threading.Thread(target=self._run, daemon=True, name="camera-reader").start()

    def _open(self):
        m = USB_PATTERN.match(self.url)
        if m:
            api = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
            return cv2.VideoCapture(int(m.group(1)), api)
        return cv2.VideoCapture(self.url, cv2.CAP_FFMPEG,
                                [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000,
                                 cv2.CAP_PROP_READ_TIMEOUT_MSEC, 8000])

    def _run(self):
        while self.running:
            cap = self._open()
            if not cap.isOpened():
                self._set_error(f"cannot open {describe(self.url)}")
                cap.release()
                self._wait(3)
                continue
            got_frame = False
            while self.running:
                ok, frame = cap.read()
                if not ok:
                    self._set_error(f"{describe(self.url)} dropped, reconnecting" if got_frame
                                    else f"cannot read {describe(self.url)}")
                    break
                if not got_frame:
                    got_frame = True
                    self._set_error(None)
                with self.cond:
                    self.frame, self.t = frame, time.time()
                    self.seq += 1
                    self.cond.notify_all()
            cap.release()
            self._wait(1)

    def _set_error(self, message):
        with self.cond:
            self.error = message
            self.cond.notify_all()

    def _wait(self, seconds):
        with self.cond:
            self.cond.wait_for(lambda: not self.running, seconds)

    def next(self, seen_seq, timeout):
        """Newest frame after seen_seq (blocking; run off-loop)."""
        with self.cond:
            self.cond.wait_for(lambda: self.seq != seen_seq or not self.running, timeout)
            return self.seq, self.frame, self.t, self.error

    def stop(self):
        with self.cond:
            self.running = False
            self.cond.notify_all()


def encode_mp4(frames, start, end, fps, path):
    """[(t, jpeg, items), ...] -> H.264 MP4 of exactly (end - start) s at a
    constant fps: each output frame shows the newest input frame at its time,
    with the followed items (sf_cart) drawn on it."""
    n = max(1, int(round((end - start) * fps)))

    def decode(f):
        img = cv2.imdecode(np.frombuffer(f[1], np.uint8), cv2.IMREAD_COLOR)
        return sf_cart.draw_items(img, f[2]) if len(f) > 2 and f[2] else img

    first = decode(frames[0])
    h, w = first.shape[:2]
    w2, h2 = w - w % 2, h - h % 2
    container = av.open(path, mode="w", options={"movflags": "faststart"})
    try:
        stream = container.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = w2, h2, "yuv420p"
        stream.options = {"crf": "26", "preset": "veryfast"}
        idx, current = 0, first
        for k in range(n):
            tk = start + k / fps
            advanced = False
            while idx + 1 < len(frames) and frames[idx + 1][0] <= tk:
                idx += 1
                advanced = True
            if advanced:
                current = decode(frames[idx])
            img = current
            if img.shape[:2] != (h2, w2):
                img = cv2.resize(img, (w2, h2)) if img.shape[:2] != (h, w) else img[:h2, :w2]
            for packet in stream.encode(av.VideoFrame.from_ndarray(img, format="bgr24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()


class CameraWorker:
    def __init__(self, hub, camera):
        self.hub = hub
        self.camera = camera
        self.id = camera["id"]
        self.session = sf_engine.Session(f"cam-{self.id}")
        self.session.zones = sf_engine.parse_zones(camera.get("zones"))
        self.session.checkout = sf_engine.parse_zones(camera.get("checkoutZones"))
        self.source = StreamSource(camera["url"])
        self.ring = deque()              # (t, jpeg, followed items), the last few seconds
        self.clip = None                 # the clip being recorded
        self.last_clip_end = 0.0
        self.finishing = set()           # clip-encoding tasks
        self.status = {"state": "connecting", "error": None, "fps": 0.0,
                       "width": None, "height": None, "recording": False, "lastFrameAt": None}
        self._fps_times = deque()
        self._fps_sent_at = 0.0
        self.task = asyncio.create_task(self.run())

    # ------------------------------------------------------------ control
    def set_zones(self, zones, checkout):
        self.session.zones = sf_engine.parse_zones(zones)
        self.session.checkout = sf_engine.parse_zones(checkout)

    def rename(self, camera):
        self.camera = camera

    async def stop(self):
        self.source.stop()
        self.task.cancel()
        try:
            await self.task
        except asyncio.CancelledError:
            pass
        if self.clip:                    # evidence already on tape is kept
            self._finish_clip()
        if self.finishing:
            await asyncio.gather(*self.finishing, return_exceptions=True)

    # ------------------------------------------------------------ status
    def _set_status(self, force=False, **changes):
        changed = any(self.status.get(k) != v for k, v in changes.items())
        self.status.update(changes)
        if changed or force:
            self.hub.publish_status(self.id, dict(self.status))

    def _count_fps(self, t):
        self._fps_times.append(t)
        while self._fps_times and self._fps_times[0] < t - 2.0:
            self._fps_times.popleft()
        fps = round(len(self._fps_times) / 2.0, 1)
        if t - self._fps_sent_at >= STATUS_FPS_EVERY_S:
            self._fps_sent_at = t
            self._set_status(force=True, fps=fps, lastFrameAt=int(t * 1000))

    # ------------------------------------------------------------ main loop
    async def run(self):
        seen = 0
        # --camera-fps as a budget per second, not a gap between frames: an RTSP
        # camera at 15 fps delivers frames 3 ms to 100 ms apart, and "skip what
        # comes sooner than one gap" threw away a third of them (15 -> 10 fps).
        budget = max(1, int(round(sf_engine.cfg.camera_fps)))
        recent = deque()                 # when the frames of the last second were analysed
        timing = defaultdict(list)       # --debug-timing: ms per step since the last report
        timing_from = time.time()
        while True:
            seq, frame, t, error = await asyncio.to_thread(self.source.next, seen, 1.0)
            now = time.time()
            if seq == seen or frame is None:
                if error:
                    self._set_status(state="error", error=error, fps=0.0)
                elif self.status["state"] == "live" and now - (self.status["lastFrameAt"] or 0) / 1000 > STALL_SECONDS:
                    self._set_status(state="connecting", error="No picture for a few seconds, reconnecting.", fps=0.0)
                if self.clip and now - self.clip["frames"][-1][0] > QUIET_S:
                    self._finish_clip()  # the camera went quiet mid-clip
                continue
            seen = seq
            while recent and recent[0] <= t - 1.0:
                recent.popleft()
            if len(recent) >= budget:
                continue                 # over the fps cap this second: skip
            recent.append(t)

            t_a = time.perf_counter()
            out = await asyncio.wrap_future(sf_engine.engine.submit(self.session, t, frame))
            if out is None:
                continue
            t_b = time.perf_counter()
            if sf_cart.enabled():
                await asyncio.to_thread(sf_cart.apply, self.session, t, frame, out)
            t_c = time.perf_counter()
            jpeg = await asyncio.to_thread(display_jpeg, frame)
            if getattr(sf_engine.cfg, "debug_timing", False):
                for k, v in (("engine", t_b - t_a), ("cart", t_c - t_b), ("jpeg", time.perf_counter() - t_c),
                             ("frame age", now - t)):
                    timing[k].append(v * 1000)
                if time.time() - timing_from >= 5.0 and timing["engine"]:
                    n, span = len(timing["engine"]), time.time() - timing_from
                    print(f"[timing] {self.session.sid} {frame.shape[1]}x{frame.shape[0]}: {n / span:.1f} fps; ms "
                          + ", ".join(f"{k} {np.median(v):.0f} (max {np.max(v):.0f})" for k, v in timing.items()))
                    timing.clear()
                    timing_from = time.time()
            h, w = frame.shape[:2]
            if self.status["state"] != "live" or self.status["width"] != w:
                self._set_status(state="live", error=None, width=w, height=h, lastFrameAt=int(t * 1000))
            self._count_fps(t)

            ts_ms = int(t * 1000)
            items = out.get("items") or []
            self.ring.append((t, jpeg, items))
            keep = RING_KEEP_S
            while self.ring and self.ring[0][0] < t - keep:
                self.ring.popleft()
            self._track_clip(t, jpeg, out)

            self.hub.publish_frame(self.id, {"type": "camera_frame", "cameraId": self.id,
                                             "frameIndex": seq, "timestampMs": ts_ms,
                                             "boxes": out["boxes"], "items": items}, jpeg)

    # ------------------------------------------------------------ clips
    def _new_clip(self, start, label, trigger, sensor, fixed_end):
        clip = {"start": start, "end": fixed_end or start,
                "fixed_end": fixed_end,          # None = ends when its items' ways have ended
                "frames": [f for f in self.ring if f[0] >= start],
                "busy": {},                      # item id -> until when it keeps the clip going
                "items": {},                     # item id -> its latest state (sf_cart)
                "label": label, "trigger": trigger, "sensor": sensor}
        self.clip = clip
        self._set_status(recording=True)
        return clip

    def _track_clip(self, t, jpeg, out):
        """Called every analysed frame: starts, feeds and ends the clip. An item
        on its way (sf_cart's followed items) keeps a clip going until a moment
        after it was put down."""
        items = out.get("items") or []
        items = [i for i in items if not i.get("provisional")]   # the surface has not judged it yet
        moving = [i for i in items if i["state"] == "held"]
        clip = self.clip
        if clip:
            clip["frames"].append((t, jpeg, items))
        elif moving:                                 # from just before the item was picked up
            oldest = self.ring[0][0] if self.ring else t
            start = min(i["pickT"] for i in moving) - ITEM_PREROLL_S
            start = max(start, self.last_clip_end, oldest)
            clip = self._new_clip(start, getattr(sf_engine.cfg, "item_label", "Item moved"), "item", None, None)
        if clip is None:
            return

        for it in items:                             # items on the way, and how their way ended
            if it["state"] == "held":
                clip["busy"][it["id"]] = t
                clip["items"][it["id"]] = it
            elif it["id"] in clip["items"]:
                if clip["items"][it["id"]]["state"] == "held":   # ended now: show it lying there a moment
                    clip["busy"][it["id"]] = (it["endT"] or t) + ITEM_TAIL_S - CLIP_TAIL_S
                clip["items"][it["id"]] = it

        if clip["fixed_end"] is not None:            # sensor clip: fixed length
            done = t >= clip["fixed_end"]
        else:                                        # every way has ended a while ago, or too long
            quiet = all(t - until > QUIET_S for until in clip["busy"].values())
            done = quiet or t - clip["start"] >= sf_engine.cfg.clip_max_seconds
        if done:
            self._finish_clip()

    def sensor_clip(self, label, sensor_name):
        """A linked sensor fired (EAS gate, door...): cut a clip from a little
        before now, under the same no-repeat rule. -> 'started' | 'busy' | 'no picture'"""
        if self.clip:
            self.clip["sensor"] = self.clip["sensor"] or sensor_name
            return "busy"
        if not self.ring:
            return "no picture"
        t = time.time()
        start = max(t - SENSOR_PREROLL_S, self.last_clip_end, self.ring[0][0])
        self._new_clip(start, label, "sensor", sensor_name, start + sf_engine.cfg.clip_seconds)
        return "started"

    def _finish_clip(self):
        clip, self.clip = self.clip, None
        self._set_status(recording=False)
        if not clip["frames"]:
            self.last_clip_end = clip["end"]
            return
        if clip["fixed_end"] is None:                # end shortly after the last thing that happened
            last = max(clip["busy"].values(), default=clip["frames"][-1][0])
            clip["end"] = min(clip["frames"][-1][0], last + CLIP_TAIL_S)
        self.last_clip_end = clip["end"]
        task = asyncio.create_task(self._save_clip(clip))
        self.finishing.add(task)
        task.add_done_callback(self.finishing.discard)

    async def _save_clip(self, clip):
        store = self.hub.clips
        started_ms = int(clip["start"] * 1000)
        cid, rel = store.new_file(self.id, started_ms)
        path = os.path.join(store.data_dir, rel)
        end = min(clip["end"], max(clip["frames"][-1][0] + 1 / sf_engine.cfg.camera_fps, clip["start"] + 1))
        try:
            await asyncio.to_thread(encode_mp4, clip["frames"], clip["start"], end,
                                    sf_engine.cfg.camera_fps, path)
        except Exception as e:  # a clip that can't be written must not stop the camera
            print(f"[camera] {self.camera['name']}: clip not saved: {e}")
            return
        duration_ms = int((end - clip["start"]) * 1000)
        description = ""
        items = []
        for it in sorted(clip["items"].values(), key=lambda i: i["pickT"]):
            pick_ms = max(0, int((it["pickT"] - clip["start"]) * 1000))
            end_ms = None if it["endT"] is None else min(duration_ms, int((it["endT"] - clip["start"]) * 1000))
            items.append({"id": it["id"], "trackId": it["trackId"], "state": it["state"],
                          "certain": it["certain"], "pickOffsetMs": pick_ms, "endOffsetMs": end_ms,
                          "path": it["path"], "end": it["end"]})
        if items:
            said = []
            for it in items:
                how = (f"{ITEM_STATE_VI.get(it['state'], it['state'])} lúc {mmss(it['endOffsetMs'])}"
                       if it["endOffsetMs"] is not None else "vẫn đang cầm khi clip kết thúc")
                said.append(f"Món {it['id']} (người #{it['trackId']}): lấy lúc {mmss(it['pickOffsetMs'])}, {how}")
            description = "; ".join(said)
        meta = {"id": cid, "cameraId": self.id,
                "cameraName": self.camera["name"], "label": clip["label"],
                "trigger": clip["trigger"], "sensorName": clip["sensor"],
                "startedAt": started_ms, "endedAt": int(end * 1000),
                "durationMs": duration_ms, "items": items, "description": description,
                "mimeType": "video/mp4", "sizeBytes": os.path.getsize(path),
                "review": "pending", "reviewedBy": None, "reviewedAt": None, "file": rel}
        store.add(meta)
        print(f"[camera] {self.camera['name']}: clip {rel} "
              f"({duration_ms / 1000:.1f}s, {clip['label']}) {description}")
        self.hub.clip_saved(public_clip(meta))
