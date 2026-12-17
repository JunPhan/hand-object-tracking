"""
cameras.py — cameras the server watches by itself, around the clock.

Each enabled camera gets a CameraWorker:
    StreamSource thread   reads RTSP/HTTP (or a USB webcam on this machine),
                          keeping only the newest frame, reconnecting on drops
    _show()               every frame the camera sends (--camera-fps cap) as
                          JPEG to whoever watches and into a ~10 s ring buffer
                          / the clip, with the newest analysis drawn over it:
                          the picture never waits for the models
    run()                 the same cap, as fast as the shared GPU engine
                          (engine) keeps up: people, items, when clips start
                          and end. A frame whose analysis fails is skipped
                          (logged), never ends the camera.
    _watch()              tells the browser why something stopped moving: the
                          picture (camera silent) or the overlays (analysis
                          behind)
    following            the item following (following) on each analysed
                          frame, off the event loop
    clips                 an item's way (following's followed items): from a
                          moment before it was picked up until a moment after
                          it was put down (or carried out of the picture), the
                          path drawn on the video; items moved meanwhile join
                          the clip. At most --clip-max-seconds. A sensor clip
                          is --clip-seconds long. A camera's clips never repeat
                          its footage. Written as H.264 MP4.
    ClipJoiner            an item seen in more than one camera's picture
                          (tracking/identity: the cameras overlap, or it was
                          carried from one into another): ONE clip of its
                          journey, from its pick to its end, cut from camera
                          to camera to whichever shows the item itself best,
                          the camera's name on the picture; the items only one
                          camera saw get that camera's clip, around them. Those
                          clips may show the same moments: each is the evidence
                          of its own items, and draws only them.
"""

import asyncio
import bisect
import os
import re
import threading
import time
import traceback
from collections import defaultdict, deque

import av
import cv2
import numpy as np

from nvr.store import USB_PATTERN, encode_credentials, public_clip, redact
from nvr import privacy, timing_log
from nvr.tone import Tone
from pose import engine
from tracking import following

DISPLAY_MAX_WIDTH = 960          # frames sent for display and kept for clips; the models use the original
DISPLAY_JPEG_QUALITY = 80
STATUS_FPS_EVERY_S = 2.0         # how often an fps-only status change goes out
STALL_SECONDS = 4.0              # no analysed frame this long while live -> say why (watchdog)
WATCH_EVERY_S = 1.0              # how often the watchdog looks
OPEN_TIMEOUT_MS = 8000           # an RTSP handshake on Wi-Fi takes ~2.5 s; give it room
READ_TIMEOUT_MS = 5000           # a stream silent this long is dropped and opened again
                                 # (was 8 s: the tile then stayed black 10-20 s per drop)
ERROR_LOG_EVERY_S = 30.0         # an analysis error repeating every frame is printed this often
BOXES_MAX_AGE_S = 1.0            # people's boxes older than this are not drawn on a newer picture
FACES_MAX_AGE_S = 2.0            # older than this, where the faces are is not known: the whole picture
                                 # is blurred in what goes to Telegram (nvr/privacy)
SENSOR_PREROLL_S = 3.0           # a sensor clip starts this long before the trigger
RING_KEEP_S = 10.0               # pre-roll on hand: sensor clips, and an item clip reaching back to the pick
QUIET_S = 4.0                    # a clip ends once nothing has happened in it for this long ...
CLIP_TAIL_S = 1.0                # ... and keeps this much after the last thing that did
ITEM_PREROLL_S = 1.0             # an item clip starts this long before the item was picked up
ITEM_TAIL_S = 3.5                # ... and runs this long after it was put down (past follow's
                                 # settle_s: the clip ends on where it lies, final)
ITEM_STATE_VI = {"placed": "đặt lại", "gone": "mang ra khỏi hình"}
JOIN_TICK_S = 1.0                # how often parked clips are checked
SWITCH_HOLD_S = 0.7              # a journey clip stays on a camera that lost sight of the item this briefly
MIN_SEGMENT_S = 1.0              # ... and never shows a camera for less than this (no flicker)
EVENT_S = 1.5                    # ... and shows a pick from just before until this long after it, and
                                 # a put-down from this long before, in the camera where it happened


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

    def __init__(self, url, tone=None):
        self.url = encode_credentials(url)   # a test connection's address comes as typed
        self.running = True
        self.cond = threading.Condition()
        self.frame, self.t, self.seq = None, 0.0, 0
        self.raw = None                      # the newest frame as the camera sent it (auto_tone)
        self.tone = Tone(tone)               # the camera's picture tone (nvr/tone.py), set by hand
        self.error = None
        threading.Thread(target=self._run, daemon=True, name="camera-reader").start()

    def _open(self):
        m = USB_PATTERN.match(self.url)
        if m:
            api = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
            return cv2.VideoCapture(int(m.group(1)), api)
        return cv2.VideoCapture(self.url, cv2.CAP_FFMPEG,
                                [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, OPEN_TIMEOUT_MS,
                                 cv2.CAP_PROP_READ_TIMEOUT_MSEC, READ_TIMEOUT_MS])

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
                shown = self.tone.apply(frame)   # Monitor, clips and analysis: one picture
                with self.cond:
                    self.raw, self.frame, self.t = frame, shown, time.time()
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

    def set_tone(self, tone):
        self.tone = Tone(tone)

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
    with the followed items (following) drawn on it."""
    encode_segments([(frames, start, end, None)], fps, path)


def _fit(img, w, h):
    """img in a w x h picture: scaled to fit, black bars for another shape."""
    ih, iw = img.shape[:2]
    if (iw, ih) == (w, h):
        return img
    k = min(w / iw, h / ih)
    nw, nh = max(1, round(iw * k)), max(1, round(ih * k))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    if (nw, nh) == (w, h):
        return small
    out = np.zeros((h, w, 3), np.uint8)
    x, y = (w - nw) // 2, (h - nh) // 2
    out[y:y + nh, x:x + nw] = small
    return out


def _caption(img, text):
    k = max(1, round(img.shape[1] / 640))
    at = (8 * k, 22 * k)
    cv2.putText(img, text, at, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * k, (0, 0, 0), 4 * k, cv2.LINE_AA)
    cv2.putText(img, text, at, cv2.FONT_HERSHEY_SIMPLEX, 0.6 * k, (255, 255, 255), k, cv2.LINE_AA)
    return img


def encode_segments(segments, fps, path):
    """[(frames, start, end, caption)] -> one H.264 MP4, the segments one
    after the other, each (end - start) s at a constant fps (the newest frame
    at each moment, the followed items drawn on it, the caption, e.g. the
    camera's name, in the corner). The picture size is the first segment's.
    Where the faces are at each moment goes next to it (privacy.save_faces):
    a frame without faces known is blurred whole in what goes to Telegram."""
    def decode(f, caption):
        img = cv2.imdecode(np.frombuffer(f[1], np.uint8), cv2.IMREAD_COLOR)
        faces = _fit_rects(f[3], img.shape[1], img.shape[0], w2, h2) if len(f) > 3 and f[3] is not None else None
        if len(f) > 2 and f[2]:
            img = following.draw_items(img, f[2])
        img = _fit(img, w2, h2)
        return (_caption(img, caption) if caption else img), faces

    first = cv2.imdecode(np.frombuffer(segments[0][0][0][1], np.uint8), cv2.IMREAD_COLOR)
    h, w = first.shape[:2]
    w2, h2 = w - w % 2, h - h % 2
    timeline = []                        # [[t in the clip, face boxes]] where they change
    container = av.open(path, mode="w", options={"movflags": "faststart"})
    try:
        stream = container.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = w2, h2, "yuv420p"
        stream.options = {"crf": "26", "preset": "veryfast"}
        stream.codec_context.thread_count = 2   # the live cameras need the other cores
        out_k = 0                        # frames written: the clip's own clock is out_k / fps
        for frames, start, end, caption in segments:
            n = max(1, int(round((end - start) * fps)))
            idx = max(0, bisect.bisect_right([f[0] for f in frames], start) - 1)
            current, faces = decode(frames[idx], caption)
            for k in range(n):
                tk = start + k / fps
                advanced = False
                while idx + 1 < len(frames) and frames[idx + 1][0] <= tk:
                    idx += 1
                    advanced = True
                if advanced:
                    current, faces = decode(frames[idx], caption)
                shown = WHOLE if faces is None else faces
                if not timeline or timeline[-1][1] != shown:
                    timeline.append([round(out_k / fps, 3), shown])
                for packet in stream.encode(av.VideoFrame.from_ndarray(current, format="bgr24")):
                    container.mux(packet)
                out_k += 1
        for packet in stream.encode():
            container.mux(packet)
    finally:
        container.close()
    try:
        privacy.save_faces(path, timeline)
    except OSError as e:                 # no faces file: the clip is not sent as a picture
        print(f"[camera] faces of {os.path.basename(path)} not saved: {e}")


WHOLE = privacy.WHOLE                    # faces not known: blur the whole picture


def _fit_rects(rects, iw, ih, w, h):
    """Normalized boxes of an iw x ih picture -> normalized boxes of it as _fit puts it in w x h."""
    k = min(w / iw, h / ih)
    nw, nh = max(1, round(iw * k)), max(1, round(ih * k))
    x0, y0 = (w - nw) // 2, (h - nh) // 2
    return [[round((x0 + x1 * nw) / w, 4), round((y0 + y1 * nh) / h, 4),
             round((x0 + x2 * nw) / w, 4), round((y0 + y2 * nh) / h, 4)] for x1, y1, x2, y2 in rects]


def _sight(f, ids):
    """How well a clip frame shows the journey's items: 2 the item itself (held,
    its box seen; or put down HERE moments ago: where it lies), 1 only the hand
    that holds it (no box: followed from the hand, e.g. carried in), 0 none."""
    best = 0
    for i in (f[2] if len(f) > 2 and f[2] else ()):
        if i["id"] not in ids:
            continue
        if i["state"] == "held":
            best = max(best, 2 if i.get("box") else 1)
        elif (i["state"] == "placed" and i.get("endedIn") is None and i.get("endT") is not None
              and f[0] - i["endT"] <= ITEM_TAIL_S):
            best = 2
    return best


def journey_cuts(parts, ids, fps, moments=()):
    """How a journey clip cuts between cameras. parts: [clip] of several
    cameras (each {"start", "end", "frames": [(t, jpeg, items)]}), ids: the
    items of the journey; moments: [(t0, t1, {part index})] around a pick or a
    put-down, the parts of the camera where it happened, shown then above all
    (several items at once: another item held in the other camera hid the
    put-down). -> [(part index, t0, t1)] in time order: at each
    moment the camera that shows the items best (_sight: the item itself over
    a hand guessed to hold it; where it was put down, there), staying on the
    camera already shown unless another shows them clearly better; moments no
    camera recorded are left out. (It stayed on a camera while that camera
    saw ANY item of the journey held: the put-down in the other camera, and
    items only the other camera saw, were never shown.)"""
    looks = []
    for clip in parts:
        looks.append(([f[0] for f in clip["frames"]], [_sight(f, ids) for f in clip["frames"]]))

    def sight(k, t):
        """Best sight of camera k over the last SWITCH_HOLD_S (a moment's miss keeps it)."""
        times, score = looks[k]
        j = bisect.bisect_right(times, t) - 1
        best = 0
        while j >= 0 and times[j] >= t - SWITCH_HOLD_S:
            best = max(best, score[j])
            j -= 1
        return best

    t0 = min(c["start"] for c in parts)
    t1 = max(c["end"] for c in parts)
    step = 1.0 / fps
    runs, cur = [], None
    for k in range(int((t1 - t0) / step) + 1):
        t = t0 + k * step
        cover = [i for i, c in enumerate(parts) if c["start"] <= t <= c["end"]]
        if not cover:
            cur = None
        else:
            now = [m for m in moments if m[0] <= t <= m[1]]
            there = min(now, key=lambda m: m[0])[2] if now else ()    # the earliest of them
            s = {i: 3 if i in there else sight(i, t) for i in cover}
            top = max(s.values())
            if not (cur in cover and s[cur] == top):
                cur = next(i for i in cover if s[i] == top)
        if runs and runs[-1][0] == cur and t - runs[-1][2] <= step * 1.5:
            runs[-1][2] = t
        else:
            runs.append([cur, t, t])
    runs = [r for r in runs if r[0] is not None]
    merged = []
    for r in runs:                   # a camera shown too briefly: the one before goes on, if it can
        if merged and r[2] - r[1] < MIN_SEGMENT_S and parts[merged[-1][0]]["end"] >= r[2]:
            merged[-1][2] = r[2]
        elif merged and merged[-1][0] == r[0]:
            merged[-1][2] = r[2]
        else:
            merged.append(r)
    return [(k, a, b + step) for k, a, b in merged]


def display_fps():
    """Frames a second on screen (--display-fps): the camera's own rate up to
    that. Offline tools without the option: the analysis rate."""
    return getattr(engine.cfg, "display_fps", None) or engine.cfg.camera_fps


def clip_fps():
    """Frames a second kept in the ring and in clips: --camera-fps (15), not
    the screen's 25: a 180 s clip waits in memory as JPEG before it is written
    (~240 MB at 15 fps, ~400 MB at 25) and the file grows with the rate."""
    return engine.cfg.camera_fps


class Rate:
    """At most `fps` frames a second, spread out: a token bucket (refills at
    fps, holds 0.3 s of frames). A camera at 25 under a cap of 15 gives 3
    frames of every 5, evenly (gaps <= 81 ms); a camera at the cap whose frames
    come 3 ms to 130 ms apart (RTSP) keeps ~95 % of them. A fixed gap between
    frames cut 15 to 10 fps; a count per second took 15 in a row and then
    nothing for 0.4 s (clips jerked once a second)."""

    def __init__(self, fps):
        self.fps = max(1e-3, float(fps))
        self.burst = max(2.0, 0.3 * self.fps)
        self.tokens, self.t = self.burst, None

    def take(self, t):
        if self.t is not None:
            self.tokens = min(self.burst, self.tokens + max(0.0, t - self.t) * self.fps)
        self.t = t
        if self.tokens >= 1.0:
            self.tokens -= 1.0
            return True
        return False


def _stamp_done(fut):
    """A pose Future's done-callback: when it came back (perf time), for the timing log."""
    fut.t_done = time.perf_counter()


class CameraWorker:
    """One camera, two loops on its frames:
        _show()  every frame the camera sends (up to --display-fps; the ring and
                 clips keep up to --camera-fps of them): JPEG, the
                 ring and the clip being recorded, out to the viewers, with the
                 newest analysis's people and items drawn over it
        run()    as many frames as the models keep up with (same cap): people,
                 items, item events, when a clip starts and ends
    The picture never waits for the models: a busy GPU makes the overlays lag
    the picture by a frame or two, not the picture stutter."""

    def __init__(self, hub, camera):
        self.hub = hub
        self.camera = camera
        self.id = camera["id"]
        self.session = engine.Session(f"cam-{self.id}")
        self.source = StreamSource(camera["url"], camera.get("tone"))
        self.ring = deque()              # (t, jpeg, followed items), the last few seconds
        self.clip = None                 # the clip being recorded
        self.last_clip_end = 0.0
        self.finishing = set()           # clip-encoding tasks
        self.status = {"state": "connecting", "error": None, "fps": 0.0,
                       "width": None, "height": None, "recording": False, "lastFrameAt": None}
        self._fps_times = deque()
        self._fps_sent_at = 0.0
        self.latest = {"t": 0.0, "boxes": [], "items": []}   # the newest analysis
        self.analysed_at = 0.0           # time.time() the last frame came out of the analysis
        self.shown_at = 0.0              # time.time() the last frame went on screen
        self.rates = timing_log.Rates(self.camera.get("name", "?"))   # --timing-log
        self._error_logged_at = 0.0
        self.tasks = {}
        for loop in ("run", "_show"):
            self._spawn(loop)
        self.watchdog = asyncio.create_task(self._watch())

    def _spawn(self, loop):
        task = asyncio.create_task(getattr(self, loop)())
        task.add_done_callback(lambda done, loop=loop: self._ended(loop, done))
        self.tasks[loop] = task

    # ------------------------------------------------------------ control
    def rename(self, camera):
        self.camera = camera
        self.source.set_tone(camera.get("tone"))   # the saved tone (ends a preview too)

    async def stop(self):
        self.source.stop()
        tasks = [self.watchdog, *self.tasks.values()]
        for task in tasks:
            task.cancel()
        for task in tasks:
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:  # noqa: BLE001  already reported by _ended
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

    async def _watch(self):
        """While live, says why something stopped moving: the picture (the
        camera went silent: state connecting; the reader drops and reopens the
        stream after READ_TIMEOUT_MS), or only the overlays (the analysis is
        behind: stays live, the reason in `error`, cleared by _analyse)."""
        while True:
            await asyncio.sleep(WATCH_EVERY_S)
            now = time.time()
            if self.status["state"] != "live":
                continue
            if now - self.shown_at > STALL_SECONDS:
                self._set_status(state="connecting", fps=0.0,
                                 error="The camera sent no picture for a few seconds. Waiting for it.")
            elif now - self.analysed_at > STALL_SECONDS:
                self._set_status(error="The analysis is behind (GPU busy): people and item paths lag the picture.")

    def _ended(self, loop, task):
        """The loops should only end by stop(); anything else is printed and
        the loop started again, instead of a picture frozen until a restart."""
        if task.cancelled() or task.exception() is None or not self.source.running:
            return
        e = task.exception()
        print(f"[camera] {self.camera['name']}: {loop}() stopped: {e!r}; starting it again in 3 s")
        traceback.print_exception(e)
        self._set_status(state="error", error=f"The camera loop stopped ({e}). Starting it again.", fps=0.0)

        def restart():
            if self.source.running:
                self._spawn(loop)
        asyncio.get_running_loop().call_later(3.0, restart)

    def _count_fps(self, t):
        """The analysed frames per second (the OSD's and StatusBar's fps)."""
        self._fps_times.append(t)
        while self._fps_times and self._fps_times[0] < t - 2.0:
            self._fps_times.popleft()
        fps = round(len(self._fps_times) / 2.0, 1)
        if t - self._fps_sent_at >= STATUS_FPS_EVERY_S:
            self._fps_sent_at = t
            self._set_status(force=True, fps=fps, lastFrameAt=int(t * 1000))

    # ------------------------------------------------------------ the picture
    async def _show(self):
        seen = 0
        shown, kept = Rate(display_fps()), Rate(clip_fps())   # on screen / in the ring and clips
        while True:
            seq, frame, t, error = await asyncio.to_thread(self.source.next, seen, 1.0)
            if seq == seen or frame is None:
                if error:                # a silent live camera is _watch()'s to report
                    self._set_status(state="error", error=error, fps=0.0)
                if self.clip and self.clip["frames"] and time.time() - self.clip["frames"][-1][0] > QUIET_S:
                    self._finish_clip()  # the camera went quiet mid-clip
                continue
            self.rates.add("sent", seq - seen if seen else 1)
            seen = seq
            if not shown.take(t):
                continue
            jpeg = await asyncio.to_thread(display_jpeg, frame)
            self.shown_at = time.time()
            self.rates.add("shown")
            h, w = frame.shape[:2]
            if self.status["state"] != "live" or self.status["width"] != w:
                self._set_status(state="live", error=None, width=w, height=h)
            latest = self.latest
            items = latest["items"]
            # people move: boxes from long ago would stand beside them (items keep
            # their state: where an item was put down stays true)
            boxes = latest["boxes"] if t - latest["t"] <= BOXES_MAX_AGE_S else []
            if kept.take(t):
                # where the faces are (a recent analysis), for what goes to Telegram; None: not known
                faces = privacy.faces_of(latest["boxes"], w, h) if t - latest["t"] <= FACES_MAX_AGE_S else None
                self._feed(t, jpeg, items, faces)
            self.hub.publish_frame(self.id, {"type": "camera_frame", "cameraId": self.id,
                                             "frameIndex": seq, "timestampMs": int(t * 1000),
                                             "boxes": boxes, "items": items}, jpeg)

    def _feed(self, t, jpeg, items, faces=None):
        """A frame on screen (up to clip_fps() of them) -> the ring (a clip's
        pre-roll) and the clip being recorded: (t, jpeg, items, faces)."""
        self.ring.append((t, jpeg, items, faces))
        while self.ring and self.ring[0][0] < t - RING_KEEP_S:
            self.ring.popleft()
        clip = self.clip
        if clip:
            clip["frames"].append((t, jpeg, items, faces))
            if clip["fixed_end"] is not None and t >= clip["fixed_end"]:
                self._finish_clip()      # sensor clip: fixed length

    # ------------------------------------------------------------ the analysis
    async def run(self):
        """The analysis loop. Overlapped (the default, --no-overlap: off): a frame's
        pose runs while the frame before goes through the item following, so a frame
        is done every max(pose, items) ms instead of every pose + items ms; the item
        following still takes the frames one at a time, in order. At most one pose
        in flight per camera (the engine would drop an older one for a newer)."""
        seen = 0
        rate = Rate(engine.cfg.camera_fps)
        overlap = getattr(engine.cfg, "overlap", True)
        self._timing = defaultdict(list)  # --debug-timing: ms per step since the last report
        self._timing_from = time.time()
        pose = None                      # the pose in flight (concurrent Future)
        rest = None                      # the frame before, in the item following (asyncio Task)
        try:
            while True:
                if pose is not None:     # its pose done (or dropped) before the next frame's starts
                    await asyncio.wait([asyncio.wrap_future(pose)])
                seq, frame, t, _ = await asyncio.to_thread(self.source.next, seen, 1.0)
                if seq == seen or frame is None:
                    continue             # _show() reports a silent camera
                seen = seq
                if not rate.take(t):
                    continue
                now, t_a = time.time(), time.perf_counter()
                pose = engine.engine.submit(self.session, t, frame)
                pose.add_done_callback(_stamp_done)
                if not overlap:
                    await self._guarded(frame, t, now, t_a, pose)
                    continue
                if rest is not None:     # the item following, in order: the frame before first
                    await rest
                rest = asyncio.create_task(self._guarded(frame, t, now, t_a, pose))
        finally:
            if rest is not None and not rest.done():
                rest.cancel()

    async def _guarded(self, frame, t, now, t_a, pose):
        timing = self._timing
        try:
            await self._analyse(frame, t, now, timing, t_a, pose)
        except Exception as e:  # noqa: BLE001  one bad frame must not end the camera
            self._set_status(error=f"Analysing the picture failed: {e}")
            if time.time() - self._error_logged_at >= ERROR_LOG_EVERY_S:
                self._error_logged_at = time.time()
                print(f"[camera] {self.camera['name']}: analysis failed (frame skipped; "
                      f"repeats are printed every {ERROR_LOG_EVERY_S:.0f} s)")
                traceback.print_exception(e)
        if timing.get("engine") and time.time() - self._timing_from >= 5.0:
            n, span = len(timing["engine"]), time.time() - self._timing_from
            print(f"[timing] {self.session.sid} {frame.shape[1]}x{frame.shape[0]}: {n / span:.1f} fps; ms "
                  + ", ".join(f"{k} {np.median(v):.0f} (max {np.max(v):.0f})" for k, v in timing.items()))
            timing.clear()
            self._timing_from = time.time()

    async def _analyse(self, frame, t, now, timing, t_a=None, pose=None):
        """One frame through the models: people, items, item events, clip decisions.
        pose: its pose already started (engine.submit at perf time t_a), or None."""
        if pose is None:
            t_a, pose = time.perf_counter(), engine.engine.submit(self.session, t, frame)
            pose.add_done_callback(_stamp_done)
        out = await asyncio.wrap_future(pose)
        if out is None:
            return
        t_b = time.perf_counter()
        if following.enabled():
            await asyncio.to_thread(following.apply, self.session, t, frame, out, self.camera)
        t_c = time.perf_counter()
        items = out.get("items") or []
        if out.get("events"):            # the picture of that very moment, for the notification
            jpeg = await asyncio.to_thread(display_jpeg, frame)
            self.hub.on_item_events(self, t, out["events"], jpeg, items,
                                    privacy.faces_of(out["boxes"], frame.shape[1], frame.shape[0]))
        if getattr(engine.cfg, "debug_timing", False):
            for k, v in (("engine", t_b - t_a), ("items", t_c - t_b), ("frame age", now - t),
                         ("overlay lag", time.time() - t)):
                timing[k].append(v * 1000)
            for k, v in out.get("timing", {}).items():   # inside items (following)
                timing["  " + k].append(v)
        self.latest = {"t": t, "boxes": out["boxes"], "items": items}
        self.analysed_at = time.time()
        if timing_log.enabled():
            self.rates.add("analysed")
            timing_log.write({"kind": "frame", "camera": self.camera.get("name", "?"), "t": round(t, 3),
                              "overlap": getattr(engine.cfg, "overlap", True),
                              "age_ms": round((now - t) * 1000, 1),
                              "result_ms": round((self.analysed_at - t) * 1000, 1),
                              "engine_ms": round((t_b - t_a) * 1000, 1), "items_ms": round((t_c - t_b) * 1000, 1),
                              # engine_ms = pose_ms (submitted -> pose done) + the wait for the item
                              # following to finish the frame before (overlapped only)
                              "pose_ms": round((getattr(pose, "t_done", t_b) - t_a) * 1000, 1),
                              "steps": {k: round(v, 1) for k, v in out.get("timing", {}).items()},
                              "events": [{"type": e.get("type"), "lag_s": round(t - e["t"], 2)}
                                         for e in out.get("events") or [] if e.get("t") is not None]})
        if self.status["state"] == "live" and self.status["error"]:
            self._set_status(error=None)  # analysing again / caught up
        self._count_fps(t)
        self._track_clip(t, items)

    # ------------------------------------------------------------ clips
    def _new_clip(self, start, label, trigger, sensor, fixed_end):
        clip = {"start": start, "end": fixed_end or start,
                "fixed_end": fixed_end,          # None = ends when its items' ways have ended
                "frames": [f for f in self.ring if f[0] >= start],
                "busy": {},                      # item id -> until when it keeps the clip going
                "items": {},                     # item id -> its latest state (following)
                "label": label, "trigger": trigger, "sensor": sensor}
        self.clip = clip
        self._set_status(recording=True)
        return clip

    def _track_clip(self, t, items):
        """Called every analysed frame: starts an item clip and ends it (its
        frames come from _feed). An item on its way (following's followed
        items) keeps a clip going until a moment after it was put down."""
        moving = [i for i in items if i["state"] == "held"]
        clip = self.clip
        if not clip and moving:                      # from just before the item was picked up
            oldest = self.ring[0][0] if self.ring else t
            start = min(i["pickT"] for i in moving) - ITEM_PREROLL_S
            start = max(start, self.last_clip_end, oldest)
            clip = self._new_clip(start, getattr(engine.cfg, "item_label", "Item moved"), "item", None, None)
        if clip is None:
            return

        now = {it["id"] for it in items}
        for old in [i for i, it in clip["items"].items() if it["state"] == "held" and i not in now]:
            del clip["items"][old]                   # renamed (identity: the same item in two cameras)
            clip["busy"].pop(old, None)
        for it in items:                             # items on the way, and how their way ended
            if it["state"] == "held":
                clip["busy"][it["id"]] = t
                clip["items"][it["id"]] = it
            elif it["id"] in clip["items"]:
                if clip["items"][it["id"]]["state"] == "held":   # ended now: show it lying there a moment
                    clip["busy"][it["id"]] = (it["endT"] or t) + ITEM_TAIL_S - CLIP_TAIL_S
                clip["items"][it["id"]] = it

        if clip["fixed_end"] is None:                # every way has ended a while ago, or too long
            quiet = all(t - until > QUIET_S for until in clip["busy"].values())
            clip["cut"] = t - clip["start"] >= engine.cfg.clip_max_seconds
            if quiet or clip["cut"]:
                self._finish_clip()                  # (a sensor clip ends in _feed)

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
        self._new_clip(start, label, "sensor", sensor_name, start + engine.cfg.clip_seconds)
        return "started"

    def _finish_clip(self):
        clip, self.clip = self.clip, None
        self._set_status(recording=False)
        if not clip["frames"]:
            self.last_clip_end = clip["end"]
            return
        if clip["trigger"] == "item" and not clip["items"] and not clip["sensor"]:
            return                                   # its items were never there: no clip, no footage used
        if clip["fixed_end"] is None:                # end shortly after the last thing that happened
            last = max(clip["busy"].values(), default=clip["frames"][-1][0])
            clip["end"] = min(clip["frames"][-1][0], last + CLIP_TAIL_S)
        self.last_clip_end = clip["end"]
        self.hub.joiner.add(self, clip)

    async def _save_clip(self, clip):
        store = self.hub.clips
        started_ms = int(clip["start"] * 1000)
        cid, rel = store.new_file(self.id, started_ms)
        path = os.path.join(store.data_dir, rel)
        end = min(clip["end"], max(clip["frames"][-1][0] + 1 / clip_fps(), clip["start"] + 1))
        try:
            await asyncio.to_thread(encode_mp4, clip["frames"], clip["start"], end,
                                    clip_fps(), path)
        except Exception as e:  # a clip that can't be written must not stop the camera
            print(f"[camera] {self.camera['name']}: clip not saved: {e}")
            return
        duration_ms = int((end - clip["start"]) * 1000)
        description = ""
        items = []
        for it in sorted(clip["items"].values(), key=lambda i: i["pickT"]):
            pick_ms = max(0, int((it["pickT"] - clip["start"]) * 1000))
            end_ms = None if it["endT"] is None else min(duration_ms, int((it["endT"] - clip["start"]) * 1000))
            items.append({"id": it["id"], "no": it.get("no"), "trackId": it["trackId"], "state": it["state"],
                          "certain": it["certain"], "pickOffsetMs": pick_ms, "endOffsetMs": end_ms,
                          "path": it["path"], "end": it["end"], "from": it.get("from"),
                          "endedIn": it.get("endedIn"), "name": it.get("name"), "colour": it.get("colour")})
        if items:
            description = _describe(items)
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


def _describe(items, where=None):
    """Clip items -> "Món 1 (người #4, bottle xanh lá): lấy lúc 0:01, đặt lại lúc 0:07; ..."
    (name and colour: the models' guesses, when they had one)."""
    said = []
    for it in items:
        how = (f"{ITEM_STATE_VI.get(it['state'], it['state'])} lúc {mmss(it['endOffsetMs'])}"
               if it["endOffsetMs"] is not None else "vẫn đang cầm khi clip kết thúc")
        who = f"#{it['trackId']}" if it["trackId"] is not None else "chưa rõ"
        looks = " ".join(x for x in (it.get("name"), it.get("colour")) if x)   # model guesses
        looks = f", {looks}" if looks else ""
        place = f" ({where(it)})" if where else ""
        said.append(f"Món {it.get('no') or it['id']} (người {who}{looks}): "
                    f"lấy lúc {mmss(it['pickOffsetMs'])}, {how}{place}")
    return "; ".join(said)


def _item_runs(clips, ids):
    """Items of `ids` in these clips -> [(ids, t0, t1)]: each item from a moment
    before its pick (the first camera's) to a moment after its end (the last;
    still held: its clip's end), items whose spans overlap in one run."""
    spans = {}
    for c in clips:
        for i, it in c["items"].items():
            if i not in ids:
                continue
            a = it["pickT"] - ITEM_PREROLL_S
            b = (it["endT"] if it["endT"] is not None else c["end"]) + ITEM_TAIL_S
            old = spans.get(i)
            spans[i] = (a, b) if old is None else (min(old[0], a), max(old[1], b))
    runs = []
    for i, (a, b) in sorted(spans.items(), key=lambda kv: kv[1][0]):
        if runs and a <= runs[-1][2]:
            runs[-1][0].add(i)
            runs[-1][2] = max(runs[-1][2], b)
        else:
            runs.append([{i}, a, b])
    return [(r[0], r[1], r[2]) for r in runs]


def _excerpt(clip, a, b, ids):
    """The part of a clip from a to b, its items and drawings only those of
    `ids` -> a clip (as _save_clip / journey_cuts take), or None (nothing there)."""
    a, b = max(a, clip["start"]), min(b, clip["end"])
    if b - a < 0.5:
        return None
    frames = [(f[0], f[1], [i for i in (f[2] if len(f) > 2 and f[2] else ()) if i["id"] in ids],
               f[3] if len(f) > 3 else None)
              for f in clip["frames"] if a - 1.0 <= f[0] <= b]      # one before a: the picture at a
    items = {i: it for i, it in clip["items"].items() if i in ids}
    if not frames or not items:
        return None
    return {**clip, "start": a, "end": b, "frames": frames, "items": items}


class ClipJoiner:
    """The server's clips of one item journey across cameras -> one clip.

    A camera's finished clip whose items are still on their way (held in
    another camera's picture, or carried out of every picture with the holder
    yet to show up: identity.Registry), or in another camera's clip still
    being recorded, is parked; the clips of the same items that finish later
    join it. When none of its items can go on any more, the parked clips are
    written (_save: a journey clip per run of items seen in more than one
    camera, journey_cuts from camera to camera; a clip per camera of the
    items only it saw); a clip that never had company is written as it is."""

    def __init__(self, hub):
        self.hub = hub
        self.groups = []                 # {"parts": [(worker, clip)], "ids": set, "since": t}
        self.finishing = set()           # encoding tasks
        self.ticker = None

    def add(self, worker, clip):
        ids = set(clip["items"])
        # a journey goes on in a clip of ANOTHER camera; the same camera's next clip is its own
        # (an item carried out and back into one picture would chain every clip of that camera)
        joined = [g for g in self.groups if g["ids"] & ids and any(w is not worker for w, _ in g["parts"])]
        for g in joined:
            self.groups.remove(g)
        group = {"parts": [p for g in joined for p in g["parts"]] + [(worker, clip)],
                 "ids": ids.union(*(g["ids"] for g in joined)),
                 "since": min([g["since"] for g in joined] + [time.time()])}
        if self._waits(group):
            self.groups.append(group)
            if self.ticker is None or self.ticker.done():
                self.ticker = asyncio.create_task(self._tick())
        else:
            self._save(group)

    def _waits(self, group):
        """Can the journey of one of its items still go on in a clip to come?"""
        if not group["ids"] or not following.across_cameras() or any(c.get("cut") for _, c in group["parts"]):
            return False
        if time.time() - group["since"] > 3 * engine.cfg.clip_max_seconds:
            return False                 # never wait forever
        mine = {id(clip) for _, clip in group["parts"]}
        theirs = {id(w) for w, _ in group["parts"]}
        recording = set()
        for w in self.hub.workers.values():          # another camera's clip of the same items
            if w.clip is not None and id(w.clip) not in mine and id(w) not in theirs:
                recording |= set(w.clip["items"])
        if any(i in recording for i in group["ids"]):
            return True
        # still on its way, out of this picture: it may show up in another camera
        last = {w.id for w, _ in group["parts"]}
        return any(following.journey_open(i, besides=last) for i in group["ids"])

    async def _tick(self):
        while self.groups:
            await asyncio.sleep(JOIN_TICK_S)
            for g in [g for g in self.groups if not self._waits(g)]:
                self.groups.remove(g)
                self._save(g)

    async def flush(self):
        """Server stopping: write every parked clip now."""
        for g in self.groups:
            self._save(g)
        self.groups = []
        if self.finishing:
            await asyncio.gather(*self.finishing, return_exceptions=True)

    def _save(self, group):
        """A clip alone: as it is. Clips of several cameras: a journey clip for
        each run of items seen in more than one camera (crossing), only those
        items, from their pick to their end; then, for each camera, a clip of
        the items only it saw, around those items. The clips may show the
        same moments (the cameras overlap): each is the evidence of its items.
        (It was one clip of every item of every joined clip: a single crossing
        item made a 2-minute clip of eight, cut to the wrong camera.)"""
        parts = sorted(group["parts"], key=lambda p: p[1]["start"])
        if len(parts) == 1:
            worker, clip = parts[0]
            self._spawn(worker._save_clip(clip))
            return
        for worker, clip in parts:       # a sensor's clip stays whole
            if clip["trigger"] != "item":
                self._spawn(worker._save_clip(clip))
        parts = [(w, c) for w, c in parts if c["trigger"] == "item"]
        cams = {}
        for w, c in parts:
            for i in c["items"]:
                cams.setdefault(i, set()).add(w.id)
        crossing = {i for i, c in cams.items() if len(c) > 1}
        for ids, a, b in _item_runs([c for _, c in parts], crossing):
            cut = [(w, ex) for w, c in parts if (ex := _excerpt(c, a, b, ids)) is not None]
            if cut:
                self._spawn(self._save_journey(cut, ids))
        for w, c in parts:               # items only this camera saw
            own = set(c["items"]) - crossing
            for ids, a, b in _item_runs([c], own):
                ex = _excerpt(c, a, b, ids)
                if ex is not None:
                    self._spawn(w._save_clip(ex))

    def _spawn(self, coro):
        task = asyncio.create_task(coro)
        self.finishing.add(task)
        task.add_done_callback(self.finishing.discard)

    async def _save_journey(self, parts, ids):
        store, fps = self.hub.clips, clip_fps()
        clips = [clip for _, clip in parts]
        # each item once: its pick from the camera that saw it first, its end from where it ended
        merged = {}
        for (worker, clip) in parts:
            for it in clip["items"].values():
                m = merged.setdefault(it["id"], {"first": (worker, it), "last": (worker, it)})
                if it["pickT"] < m["first"][1]["pickT"]:
                    m["first"] = (worker, it)
                last = m["last"][1]
                ends = (it["endT"] is None, it.get("endedIn") is None, it["endT"] or 0)
                if ends > (last["endT"] is None, last.get("endedIn") is None, last["endT"] or 0):
                    m["last"] = (worker, it)
        # around each pick and each put-down: the camera where it happened
        moments = []
        for m in merged.values():
            (w0, a), (w1, b) = m["first"], m["last"]
            moments.append((a["pickT"] - ITEM_PREROLL_S, a["pickT"] + EVENT_S,
                            {k for k, (w, _) in enumerate(parts) if w is w0}))
            if b["endT"] is not None:
                moments.append((b["endT"] - EVENT_S, b["endT"] + ITEM_TAIL_S,
                                {k for k, (w, _) in enumerate(parts) if w is w1}))
        cuts = journey_cuts(clips, ids, fps, moments)
        if not cuts:
            return
        out0, segments, runs = 0.0, [], []
        for k, a, b in cuts:
            worker, clip = parts[k]
            name = worker.camera["name"]
            segments.append((clip["frames"], a, b, name))
            runs.append({"cameraId": worker.id, "cameraName": name, "t0": a, "t1": b, "out0": out0})
            out0 += b - a
        total = out0

        def offset(t):
            """Server time -> ms into the joined clip (a moment no camera shows: the next one shown)."""
            for r in runs:
                if t < r["t0"]:
                    return round(r["out0"] * 1000)
                if t <= r["t1"]:
                    return round((r["out0"] + t - r["t0"]) * 1000)
            return int(total * 1000)

        first = runs[0]
        started_ms = int(first["t0"] * 1000)
        cid, rel = store.new_file(first["cameraId"], started_ms)
        path = os.path.join(store.data_dir, rel)
        try:
            await asyncio.to_thread(encode_segments, segments, fps, path)
        except Exception as e:  # a clip that can't be written must not stop the cameras
            print(f"[camera] journey clip not saved: {e}")
            return
        duration_ms = int(total * 1000)
        items = []
        for m in sorted(merged.values(), key=lambda m: m["first"][1]["pickT"]):
            (w0, a), (w1, b) = m["first"], m["last"]
            items.append({"id": b["id"], "no": b.get("no") or a.get("no"),
                          "trackId": b["trackId"] if b["trackId"] is not None else a["trackId"],
                          "state": b["state"], "certain": a["certain"],
                          "pickOffsetMs": offset(a["pickT"]),
                          "endOffsetMs": None if b["endT"] is None else min(duration_ms, offset(b["endT"])),
                          "path": b["path"], "end": b["end"], "cameraId": w1.id,
                          "pickCameraId": w0.id,
                          "name": b.get("name") or a.get("name"), "colour": b.get("colour") or a.get("colour")})
        names = {w.id: w.camera["name"] for w, _ in parts}
        shown = []                       # the cameras in the order shown, a camera shown again listed again
        for r in runs:
            if shown and shown[-1]["cameraId"] == r["cameraId"]:
                continue
            shown.append({"cameraId": r["cameraId"], "cameraName": r["cameraName"],
                          "offsetMs": int(r["out0"] * 1000)})
        description = _describe(items, lambda it: names.get(it["cameraId"], ""))
        description += ". Camera: " + " → ".join(f"{p['cameraName']} {mmss(p['offsetMs'])}" for p in shown)
        sensor = next((c["sensor"] for c in clips if c["sensor"]), None)
        meta = {"id": cid, "cameraId": first["cameraId"], "cameraName": first["cameraName"],
                "cameraIds": list(dict.fromkeys(r["cameraId"] for r in runs)), "parts": shown,
                "label": clips[0]["label"], "trigger": "item", "sensorName": sensor,
                "startedAt": started_ms, "endedAt": int(runs[-1]["t1"] * 1000),
                "durationMs": duration_ms, "items": items, "description": description,
                "mimeType": "video/mp4", "sizeBytes": os.path.getsize(path),
                "review": "pending", "reviewedBy": None, "reviewedAt": None, "file": rel}
        store.add(meta)
        print(f"[camera] journey clip {rel} ({duration_ms / 1000:.1f}s, "
              f"{' → '.join(p['cameraName'] for p in shown)}) {description}")
        self.hub.clip_saved(public_clip(meta))
