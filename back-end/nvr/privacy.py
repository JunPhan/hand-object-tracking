"""Privacy: faces blurred in what leaves the server, and who opened which clip.

Faces. The pose model already gives each person's nose, eyes and ears (COCO keypoints 0-4), so where a face
is comes for free with every analysed frame; no face detector runs. faces_of() turns a frame's people into
head boxes (normalized). The camera keeps them with each frame of its ring and clips, encode_segments()
writes them next to the clip (<clip>.faces.json, the boxes of each moment of the clip), and what goes to
Telegram is blurred with them: the picture of a notification (blur_jpeg), and the clip, as a blurred copy
made at send time (blurred_copy) and removed after. The clip kept on the server is NOT blurred: it is the
evidence the person in charge reviews. A clip without its faces file is not sent as a picture or video
(text only): what is not known to be blurred does not leave.

Access log. Every clip opened, reviewed or deleted, with the account name the browser sends (the server
has no sign-in yet, so the name is the browser's word for it) or "telegram:<name>" / "system", in
data/clip_access.jsonl, newest last; Admins read it on the Clips page.
"""
import json
import os
import threading
import time

import cv2
import numpy as np

FACE_KP = (0, 1, 2, 3, 4)          # nose, eyes, ears
SHOULDER_KP = (5, 6)
KP_CONF = 0.3
HEAD_PER_FACE_SPAN = 1.6           # head width / the widest span of the face points seen (ear to ear)
HEAD_PER_SHOULDERS = 0.75          # head width / shoulder width
HEAD_MIN_PER_BOX = 0.3             # head width at least this share of the person box's width
MARGIN = 1.35                      # the box grown for the moments until the next analysis
NEAR_S = 0.35                      # a clip moment is blurred with the boxes this close to it (people move)

WHOLE = [[0.0, 0.0, 1.0, 1.0]]     # where the faces are is not known: the whole picture

VIEW_AGAIN_S = 60                  # the same account opening the same clip again within this: one entry
LOG_KEEP = 5000                    # entries kept in the access log


# ------------------------------------------------------------------ where the faces are
def faces_of(boxes, w, h):
    """A frame's people (server boxes: x1..y2 and keypoints normalized) -> [[x1, y1, x2, y2]] head boxes,
    normalized. A person whose face points are hidden (seen from behind) still gets one above the
    shoulders; one with no head or shoulder point, the top of the box: blur too much rather than too
    little."""
    out = []
    for b in boxes or ():
        try:
            bx1, by1, bx2, by2 = (float(b[k]) * s for k, s in (("x1", w), ("y1", h), ("x2", w), ("y2", h)))
        except (KeyError, TypeError, ValueError):
            continue
        kps = b.get("keypoints") or []
        pts = [(kps[i][0] * w, kps[i][1] * h) for i in FACE_KP if i < len(kps) and kps[i][2] >= KP_CONF]
        sh = [(kps[i][0] * w, kps[i][1] * h) for i in SHOULDER_KP if i < len(kps) and kps[i][2] >= KP_CONF]
        bw = max(1.0, bx2 - bx1)
        sw = abs(sh[0][0] - sh[1][0]) if len(sh) == 2 else 0.0
        if pts:
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            span = max(max(xs) - min(xs), max(ys) - min(ys))
            size = max(span * HEAD_PER_FACE_SPAN, sw * HEAD_PER_SHOULDERS, bw * HEAD_MIN_PER_BOX)
            cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        elif len(sh) == 2:
            size = max(sw * HEAD_PER_SHOULDERS * 1.2, bw * HEAD_MIN_PER_BOX)
            cx, cy = (sh[0][0] + sh[1][0]) / 2, (sh[0][1] + sh[1][1]) / 2 - size * 0.7
        else:
            size = min(bw, (by2 - by1) * 0.3)
            cx, cy = (bx1 + bx2) / 2, by1 + size / 2
        half = size * MARGIN / 2
        x1, y1, x2, y2 = max(0.0, cx - half), max(0.0, cy - half), min(w, cx + half), min(h, cy + half)
        if x2 - x1 >= 2 and y2 - y1 >= 2:
            out.append([round(x1 / w, 4), round(y1 / h, 4), round(x2 / w, 4), round(y2 / h, 4)])
    return out


def blur(img, rects):
    """Pixelate then smooth each normalized box of img, in place -> img."""
    h, w = img.shape[:2]
    for x1, y1, x2, y2 in rects or ():
        a, b = max(0, int(x1 * w)), max(0, int(y1 * h))
        c, d = min(w, int(np.ceil(x2 * w))), min(h, int(np.ceil(y2 * h)))
        if c - a < 2 or d - b < 2:
            continue
        roi = img[b:d, a:c]
        cells = (max(1, (c - a) // 10), max(1, (d - b) // 10))
        small = cv2.resize(roi, cells, interpolation=cv2.INTER_AREA)
        roi[:] = cv2.GaussianBlur(cv2.resize(small, (c - a, d - b), interpolation=cv2.INTER_NEAREST), (0, 0), 3)
    return img


def blur_jpeg(jpeg, rects):
    """JPEG bytes with these faces blurred -> JPEG bytes."""
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    return cv2.imencode(".jpg", blur(img, rects), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


# ------------------------------------------------------------------ a clip's faces
def faces_path(clip_path):
    return os.path.splitext(clip_path)[0] + ".faces.json"


def save_faces(clip_path, timeline):
    """timeline: [[t (s into the clip), rects]] in time order, an entry where the boxes change."""
    tmp = faces_path(clip_path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"version": 1, "frames": timeline}, f, separators=(",", ":"))
    os.replace(tmp, faces_path(clip_path))


def load_faces(clip_path):
    """-> the timeline, or None (no faces file: not known where the faces are)."""
    try:
        with open(faces_path(clip_path), encoding="utf-8") as f:
            return json.load(f)["frames"]
    except (OSError, ValueError, KeyError):
        return None


def rects_at(timeline, t):
    """The boxes to blur at t: those of every entry in force within NEAR_S of t."""
    out = []
    for k, (tk, rects) in enumerate(timeline):
        end = timeline[k + 1][0] if k + 1 < len(timeline) else float("inf")
        if tk <= t + NEAR_S and end >= t - NEAR_S:
            out.extend(rects)
    return out


def blurred_copy(clip_path, out_path=None):
    """The clip with its faces blurred, as a new MP4 -> its path, or None (no faces file, or the clip
    could not be read: then nothing is sent)."""
    import av
    timeline = load_faces(clip_path)
    if timeline is None or not os.path.isfile(clip_path):
        return None
    out_path = out_path or os.path.splitext(clip_path)[0] + ".telegram.mp4"
    try:
        with av.open(clip_path) as src, av.open(out_path, mode="w", options={"movflags": "faststart"}) as dst:
            vin = src.streams.video[0]
            rate = vin.average_rate or 15
            vout = dst.add_stream("libx264", rate=rate)
            vout.width, vout.height, vout.pix_fmt = vin.codec_context.width, vin.codec_context.height, "yuv420p"
            vout.options = {"crf": "28", "preset": "veryfast"}
            vout.codec_context.thread_count = 2
            for k, frame in enumerate(src.decode(vin)):
                t = float(frame.time) if frame.time is not None else k / float(rate)
                img = blur(frame.to_ndarray(format="bgr24"), rects_at(timeline, t))
                for packet in vout.encode(av.VideoFrame.from_ndarray(img, format="bgr24")):
                    dst.mux(packet)
            for packet in vout.encode():
                dst.mux(packet)
    except Exception as e:  # noqa: BLE001  a copy that fails is not sent
        print(f"[privacy] no blurred copy of {os.path.basename(clip_path)}: {e}")
        try:
            os.remove(out_path)
        except OSError:
            pass
        return None
    return out_path


def blurred_frame_at(clip_path, ms):
    """A frame of the clip at ms (the last one when beyond), faces blurred -> JPEG bytes, or None.
    The clip is decoded from its start, not sought: a seek lands on a nearby frame, and the face
    boxes of one moment on the picture of another can miss the faces."""
    import av
    timeline = load_faces(clip_path)
    if timeline is None:
        return None
    want = max(0, ms) / 1000
    img, t = None, 0.0
    try:
        with av.open(clip_path) as src:
            vin = src.streams.video[0]
            rate = float(vin.average_rate or 15)
            for k, frame in enumerate(src.decode(vin)):
                tk = float(frame.time) if frame.time is not None else k / rate
                if img is not None and tk > want:
                    break
                img, t = frame.to_ndarray(format="bgr24"), tk
    except Exception as e:  # noqa: BLE001  no picture: the text still goes
        print(f"[privacy] no picture from {os.path.basename(clip_path)}: {e}")
        return None
    if img is None:
        return None
    return cv2.imencode(".jpg", blur(img, rects_at(timeline, t)), [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


# ------------------------------------------------------------------ who opened which clip
class AccessLog:
    """data/clip_access.jsonl: {"at" (ms), "user", "action" (view, review, delete), "clipId", "clip"
    (camera and start time, so the entry still reads after the clip is gone), "detail"}."""

    def __init__(self, data_dir):
        self.path = os.path.join(data_dir, "clip_access.jsonl")
        self.lock = threading.Lock()
        self.entries = []
        try:
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    try:
                        self.entries.append(json.loads(line))
                    except ValueError:
                        pass
        except OSError:
            pass
        self.entries = self.entries[-LOG_KEEP:]

    def add(self, action, clip, user, detail=None, now=None):
        """One entry -> it, or None (the same account opened the same clip a moment ago)."""
        now = time.time() if now is None else now
        user = (str(user or "").strip()[:64]) or "unknown"
        cid = (clip or {}).get("id")
        entry = {"at": int(now * 1000), "user": user, "action": action, "clipId": cid,
                 "clip": _label(clip), "detail": detail}
        with self.lock:
            if action == "view":
                for e in reversed(self.entries):
                    if now * 1000 - e["at"] > VIEW_AGAIN_S * 1000:
                        break
                    if e["action"] == "view" and e["user"] == user and e["clipId"] == cid:
                        return None
            self.entries.append(entry)
            trim = len(self.entries) > LOG_KEEP * 1.2
            if trim:
                self.entries = self.entries[-LOG_KEEP:]
            try:
                if trim:
                    tmp = self.path + ".tmp"
                    with open(tmp, "w", encoding="utf-8") as f:
                        f.writelines(json.dumps(e, ensure_ascii=False) + "\n" for e in self.entries)
                    os.replace(tmp, self.path)
                else:
                    with open(self.path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            except OSError as e:
                print(f"[privacy] access log not written: {e}")
        return entry

    def recent(self, n=500):
        """The newest n entries, newest first."""
        with self.lock:
            return list(reversed(self.entries[-n:]))


def _label(clip):
    if not clip:
        return None
    at = clip.get("startedAt")
    when = time.strftime("%d/%m %H:%M:%S", time.localtime(at / 1000)) if at else ""
    return f"{clip.get('cameraName') or ''} {when}".strip() or None
