"""
store.py — what the server keeps on disk, as plain JSON next to the clips:

    <data>/cameras.json               registered cameras
    <data>/clips.json                 evidence clip index (newest last)
    <data>/clips/<camera>/<day>/<time>_<id>.mp4

Writes go to a temp file and are renamed over the old one, so a crash never
leaves half a file. Camera passwords live only here: whatever leaves the
server has them as ***.
"""

import json
import os
import re
import shutil
import threading
import time
import uuid
from urllib.parse import quote
from nvr.tone import clean_tone

STREAM_SCHEMES = ("rtsp://", "rtsps://", "http://", "https://")  # http(s): MJPEG cameras
USB_PATTERN = re.compile(r"^usb:(\d)$")
_CREDENTIALS = re.compile(r"(//[^/@:]+:)([^/@]*)@")
_REDACTED = re.compile(r"(//[^/@:]+:)\*\*\*@")
REVIEWS = ("pending", "confirmed", "false_alarm")


def encode_credentials(url):
    """rtsp://admin:p@ss@10.0.0.5/live -> rtsp://admin:p%40ss@10.0.0.5/live.
    A raw @ (or / ? #) in the password leaves two readings of the address:
    redact() would show the part after the first @, and not every reader splits
    it at the last one. FFmpeg decodes %40 back (checked on a Tapo C200).
    Already encoded addresses come back unchanged."""
    url = url or ""
    if "://" not in url or USB_PATTERN.match(url):
        return url
    scheme, rest = url.split("://", 1)
    if "@" not in rest:
        return url
    userinfo, host = rest.rsplit("@", 1)
    return f"{scheme}://{quote(userinfo, safe=':%!$&()*+,;=' + chr(39))}@{host}"


def redact(url):
    """rtsp://admin:secret@10.0.0.5/live -> rtsp://admin:***@10.0.0.5/live"""
    return _CREDENTIALS.sub(r"\1***@", url or "")


def unredact(edited, saved):
    """A *** left in an edited URL keeps the saved password."""
    m = _CREDENTIALS.search(saved or "")
    if not m:
        return edited
    return _REDACTED.sub(lambda r: f"{r.group(1)}{m.group(2)}@", edited)


def json_default(o):
    """json's fallback for numpy numbers and arrays (a model's float32 box):
    written as plain numbers instead of a TypeError."""
    if hasattr(o, "dtype") and hasattr(o, "tolist"):
        return o.tolist()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def _write_json(path, data):
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1, default=json_default)
    os.replace(tmp, path)


def _read_json(path, default):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return default


class CameraStore:
    """Registered cameras: {id, name, location, source (rtsp|usb), url,
    enabled, note, createdAt}."""

    def __init__(self, data_dir, max_running=2):
        self.path = os.path.join(data_dir, "cameras.json")
        self.lock = threading.Lock()
        self.cameras = _read_json(self.path, [])
        # older versions saved a password's @ as typed: encode it once, here
        changed = False
        for c in self.cameras:
            if c.get("source") == "rtsp" and encode_credentials(c["url"]) != c["url"]:
                c["url"] = encode_credentials(c["url"])
                changed = True
        if changed:
            _write_json(self.path, self.cameras)
        # cameras turned on at once: they share one GPU (the hand model, ~150 ms
        # a look, is what runs out first; see tracking/README.md)
        self.max_running = max_running

    def all(self):
        with self.lock:
            return [dict(c) for c in self.cameras]

    def get(self, cid):
        with self.lock:
            return next((dict(c) for c in self.cameras if c["id"] == cid), None)

    def save(self, incoming):
        """Create or update from a browser's form -> the stored camera. On an
        update, fields left out keep their stored value. Raises ValueError with
        a message meant for the user."""
        with self.lock:
            old = next((c for c in self.cameras if c["id"] == incoming.get("id")), None)
            if incoming.get("id") and old is None:
                raise ValueError("That camera no longer exists.")
            incoming = {**(old or {}), **{k: v for k, v in incoming.items() if v is not None}}
            name = str(incoming.get("name") or "").strip()
            if not name:
                raise ValueError("Give the camera a name.")
            source = incoming.get("source")
            url = str(incoming.get("url") or "").strip()
            if source == "rtsp":
                url = encode_credentials(unredact(url, old["url"] if old else None))
                if not url.lower().startswith(STREAM_SCHEMES):
                    raise ValueError("The stream address must start with rtsp://, rtsps://, http:// or https://.")
            elif source == "usb":
                if not USB_PATTERN.match(url):
                    raise ValueError("Pick a USB camera number from 0 to 9.")
                clash = next((c for c in self.cameras if c["url"] == url and c is not old), None)
                if clash:
                    raise ValueError(f'USB camera {url[4:]} is already used by "{clash["name"]}".')
            else:
                raise ValueError("Pick a source: RTSP or USB.")
            enabled = bool(incoming.get("enabled", True))
            running = [c for c in self.cameras if c["enabled"] and c is not old]
            if enabled and len(running) >= self.max_running:
                raise ValueError(f"At most {self.max_running} cameras run at once (they share one GPU). "
                                 f"Turn {'one' if len(running) == 1 else 'another'} off first, or save this one off.")
            camera = {
                "id": old["id"] if old else uuid.uuid4().hex[:12],
                "name": name,
                "location": str(incoming.get("location") or "").strip(),
                "source": source,
                "url": url,
                "enabled": enabled,
                "note": str(incoming.get("note") or "").strip(),
                "createdAt": old["createdAt"] if old else int(time.time() * 1000),
            }
            tone = clean_tone(incoming.get("tone"))   # the picture's tone, set by hand (nvr/tone.py)
            if tone:
                camera["tone"] = tone
            self.cameras = [camera if c is old else c for c in self.cameras] if old else [*self.cameras, camera]
            _write_json(self.path, self.cameras)
            return dict(camera)

    def delete(self, cid):
        with self.lock:
            self.cameras = [c for c in self.cameras if c["id"] != cid]
            _write_json(self.path, self.cameras)


def public_camera(camera):
    """What a browser may see: no password."""
    # zones / checkoutZones: left in cameras.json by older versions, no longer used
    shown = {k: v for k, v in camera.items() if k not in ("zones", "checkoutZones")}
    return {**shown, "url": redact(camera["url"])}


def _remove_clip_files(path):
    """A clip's video and the faces file next to it (nvr/privacy)."""
    for f in (path, os.path.splitext(path)[0] + ".faces.json"):
        try:
            os.remove(f)
        except FileNotFoundError:
            pass


class ClipStore:
    """Evidence clips: metadata in clips.json, video under clips/."""

    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.path = os.path.join(data_dir, "clips.json")
        self.lock = threading.Lock()
        self.clips = _read_json(self.path, [])

    def file_path(self, clip):
        return os.path.join(self.data_dir, clip["file"])

    def new_file(self, camera_id, started_at_ms):
        """-> (clip id, relative path) for a clip about to be written."""
        cid = uuid.uuid4().hex[:12]
        lt = time.localtime(started_at_ms / 1000)
        rel = os.path.join("clips", camera_id, time.strftime("%Y-%m-%d", lt),
                           f"{time.strftime('%H%M%S', lt)}_{cid[:6]}.mp4")
        os.makedirs(os.path.dirname(os.path.join(self.data_dir, rel)), exist_ok=True)
        return cid, rel

    def add(self, clip):
        with self.lock:
            self.clips.append(clip)
            _write_json(self.path, self.clips)

    def all(self):
        """Newest first, without the server-side file path."""
        with self.lock:
            return [public_clip(c) for c in sorted(self.clips, key=lambda c: -c["startedAt"])]

    def get(self, cid):
        with self.lock:
            return next((dict(c) for c in self.clips if c["id"] == cid), None)

    def review(self, cid, review, reviewer):
        if review not in REVIEWS:
            raise ValueError("Pick a review.")
        with self.lock:
            clip = next((c for c in self.clips if c["id"] == cid), None)
            if clip is None:
                raise ValueError("That clip no longer exists.")
            reviewed = review != "pending"
            clip.update(review=review,
                        reviewedBy=(str(reviewer or "")[:64] or None) if reviewed else None,
                        reviewedAt=int(time.time() * 1000) if reviewed else None)
            _write_json(self.path, self.clips)
            return public_clip(clip)

    def delete(self, cid):
        with self.lock:
            clip = next((c for c in self.clips if c["id"] == cid), None)
            if clip is None:
                return False
            self.clips = [c for c in self.clips if c is not clip]
            _write_json(self.path, self.clips)
        _remove_clip_files(self.file_path(clip))
        return True

    def delete_many(self, ids):
        """Delete these clips with one write of clips.json, except the ones
        reviewed Correct (kept: they are what the review is for).
        -> (deleted ids, kept ids); ids that no longer exist are in neither."""
        wanted = {str(i) for i in ids or []}
        with self.lock:
            gone = [c for c in self.clips if c["id"] in wanted and c["review"] != "confirmed"]
            kept = [c["id"] for c in self.clips if c["id"] in wanted and c["review"] == "confirmed"]
            if gone:
                drop = {id(c) for c in gone}
                self.clips = [c for c in self.clips if id(c) not in drop]
                _write_json(self.path, self.clips)
        for clip in gone:
            _remove_clip_files(self.file_path(clip))
        return [c["id"] for c in gone], kept

    def expire(self, keep_days):
        """Drop clips older than keep_days, except confirmed thefts -> ids removed."""
        if keep_days <= 0:
            return []
        cutoff = (time.time() - keep_days * 86400) * 1000
        old = [c["id"] for c in self.all() if c["startedAt"] < cutoff and c["review"] != "confirmed"]
        for cid in old:
            self.delete(cid)
        # empty day folders left behind
        root = os.path.join(self.data_dir, "clips")
        for dirpath, dirnames, filenames in sorted(os.walk(root), reverse=True):
            if dirpath != root and not dirnames and not filenames:
                shutil.rmtree(dirpath, ignore_errors=True)
        return old


def public_clip(clip):
    return {k: v for k, v in clip.items() if k != "file"}
