"""
server.py — the dashboard's server: what people pick up in front of the
cameras, and where they put it, for several cameras at once, around the clock.

    cameras (RTSP / HTTP-MJPEG, or USB on this machine)
        -> one CameraWorker each (cameras): every frame shown (--display-fps
           cap), the newest analysed (--camera-fps cap)
        -> one GPU engine for all (engine): YOLOv8-pose batched across
           cameras, ByteTrack per camera
        -> the item following (following, tracking/) beside the engine: when a
           hand picks something up and puts it down (Hands23),
           each item followed (follow): its path while held, where it was
           put down (or carried out of the picture)
        -> picture + people + items on the move to every browser that watches,
           and an H.264 clip on disk of each item's way, the path drawn on it
           (at most --clip-max-seconds)
    sensors (sensors): door, motion, EAS gate, shelf weight, temperature,
        humidity; simulated here or sent by a device (sensor_http: an ESP32
        POSTs readings, --sensor-http); a sensor linked to a camera makes
        it cut a clip when it triggers
    data (store, sensors): <data-dir>/cameras.json, clips.json, clips/...,
        sensors.json, sensor_events.jsonl

The browser is only a viewer: closing it changes nothing. Cameras run while
they are enabled.

Weights ship beside this file (model/: yolov8n-pose.pt and the item models of
tracking/item_models, downloaded on first use or ahead of time with
`python -m tracking.item_models --fetch`; --model-dir points elsewhere). The
hand model (Hands23) needs detectron2 and its weights in third_party/
(tracking/README.md). Python 3.12 with the packages in requirements.txt (CUDA
torch, ultralytics, PyAV, websockets):

    python -m venv .venv
    .venv\\Scripts\\pip install -r requirements.txt
    .venv\\Scripts\\python.exe server.py

NO SIGN-IN YET: anyone who can reach the port can change cameras and delete
clips. It listens on 127.0.0.1 by default; keep it that way until the server
checks accounts.

Protocol (WebSocket, JSON text + binary)
  Requests carry a "requestId"; the answer is
      {"type":"reply","requestId","ok":true,"data"} | {..."ok":false,"error"}
  in : list_cameras                      -> [camera + status]   (url has no password)
       save_camera {camera}              -> camera   (new if no id; "***" keeps the password;
                                            camera.tone: picture tone, nvr/tone.py)
       preview_tone {id, tone|null}      -> null     (show a tone on the running camera, unsaved)
       auto_tone {id}                    -> {warmth, tint}   (grey-world white balance)
       list_usb                          -> [{index, name, usedBy}]: cameras on this machine,
                                            in usb:N order (only listed, none switched on)
       delete_camera {id}                   clips stay
       watch {cameraIds}                    replaces the set this connection watches
       list_clips                        -> [clip], newest first
       get_clip {id}                     -> reply {size, mimeType} followed by ONE binary = the MP4
       review_clip {id, review, reviewedBy}   review: pending | confirmed | false_alarm
       delete_clip {id}
       delete_clips {ids}                -> {deleted, kept}: many at once (the Clips page's cleanup);
                                            clips reviewed Correct are kept
       list_sensors                      -> [sensor + topic, status, triggered, latest, history]
       save_sensor {sensor}              -> sensor   (type: door|motion|eas_gate|shelf_weight|
                                            temperature|humidity; feed: sim|external; cameraId: clip on trigger)
       get_sensor_token {id}             -> {token, url}: what a device needs (nvr/sensor_http; url null
                                            with --sensor-http off)
       delete_sensor {id} | trigger_sensor {id} (simulated: "Trigger now")
       list_sensor_events                -> [event], newest first
       get_notify                        -> {settings, tokenSet, bot, error, chats, kinds}: Telegram
                                            notifications (nvr/notify; the token stays in .env)
       save_notify {settings}            -> the same; test_notify {recipientId?} -> [{name, ok, error}]
       sensor_reading {sensorId, payload}   a device's reading (also without requestId);
           payload = the MQTT contract {"value", "unit"?, "battery"?, "ts"?}, topic anomaly/sensors/<id>
  out (pushed):
       camera_frame {cameraId, frameIndex, timestampMs, boxes, items} + ONE binary JPEG
           to watchers only, newest only: a slow viewer skips frames, never lags
       camera_status {cameraId, status}      status: state (connecting|live|error|disabled),
           error, fps, width, height, recording, lastFrameAt
       cameras_changed | clip_saved {clip} | clip_changed {clip} | clip_deleted {id}
       sensor_reading {reading, triggered} | sensor_status {sensorId, status} |
       sensor_event {event} | sensors_changed
       item_event {cameraId, event {t, type: pick|placed|carried_out|carried_in, item, person,
           x, y (0-1, or null), fromCamera}}   what happened to an item, for the Monitor's event log

  "Test connection" (one stream, its own session):
       start_session {source {kind: rtsp|usb, url, cameraId?}} -> session_started {sessionId}
       stream_frame {frameIndex, timestampMs, boxes, items} + JPEG (read by the server), error {message}
       end_session {sessionId}

Box: x1,y1,x2,y2,conf (normalized), trackId, keypoints (17 x [x, y, conf], normalized).
Clips carry trigger (item | sensor) and items (below, with pickOffsetMs / endOffsetMs
into the clip). A journey clip (an item carried from one camera's picture into
another's: one clip, cut from camera to camera) also carries cameraIds and
parts [{cameraId, cameraName, offsetMs}].

Item (camera_frame / stream_frame "items"): id (the same on every camera),
trackId (who holds / took it), state (held | placed | gone), certain, pickT /
endT (server clock, s; endT null while held), path ([[x, y], ...] normalized,
at most 80 points; its last point is the item now while held), end ([x, y]
where it ended, or null), box (the item's box or null), label (the detector's
guess), from (carried in from that camera, or null), endedIn (its way ended in
that camera, or null).

trackId (boxes and items) is the person's id on every camera the server runs
(tracking/identity: ReID), null while a new person is being looked at; a test
stream and --no-cross-camera keep the camera's own track ids.
"""

import argparse
import asyncio
import json
import os
import sys
import uuid
from collections import deque

# Clip notes are Vietnamese: a console or log file in another code page must
# not turn a print into an exception (a clip that never gets announced).
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass

# RTSP over TCP: UDP drops packets on busy networks and smears the picture. Set before
# anything imports cv2 (cameras below).
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import torch  # noqa: E402
import websockets  # noqa: E402

from nvr import positions  # noqa: E402
from nvr import privacy  # noqa: E402
from nvr import timing_log  # noqa: E402
from nvr.notify import Notifier, safe as safe_error  # noqa: E402
from nvr.tone import auto_balance as tone_auto_balance  # noqa: E402
from nvr.cameras import CameraWorker, ClipJoiner, StreamSource, describe, display_jpeg, list_usb_cameras  # noqa: E402
from nvr.sensor_http import SensorHttp  # noqa: E402
from nvr.sensors import SensorHub, SensorStore  # noqa: E402
from nvr.store import (STREAM_SCHEMES, USB_PATTERN, CameraStore, ClipStore,  # noqa: E402
                       json_default, public_camera, unredact)
from pose import engine  # noqa: E402
from tracking import following  # noqa: E402
from tracking import knobs  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "model")          # pose + item model weights
OUTBOX_LIMIT = 500           # queued JSON messages per viewer before the oldest go
ITEM_EVENTS_SHOWN = ("pick", "placed", "carried_out", "carried_in")   # item_event to the browsers
DROPPED_PRINTED = 5          # unsendable messages printed per viewer (the rest only counted)
RETENTION_EVERY_S = 3600
IDENTITIES_EVERY_S = 60       # how often what each person looks like is saved (tracking/identity)

sessions = {}                # "Test connection" sessions, by id


class Sender:
    """Serializes sends on one socket: a header and its binary must arrive
    back to back, whoever else is talking."""

    def __init__(self, ws):
        self.ws = ws
        self.lock = asyncio.Lock()

    async def json(self, payload):
        text = json.dumps(payload, default=json_default)    # before the lock: a bad payload sends nothing
        async with self.lock:
            await self.ws.send(text)

    async def pair(self, payload, binary):
        text = json.dumps(payload, default=json_default)
        async with self.lock:
            await self.ws.send(text)
            await self.ws.send(binary)


class Viewer:
    """One browser connection: what it watches, and a pump that sends it
    events in order and camera pictures newest-only."""

    def __init__(self, ws):
        self.send = Sender(ws)
        self.watching = set()
        self.outbox = deque(maxlen=OUTBOX_LIMIT)
        self.frames = {}             # camera id -> (header, jpeg), newest only
        self.wake = asyncio.Event()
        self.dropped = 0             # messages that could not be sent (printed the first few)
        self.task = asyncio.create_task(self._pump())

    def push(self, message):
        self.outbox.append(message)
        self.wake.set()

    def offer_frame(self, camera_id, header, jpeg):
        self.frames[camera_id] = (header, jpeg)
        self.wake.set()

    async def _pump(self):
        """A message that cannot be sent is dropped and printed (the first few
        times): it must never end the pump, or this browser keeps an open socket
        that gets no picture and no status again, frozen until a reload."""
        try:
            while True:
                await self.wake.wait()
                self.wake.clear()
                while self.outbox:
                    await self._try(self.send.json, self.outbox.popleft())
                frames, self.frames = self.frames, {}
                for header, jpeg in frames.values():
                    await self._try(self.send.pair, header, jpeg)
        except websockets.ConnectionClosed:
            pass
        except Exception as e:  # noqa: BLE001  close, so the browser reconnects
            print(f"[viewer] pump stopped: {e!r}; closing the connection")
            await self.send.ws.close(1011, "server error")

    async def _try(self, send, *args):
        try:
            await send(*args)
        except websockets.ConnectionClosed:
            raise
        except Exception as e:  # noqa: BLE001
            self.dropped += 1
            if self.dropped <= DROPPED_PRINTED:
                kind = args[0].get("type") if isinstance(args[0], dict) else "?"
                print(f"[viewer] dropped a {kind} message: {e!r}")


class Hub:
    """The cameras the server runs, and the browsers watching them."""

    def __init__(self, cameras, clips):
        self.cameras = cameras
        self.clips = clips
        self.access = privacy.AccessLog(clips.data_dir)   # who opened, reviewed, deleted which clip
        self.workers = {}            # camera id -> CameraWorker
        self.notifier = None         # nvr/notify.Notifier (Telegram), set in main()
        self.joiner = ClipJoiner(self)   # one clip per item journey across cameras
        self.viewers = set()
        self.sensors = None          # SensorHub, set in main()
        self.sensor_http = None      # nvr/sensor_http.SensorHttp (--sensor-http), set in main()

    def sensor_clip(self, camera_id, label, sensor_name):
        """A linked sensor fired: its camera cuts a clip, if it is running."""
        worker = self.workers.get(camera_id)
        return worker.sensor_clip(label, sensor_name) if worker else "camera off"

    # ------------------------------------------------------------ cameras
    def start_all(self):
        """Every enabled camera, up to --max-cameras (a cameras.json from an
        older version may have more on: the rest stay off until one is turned off)."""
        on = [c for c in self.cameras.all() if c["enabled"]]
        for camera in on[:self.cameras.max_running]:
            self._start(camera)
        for camera in on[self.cameras.max_running:]:
            print(f"[camera] {camera['name']} not started: over --max-cameras {self.cameras.max_running}")

    def _start(self, camera):
        print(f"[camera] start {camera['name']} ({describe(camera['url'])})")
        self.workers[camera["id"]] = CameraWorker(self, camera)

    async def _stop(self, cid):
        worker = self.workers.pop(cid, None)
        if worker:
            print(f"[camera] stop {worker.camera['name']}")
            await worker.stop()

    async def stop_all(self):
        for cid in list(self.workers):
            await self._stop(cid)
        await self.joiner.flush()

    async def apply(self, camera):
        """Bring the running worker in line with a saved camera."""
        worker = self.workers.get(camera["id"])
        if not camera["enabled"]:
            await self._stop(camera["id"])
        elif worker is None:
            self._start(camera)
        elif worker.camera["url"] != camera["url"]:
            await self._stop(camera["id"])
            self._start(camera)
        else:
            worker.rename(camera)
        self.broadcast({"type": "cameras_changed"})
        if not camera["enabled"]:
            self.publish_status(camera["id"], self.status_of(camera["id"]))

    def status_of(self, cid):
        worker = self.workers.get(cid)
        if worker:
            return dict(worker.status)
        return {"state": "disabled", "error": None, "fps": 0.0, "width": None,
                "height": None, "recording": False, "lastFrameAt": None}

    def view(self, camera):
        return {**public_camera(camera), "status": self.status_of(camera["id"])}

    def usb_owner(self, url):
        return next((w.camera for w in self.workers.values() if w.camera["url"] == url), None)

    # ------------------------------------------------------------ fan-out
    def broadcast(self, message):
        for viewer in self.viewers:
            viewer.push(message)
        if self.notifier is not None:            # what people should know on Telegram
            try:
                self.notifier.on_broadcast(message)
            except Exception as e:  # noqa: BLE001  a notification must never stop the server
                print(f"[notify] {safe_error(e)}")

    def on_item_events(self, worker, t, events, jpeg, items, faces=None):
        """A camera's item events of one analysed frame (cameras.CameraWorker):
        to every browser (the Monitor's event log) and to the notifier."""
        for ev in events:
            if ev["type"] in ITEM_EVENTS_SHOWN:
                self.broadcast({"type": "item_event", "cameraId": worker.id,
                                "event": {k: ev.get(k) for k in ("t", "type", "item", "no", "person", "x", "y", "fromCamera")}})
        if self.notifier is not None:
            try:
                self.notifier.on_item_events(worker, t, events, jpeg, items, faces)
            except Exception as e:  # noqa: BLE001
                print(f"[notify] {safe_error(e)}")

    def publish_frame(self, cid, header, jpeg):
        for viewer in self.viewers:
            if cid in viewer.watching:
                viewer.offer_frame(cid, header, jpeg)

    def publish_status(self, cid, status):
        self.broadcast({"type": "camera_status", "cameraId": cid, "status": status})

    def clip_saved(self, clip):
        self.broadcast({"type": "clip_saved", "clip": clip})

    async def expire_clips(self, keep_days):
        before = {c["id"]: c for c in self.clips.all()}
        removed = await asyncio.to_thread(self.clips.expire, keep_days)
        for cid in removed:
            self.access.add("delete", before.get(cid) or {"id": cid}, "system", f"older than {keep_days} days")
            self.broadcast({"type": "clip_deleted", "id": cid})
        if removed:
            print(f"[clips] removed {len(removed)} clip(s) older than {keep_days} days")


# ===========================================================================
# requests
# ===========================================================================
class RequestError(Exception):
    """A request the user can fix; the message goes back as is."""


async def handle_request(hub, viewer, msg):
    kind = msg["type"]
    if kind == "list_cameras":
        return [hub.view(c) for c in hub.cameras.all()]
    if kind == "save_camera":
        try:
            camera = hub.cameras.save(msg.get("camera") or {})
        except ValueError as e:
            raise RequestError(str(e))
        await hub.apply(camera)
        return hub.view(camera)
    if kind in ("preview_tone", "auto_tone"):
        # a camera's picture tone (nvr/tone.py): preview_tone shows a tone on the running
        # camera without saving it (null: back to the saved one); auto_tone suggests the
        # warmth and tint that make its picture's greys grey
        worker = hub.workers.get(msg.get("id"))
        if worker is None:
            raise RequestError("The camera is not running: turn it on to adjust its picture.")
        if kind == "preview_tone":
            worker.source.set_tone(msg.get("tone") if msg.get("tone") is not None else worker.camera.get("tone"))
            return None
        got = tone_auto_balance(worker.source.raw)
        if got is None:
            raise RequestError("Too little grey or white in the picture to balance it by itself.")
        return got
    if kind == "delete_camera":
        await hub._stop(msg.get("id"))
        hub.cameras.delete(msg.get("id"))
        hub.sensors.camera_deleted(msg.get("id"))
        hub.broadcast({"type": "cameras_changed"})
        return None
    # ---------- sensors
    if kind == "list_sensors":
        return hub.sensors.list()
    if kind == "list_sensor_events":
        return hub.sensors.recent_events()
    if kind == "get_sensor_token":
        try:
            token = hub.sensors.token_of(msg.get("id"))
        except ValueError as e:
            raise RequestError(str(e)) from None
        return {"token": token, "url": hub.sensor_http.url() if hub.sensor_http else None}
    if kind in ("save_sensor", "delete_sensor", "trigger_sensor", "sensor_reading"):
        try:
            if kind == "save_sensor":
                return hub.sensors.save(msg.get("sensor") or {})
            if kind == "delete_sensor":
                hub.sensors.delete(msg.get("id"))
                return None
            if kind == "trigger_sensor":
                hub.sensors.force_trigger(msg.get("id"))
                return None
            return hub.sensors.ingest(msg.get("sensorId"), msg.get("payload"))
        except ValueError as e:
            raise RequestError(str(e))
    if kind == "list_usb":
        names = await asyncio.to_thread(list_usb_cameras)
        used = {c["url"]: c["name"] for c in hub.cameras.all() if c["source"] == "usb"}
        return [{"index": i, "name": n, "usedBy": used.get(f"usb:{i}")} for i, n in enumerate(names)]
    if kind == "watch":
        viewer.watching = {str(c) for c in (msg.get("cameraIds") or [])}
        return sorted(viewer.watching)
    if kind == "list_clips":
        return hub.clips.all()
    if kind == "review_clip":
        try:
            clip = hub.clips.review(msg.get("id"), msg.get("review"), msg.get("reviewedBy"))
        except ValueError as e:
            raise RequestError(str(e))
        hub.access.add("review", clip, msg.get("reviewedBy"), clip.get("review"))
        hub.broadcast({"type": "clip_changed", "clip": clip})
        return clip
    if kind == "delete_clip":
        clip = hub.clips.get(msg.get("id"))
        if hub.clips.delete(msg.get("id")):
            hub.access.add("delete", clip, msg.get("by"))
            hub.broadcast({"type": "clip_deleted", "id": msg.get("id")})
        return None
    if kind == "delete_clips":
        ids = msg.get("ids")
        if not isinstance(ids, list):
            raise RequestError("Send the ids of the clips to delete.")
        before = {c["id"]: c for c in hub.clips.all()}
        deleted, kept = hub.clips.delete_many(ids)
        for cid in deleted:
            hub.access.add("delete", before.get(cid) or {"id": cid}, msg.get("by"))
            hub.broadcast({"type": "clip_deleted", "id": cid})
        return {"deleted": deleted, "kept": kept}
    if kind == "list_clip_access":
        return hub.access.recent(int(msg.get("limit") or 500))
    if kind == "get_notify":
        return hub.notifier.view()
    if kind == "save_notify":
        try:
            return hub.notifier.save(msg.get("settings"))
        except ValueError as e:
            raise RequestError(str(e))
    if kind == "test_notify":
        try:
            return await hub.notifier.test(msg.get("recipientId"))
        except ValueError as e:
            raise RequestError(str(e))
    raise RequestError(f"unknown request: {kind}")


async def send_clip(hub, viewer, msg):
    clip = hub.clips.get(msg.get("id"))
    path = hub.clips.file_path(clip) if clip else None
    if not path or not os.path.exists(path):
        await viewer.send.json({"type": "reply", "requestId": msg["requestId"], "ok": False,
                                "error": "The video file is missing on the server."})
        return
    data = await asyncio.to_thread(lambda: open(path, "rb").read())
    hub.access.add("view", clip, msg.get("by"))
    await viewer.send.pair({"type": "reply", "requestId": msg["requestId"], "ok": True,
                            "data": {"size": len(data), "mimeType": clip["mimeType"]}}, data)


# ===========================================================================
# "Test connection": one stream, read by the server, on its own session
# ===========================================================================
async def pump_stream(send, sess, source):
    """A server-read test stream: newest frame -> the engine -> JPEG + people back."""
    seen, reported = 0, None
    while True:
        seq, frame, t, error = await asyncio.to_thread(source.next, seen, 1.0)
        if error != reported:
            reported = error
            if error:
                await send.json({"type": "error", "message": error})
        if seq == seen or frame is None:
            continue
        seen = seq
        out = await asyncio.wrap_future(engine.engine.submit(sess, t, frame))
        if out is None:
            continue
        if following.enabled():
            await asyncio.to_thread(following.apply, sess, t, frame, out)
        ts_ms = int(t * 1000)
        jpeg = await asyncio.to_thread(display_jpeg, frame)
        await send.pair({"type": "stream_frame", "frameIndex": seq, "timestampMs": ts_ms,
                         "boxes": out["boxes"], "items": out.get("items") or []}, jpeg)


# ===========================================================================
# connection handler
# ===========================================================================
def make_handler(hub):
    async def handle(ws):
        peer = getattr(ws, "remote_address", "?")
        viewer = Viewer(ws)
        hub.viewers.add(viewer)
        send = viewer.send
        mine = {}                    # test session id -> (StreamSource, task)

        async def send_err(m):
            await send.json({"type": "error", "message": m})

        def end(sid):
            stream = mine.pop(sid, None)
            sessions.pop(sid, None)
            if stream:
                source, task = stream
                source.stop()
                task.cancel()

        try:
            async for message in ws:
                if isinstance(message, (bytes, bytearray)):
                    await send_err("unexpected binary message")
                    continue
                try:
                    msg = json.loads(message)
                except Exception:
                    await send_err("malformed JSON")
                    continue
                kind = msg.get("type")

                # ---------- requests (camera wall, cameras, clips) ----------
                if "requestId" in msg:
                    if kind == "get_clip":
                        await send_clip(hub, viewer, msg)
                        continue
                    try:
                        data = await handle_request(hub, viewer, msg)
                        await send.json({"type": "reply", "requestId": msg["requestId"], "ok": True, "data": data})
                    except RequestError as e:
                        await send.json({"type": "reply", "requestId": msg["requestId"], "ok": False, "error": str(e)})
                    continue

                # ---------- "Test connection" ----------
                if kind == "start_session":
                    source = msg.get("source") or {}
                    url = str(source.get("url") or "")
                    # Testing a saved camera: the browser only has its URL with ***.
                    saved = hub.cameras.get(source.get("cameraId")) if source.get("cameraId") else None
                    if saved and source.get("kind") == "rtsp":
                        url = unredact(url, saved["url"])
                    if source.get("kind") not in ("rtsp", "usb"):
                        await send_err("a test session reads an rtsp or usb source")
                        continue
                    if source.get("kind") == "rtsp" and not url.lower().startswith(STREAM_SCHEMES):
                        await send_err("camera URL must start with rtsp://, rtsps://, http:// or https://")
                        continue
                    if source.get("kind") == "usb":
                        if not USB_PATTERN.match(url):
                            await send_err("pick a USB camera number from 0 to 9")
                            continue
                        owner = hub.usb_owner(url)
                        if owner and saved and owner["id"] == saved["id"]:
                            await send_err(f'"{owner["name"]}" is running: its picture is on the Monitor page')
                            continue
                        if owner:
                            await send_err(f'{describe(url)} is in use by "{owner["name"]}": '
                                           "its picture is on the Monitor page")
                            continue
                    sid = uuid.uuid4().hex[:12]
                    sess = await asyncio.to_thread(engine.Session, sid)
                    sessions[sid] = sess
                    stream = StreamSource(url)
                    mine[sid] = (stream, asyncio.create_task(pump_stream(send, sess, stream)))
                    print(f"[session] started {sid} reading {describe(url)}")
                    await send.json({"type": "session_started", "sessionId": sid})

                elif kind == "sensor_reading":
                    # a device (or an MQTT bridge) pushing one reading, no reply wanted
                    try:
                        hub.sensors.ingest(msg.get("sensorId"), msg.get("payload"))
                    except ValueError as e:
                        await send_err(f"sensor reading refused: {e}")

                elif kind == "end_session":
                    sid = msg.get("sessionId")
                    if sid in mine:
                        end(sid)
                        print(f"[session] ended {sid}")

                else:
                    await send_err(f"unknown message type: {kind}")

        except websockets.ConnectionClosed:
            pass
        finally:
            for sid in list(mine):
                end(sid)
            hub.viewers.discard(viewer)
            viewer.task.cancel()
            print(f"[-] disconnected {peer}")

    return handle


# ===========================================================================
def parse_args(argv=None):
    """The server's options (also tools/run_cameras.py's). -> argparse.Namespace"""
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", default=MODEL_DIR,
                   help="pose and item model weights (yolov8n-pose.pt, YOLOE, VitTrack, ReID)")
    p.add_argument("--yolo-weights", help="pose model (default: <model-dir>/yolov8n-pose.pt)")
    p.add_argument("--pose-trt", action="store_true",
                   help="run the pose model as the TensorRT engine tools/export_trt.py built "
                        "(<model-dir>/yolov8n-pose.engine)")
    p.add_argument("--host", default="127.0.0.1",
                   help="keep 127.0.0.1 until the server checks accounts")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--sensor-http", metavar="HOST:PORT", default="0.0.0.0:8766",
                   help="where sensor devices (an ESP32 on the Wi-Fi) send readings over plain HTTP "
                        "(nvr/sensor_http): readings only, each with its sensor's token, so it faces the "
                        "LAN while the WebSocket stays on --host; 'off' to close it")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--conf", type=float, default=0.4, help="person detection confidence")
    # The item following (following, tracking/).
    p.add_argument("--no-follow", dest="follow", action="store_false",
                   help="do not follow items (pose and tracking only, no item clips)")
    p.add_argument("--no-item-models", dest="item_models", action="store_false",
                   help="follow items by the hand only, without YOLOE / VitTrack "
                        "(tracking/item_models; weights in --model-dir)")
    p.add_argument("--item-keep", type=float, default=120.0,
                   help="seconds an item stays drawn after it was put down (as a numbered dot)")
    p.add_argument("--no-log-positions", dest="log_positions", action="store_false",
                   help="do not write where each item in hand is, every frame, to "
                        "<data-dir>/positions/<day>.csv")
    p.add_argument("--item-path-keep", type=float, default=3.0,
                   help="seconds an item's way stays drawn after it was put down / carried out")
    p.add_argument("--item-path-step", type=float, default=0.5,
                   help="an item's way gets a new point only once the item went this far (torso "
                        "lengths, at most 6%% of the picture height) or stopped somewhere new; moving it "
                        "back and forth on one spot draws one line, not a scribble. 0: every point")
    p.add_argument("--item-path-dwell", type=float, default=1.0,
                   help="seconds an item stays on a spot to count as stopped there (--item-path-step)")
    p.add_argument("--item-label", default="Item moved", help="label of an item clip")
    p.add_argument("--reid-model", default="x0_25", choices=("x0_25", "x0_5", "x0_75", "x1_0"),
                   help="width of the ReID model (OSNet-AIN): x0_25 is the lightest, x1_0 tells people "
                        "dressed alike apart a little better")
    p.add_argument("--debug-identity", action="store_true",
                   help="print every decision about who a new person is, and how close the looks were")
    p.add_argument("--no-cross-camera", dest="cross_camera", action="store_false",
                   help="ids per camera: no ReID (tracking/reid_model), an item carried into another "
                        "camera's picture is not followed there, one clip per camera")
    p.add_argument("--ablate", default="",
                   help="experiments: turn these rules off, comma-separated (tracking/knobs.py: "
                        "vittrack, yoloe, dualbg, handstill, hysteresis, rejoin, ownbody, overlap)")
    p.add_argument("--set", nargs="*", default=[], metavar="SECTION.NAME=VALUE",
                   help="experiments: change a threshold, e.g. hands.hold_on=0.6 follow.move_min=0.5 "
                        "item_tracker.REJOIN_S=5 (tracking/knobs.py)")
    p.add_argument("--sync-models", action="store_true",
                   help="experiments, offline (tools/run_cameras.py): Hands23, YOLOE, ReID and the item "
                        "names run inline, so a recording gives the same results every run")
    p.add_argument("--timing-log", metavar="FILE",
                   help="one JSON line per analysed frame (frame age, result ready, ms per step) and "
                        "frames sent / analysed / shown per camera every 5 s (nvr/timing_log.py; "
                        "tools/latency_report.py sums it up)")
    p.add_argument("--debug-timing", action="store_true",
                   help="every 5 s per camera: fps and the median / max ms of each step "
                        "(engine = pose + tracking, items = item following, jpeg)")
    # Dashboard and cameras.
    p.add_argument("--camera-fps", type=float, default=15,
                   help="frames per second each camera is analysed at (the GPU is shared)")
    p.add_argument("--display-fps", type=float, default=25,
                   help="frames per second each camera is shown at on the Monitor, up to what it "
                        "sends (its own loop: the picture never waits for the analysis); the ring "
                        "and clips keep --camera-fps of them (memory, file size)")
    p.add_argument("--no-overlap", dest="overlap", action="store_false",
                   help="each camera's frame goes through pose and then the item following before the "
                        "next frame's pose starts (as before 2026-12-05); by default the next frame's pose "
                        "runs while the item following works on the frame before")
    p.add_argument("--batch-wait-ms", type=float, default=4,
                   help="how long a GPU round waits for other cameras' frames")
    p.add_argument("--clip-seconds", type=float, default=10,
                   help="length of a sensor-triggered clip")
    p.add_argument("--clip-max-seconds", type=float, default=180,
                   help="longest an item clip may run before it is cut and a new one starts")
    p.add_argument("--data-dir", default=os.path.join(HERE, "data"),
                   help="cameras.json, clips.json and the clip videos")
    p.add_argument("--max-cameras", type=int, default=2,
                   help="cameras that may run at once; they share the GPU, and the hand model "
                        "(~150 ms a look, ~4 a second per camera) runs out of it first")
    p.add_argument("--keep-days", type=int, default=30,
                   help="delete clips older than this (confirmed ones stay); 0 = keep all")
    a = p.parse_args(argv)
    knobs.configure(a.ablate, a.set, a.sync_models)
    timing_log.open_log(a.timing_log)
    if a.timing_log:
        a.debug_timing = True        # the ms per step inside the item following

    a.model_dir = os.path.abspath(a.model_dir)
    a.yolo_weights = a.yolo_weights or os.path.join(a.model_dir, "yolov8n-pose.pt")
    if a.pose_trt:
        engine_file = os.path.splitext(a.yolo_weights)[0] + ".engine"
        if not os.path.isfile(engine_file):
            raise SystemExit(f"--pose-trt: no {engine_file}; build it with tools/export_trt.py (server stopped)")
        a.yolo_weights = engine_file
    a.quantize = 16 if a.device.startswith("cuda") else None  # FP16 pose inference on GPU
    return a


def load_models(a):
    """The pose engine and, unless --no-follow, the item following's models, warmed up."""
    if a.follow:
        try:
            following.load()
        except ImportError as e:
            raise SystemExit(str(e))
    engine.load(a)
    if a.follow and a.item_models:
        following.preload_vision()
    if a.follow:
        following.preload_hands()
        if a.cross_camera:
            following.preload_reid()


async def main():
    a = parse_args()
    load_models(a)
    os.makedirs(a.data_dir, exist_ok=True)
    following.load_identities()          # everyone keeps their id across a restart
    hub = Hub(CameraStore(a.data_dir, a.max_cameras), ClipStore(a.data_dir))

    print(f"pose: {a.yolo_weights}  device={a.device}  camera_fps={a.camera_fps}  display_fps={a.display_fps}")
    if a.follow:
        print(f"items: followed anywhere in the picture, kept {a.item_keep:.0f}s; "
              "picks / put-downs: Hands23; item boxes: "
              + ("YOLOE-11s-pf + VitTrack" if a.item_models else "off, by the hand only"))
    else:
        print("items: not followed")
    if a.follow:
        print("across cameras: " + ("one id per person (ReID OSNet-AIN) and per item; an item's journey "
                                    "is one clip" if a.cross_camera else "off, ids per camera"))
    print(f"data: {a.data_dir}")
    if a.host not in ("127.0.0.1", "localhost", "::1"):
        print("WARNING: no sign-in yet; anyone on the network can change cameras and delete clips")

    hub.sensors = SensorHub(a.data_dir, SensorStore(a.data_dir), hub.broadcast, hub.sensor_clip,
                            lambda cid: hub.cameras.get(cid) is not None)
    hub.notifier = Notifier(hub, a.data_dir, HERE)
    hub.notifier.start()
    hub.start_all()
    hub.sensors.start()
    if a.sensor_http and a.sensor_http.lower() != "off":
        host, _, port = a.sensor_http.rpartition(":")
        hub.sensor_http = SensorHttp(hub.sensors, asyncio.get_running_loop(), host or "0.0.0.0", int(port))
        hub.sensor_http.start()
    await hub.expire_clips(a.keep_days)

    async def retention():
        while True:
            await asyncio.sleep(RETENTION_EVERY_S)
            await hub.expire_clips(a.keep_days)

    async def remember():
        while True:
            await asyncio.sleep(IDENTITIES_EVERY_S)
            await asyncio.to_thread(following.save_identities)

    keeper = asyncio.create_task(retention())
    rememberer = asyncio.create_task(remember())
    print(f"listening ws://{a.host}:{a.port}")
    try:
        # compression=None: no permessage-deflate. Nearly everything sent is JPEG (already
        # compressed): deflating it cost ~7 % of the server's CPU (py-spy, 2026-12-05) for nothing
        async with websockets.serve(make_handler(hub), a.host, a.port, max_size=None, compression=None):
            await asyncio.Future()
    finally:
        keeper.cancel()
        rememberer.cancel()
        await hub.notifier.stop()
        if hub.sensor_http:
            hub.sensor_http.stop()
        await hub.sensors.stop()
        await hub.stop_all()     # clips being recorded are written out
        following.save_identities()
        positions.close_all()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
