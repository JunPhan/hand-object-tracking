"""
notify.py — tell people on Telegram what they need to know, and only that.

A lab sees many picks and put-downs an hour, some of them wrong: a message
for each would be muted within a day. So only these, each as it happens:

    gone         an item carried out of every camera (its journey ended
                 "gone": the holder did not show up in another camera
                 within the wait); with a picture and the clip, sent
                 GONE_CONFIRM_S later unless the item is back in a hand
    after_hours  someone picked something up outside working hours
    sensor       a sensor triggered (door, EAS gate, shelf weight, too hot /
                 humid / dry...), with the linked camera's picture; a
                 temperature or humidity back within limits, and for how long
                 it was not
    system       a camera without picture, or a sensor device without
                 readings, for --offlineMinutes; the disk getting full, the
                 server started / stopped

and once a day a digest: picks and put-downs per camera, items carried out,
items not put back where they were taken from, clips still to review, and
each temperature / humidity sensor's lowest, highest and minutes out of limits.

Who gets what is in <data-dir>/notify.json (the Notifications page): each
recipient is a Telegram chat (a person who sent /start to the bot, or a group
the bot is in) with the kinds it wants, pictures or text only, and quiet hours
(messages then arrive without a sound). The same kind for the same camera or
sensor goes out at most once per cooldown; what was held back is counted in
the next one. A clip's message has Correct / Wrong buttons: the review is
saved as from the Clips page.

The bot token is a secret: TELEGRAM_BOT_TOKEN in the environment or in
back-end/.env, never in notify.json. Pictures and clips of people leave the
lab for Telegram's servers: a recipient can get text only.
"""

import asyncio
import html
import json
import os
import re
import shutil
import threading
import time
from collections import defaultdict, deque

import cv2
import numpy as np

from nvr import privacy

KINDS = ("gone", "after_hours", "sensor", "system", "digest")
CLIMATE = {"temperature": ("Nhiệt độ", "°C"), "humidity": ("Độ ẩm", "%")}   # sensor type -> (words, unit)


def _num(v):
    """26.4 -> "26,4"; 61.0 -> "61" (Vietnamese decimals)."""
    return f"{v:.1f}".rstrip("0").rstrip(".").replace(".", ",") if isinstance(v, (int, float)) else str(v)
KIND_VI = {"gone": "món bị mang ra khỏi mọi camera", "after_hours": "lấy đồ ngoài giờ",
           "sensor": "cảm biến kích hoạt", "system": "sự cố hệ thống", "digest": "tóm tắt cuối ngày"}
API = "https://api.telegram.org/bot{token}/{method}"
_TOKEN_RE = re.compile(r"bot\d+:[A-Za-z0-9_-]+")


def safe(e):
    """An error's text with the bot token cut out (a failed request prints its URL)."""
    return _TOKEN_RE.sub("bot<token>", str(e))
VIDEO_MAX_BYTES = 45 * 1024 * 1024        # Telegram bots may send up to 50 MB
WATCH_EVERY_S = 30.0
CHATS_KEPT = 20
GONE_CONFIRM_S = 60.0     # a "carried out" waits this long, and is dropped if the item is back in a
                          # hand meanwhile: a holder the pose model lost behind a chair "left" the
                          # picture, and was back with it 27 s later (2026-11-19)

DEFAULTS = {
    "enabled": False,
    "afterHours": {"from": "22:00", "to": "06:00", "weekends": True},
    "digestAt": "20:00",
    "offlineMinutes": 2,
    "diskMinGb": 5,
    "cooldownMinutes": 5,
    "recipients": [],
}


# ------------------------------------------------------------------ settings
def _hhmm(s, default):
    try:
        h, m = (int(v) for v in str(s).split(":"))
        if 0 <= h < 24 and 0 <= m < 60:
            return f"{h:02d}:{m:02d}"
    except (ValueError, TypeError):
        pass
    return default


def _in_window(lt, start, end):
    """Is local time lt (struct_time) within [start, end) ("HH:MM"), across midnight?"""
    if not start or not end or start == end:
        return False
    now = lt.tm_hour * 60 + lt.tm_min
    a = int(start[:2]) * 60 + int(start[3:])
    b = int(end[:2]) * 60 + int(end[3:])
    return a <= now < b if a < b else now >= a or now < b


def clean_settings(raw):
    """What the Notifications page sent -> settings, every field checked. Raises ValueError."""
    if not isinstance(raw, dict):
        raise ValueError("Settings must be an object.")
    s = json.loads(json.dumps(DEFAULTS))
    s["enabled"] = bool(raw.get("enabled", s["enabled"]))
    ah = raw.get("afterHours") or {}
    s["afterHours"] = {"from": _hhmm(ah.get("from"), "22:00"), "to": _hhmm(ah.get("to"), "06:00"),
                       "weekends": bool(ah.get("weekends", True))}
    if "digestAt" in raw:                     # "" = no digest; left out = the default
        s["digestAt"] = _hhmm(raw["digestAt"], "") if raw["digestAt"] else ""
    for key, lo, hi in (("offlineMinutes", 1, 120), ("diskMinGb", 1, 1000), ("cooldownMinutes", 0, 240)):
        try:
            s[key] = min(hi, max(lo, int(raw.get(key, s[key]))))
        except (TypeError, ValueError):
            raise ValueError(f"{key} must be a whole number.") from None
    out, seen = [], set()
    for r in raw.get("recipients") or []:
        chat = str(r.get("chatId", "")).strip()
        if not chat.lstrip("-").isdigit():
            raise ValueError(f"Chat id {chat!r} is not a Telegram chat id (digits, a group's starts with -).")
        if chat in seen:
            raise ValueError(f"Chat {chat} is listed twice.")
        seen.add(chat)
        out.append({"id": str(r.get("id") or chat), "name": str(r.get("name") or chat)[:60], "chatId": chat,
                    "kinds": [k for k in KINDS if k in (r.get("kinds") or [])],
                    "images": bool(r.get("images", True)),
                    "quietFrom": _hhmm(r.get("quietFrom"), "") if r.get("quietFrom") else "",
                    "quietTo": _hhmm(r.get("quietTo"), "") if r.get("quietTo") else ""})
    s["recipients"] = out
    return s


def read_token(back_end_dir):
    """TELEGRAM_BOT_TOKEN from the environment, else from back-end/.env (KEY=value lines)."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if token:
        return token
    path = os.path.join(back_end_dir, ".env")
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                key, _, value = line.strip().partition("=")
                if key.strip() == "TELEGRAM_BOT_TOKEN":
                    return value.strip().strip('"').strip("'")
    except OSError:
        pass
    return ""


# ------------------------------------------------------------------ Telegram
class Telegram:
    """The few Bot API calls used, blocking (run them off the event loop)."""

    def __init__(self, token):
        import requests
        self.token = token
        self.http = requests.Session()

    def call(self, method, files=None, timeout=20, **params):
        params = {k: v for k, v in params.items() if v is not None}
        if files:
            data = {k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in params.items()}
            r = self.http.post(API.format(token=self.token, method=method), data=data, files=files, timeout=timeout)
        else:
            r = self.http.post(API.format(token=self.token, method=method), json=params, timeout=timeout)
        body = r.json()
        if not body.get("ok"):
            raise RuntimeError(body.get("description") or f"HTTP {r.status_code}")
        return body["result"]


# ------------------------------------------------------------------ the notifier
class Notifier:
    def __init__(self, hub, data_dir, back_end_dir):
        self.hub = hub
        self.path = os.path.join(data_dir, "notify.json")
        self.data_dir = data_dir
        self.settings = self._load()
        self.token = read_token(back_end_dir)
        self.tg = Telegram(self.token) if self.token else None
        self.bot = None                       # getMe result
        self.error = None                     # the last problem talking to Telegram
        self.chats = deque(maxlen=CHATS_KEPT)  # chats that wrote to the bot lately (to add them)
        self.queue = asyncio.Queue()
        self.tasks = []
        self.lock = threading.Lock()
        self.last_sent = {}                   # (kind, key) -> time
        self.held = {}                        # (kind, key) -> [count, first, last time] held back since
        self.offline = {}                     # camera id -> (since, notified)
        self.sensors_off = {}                 # sensor id -> (since, notified): a device without readings
        self.alarm_since = {}                 # sensor id -> when its temperature / humidity alarm began
        self.climate = {}                     # sensor id -> today's {min, max, alarm_s, last_ts, last_on}
        self.climate_day = ""
        self.notified_items = deque(maxlen=500)
        self.gone_confirm_s = GONE_CONFIRM_S
        self.pending_gone = {}                # clip id -> (TimerHandle, clip, items) of a "carried out" not sent yet
        self.day = time.strftime("%Y-%m-%d")
        self.counts = defaultdict(lambda: defaultdict(int))   # camera name -> {"pick": n, "placed": n}
        self.after_hours = 0
        self.digest_sent = ""
        self.disk_warned = ""
        self.last_error = {}                  # camera id -> why it has no picture

    # ---------------------------------------------------------- settings
    def _load(self):
        try:
            with open(self.path, encoding="utf-8") as f:
                return clean_settings(json.load(f))
        except FileNotFoundError:
            return clean_settings({})
        except (OSError, ValueError, json.JSONDecodeError) as e:
            print(f"[notify] {self.path} unreadable ({e}): notifications off until saved again")
            return clean_settings({})

    def save(self, raw):
        s = clean_settings(raw)
        part = self.path + ".part"
        with open(part, "w", encoding="utf-8") as f:
            json.dump(s, f, ensure_ascii=False, indent=1)
        os.replace(part, self.path)
        self.settings = s
        return self.view()

    def view(self):
        return {"settings": self.settings, "tokenSet": bool(self.token),
                "bot": None if not self.bot else {"username": self.bot.get("username"),
                                                  "name": self.bot.get("first_name")},
                "error": self.error, "chats": list(self.chats), "kinds": list(KINDS)}

    # ---------------------------------------------------------- lifecycle
    def start(self):
        if self.tg is None:
            print("[notify] no TELEGRAM_BOT_TOKEN (environment or back-end/.env): notifications off")
            return
        self.tasks = [asyncio.create_task(self._sender()), asyncio.create_task(self._poll()),
                      asyncio.create_task(self._watch())]
        self.system("Server đã chạy.", key="server")

    async def stop(self):
        for handle, clip, gone in list(self.pending_gone.values()):   # stopping: what is still gone goes out now
            handle.cancel()
            self._confirm_gone(clip, gone)
        if self.tg is not None and self.tasks:
            self.system("Server dừng.", key="server-stop")
            try:
                await asyncio.wait_for(self.queue.join(), timeout=5)
            except asyncio.TimeoutError:
                pass
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)

    # ---------------------------------------------------------- what happens
    def on_broadcast(self, msg):
        """Every message the server sends the browsers passes here."""
        if self.tg is None or not self.settings["enabled"]:
            return
        kind = msg.get("type")
        if kind == "clip_saved":
            self._clip_saved(msg["clip"])
        elif kind == "sensor_event":
            ev = msg["event"]
            if ev.get("kind") == "triggered":
                self._sensor(ev)
            elif ev.get("kind") == "cleared":
                self._sensor_cleared(ev)
            elif ev.get("kind") in ("offline", "online"):
                self._sensor_link(ev)
        elif kind == "sensor_reading":
            self._climate_stats(msg["reading"])
        elif kind == "camera_status":
            self._camera_status(msg["cameraId"], msg["status"])

    def on_item_events(self, worker, t, events, frame_jpeg, items, faces=None):
        """A camera's item events of one analysed frame (following's out["events"]); faces: where the
        faces are in that frame (privacy.faces_of; None: not known, the whole picture is blurred)."""
        name = worker.camera["name"]
        for ev in events:
            if ev["type"] in ("pick", "placed"):
                self.counts[name][ev["type"]] += 1
        if self.tg is None or not self.settings["enabled"]:
            return
        picks = [ev for ev in events if ev["type"] == "pick"]
        if picks and self._after_hours(time.localtime(t)):
            self.after_hours += len(picks)
            who = ", ".join(f"món {ev.get('no') or ev['item']} (người #{ev['person'] if ev['person'] is not None else '?'})"
                            for ev in picks)
            text = (f"<b>Lấy đồ ngoài giờ</b>\n{html.escape(name)}, {time.strftime('%H:%M:%S', time.localtime(t))}: "
                    f"{html.escape(who)}")
            self.send("after_hours", text, key=worker.id, photo=lambda: _drawn(frame_jpeg, items, faces))

    def _clip_saved(self, clip):
        gone = [it for it in clip.get("items") or []
                if it.get("state") == "gone" and it["id"] not in self.notified_items]
        if not gone:
            return
        self.notified_items.extend(it["id"] for it in gone)
        if self.gone_confirm_s > 0:
            handle = asyncio.get_running_loop().call_later(self.gone_confirm_s, self._confirm_gone, clip, gone)
            self.pending_gone[clip["id"]] = (handle, clip, gone)
        else:
            self._send_gone(clip, gone)

    def _confirm_gone(self, clip, gone):
        self.pending_gone.pop(clip["id"], None)
        back = [it for it in gone if self._back_in_hand(it["id"])]
        for it in back:
            print(f"[notify] item {it['id']} is back in a camera's picture: no \"carried out\" message")
        gone = [it for it in gone if it not in back]
        if gone:
            self._send_gone(clip, gone)

    def _back_in_hand(self, item_id):
        """Is the item followed again (held or put down) in a camera the server runs?"""
        for worker in self.hub.workers.values():
            items = getattr(getattr(worker, "session", None), "following", None)
            for tr in (items.tracker.follow.trails if items is not None else ()):
                if tr.item.id == item_id and tr.state != "gone":
                    return True
        return False

    def _send_gone(self, clip, gone):
        if self.hub.clips.get(clip["id"]) is None:
            return                           # deleted meanwhile
        names = {c["id"]: c["name"] for c in self.hub.cameras.all()}
        lines = []
        for it in gone:
            pick_cam = names.get(it.get("pickCameraId") or clip.get("cameraId"), clip.get("cameraName", ""))
            end_cam = names.get(it.get("cameraId") or clip.get("cameraId"), clip.get("cameraName", ""))
            at = clip["startedAt"] / 1000
            took = time.strftime("%H:%M:%S", time.localtime(at + it["pickOffsetMs"] / 1000))
            out = ("" if it.get("endOffsetMs") is None else
                   time.strftime("%H:%M:%S", time.localtime(at + it["endOffsetMs"] / 1000)))
            who = f"#{it['trackId']}" if it.get("trackId") is not None else "chưa rõ"
            lines.append(f"Món {it.get('no') or it['id']}, người {who}: lấy ở {html.escape(pick_cam)} lúc {took}"
                         + (f", ra khỏi hình ở {html.escape(end_cam)} lúc {out}" if out else ""))
        text = "<b>Món bị mang ra khỏi mọi camera</b>\n" + "\n".join(lines)
        path = self.hub.clips.file_path(self.hub.clips.get(clip["id"]))
        end_ms = max((it.get("endOffsetMs") or 0) for it in gone)
        self.send("gone", text, key=clip["id"], cooldown=False,
                  photo=lambda: privacy.blurred_frame_at(path, end_ms - 1000), video=path, review=clip["id"])

    def _sensor(self, ev):
        if ev.get("type") in CLIMATE:
            self.alarm_since[ev["sensorId"]] = ev["ts"] / 1000
            text = self._climate_alarm_text(ev)
        else:
            text = (f"<b>Cảm biến kích hoạt</b>\n{html.escape(ev['sensorName'])}: {html.escape(ev['message'])}"
                    + (f" ({ev['value']})" if ev.get("value") not in (None, True, False) else ""))
        worker = self.hub.workers.get(ev.get("cameraId")) if ev.get("cameraId") else None
        photo = None
        if worker is not None and worker.ring:
            f = worker.ring[-1]
            jpeg, items, faces = f[1], f[2], f[3] if len(f) > 3 else None
            photo = (lambda jpeg=jpeg, items=items, faces=faces: _drawn(jpeg, items, faces))
            text += f"\nCamera: {html.escape(worker.camera['name'])}"
        self.send("sensor", text, key=ev["sensorId"], photo=photo)

    # ---------------------------------------------------------- temperature / humidity
    def _limits(self, sid):
        """(high, low) of a sensor now, or (None, None)."""
        sensor = self.hub.sensors.store.get(sid) if getattr(self.hub, "sensors", None) else None
        if not sensor:
            return None, None
        from nvr.sensors import low_limit
        return sensor.get("threshold"), low_limit(sensor)

    def _climate_alarm_text(self, ev):
        what, unit = CLIMATE[ev["type"]]
        high, low = self._limits(ev["sensorId"])
        low_side = ev.get("alarm") == "low"
        limit = low if low_side else high
        return (f"<b>{what} {'thấp' if low_side else 'cao'}</b>\n{html.escape(ev['sensorName'])}: "
                f"{_num(ev['value'])} {unit}"
                + (f" ({'dưới' if low_side else 'trên'} ngưỡng {_num(limit)} {unit})" if limit is not None else ""))

    def _sensor_cleared(self, ev):
        """A temperature / humidity back within limits: said once its alarm was."""
        since = self.alarm_since.pop(ev["sensorId"], None)
        if ev.get("type") not in CLIMATE or since is None:
            return
        what, unit = CLIMATE[ev["type"]]
        minutes = max(1, round((ev["ts"] / 1000 - since) / 60))
        self.send("sensor", f"{what} đã về bình thường\n{html.escape(ev['sensorName'])}: {_num(ev['value'])} {unit} "
                            f"(vượt ngưỡng {minutes} phút)", key=f"{ev['sensorId']}-ok", cooldown=False)

    def _sensor_link(self, ev):
        """A sensor device stopped / started sending: a message after
        --offlineMinutes (_check_sensors), and when it is back."""
        sid = ev["sensorId"]
        if ev["kind"] == "offline":
            self.sensors_off.setdefault(sid, (ev["ts"] / 1000, False))
            self.alarm_since.pop(sid, None)          # its alarm ended with it
            return
        since, notified = self.sensors_off.pop(sid, (None, False))
        if notified:
            gone_min = (ev["ts"] / 1000 - since) / 60
            self.system(f"{html.escape(ev['sensorName'])} có số đo lại (mất {gone_min:.0f} phút).", key=f"sensor-{sid}-back")

    def _check_sensors(self):
        limit = self.settings["offlineMinutes"] * 60
        for sid, (since, notified) in list(self.sensors_off.items()):
            if not notified and time.time() - since >= limit:
                self.sensors_off[sid] = (since, True)
                sensor = self.hub.sensors.store.get(sid) if getattr(self.hub, "sensors", None) else None
                if sensor is None or not sensor.get("enabled", True):
                    self.sensors_off.pop(sid, None)
                    continue
                self.system(f"<b>{html.escape(sensor['name'])} mất kết nối</b>: không có số đo từ "
                            f"{time.strftime('%H:%M', time.localtime(since))} (thiết bị tắt, mất Wi-Fi hoặc hết pin?)",
                            key=f"sensor-{sid}")

    def _climate_stats(self, reading):
        """Today's lowest / highest and time out of limits, per temperature /
        humidity sensor, for the digest."""
        sid, ts, value = reading["sensorId"], reading["ts"] / 1000, reading["value"]
        sensor = self.hub.sensors.store.get(sid) if getattr(self.hub, "sensors", None) else None
        if sensor is None or sensor["type"] not in CLIMATE or isinstance(value, bool):
            return
        day = time.strftime("%Y-%m-%d", time.localtime(ts))
        if day != self.climate_day:
            self.climate_day, self.climate = day, {}
        st = self.climate.setdefault(sid, {"min": value, "max": value, "alarm_s": 0.0, "last_ts": None,
                                           "last_on": False})
        st["min"], st["max"] = min(st["min"], value), max(st["max"], value)
        if st["last_on"] and st["last_ts"] is not None:      # out of limits since the last reading
            st["alarm_s"] += min(ts - st["last_ts"], 3 * sensor["intervalS"])
        st["last_ts"], st["last_on"] = ts, bool(reading["triggered"])

    def _climate_lines(self):
        lines = []
        for sid, st in self.climate.items():
            sensor = self.hub.sensors.store.get(sid) if getattr(self.hub, "sensors", None) else None
            if sensor is None:
                continue
            what, unit = CLIMATE[sensor["type"]]
            lines.append(f"{what} ({html.escape(sensor['name'])}): {_num(st['min'])}–{_num(st['max'])} {unit}, "
                         + (f"vượt ngưỡng {st['alarm_s'] / 60:.0f} phút" if st["alarm_s"] >= 30 else "luôn trong ngưỡng"))
        return lines

    def _camera_status(self, cid, status):
        camera = self.hub.cameras.get(cid)
        name = camera["name"] if camera else cid
        state = status.get("state")
        if state == "live" or state == "disabled":
            since, notified = self.offline.pop(cid, (None, False))
            if notified and state == "live":
                gone_min = (time.time() - since) / 60
                self.system(f"{html.escape(name)} có hình lại (mất {gone_min:.0f} phút).", key=f"cam-{cid}-back")
            return
        if cid not in self.offline:
            self.offline[cid] = (time.time(), False)
        self.last_error[cid] = status.get("error")

    # ---------------------------------------------------------- the watch: cameras, disk, digest
    async def _watch(self):
        while True:
            await asyncio.sleep(WATCH_EVERY_S)
            try:
                if self.settings["enabled"]:
                    self._check_cameras()
                    self._check_sensors()
                    self._check_disk()
                    self._check_digest()
            except Exception as e:  # noqa: BLE001  the watch must go on
                print(f"[notify] watch: {safe(e)}")

    def _check_cameras(self):
        limit = self.settings["offlineMinutes"] * 60
        for cid, (since, notified) in list(self.offline.items()):
            if not notified and time.time() - since >= limit:
                self.offline[cid] = (since, True)
                camera = self.hub.cameras.get(cid)
                why = self.last_error.get(cid)
                self.system(f"<b>{html.escape(camera['name'] if camera else cid)} mất hình</b> từ "
                            f"{time.strftime('%H:%M', time.localtime(since))}"
                            + (f": {html.escape(why)}" if why else "."), key=f"cam-{cid}")

    def _check_disk(self):
        today = time.strftime("%Y-%m-%d")
        free = shutil.disk_usage(self.data_dir).free / 1e9
        if free < self.settings["diskMinGb"] and self.disk_warned != today:
            self.disk_warned = today
            self.system(f"<b>Ổ đĩa sắp đầy</b>: còn {free:.1f} GB chỗ cho clip ({html.escape(self.data_dir)}).",
                        key="disk")

    def _check_digest(self):
        at = self.settings["digestAt"]
        today = time.strftime("%Y-%m-%d")
        if today != self.day:                 # a new day: the counts start again
            self.day, self.after_hours = today, 0
            self.counts = defaultdict(lambda: defaultdict(int))
        if not at or self.digest_sent == today or time.strftime("%H:%M") < at:
            return
        self.digest_sent = today
        self.send("digest", self.digest_text(), key="digest", cooldown=False)

    def digest_text(self):
        midnight = time.mktime(time.strptime(time.strftime("%Y-%m-%d"), "%Y-%m-%d")) * 1000
        clips = [c for c in self.hub.clips.all() if c["startedAt"] >= midnight]
        items = [it for c in clips for it in c.get("items") or []]
        gone = sum(1 for it in items if it.get("state") == "gone")
        moved = 0
        for it in items:                      # put down far from where it was taken (in one camera)
            if (it.get("state") == "placed" and it.get("end") and it.get("path")
                    and it.get("pickCameraId", it.get("cameraId")) == it.get("cameraId")):
                (x0, y0), (x1, y1) = it["path"][0], it["end"]
                if np.hypot(x1 - x0, y1 - y0) > 0.15:
                    moved += 1
        pending = sum(1 for c in clips if c.get("review") == "pending")
        lines = [f"<b>Tóm tắt {time.strftime('%d/%m/%Y')}</b>"]
        for name in sorted(self.counts):
            c = self.counts[name]
            lines.append(f"{html.escape(name)}: {c['pick']} lần lấy, {c['placed']} lần đặt")
        if not self.counts:
            lines.append("Chưa có lần lấy nào kể từ khi server chạy hôm nay.")
        lines.append(f"Clip: {len(clips)} ({pending} chưa đánh giá)")
        lines.append(f"Món bị mang ra khỏi mọi camera: {gone}")
        lines.append(f"Món không về chỗ cũ: {moved}")
        if self.after_hours:
            lines.append(f"Lấy đồ ngoài giờ: {self.after_hours}")
        lines += self._climate_lines()
        down = [self.hub.cameras.get(cid) for cid in self.offline]
        if down:
            lines.append("Đang mất hình: " + ", ".join(html.escape(c["name"]) for c in down if c))
        return "\n".join(lines)

    # ---------------------------------------------------------- sending
    def system(self, text, key):
        self.send("system", text, key=key)

    def send(self, kind, text, key="", photo=None, video=None, review=None, cooldown=True):
        """Queue a message of `kind` to every recipient that wants it (each
        with its own pictures / quiet hours). photo: callable -> JPEG bytes."""
        if self.tg is None:
            return
        if cooldown:
            k = (kind, key)
            wait = self.settings["cooldownMinutes"] * 60
            if time.time() - self.last_sent.get(k, 0) < wait:
                now = time.time()
                h = self.held.setdefault(k, [0, now, now])
                h[0], h[2] = h[0] + 1, now
                return
            self.last_sent[k] = time.time()
            h = self.held.pop(k, None)
            if h:
                n, first, last = h
                when = time.strftime("%H:%M", time.localtime(first))
                if time.strftime("%H:%M", time.localtime(last)) != when:
                    when += "–" + time.strftime("%H:%M", time.localtime(last))
                text += (f"\n<i>(và {n} lần nữa lúc {when}, không gửi riêng: cùng camera / cảm biến "
                         f"chỉ gửi loại tin này 1 lần mỗi {self.settings['cooldownMinutes']} phút)</i>")
        targets = [r for r in self.settings["recipients"] if kind in r["kinds"]]
        if targets:
            self.queue.put_nowait((targets, text, photo, video, review))

    async def _sender(self):
        while True:
            targets, text, photo, video, review = await self.queue.get()
            sent_video = None
            try:
                # only a copy with the faces blurred leaves the server (nvr/privacy); none: picture or text
                if video is not None and any(r["images"] for r in targets):
                    sent_video = await asyncio.to_thread(privacy.blurred_copy, video)
                video = sent_video
                jpeg = None
                if photo is not None and any(r["images"] for r in targets):
                    try:
                        jpeg = await asyncio.to_thread(photo)
                    except Exception as e:  # noqa: BLE001  no picture: the text still goes
                        print(f"[notify] no picture: {safe(e)}")
                for r in targets:
                    lt = time.localtime()
                    silent = _in_window(lt, r["quietFrom"], r["quietTo"])
                    await asyncio.to_thread(self._deliver, r, text, jpeg if r["images"] else None,
                                            video if r["images"] else None, review, silent)
            except Exception as e:  # noqa: BLE001  one failed message must not stop the rest
                self.error = safe(e)
                print(f"[notify] not sent: {safe(e)}")
            finally:
                if sent_video:
                    try:
                        os.remove(sent_video)
                    except OSError:
                        pass
                self.queue.task_done()

    def _deliver(self, r, text, jpeg, video, review, silent):
        markup = None
        if review:
            markup = {"inline_keyboard": [[{"text": "Đúng", "callback_data": f"rv:{review}:c"},
                                           {"text": "Sai", "callback_data": f"rv:{review}:f"}]]}
        try:
            if video and os.path.isfile(video) and os.path.getsize(video) <= VIDEO_MAX_BYTES:
                with open(video, "rb") as f:
                    self.tg.call("sendVideo", files={"video": ("clip.mp4", f, "video/mp4")}, chat_id=r["chatId"],
                                 caption=text, parse_mode="HTML", disable_notification=silent,
                                 reply_markup=markup, supports_streaming=True, timeout=120)
            elif jpeg:
                self.tg.call("sendPhoto", files={"photo": ("frame.jpg", jpeg, "image/jpeg")}, chat_id=r["chatId"],
                             caption=text, parse_mode="HTML", disable_notification=silent, reply_markup=markup)
            else:
                self.tg.call("sendMessage", chat_id=r["chatId"], text=text, parse_mode="HTML",
                             disable_notification=silent, reply_markup=markup)
            self.error = None
        except Exception as e:  # noqa: BLE001
            self.error = f"{r['name']}: {e}"
            print(f"[notify] to {r['name']}: {safe(e)}")

    async def test(self, recipient_id=None):
        """Send a test message -> [{name, ok, error}]."""
        if self.tg is None:
            raise ValueError("No bot token: set TELEGRAM_BOT_TOKEN in back-end/.env and restart the server.")
        out = []
        for r in self.settings["recipients"]:
            if recipient_id and r["id"] != recipient_id:
                continue
            try:
                await asyncio.to_thread(self.tg.call, "sendMessage", chat_id=r["chatId"],
                                        text=f"Thử thông báo từ hệ thống camera. {html.escape(r['name'])} sẽ nhận: "
                                             + (", ".join(KIND_VI[k] for k in r["kinds"]) or "chưa chọn loại nào")
                                             + "." + ("" if self.settings["enabled"] else
                                                      " (Chưa bật Send notifications: chưa có tin nào được gửi.)"),
                                        parse_mode="HTML")
                out.append({"name": r["name"], "ok": True, "error": None})
            except Exception as e:  # noqa: BLE001
                out.append({"name": r["name"], "ok": False, "error": safe(e)})
        return out

    def _after_hours(self, lt):
        ah = self.settings["afterHours"]
        return (ah["weekends"] and lt.tm_wday >= 5) or _in_window(lt, ah["from"], ah["to"])

    # ---------------------------------------------------------- what people send the bot
    async def _poll(self):
        offset = None
        try:
            self.bot = await asyncio.to_thread(self.tg.call, "getMe")
            print(f"[notify] Telegram bot @{self.bot.get('username')}")
        except Exception as e:  # noqa: BLE001
            self.error = f"getMe: {e}"
            print(f"[notify] Telegram: {safe(e)}")
        while True:
            try:
                updates = await asyncio.to_thread(self.tg.call, "getUpdates", offset=offset, timeout=50,
                                                  allowed_updates=["message", "callback_query"])
                for u in updates:
                    offset = u["update_id"] + 1
                    await self._update(u)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001  network down: try again a little later
                self.error = f"getUpdates: {e}"
                await asyncio.sleep(10)

    async def _update(self, u):
        if "message" in u:
            m = u["message"]
            chat = m["chat"]
            name = chat.get("title") or " ".join(x for x in (chat.get("first_name"), chat.get("last_name")) if x) \
                or chat.get("username") or str(chat["id"])
            known = {c["chatId"] for c in self.chats}
            if str(chat["id"]) not in known:
                self.chats.appendleft({"chatId": str(chat["id"]), "name": name, "at": int(time.time() * 1000)})
            if (m.get("text") or "").startswith("/start"):
                listed = any(r["chatId"] == str(chat["id"]) for r in self.settings["recipients"])
                await asyncio.to_thread(
                    self.tg.call, "sendMessage", chat_id=chat["id"],
                    text=(f"Chat id: {chat['id']}. " + ("Bạn đang nhận thông báo." if listed else
                          "Nhờ admin thêm chat này ở trang Notifications để nhận thông báo.")))
        elif "callback_query" in u:
            q = u["callback_query"]
            chat_id = str(q.get("message", {}).get("chat", {}).get("id"))
            reply = "Không có quyền."
            if any(r["chatId"] == chat_id for r in self.settings["recipients"]):
                parts = (q.get("data") or "").split(":")
                if len(parts) == 3 and parts[0] == "rv":
                    review = "confirmed" if parts[2] == "c" else "false_alarm"
                    who = q.get("from", {}).get("username") or q.get("from", {}).get("first_name") or "telegram"
                    try:
                        clip = self.hub.clips.review(parts[1], review, f"telegram:{who}")
                        if getattr(self.hub, "access", None) is not None:
                            self.hub.access.add("review", clip, f"telegram:{who}", review)
                        self.hub.broadcast({"type": "clip_changed", "clip": clip})
                        reply = "Đã ghi: " + ("Đúng" if review == "confirmed" else "Sai")
                        await asyncio.to_thread(self.tg.call, "editMessageReplyMarkup", chat_id=chat_id,
                                                message_id=q["message"]["message_id"],
                                                reply_markup={"inline_keyboard": [[{"text": f"{reply} ({who})",
                                                                                     "callback_data": "done"}]]})
                    except Exception as e:  # noqa: BLE001  e.g. the clip was deleted meanwhile
                        reply = f"Không ghi được: {e}"
                elif parts[0] == "done":
                    reply = "Đã đánh giá rồi."
            try:
                await asyncio.to_thread(self.tg.call, "answerCallbackQuery", callback_query_id=q["id"], text=reply)
            except Exception:  # noqa: BLE001
                pass


# ------------------------------------------------------------------ pictures
def _drawn(jpeg, items, faces=None):
    """A display JPEG, the faces blurred (None: not known where they are, the whole picture), the
    followed items drawn on it -> JPEG bytes."""
    from tracking import following
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    privacy.blur(img, privacy.WHOLE if faces is None else faces)
    if items and following.enabled():
        img = following.draw_items(img, items)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()

