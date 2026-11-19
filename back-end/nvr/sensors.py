"""
sensors.py — IoT sensors next to the cameras: door contacts, PIR motion,
EAS anti-theft gates, shelf weight pads, temperature, humidity.

Every reading follows one contract, whatever brings it in:
    topic    anomaly/sensors/<sensorId>                  (MQTT, when a broker is added)
    payload  {"value": number | bool, "unit"?: str, "battery"?: 0-100, "ts"?: epoch ms}
    feed "sim"       the server plays the device itself (demo, no hardware)
    feed "external"  a device POSTs each payload to the sensor HTTP port
                     (sensor_http, port 8766 by default) with the sensor's
                     token; a bridge on this machine may also send it over the
                     WebSocket: {"type":"sensor_reading","sensorId","payload"}
parse_reading() turns a payload into a reading and decides "triggered" by the
sensor's type. A sensor linked to a camera makes that camera cut a clip when
it triggers (an EAS alarm at the exit, a stock-room door opening...).

On disk (next to cameras.json): sensors.json, sensor_events.jsonl.
"""

import asyncio
import json
import os
import hmac
import random
import secrets
import threading
import time
import uuid
from collections import deque

TYPES = {
    #               kind     unit   what "triggered" means                 and when it clears
    "door":         ("bool",   None, "Door opened",                        "Door closed"),
    "motion":       ("bool",   None, "Motion detected",                    "Motion stopped"),
    "eas_gate":     ("bool",   None, "EAS alarm: tagged item at the gate", "EAS gate quiet"),
    "shelf_weight": ("number", "g",  "Weight dropped: item taken",         "Shelf weight back"),
    "temperature":  ("number", "°C", "Temperature too high",               "Temperature normal"),
    "humidity":     ("number", "%",  "Humidity too high",                  "Humidity normal"),
}
FEEDS = ("sim", "external")
DEFAULT_THRESHOLD = {"shelf_weight": 150.0, "temperature": 35.0, "humidity": 70.0}  # g dropped / °C / %RH
# a triggered reading clears only this far back below the threshold: a value
# hovering at 35.0 would otherwise trigger and clear (and notify) every reading
HYSTERESIS = {"temperature": 1.0, "humidity": 3.0}
# the low limit, for the types that have one: below it is an alarm too (dry air:
# static on electronics); None = no low limit. A sensor's own "thresholdLow" wins.
DEFAULT_LOW = {"temperature": None, "humidity": 30.0}
LOW_TEXT = {"temperature": "Temperature too low", "humidity": "Humidity too low"}
# a climate alarm starts (or ends) only when this many readings in a row say so:
# a DHT11 now and then reads one value far off
CONFIRM_READINGS = {"temperature": 2, "humidity": 2}
OFFLINE_AFTER_INTERVALS = 3          # no reading for this many intervals -> offline
HISTORY = 150                        # readings kept per sensor, for the sparkline
EVENTS_KEPT = 500
FORCE_SECONDS = 4.0                  # "Trigger now" holds the simulated trigger this long


def topic(sensor_id):
    return f"anomaly/sensors/{sensor_id}"


def _write_json(path, data):
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


class SensorStore:
    """{id, name, location, type, feed, cameraId, intervalS, threshold,
    enabled, note, createdAt} in sensors.json."""

    def __init__(self, data_dir):
        self.path = os.path.join(data_dir, "sensors.json")
        self.lock = threading.Lock()
        try:
            with open(self.path, encoding="utf-8") as f:
                self.sensors = json.load(f)
        except FileNotFoundError:
            self.sensors = []
        # older sensors.json: give each a token, and temperature / humidity their low limit
        # field (the type's default), so the edit form shows what the server goes by
        stale = [s for s in self.sensors if not s.get("token")
                 or (s.get("type") in DEFAULT_LOW and "thresholdLow" not in s)]
        for s in stale:
            s["token"] = s.get("token") or new_token()
            if s.get("type") in DEFAULT_LOW:
                s.setdefault("thresholdLow", DEFAULT_LOW[s["type"]])
        if stale:
            _write_json(self.path, self.sensors)

    def all(self):
        with self.lock:
            return [dict(s) for s in self.sensors]

    def get(self, sid):
        with self.lock:
            return next((dict(s) for s in self.sensors if s["id"] == sid), None)

    def save(self, incoming, camera_exists):
        """Create or update (fields left out keep their value). Raises
        ValueError with a message meant for the user."""
        with self.lock:
            old = next((s for s in self.sensors if s["id"] == incoming.get("id")), None)
            if incoming.get("id") and old is None:
                raise ValueError("That sensor no longer exists.")
            merged = {**(old or {}), **{k: v for k, v in incoming.items() if k != "id"}}
            name = str(merged.get("name") or "").strip()
            if not name:
                raise ValueError("Give the sensor a name.")
            kind = merged.get("type")
            if kind not in TYPES:
                raise ValueError("Pick a sensor type.")
            feed = merged.get("feed", "sim")
            if feed not in FEEDS:
                raise ValueError("Pick where readings come from.")
            camera_id = merged.get("cameraId") or None
            if camera_id and not camera_exists(camera_id):
                raise ValueError("The linked camera no longer exists.")
            try:
                interval = float(merged.get("intervalS", 2))
            except (TypeError, ValueError):
                raise ValueError("The reading interval must be a number of seconds.")
            if not 0.5 <= interval <= 60:
                raise ValueError("The reading interval must be between 0.5 and 60 seconds.")
            threshold = merged.get("threshold")
            if kind in DEFAULT_THRESHOLD:
                try:
                    threshold = float(DEFAULT_THRESHOLD[kind] if threshold in (None, "") else threshold)
                except (TypeError, ValueError):
                    raise ValueError("The threshold must be a number.")
                if kind == "shelf_weight" and threshold <= 0:
                    raise ValueError("The weight drop must be more than 0 g.")
            else:
                threshold = None
            low = merged.get("thresholdLow", DEFAULT_LOW.get(kind)) if kind in DEFAULT_LOW else None
            if low in ("",):
                low = None
            if low is not None:
                try:
                    low = float(low)
                except (TypeError, ValueError):
                    raise ValueError("The low limit must be a number, or left empty for none.")
                if low >= threshold:
                    raise ValueError("The low limit must be below the high one.")
            sensor = {
                "id": old["id"] if old else uuid.uuid4().hex[:12],
                "name": name,
                "location": str(merged.get("location") or "").strip(),
                "type": kind,
                "feed": feed,
                "cameraId": camera_id,
                "intervalS": interval,
                "threshold": threshold,
                "thresholdLow": low,             # temperature / humidity: alarm below too (None: off)
                "enabled": bool(merged.get("enabled", True)),
                "note": str(merged.get("note") or "").strip(),
                "createdAt": old["createdAt"] if old else int(time.time() * 1000),
                "token": (old or {}).get("token") or new_token(),   # a device's key (sensor HTTP)
            }
            self.sensors = [sensor if s is old else s for s in self.sensors] if old else [*self.sensors, sensor]
            _write_json(self.path, self.sensors)
            return dict(sensor)

    def delete(self, sid):
        with self.lock:
            self.sensors = [s for s in self.sensors if s["id"] != sid]
            _write_json(self.path, self.sensors)

    def unlink_camera(self, camera_id):
        """A deleted camera: sensors that pointed at it now record nothing."""
        with self.lock:
            changed = False
            for s in self.sensors:
                if s.get("cameraId") == camera_id:
                    s["cameraId"] = None
                    changed = True
            if changed:
                _write_json(self.path, self.sensors)
            return changed


def new_token():
    return secrets.token_urlsafe(18)


def public_sensor(sensor):
    """What every browser may see: no token (only an admin's request reads it)."""
    return {k: v for k, v in sensor.items() if k != "token"}


class State:
    """What the server knows about one sensor right now."""

    def __init__(self):
        self.latest = None               # the last reading
        self.history = deque(maxlen=HISTORY)
        self.triggered = False
        self.alarm = None                # temperature / humidity: "high" | "low" while triggered
        self.streak = 0                  # readings in a row that disagree with the alarm state
        self.status = "waiting"          # waiting | online | offline | disabled
        self.baseline = None             # shelf weight with nothing taken
        self.forced_until = 0.0          # "Trigger now" (sim)
        self.wake = asyncio.Event()      # wakes the simulator early


def parse_reading(sensor, payload, state):
    """Contract payload -> reading {sensorId, ts, value, unit, battery, triggered}.
    Raises ValueError for a payload that doesn't fit the sensor's type."""
    if not isinstance(payload, dict) or "value" not in payload:
        raise ValueError('a reading needs a "value"')
    kind, unit = TYPES[sensor["type"]][0], TYPES[sensor["type"]][1]
    value = payload["value"]
    if kind == "bool":
        if not isinstance(value, (bool, int)):
            raise ValueError("this sensor sends true / false")
        value = bool(value)
        triggered = value
    else:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("this sensor sends a number")
        value = float(value)
        if sensor["type"] == "shelf_weight":
            # Items taken = the weight fell this far below what the shelf holds;
            # the baseline follows slow drift (and restocking) while nothing is missing.
            if state.baseline is None:
                state.baseline = value
            triggered = state.baseline - value >= sensor["threshold"]
            if not triggered:
                state.baseline = max(value, 0.9 * state.baseline + 0.1 * value)
        else:
            alarm = climate_alarm(sensor, value, state)
            triggered = alarm is not None
    battery = payload.get("battery")
    battery = None if battery is None else max(0, min(100, int(battery)))
    ts = payload.get("ts")
    ts = int(ts) if isinstance(ts, (int, float)) else int(time.time() * 1000)
    reading = {"sensorId": sensor["id"], "ts": ts, "value": value,
               "unit": payload.get("unit") or unit, "battery": battery, "triggered": triggered}
    if sensor["type"] in DEFAULT_LOW:
        reading["alarm"] = alarm
    return reading


def low_limit(sensor):
    """The sensor's low limit, or None (older sensors.json: the type's default)."""
    return sensor.get("thresholdLow", DEFAULT_LOW.get(sensor["type"]))


def climate_alarm(sensor, value, state):
    """Temperature / humidity -> "high" | "low" | None, as the sensor's state
    should be after this reading: an alarm ends only HYSTERESIS back inside the
    limits, and a change needs CONFIRM_READINGS readings in a row."""
    margin = HYSTERESIS.get(sensor["type"], 0.0)
    high, low = sensor["threshold"], low_limit(sensor)
    if value > high - (margin if state.alarm == "high" else 0.0):
        now = "high"
    elif low is not None and value < low + (margin if state.alarm == "low" else 0.0):
        now = "low"
    else:
        now = None
    if now == state.alarm:
        state.streak = 0
        return now
    state.streak += 1
    if state.streak < CONFIRM_READINGS.get(sensor["type"], 1):
        return state.alarm               # one odd reading: not yet
    state.streak = 0
    return now


class SensorHub:
    """Runs the simulated sensors, takes in external readings, keeps each
    sensor's state and events, and tells the browsers."""

    def __init__(self, data_dir, store, broadcast, camera_clip, camera_exists):
        self.store = store
        self.broadcast = broadcast          # message -> every browser
        self.camera_clip = camera_clip      # (camera id, label, sensor name) -> started?
        self.camera_exists = camera_exists
        self.states = {}                    # sensor id -> State
        self.sims = {}                      # sensor id -> simulator task
        self.events_path = os.path.join(data_dir, "sensor_events.jsonl")
        self.events = deque(self._load_events(), maxlen=EVENTS_KEPT)
        self.watchdog = None

    # ------------------------------------------------------------ lifecycle
    def start(self):
        for sensor in self.store.all():
            self._apply(sensor)
        self.watchdog = asyncio.create_task(self._watch_offline())

    async def stop(self):
        for task in [*self.sims.values(), self.watchdog]:
            if task:
                task.cancel()

    def _state(self, sid):
        return self.states.setdefault(sid, State())

    def _apply(self, sensor):
        """Bring the simulator and status in line with a saved sensor."""
        sid = sensor["id"]
        task = self.sims.pop(sid, None)
        if task:
            task.cancel()
        state = self._state(sid)
        if not sensor["enabled"]:
            self._set_status(sensor, "disabled")
            return
        if state.status == "disabled":
            self._set_status(sensor, "waiting")
        if sensor["feed"] == "sim":
            self.sims[sid] = asyncio.create_task(self._simulate(sid))

    def save(self, incoming):
        sensor = self.store.save(incoming, self.camera_exists)
        state = self._state(sensor["id"])
        state.baseline = None if incoming.get("type") else state.baseline
        self._apply(sensor)
        self.broadcast({"type": "sensors_changed"})
        return self.view(sensor)

    def delete(self, sid):
        task = self.sims.pop(sid, None)
        if task:
            task.cancel()
        self.states.pop(sid, None)
        self.store.delete(sid)
        self.broadcast({"type": "sensors_changed"})

    def camera_deleted(self, camera_id):
        if self.store.unlink_camera(camera_id):
            self.broadcast({"type": "sensors_changed"})

    # ------------------------------------------------------------ views
    def view(self, sensor):
        state = self._state(sensor["id"])
        return {**public_sensor(sensor), "topic": topic(sensor["id"]), "status": state.status,
                "triggered": state.triggered, "latest": state.latest,
                "history": list(state.history)}

    def list(self):
        return [self.view(s) for s in self.store.all()]

    def recent_events(self, limit=200):
        return list(self.events)[-limit:][::-1]

    # ------------------------------------------------------------ readings
    def ingest(self, sid, payload):
        """One reading from any feed. Raises ValueError for a bad one."""
        sensor = self.store.get(sid)
        if sensor is None:
            raise ValueError(f"unknown sensor {sid}")
        if not sensor["enabled"]:
            return None
        state = self._state(sid)
        reading = parse_reading(sensor, payload, state)
        state.latest = reading
        v = reading["value"]
        state.history.append([reading["ts"], float(v) if not isinstance(v, bool) else (1.0 if v else 0.0)])
        if state.status != "online":
            if state.status == "offline":
                self._event(sensor, "online", "Back online", v)
            self._set_status(sensor, "online")
        alarm = reading.get("alarm")
        if reading["triggered"] != state.triggered or alarm != state.alarm:
            state.triggered, state.alarm = reading["triggered"], alarm
            on, off = TYPES[sensor["type"]][2], TYPES[sensor["type"]][3]
            if alarm == "low":
                on = LOW_TEXT[sensor["type"]]
            self._event(sensor, "triggered" if state.triggered else "cleared", on if state.triggered else off, v,
                        alarm=alarm)
            if state.triggered and sensor.get("cameraId"):
                outcome = self.camera_clip(sensor["cameraId"], f"{on.split(':')[0]} · {sensor['name']}", sensor["name"])
                if outcome == "started":
                    print(f"[sensor] {sensor['name']}: clip on the linked camera")
        self.broadcast({"type": "sensor_reading", "reading": reading, "triggered": state.triggered})
        return reading

    def ingest_device(self, sid, token, payload):
        """A device's reading over the sensor HTTP port: its token must be the
        sensor's. -> reading. Raises PermissionError / LookupError / ValueError."""
        sensor = self.store.get(sid)
        if sensor is None:
            raise LookupError("unknown sensor")
        if not token or not hmac.compare_digest(str(token), sensor.get("token") or ""):
            raise PermissionError("wrong token")
        if sensor["feed"] != "external":
            raise ValueError("this sensor is simulated by the server: set it to a real device first")
        return self.ingest(sid, payload)

    def token_of(self, sid):
        sensor = self.store.get(sid)
        if sensor is None:
            raise ValueError("That sensor no longer exists.")
        return sensor["token"]

    def force_trigger(self, sid):
        """'Trigger now' for a simulated sensor: its next readings trigger."""
        sensor = self.store.get(sid)
        if sensor is None:
            raise ValueError("That sensor no longer exists.")
        if sensor["feed"] != "sim":
            raise ValueError("Only simulated sensors can be triggered from here; a real one triggers itself.")
        if not sensor["enabled"]:
            raise ValueError("The sensor is turned off.")
        state = self._state(sid)
        state.forced_until = time.time() + FORCE_SECONDS
        state.wake.set()

    # ------------------------------------------------------------ status, events
    def _set_status(self, sensor, status):
        state = self._state(sensor["id"])
        if state.status == status:
            return
        state.status = status
        if status != "online":
            state.triggered, state.alarm, state.streak = False, None, 0
        self.broadcast({"type": "sensor_status", "sensorId": sensor["id"], "status": status})

    def _event(self, sensor, kind, message, value, alarm=None):
        event = {"id": uuid.uuid4().hex[:12], "sensorId": sensor["id"], "sensorName": sensor["name"],
                 "cameraId": sensor.get("cameraId"), "type": sensor["type"], "kind": kind,
                 "message": message, "value": value, "ts": int(time.time() * 1000)}
        if alarm is not None:
            event["alarm"] = alarm               # temperature / humidity: "high" | "low"
        self.events.append(event)
        try:
            with open(self.events_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")
        except OSError as e:
            print(f"[sensor] event not written: {e}")
        self.broadcast({"type": "sensor_event", "event": event})

    def _load_events(self):
        try:
            with open(self.events_path, encoding="utf-8") as f:
                lines = f.readlines()[-EVENTS_KEPT:]
        except FileNotFoundError:
            return []
        events = []
        for line in lines:
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return events

    async def _watch_offline(self):
        while True:
            await asyncio.sleep(1)
            now_ms = time.time() * 1000
            for sensor in self.store.all():
                state = self._state(sensor["id"])
                if not sensor["enabled"] or state.status not in ("online", "waiting") or not state.latest:
                    continue
                if now_ms - state.latest["ts"] > sensor["intervalS"] * 1000 * OFFLINE_AFTER_INTERVALS:
                    self._event(sensor, "offline", "No readings: sensor offline", None)
                    self._set_status(sensor, "offline")

    # ------------------------------------------------------------ the simulated device
    async def _simulate(self, sid):
        """Plays a plausible device of the sensor's type, sending contract payloads."""
        rng = random.Random(sid)
        battery = rng.uniform(55, 100)
        until = 0.0                          # bool sensors: "on" until then
        shelf = rng.uniform(1800, 3200)      # g on a full shelf
        taken = 0.0
        temp = rng.uniform(23, 27)
        humid = rng.uniform(45, 65)
        while True:
            sensor = self.store.get(sid)
            if sensor is None or not sensor["enabled"]:
                return
            state = self._state(sid)
            now = time.time()
            forced = state.forced_until > now
            kind = sensor["type"]
            if kind == "door":
                if now > until and rng.random() < 0.02:
                    until = now + rng.uniform(3, 8)
                value = forced or now < until
            elif kind == "motion":
                if now > until and rng.random() < 0.08:
                    until = now + rng.uniform(2, 6)
                value = forced or now < until
            elif kind == "eas_gate":
                if now > until and rng.random() < 0.004:
                    until = now + 3
                value = forced or now < until
            elif kind == "shelf_weight":
                if taken == 0 and rng.random() < 0.01:
                    taken = rng.uniform(200, 600)
                elif taken and rng.random() < 0.05:
                    taken = 0.0              # restocked
                if forced:
                    taken = max(taken, sensor["threshold"] + 150)
                value = round(shelf - taken + rng.gauss(0, 3), 1)
            elif kind == "humidity":
                humid = min(80.0, max(35.0, humid + rng.gauss(0, 0.2)))
                value = round(humid + (sensor["threshold"] - humid + 5 if forced else 0), 1)
            else:
                temp = min(30.0, max(22.0, temp + rng.gauss(0, 0.05)))
                value = round(temp + (sensor["threshold"] - temp + 2 if forced else 0), 1)
            battery = max(0.0, battery - 0.002)
            try:
                self.ingest(sid, {"value": value, "battery": round(battery), "ts": int(now * 1000)})
            except ValueError as e:
                print(f"[sensor] {sensor['name']}: {e}")
            state.wake.clear()
            try:
                await asyncio.wait_for(state.wake.wait(), sensor["intervalS"])
            except asyncio.TimeoutError:
                pass
