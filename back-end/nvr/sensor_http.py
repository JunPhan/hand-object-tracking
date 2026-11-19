"""
sensor_http.py — the one door a sensor device (an ESP32 on the Wi-Fi) has
into the server: plain HTTP, readings only, each with its sensor's token.

    POST /sensors/<sensorId>
    X-Sensor-Token: <the sensor's token, on its edit form>
    Content-Type: application/json
    {"value": 26.4, "battery"?: 0-100, "ts"?: epoch ms}     (sensors.py's contract)

    204  taken         400  not a reading for this sensor (the reason in the body)
    401  wrong token   404  no such sensor            GET /health -> 200 "ok"

    A device need not know the address: it broadcasts "LAB-SENSORS?" to UDP
    <port> on its Wi-Fi and the server answers "LAB-SENSORS <http port>" from
    "LAB-SENSORS <its address> <http port>" (the same firmware at home and in
    the lab).

It listens apart from the WebSocket (server.py --sensor-http HOST:PORT): the
browsers' socket has no login and stays on 127.0.0.1, while this one may face
the LAN, as nothing here reads or changes anything but a reading. Runs on its
own thread (http.server); each reading is handed to the event loop.
"""

import asyncio
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_BODY = 4096
TIMEOUT_S = 5.0
DISCOVER_ASK = b"LAB-SENSORS?"          # a device looking for the server (UDP broadcast) ...
DISCOVER_ANSWER = b"LAB-SENSORS"        # ... and the answer, then its address and the HTTP port


def lan_address(towards="10.255.255.255"):
    """This machine's address on the route to `towards` (a device: the address
    it should call back; by default the LAN's), or None. A UDP "connect" only
    picks the route; nothing is sent."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect((towards, 1))
            return s.getsockname()[0]
    except OSError:
        return None


class SensorHttp:
    def __init__(self, sensors, loop, host, port):
        self.sensors, self.loop = sensors, loop
        self.host, self.port = host, port
        self.refused = {}            # (sensor id, status) -> when last printed
        hub = self

        class Handler(BaseHTTPRequestHandler):
            server_version = "lab-sensors"

            def log_message(self, fmt, *args):   # quiet: a device posts every 30 s
                pass

            def _reply(self, code, text=""):
                body = text.encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def do_GET(self):
                if self.path == "/health":
                    self._reply(200, "ok")
                else:
                    self._reply(404, "POST /sensors/<id>")

            def do_POST(self):
                parts = self.path.strip("/").split("/")
                if len(parts) != 2 or parts[0] != "sensors":
                    return self._reply(404, "POST /sensors/<id>")
                length = int(self.headers.get("Content-Length") or 0)
                if not 0 < length <= MAX_BODY:
                    return self._reply(400, "a JSON body of at most 4 KB")
                try:
                    payload = json.loads(self.rfile.read(length))
                except (ValueError, UnicodeDecodeError):
                    return self._reply(400, "malformed JSON")
                code, text = hub.take(parts[1], self.headers.get("X-Sensor-Token"), payload)
                self._reply(code, text)

        self.httpd = ThreadingHTTPServer((host, port), Handler)
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True, name="sensor-http")
        # Discovery: a device broadcasts DISCOVER_ASK to UDP <port> on its LAN, this
        # answers DISCOVER_ANSWER <http port>, and the device has the address from
        # the reply: the same firmware works at home and in the lab, whatever IP
        # the server got on each Wi-Fi.
        self.udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.udp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.udp.bind(("", self.httpd.server_address[1]))   # every interface: broadcasts come in there
        self.running = True
        self.udp_thread = threading.Thread(target=self._discovery, daemon=True, name="sensor-discovery")

    def _discovery(self):
        while self.running:
            try:
                data, addr = self.udp.recvfrom(64)
            except OSError:
                return                   # closed: stopping
            if data.strip() == DISCOVER_ASK:
                # the address on the route back to the device, said in the answer:
                # with several network adapters the reply may leave from another one
                me = lan_address(addr[0]) or ""
                try:
                    self.udp.sendto(b"%s %s %d" % (DISCOVER_ANSWER, me.encode(), self.httpd.server_address[1]), addr)
                except OSError:
                    pass

    def take(self, sid, token, payload):
        """On the HTTP thread: the reading goes through the event loop (SensorHub
        is not thread-safe). -> (status, text)."""
        async def ingest():
            return self.sensors.ingest_device(sid, token, payload)
        try:
            asyncio.run_coroutine_threadsafe(ingest(), self.loop).result(TIMEOUT_S)
        except LookupError:
            return self._refused(sid, 404, "no such sensor (the id is the end of the Address on its form)")
        except PermissionError:
            return self._refused(sid, 401, "wrong token (Copy token on the sensor's form)")
        except ValueError as e:
            return self._refused(sid, 400, str(e))
        except Exception as e:  # noqa: BLE001  a device must get an answer
            print(f"[sensor-http] {sid}: {e!r}")
            return 500, "server error"
        return 204, ""

    def _refused(self, sid, code, why):
        """A refused reading, printed once a minute per sensor id and reason (a
        device retries every 30 s): what to fix shows in the server's console."""
        key, now = (sid, code), time.time()
        if now - self.refused.get(key, 0.0) >= 60.0:
            self.refused[key] = now
            print(f"[sensor-http] refused a reading for sensor {sid!r}: {code} {why}")
        return code, why

    def url(self):
        """What a device should POST to (the sensor id appended), or None."""
        host = lan_address() if self.host in ("0.0.0.0", "") else self.host
        return f"http://{host}:{self.httpd.server_address[1]}/sensors/" if host else None

    def start(self):
        self.thread.start()
        self.udp_thread.start()
        print(f"[sensor-http] devices POST readings to {self.url() or f'port {self.port}'}<sensor id>; "
              f"they find this address by a UDP broadcast to port {self.httpd.server_address[1]}")

    def stop(self):
        self.running = False
        self.udp.close()
        self.httpd.shutdown()
        self.httpd.server_close()
