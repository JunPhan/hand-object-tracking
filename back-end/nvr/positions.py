"""
positions.py — where every item in hand was, frame by frame, as CSV.

<data-dir>/positions/YYYY-MM-DD.csv, one file per day (local time), one row
per item in hand per analysed frame of a camera (5-15 a second while someone
holds something; nothing while nobody does), and one row when its way ends
(put down / carried out / its journey ended in another camera):

    time_ms     server clock, ms since 1970 (the frame's time)
    time        the same, local, readable (YYYY-mm-dd HH:MM:SS.mmm)
    camera_id, camera
    item        the item's id (the same on every camera)
    person      who holds it (#id on every camera; empty while not known)
    x, y        the item in that camera's picture, 0-1 from the left / top edge
    box_x1 .. box_y2   the item's box, 0-1 (empty when there is none)
    source      what x, y come from: hands23 (the hand model saw the item),
                box (the item models' box), hand (only the hand that holds it)
    state       held | placed | gone

x, y of two cameras are not comparable: each is its own picture. The files
show real people's movements: they stay in data/, never committed.
"""

import csv
import os
import threading
import time

COLUMNS = ["time_ms", "time", "camera_id", "camera", "item", "person", "x", "y",
           "box_x1", "box_y1", "box_x2", "box_y2", "source", "state"]
FLUSH_S = 1.0


class PositionLog:
    """Appends rows to the day's file; shared by every camera (one lock)."""

    def __init__(self, data_dir):
        self.dir = os.path.join(data_dir, "positions")
        self.lock = threading.Lock()
        self.day, self.f, self.w = None, None, None
        self.flushed = 0.0

    def _open(self, day):
        if self.f is not None:
            self.f.close()
        os.makedirs(self.dir, exist_ok=True)
        path = os.path.join(self.dir, f"{day}.csv")
        new = not os.path.isfile(path) or os.path.getsize(path) == 0
        # utf-8-sig: Excel opens the camera names right
        self.f = open(path, "a", newline="", encoding="utf-8-sig" if new else "utf-8")
        self.w = csv.writer(self.f)
        if new:
            self.w.writerow(COLUMNS)
        self.day = day

    def write(self, rows):
        """rows: [dict with COLUMNS keys, time_ms set]."""
        if not rows:
            return
        with self.lock:
            for r in rows:
                t = r["time_ms"] / 1000
                lt = time.localtime(t)
                day = time.strftime("%Y-%m-%d", lt)
                if day != self.day:
                    self._open(day)
                r["time"] = time.strftime("%Y-%m-%d %H:%M:%S", lt) + f".{int(r['time_ms']) % 1000:03d}"
                self.w.writerow(["" if r.get(c) is None else r.get(c) for c in COLUMNS])
            now = time.monotonic()
            if now - self.flushed >= FLUSH_S:
                self.f.flush()
                self.flushed = now

    def close(self):
        with self.lock:
            if self.f is not None:
                self.f.close()
                self.f = None
                self.day = None


_shared = {}
_lock = threading.Lock()


def shared(data_dir):
    key = os.path.abspath(data_dir)
    with _lock:
        if key not in _shared:
            _shared[key] = PositionLog(key)
        return _shared[key]


def close_all():
    with _lock:
        for log in _shared.values():
            log.close()
