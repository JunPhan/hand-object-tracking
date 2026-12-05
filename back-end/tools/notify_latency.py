"""
notify_latency.py — how late the Telegram messages came, from the bot chat
exported by Telegram Desktop (Export chat history, JSON, no media).

    python tools/notify_latency.py data/telegram_export/result.json --since "2026-11-19 23:26"
    ... --camera "Camera 3"     only that camera's messages (a gone message naming
                                another camera too is left out); writes <export>.latency.Camera_3.json

Each message carries the moment it is about in its text (nvr/notify.py) and
Telegram's own date (when the message, its video uploaded, reached Telegram):

    after_hours   "Lấy đồ ngoài giờ / <camera>, HH:MM:SS: món ..."   the frame that
                  reported the pick -> message date (picture drawn + sendPhoto)
    gone          "... ra khỏi hình ở <camera> lúc HH:MM:SS"          the item last
                  seen -> message date. Split with the clip (data/clips.json, by the
                  clip id in the Đúng/Sai buttons): item last seen -> clip closed
                  (waiting until the holder is surely gone, the clip's tail),
                  then clip closed -> message (encoding, the 60 s wait by design,
                  frame + sendVideo).

Both times have 1 s steps. Messages sent while the server stopped (everything
pending goes out at once) are left out of "gone". Writes <export>.latency.json.
"""

import argparse
import base64
import datetime as dt
import json
import os
import re

import numpy as np

TIME = r"(\d\d:\d\d:\d\d)"
GONE_END = re.compile(r"ra khỏi hình ở (.*?) lúc " + TIME)
AFTER = re.compile(r"([^\n,]+), " + TIME + r": ")


def text_of(m):
    t = m.get("text")
    return t if isinstance(t, str) else "".join(e if isinstance(e, str) else e.get("text", "") for e in t)


def at_or_before(sent, hhmmss):
    """The datetime of a HH:MM:SS that happened at or before `sent` (within a day)."""
    h, mi, s = map(int, hhmmss.split(":"))
    t = sent.replace(hour=h, minute=mi, second=s)
    return t - dt.timedelta(days=1) if t > sent + dt.timedelta(seconds=1) else t


def clip_id(m):
    for row in m.get("inline_bot_buttons") or []:
        for b in row:
            raw = b.get("dataBase64")
            if raw:
                data = base64.b64decode(raw + "=" * (-len(raw) % 4)).decode("utf-8", "replace")
                if data.startswith("rv:"):
                    return data.split(":")[1]
    return None


def pct(v):
    if not v:
        return None
    a = np.asarray(v, float)
    return {"n": len(a), "p50": round(float(np.percentile(a, 50)), 1), "p95": round(float(np.percentile(a, 95)), 1),
            "min": round(float(a.min()), 1), "max": round(float(a.max()), 1)}


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("export", help="result.json of the exported bot chat")
    ap.add_argument("--clips", default=os.path.join(here, "data", "clips.json"))
    ap.add_argument("--since", help="only messages from this local time (YYYY-MM-DD HH:MM)")
    ap.add_argument("--camera", help="only this camera's messages (e.g. \"Camera 3\")")
    ap.add_argument("--stop-window", type=float, default=15.0,
                    help="a gone message this many s before 'Server dừng.' was flushed at stop")
    a = ap.parse_args()

    msgs = json.load(open(a.export, encoding="utf-8"))["messages"]
    since = dt.datetime.strptime(a.since, "%Y-%m-%d %H:%M") if a.since else None
    clips = {}
    if os.path.isfile(a.clips):
        raw = json.load(open(a.clips, encoding="utf-8"))
        clips = {c["id"]: c for c in (raw if isinstance(raw, list) else raw.get("clips", []))}
    stops = [dt.datetime.fromisoformat(m["date"]) for m in msgs if text_of(m).startswith("Server dừng")]

    after, gone, flushed = [], [], 0
    split = {"seen_to_clip_end_s": [], "clip_end_to_message_s": [], "after_wait_s": []}
    sizes = []
    for m in msgs:
        if m.get("type") != "message":
            continue
        sent = dt.datetime.fromisoformat(m["date"])
        if since and sent < since:
            continue
        text = text_of(m)
        if text.startswith("Lấy đồ ngoài giờ"):
            hit = AFTER.search(text)
            if hit and (not a.camera or hit.group(1).strip() == a.camera):
                after.append((sent - at_or_before(sent, hit.group(2))).total_seconds())
        elif text.startswith("Món bị mang ra"):
            found = GONE_END.findall(text)
            if a.camera and any(cam.strip() != a.camera for cam, _ in found):
                continue
            ends = [at_or_before(sent, x) for _, x in found]
            if not ends:
                continue
            if any(dt.timedelta(0) <= s - sent <= dt.timedelta(seconds=a.stop_window) for s in stops):
                flushed += 1
                continue
            last = max(ends)
            gone.append((sent - last).total_seconds())
            c = clips.get(clip_id(m))
            if c and c.get("endedAt"):
                clip_end = dt.datetime.fromtimestamp(c["endedAt"] / 1000)
                split["seen_to_clip_end_s"].append((clip_end - last).total_seconds())
                split["clip_end_to_message_s"].append((sent - clip_end).total_seconds())
                split["after_wait_s"].append((sent - clip_end).total_seconds() - 60.0)
                if m.get("file_size"):
                    sizes.append(m["file_size"] / 1e6)

    report = {"since": a.since, "camera": a.camera, "after_hours_s": pct(after), "gone_s": pct(gone), "gone_flushed_at_stop": flushed,
              "gone_split": {k: pct(v) for k, v in split.items()}, "gone_video_mb": pct(sizes)}
    for k, v in report.items():
        print(f"{k}: {v}")
    out = os.path.splitext(a.export)[0] + ".latency" + (f".{a.camera.replace(' ', '_')}" if a.camera else "") + ".json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
