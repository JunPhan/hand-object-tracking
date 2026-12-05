"""
record_camera.py — save a camera's raw picture (no drawings) to a video file,
to replay later through the item follower offline:

    python tools/record_camera.py "Camera 3" --seconds 180
    python tools/run_video.py data/recordings/<file>.mp4

Several cameras at once, on one clock (tools/run_cameras.py replays them
together: ids and items across cameras):

    python tools/record_camera.py "Camera 1" "Camera 2" --seconds 180

The camera is looked up by name or id in data/cameras.json (its RTSP URL or
usb:N). An RTSP camera can be recorded while the server watches it; a USB
camera cannot (only one program may open it), so stop the server first.
Files go to data/recordings/ (git-ignored with the rest of data/: they show
real people), named <camera id>_<YYYYmmdd_HHMMSS>.mp4, H.264 at the camera's
own size and --fps, each frame at the time it was read (a camera that sends
fewer frames does not make the video run fast), and <...>.json with the time
of the first frame, to line recordings of several cameras up.
"""

import argparse
import json
import os
import re
import sys
import threading
import time
from fractions import Fraction

import av
import cv2

BACK_END = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, BACK_END)   # back-end/: the nvr package, data/
from nvr.store import USB_PATTERN  # noqa: E402


def find_camera(data_dir, which):
    with open(os.path.join(data_dir, "cameras.json"), encoding="utf-8") as f:
        cams = json.load(f)
    cams = cams if isinstance(cams, list) else cams.get("cameras", cams)
    cams = cams if isinstance(cams, list) else list(cams.values())
    for c in cams:
        if which in (c.get("id"), c.get("name")):
            return c
    names = ", ".join(f"{c.get('name')} ({c.get('id')})" for c in cams)
    raise SystemExit(f"no camera {which!r}; cameras: {names}")


def open_source(url):
    m = USB_PATTERN.match(url)
    if m:
        return cv2.VideoCapture(int(m.group(1)), cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
    return cv2.VideoCapture(url, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000,
                                                  cv2.CAP_PROP_READ_TIMEOUT_MSEC, 8000])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("camera", nargs="+", help="camera name(s) or id(s), as in data/cameras.json")
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--fps", type=float, default=15, help="frames per second written (the server analyses 15)")
    ap.add_argument("--stream", type=int, choices=(1, 2),
                    help="RTSP .../streamN to read instead of the camera's own URL: a Tapo camera "
                         "serves its main stream (1) to few viewers at once; the sub stream (2) is "
                         "smaller but free while the server reads stream1")
    ap.add_argument("--data-dir", default=os.path.join(BACK_END, "data"))
    ap.add_argument("--out", help="output file, one camera only (default: <data-dir>/recordings/<id>_<time>.mp4)")
    a = ap.parse_args()
    if a.out and len(a.camera) > 1:
        ap.error("--out is for one camera")

    cams = [find_camera(a.data_dir, c) for c in a.camera]
    stamp = time.strftime("%Y%m%d_%H%M%S")
    stop = threading.Event()
    threads = []
    for cam in cams:
        out = a.out or os.path.join(a.data_dir, "recordings", f"{cam['id']}_{stamp}.mp4")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        th = threading.Thread(target=record, args=(cam, out, a, stop), daemon=True)
        th.start()
        threads.append(th)
    try:
        while any(th.is_alive() for th in threads):
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("stopped", file=sys.stderr)
        stop.set()
        for th in threads:
            th.join()


def record(cam, out, a, stop):
    url = cam["url"]
    if a.stream and re.search(r"/stream\d$", url):
        url = re.sub(r"/stream\d$", f"/stream{a.stream}", url)
    usb = USB_PATTERN.match(url) is not None
    for attempt in range(1 if usb else 5):   # an IP camera may refuse a session for a moment
        cap = open_source(url)               # (Tapo: few at once; a closed one lingers)
        if cap.isOpened():
            break
        cap.release()
        time.sleep(3)
    else:
        print(f"cannot open {cam.get('name')}: "
              + ("a USB camera is busy while the server runs; stop the server first" if usb
                 else "the camera refused the stream (too many viewers: the server, the Tapo "
                      "app? try --stream 2)"), file=sys.stderr)
        return

    container = stream = None
    gap, t0, next_t, n, first, last_pts = 1.0 / a.fps, time.time(), 0.0, 0, None, -1
    try:
        while time.time() - t0 < a.seconds and not stop.is_set():
            ok, frame = cap.read()
            if not ok:
                if usb:
                    print(f"{cam.get('name')} stopped sending; keeping what was recorded", file=sys.stderr)
                    break
                # an RTSP camera drops a session now and then (2026-11-30 15:43: the server
                # started meanwhile, Camera 3 stopped after 43 s of 300): open it again and go
                # on; the gap stays a gap (each frame is written at the time it was read)
                print(f"{cam.get('name')} stopped sending at {time.time() - t0:.0f} s; opening it again",
                      file=sys.stderr)
                cap.release()
                cap = None
                while cap is None and time.time() - t0 < a.seconds and not stop.is_set():
                    c = open_source(url)
                    if c.isOpened():
                        cap = c
                    else:
                        c.release()
                        time.sleep(2)
                if cap is None:
                    break
                continue
            now = time.time()
            if now - t0 < next_t:            # faster than --fps: drop
                continue
            next_t += gap
            if container is None:
                h, w = frame.shape[:2]
                container = av.open(out, mode="w")
                stream = container.add_stream("libx264", rate=Fraction(round(a.fps * 1000), 1000))
                stream.width, stream.height, stream.pix_fmt = w - w % 2, h - h % 2, "yuv420p"
                stream.options = {"crf": "18", "preset": "veryfast"}
                first = now
                with open(os.path.splitext(out)[0] + ".json", "w", encoding="utf-8") as f:
                    json.dump({"camera": cam.get("name"), "cameraId": cam.get("id"), "startedAt": first,
                               "fps": a.fps}, f)
                print(f"recording {cam.get('name')} {w}x{h} at {a.fps:g} fps for {a.seconds:g} s -> {out}",
                      flush=True)
            pts = max(last_pts + 1, int(round((now - first) * a.fps)))   # when it was read
            last_pts = pts
            vf = av.VideoFrame.from_ndarray(frame[:stream.height, :stream.width], format="bgr24")
            vf.pts = pts
            for packet in stream.encode(vf):
                container.mux(packet)
            n += 1
    finally:
        if cap is not None:
            cap.release()
        if container is not None:
            for packet in stream.encode():
                container.mux(packet)
            container.close()
    print(f"{cam.get('name')}: saved {n} frames ({0 if first is None else time.time() - first:.0f} s) to {out}")


if __name__ == "__main__":
    main()
