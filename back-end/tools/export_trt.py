"""
export_trt.py — the pose model as a TensorRT engine (FP16), and how much
faster it is, on this machine's GPU.

    python tools/export_trt.py                 (from back-end/, the server stopped)
    python server.py --pose-trt                 then use it

Writes model/yolov8n-pose.engine (git-ignored: an engine only runs on the GPU
and TensorRT version it was built with), then times the .pt (FP16) and the
engine on frames of a recording, batches of --batch frames (the server runs
one batch for all its cameras). Run it with the server stopped: the server
holds most of a laptop GPU's memory, and timings with another program on the
GPU say nothing.
"""

import argparse
import glob
import os
import sys
import time

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
BACK_END = os.path.abspath(os.path.join(HERE, ".."))
MODEL_DIR = os.path.join(BACK_END, "model")


def frames(video, n):
    cap = cv2.VideoCapture(video)
    out = []
    while len(out) < n:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    return out or [np.zeros((1080, 1920, 3), np.uint8)] * n


def timing(model, batches, half):
    for b in batches[:3]:                    # warm up
        model.predict(b, half=half, verbose=False)
    torch.cuda.synchronize()
    ms = []
    for b in batches:
        t0 = time.perf_counter()
        model.predict(b, half=half, verbose=False)
        torch.cuda.synchronize()
        ms.append((time.perf_counter() - t0) * 1000)
    return np.median(ms), np.percentile(ms, 95)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--weights", default=os.path.join(MODEL_DIR, "yolov8n-pose.pt"))
    ap.add_argument("--batch", type=int, default=2, help="largest batch (the server's --max-cameras)")
    ap.add_argument("--video", help="frames to time on (default: the newest recording in data/recordings)")
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--no-export", action="store_true", help="only time an engine already there")
    a = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("TensorRT needs the CUDA GPU")
    free, total = torch.cuda.mem_get_info()
    if free < 1.5e9:
        print(f"WARNING: only {free / 1e9:.1f} of {total / 1e9:.1f} GB of GPU memory free: is the server "
              "running? Building may fail and the timings will be off.")

    from ultralytics import YOLO
    engine = os.path.splitext(a.weights)[0] + ".engine"
    if not a.no_export:
        print(f"building {engine} (FP16, batch 1-{a.batch}): a few minutes ...")
        YOLO(a.weights).export(format="engine", half=True, dynamic=True, batch=a.batch, imgsz=640,
                               device=0, workspace=2, verbose=False)
    video = a.video or max(glob.glob(os.path.join(BACK_END, "data", "recordings", "*.mp4")),
                           key=os.path.getmtime, default=None)
    imgs = frames(video, a.rounds * a.batch) if video else frames(None, a.rounds * a.batch)
    batches = [imgs[i:i + a.batch] for i in range(0, len(imgs) - a.batch + 1, a.batch)][:a.rounds]
    pt = timing(YOLO(a.weights), batches, True)
    trt = timing(YOLO(engine, task="pose"), batches, True)
    print(f"pose, batches of {a.batch} ({len(batches)} rounds): "
          f".pt FP16 {pt[0]:.1f} ms (p95 {pt[1]:.1f}), TensorRT FP16 {trt[0]:.1f} ms (p95 {trt[1]:.1f}): "
          f"{pt[0] / trt[0]:.1f}x")


if __name__ == "__main__":
    sys.exit(main())
