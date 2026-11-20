"""Demo figure for the SSRC paper: one real journey (item 1517, person #488, Camera 3,
19/11/2026 16:55:13 -> 16:55:25) taken from the saved clip, four frames with the
system's own overlay, faces blurred.

run with the back-end venv:
  back-end/.venv/Scripts/python.exe docs/bao-cao/_nguon/fig_demo.py
"""
import os
import cv2
import numpy as np
from ultralytics import YOLO

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
CLIP = os.path.join(ROOT, "back-end", "data", "clips", "22d050b924bf", "2026-11-19", "165432_5add84.mp4")
POSE = os.path.join(ROOT, "back-end", "model", "yolov8n-pose.pt")
OUT = os.path.join(ROOT, "docs", "bao-cao", "hinh", "demo_hanh_trinh.png")

# clip offset (s) -> panel label
PANELS = [
    (40.8, "(a) 16:55:13"),
    (42.4, "(b) 16:55:15"),
    (44.0, "(c) 16:55:17"),
    (52.6, "(d) 16:55:25"),
]


def blur_faces(img, model):
    """Blur an ellipse around each head found from the face keypoints (nose, eyes, ears)."""
    h, w = img.shape[:2]
    res = model.predict(img, imgsz=960, conf=0.15, device="cpu", verbose=False)[0]
    if res.keypoints is None:
        return img
    out = img.copy()
    blurred = cv2.GaussianBlur(img, (0, 0), 9)
    mask = np.zeros((h, w), np.uint8)
    kxy, kc = res.keypoints.xy.numpy(), res.keypoints.conf.numpy()
    for i in range(len(kxy)):
        pts = kxy[i][:5][kc[i][:5] > 0.3]
        if len(pts) == 0:
            continue
        cx, cy = pts.mean(axis=0)
        # head size from the box width, bounded so a half-seen person still gets a sensible blur
        x1, y1, x2, y2 = res.boxes.xyxy[i].numpy()
        r = int(np.clip((x2 - x1) * 0.22, 14, 40))
        cv2.ellipse(mask, (int(cx), int(cy - r * 0.15)), (r, int(r * 1.25)), 0, 0, 360, 255, -1)
    m = cv2.GaussianBlur(mask, (0, 0), 3)[..., None] / 255.0
    return (blurred * m + out * (1 - m)).astype(np.uint8)


def label(img, text):
    cv2.rectangle(img, (0, img.shape[0] - 46), (250, img.shape[0]), (0, 0, 0), -1)
    cv2.putText(img, text, (10, img.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2, cv2.LINE_AA)
    return img


CLIP_DAY = os.path.join(ROOT, "back-end", "data", "clips", "22d050b924bf", "2026-11-19")
BG_OUT = os.path.join(ROOT, "docs", "bao-cao", "hinh", "nen_camera3_lab.png")
# the times Camera 3 looked at the lab exactly as in the clip above (ORB + homography against
# its first frame, mean corner shift <= 6 px): 13:10-17:14 and 17:21-19:24 on 19/11. Before,
# between and after, the camera was turned; from 20:29 it was in another room.
VIEW = [("131100", "171400"), ("172100", "192400")]


def background(model):
    """The empty lab in that view: the median of mid-clip frames over the afternoon removes
    the people walking by and the drawn items; a face left by someone sitting there for hours
    and the timestamp line are blurred."""
    names = sorted(f for f in os.listdir(CLIP_DAY) if f.endswith(".mp4")
                   and any(a <= f[:6] <= b for a, b in VIEW))
    frames = []
    for f in names[:: max(1, len(names) // 200)]:
        cap = cv2.VideoCapture(os.path.join(CLIP_DAY, f))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // 2)
        ok, im = cap.read()
        if ok and im.shape == (540, 960, 3):
            frames.append(im)
    bg = np.median(np.stack(frames), axis=0).astype(np.uint8)
    bg = blur_faces(bg, model)
    soft = cv2.GaussianBlur(bg, (0, 0), 12)
    bg[0:32, 0:350] = soft[0:32, 0:350]                     # the timestamp, smeared by the median
    # the person at the middle desk sat there most of the afternoon: blur the head left behind
    m = np.zeros(bg.shape[:2], np.uint8)
    cv2.ellipse(m, (555, 330), (55, 60), 0, 0, 360, 255, -1)
    m = cv2.GaussianBlur(m, (0, 0), 6)[..., None] / 255.0
    bg = (soft * m + bg * (1 - m)).astype(np.uint8)
    cv2.imwrite(BG_OUT, bg)
    print("wrote", BG_OUT, f"(median of {len(frames)} clips)")


def main():
    model = YOLO(POSE)
    background(model)
    cap = cv2.VideoCapture(CLIP)
    tiles = []
    for t, text in PANELS:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, f = cap.read()
        if not ok:
            raise SystemExit(f"cannot read frame at {t}s")
        tiles.append(label(blur_faces(f, model), text))
    gap = 8
    white_v = np.full((tiles[0].shape[0], gap, 3), 255, np.uint8)
    rows = [np.hstack([tiles[0], white_v, tiles[1]]), np.hstack([tiles[2], white_v, tiles[3]])]
    white_h = np.full((gap, rows[0].shape[1], 3), 255, np.uint8)
    cv2.imwrite(OUT, np.vstack([rows[0], white_h, rows[1]]))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
