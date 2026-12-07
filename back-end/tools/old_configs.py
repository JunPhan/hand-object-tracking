"""
old_configs.py — the two earlier model sets of the SSRC paper's table "So sánh các cấu
hình mô hình", run again on the annotated videos (V14, V21) and scored like the
proposed one (tools/score.py, the same truth files, a match within 3 s):

    videomae      VideoMAE-SSv2 alone says when a hand picks up / puts down; the
                  item's way follows the hand (no Hands23, no YOLOE / SAM / VitTrack)
    videomae_sam  VideoMAE + Hands23 + the item models of then (YOLOE, SAM 2.1,
                  VitTrack): the server as it was before 2026-11-19

Both run the code of commit b564e45 (2026-11-17, the last one with VideoMAE and
SAM 2.1), unpacked from git into tools/out/code_b564e45 on first use, with the
weights of today's back-end/model and back-end/third_party. Every model runs
inline (sync), so a video gives the same events every run.

    python tools/old_configs.py                         both configs, both videos
    python tools/old_configs.py --configs videomae --videos V14 --seconds 30    a quick try
    python tools/old_configs.py --summary               the table of the runs done
    python tools/old_configs.py --video                 demo videos: tools/out/old_configs/demo/<config>/<video>/demo.mp4
                                                        (a run of its own: drawing slows it, not a timing)

One video of your own, the two old configs and today's (de_xuat: tools/run_cameras.py,
models in step) in turn, a table of what each reported (scored with --truth), and with
--video their demo videos side by side (so_sanh.mp4):

    python tools/old_configs.py --input D:/videos/lab.mp4 --video
    python tools/old_configs.py --input D:/videos/lab.mp4 --truth truth_lab.csv --video
    python tools/old_configs.py --input D:/videos --video          every video in the folder
    -> tools/out/old_configs/input/<name>/<config>/ and so_sanh.mp4; input/compare.csv: all of them
       with --video also chong.mp4: the video as it is, the three configs' items on it, one colour
       each (COLOURS: VideoMAE blue, VideoMAE + Hands23 + SAM 2.1 red, de_xuat green)

Out: tools/out/old_configs/<config>/<video>/events.csv (score.py's format),
score.json, run.json (wall time, frames); tools/out/old_configs/summary.csv.
The wall time counts only when no other process uses the GPU (the live server):
check nvidia-smi first.
"""

import argparse
import csv
import io
import json
import os
import subprocess
import sys
import tarfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BACK = os.path.dirname(HERE)
REPO = os.path.dirname(BACK)
COMMIT = "b564e45"
SNAP = os.path.join(HERE, "out", f"code_{COMMIT}")
OUT = os.path.join(HERE, "out", "old_configs")
MANIFEST = os.path.join(BACK, "data", "experiments", "ssrc_hienco.json")
CONFIGS = ("videomae", "videomae_sam")


def snapshot():
    """Unpack back-end/ of COMMIT into SNAP (once) -> its back-end folder."""
    root = os.path.join(SNAP, "back-end")
    if not os.path.isdir(root):
        tar = subprocess.run(["git", "-C", REPO, "archive", "--format=tar", COMMIT, "back-end"],
                             check=True, capture_output=True).stdout
        with tarfile.open(fileobj=io.BytesIO(tar)) as t:
            t.extractall(SNAP, filter="data")
        print(f"code of {COMMIT}: {root}")
    return root


def load_old(root):
    """Import the old modules (old ones first on the path: engine, item_tracker, ...)."""
    sys.path[:0] = [os.path.join(root, "tracking"), root]
    import engine           # noqa: F401  (b564e45's, not pose/engine)
    import run_video
    return run_video


def make_runner(rv, cfg, device):
    """b564e45's run_video.Runner with the models of `cfg` (its own __init__ loads all)."""
    import engine
    import action_model
    import hand_model
    import item_models
    import item_tracker
    a = argparse.Namespace(device=device, conf=0.4, item_models=cfg == "videomae_sam", stabilize=False)
    if engine.cfg is None:
        engine.cfg = rv.engine_args(a)
        engine.cfg.yolo_weights = os.path.join(BACK, "model", "yolov8n-pose.pt")
        engine.models = engine.Models(engine.cfg)
    run = rv.Runner.__new__(rv.Runner)
    run.models, run.a, run.n, run.stab = engine.models, a, 0, None
    run.bt = run.models.new_tracker()
    actions = action_model.ActionWatch(action_model.shared(device))
    hands = vision = None
    if cfg == "videomae_sam":
        third = os.path.join(BACK, "third_party", "hands23_detector")
        model = hand_model.HandsModel(device, root=third,
                                      weights=os.path.join(third, "model_weights", "model_hands23.pth"))
        if not model.ready():
            sys.exit(f"Hands23 did not load: {model.error}")
        hands = hand_model.HandsFeed(model, sync=True)
        vision = item_models.shared(model_dir=os.path.join(BACK, "model"), device=device)
    run.tracker = item_tracker.ItemTracker(vision=vision, actions=actions, hands=hands)
    return run


TITLE = {"videomae": "VideoMAE only", "videomae_sam": "VideoMAE + Hands23 + SAM 2.1"}
# the colour of each old config's ways in its demo (BGR): told apart from today's amber at a glance
WAY = {"videomae": (255, 140, 30), "videomae_sam": (40, 40, 230)}       # blue, red


def draw_items(img, items, way):
    """b564e45's follow.draw with the way, the item held and its name in `way` (it drew
    them amber, as today's server does): where it was taken from (red ring, cross), its
    way, its box while held, a green dot where it was put down."""
    import cv2
    import numpy as np
    red, green = (77, 90, 255), (138, 195, 76)
    h, w = img.shape[:2]
    k = max(1, round(w / 640))
    for it in items:
        pts = np.int32([[x * w, y * h] for x, y in it["path"]])
        if len(pts) == 0:
            if it["end"] is not None and it["state"] != "held":   # long ended: where it lies, its number
                x, y = int(it["end"][0] * w), int(it["end"][1] * h)
                dot = green if it["state"] == "placed" else (230, 230, 230)
                cv2.circle(img, (x, y), 3 * k, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(img, (x, y), 3 * k - 1, dot, -1, cv2.LINE_AA)
                for col, th in (((0, 0, 0), 3 * k), (dot, k)):
                    cv2.putText(img, str(it["id"]), (x + 4 * k, y - 3 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * k,
                                col, th, cv2.LINE_AA)
            continue
        held = it["state"] == "held"
        color = way
        if len(pts) > 1:
            cv2.polylines(img, [pts], False, (0, 0, 0), k + 2, cv2.LINE_AA)
            cv2.polylines(img, [pts], False, way, k, cv2.LINE_AA)
        sx, sy = (int(v) for v in pts[0])
        r = 6 * k
        cv2.circle(img, (sx, sy), r, (0, 0, 0), k + 2, cv2.LINE_AA)
        cv2.circle(img, (sx, sy), r, red, k, cv2.LINE_AA)
        d = int(r * 0.6)
        cv2.line(img, (sx - d, sy - d), (sx + d, sy + d), red, k, cv2.LINE_AA)
        cv2.line(img, (sx - d, sy + d), (sx + d, sy - d), red, k, cv2.LINE_AA)
        box = it.get("box")
        name = f"item {it['id']}"
        if box is not None:
            bx = (int(box[0] * w), int(box[1] * h), int(box[2] * w), int(box[3] * h))
            cv2.rectangle(img, bx[:2], bx[2:], (0, 0, 0), k + 2)
            cv2.rectangle(img, bx[:2], bx[2:], color, k)
        if held and box is not None:
            label, at = name, (bx[0], bx[1] - 4 * k)
        elif held:
            x, y = int(pts[-1][0]), int(pts[-1][1])
            r = 12 * k
            cv2.rectangle(img, (x - r, y - r), (x + r, y + r), color, k)
            label, at = name, (int(x - r), int(y - r - 4 * k))
        elif it["end"] is not None:
            x, y = int(it["end"][0] * w), int(it["end"][1] * h)
            r = 6 * k
            if it["state"] == "placed":
                cv2.circle(img, (x, y), r, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(img, (x, y), r - k, green, -1, cv2.LINE_AA)
                color = green
                label = f"{name} put down here"
            else:
                cv2.rectangle(img, (x - r, y - r), (x + r, y + r), (0, 0, 0), -1)
                cv2.rectangle(img, (x - r + k, y - r + k), (x + r - k, y + r - k), color, -1)
                label = f"{name} {it['state']}"
            at = (x + r + 3 * k, y + 4 * k)
        else:
            continue
        cv2.putText(img, label, at, cv2.FONT_HERSHEY_SIMPLEX, 0.45 * k, (0, 0, 0), 3 * k, cv2.LINE_AA)
        cv2.putText(img, label, at, cv2.FONT_HERSHEY_SIMPLEX, 0.45 * k, color, k, cv2.LINE_AA)
    return img


class Demo:
    """--video: what the config saw, drawn as b564e45's run_video drew it (people, the
    items and their ways, the last events), its name and the time on top; H.264."""

    def __init__(self, path, w, h, fps, title):
        import av
        self.av, self.title = av, title
        self.container = av.open(path, mode="w")
        self.stream = self.container.add_stream("libx264", rate=round(fps))
        self.stream.width, self.stream.height, self.stream.pix_fmt = w - w % 2, h - h % 2, "yuv420p"
        self.stream.options = {"crf": "24", "preset": "veryfast"}

    def write(self, img, t):
        import cv2
        img = img[:self.stream.height, :self.stream.width]
        cv2.rectangle(img, (0, 0), (img.shape[1], 40), (0, 0, 0), -1)
        cv2.putText(img, f"{self.title}   {t:6.1f}s", (12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2,
                    cv2.LINE_AA)
        for packet in self.stream.encode(self.av.VideoFrame.from_ndarray(img, format="bgr24")):
            self.container.mux(packet)

    def close(self):
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()


def run_one(rv, cfg, name, video, camera, device, fps, seconds, want_video=False, out_dir=None):
    import cv2
    from collections import deque
    # a demo run apart (tools/out/old_configs/demo/...): its run time must not land in the summary
    if out_dir is None:
        out_dir = os.path.join(OUT, "demo", cfg, name) if want_video else os.path.join(OUT, cfg, name)
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(os.path.join(BACK, video))
    if not cap.isOpened():
        sys.exit(f"cannot open {video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25
    W, H = int(cap.get(3)), int(cap.get(4))
    step = max(1, round(src_fps / fps))
    scale = 2 if W < 500 else 1
    demo = Demo(os.path.join(out_dir, "demo.mp4"), W * scale, H * scale, src_fps / step, TITLE[cfg]) \
        if want_video else None
    recent = deque(maxlen=6)
    run = make_runner(rv, cfg, device)
    import follow                       # b564e45's: run_video.draw calls follow.draw
    follow.draw = lambda img, items, way=WAY[cfg]: draw_items(img, items, way)
    rows, idx, n = [], 0, 0
    tracks, ended = [], set()          # where each item is, every analysed frame (overlay)
    t0 = time.perf_counter()
    while True:
        ok, img = cap.read()
        if not ok:
            break
        idx += 1
        t = idx / src_fps
        if seconds is not None and t > seconds:
            break
        if idx % step:
            continue
        n += 1
        people, events = run.step(t, img)
        tracks += track_rows(run.tracker.follow.trails, t, W, H, ended)
        recent.extend(ev for ev in events if ev["type"] not in ("left", "end"))
        if demo is not None:
            demo.write(rv.draw(run.frame, people, run.tracker, list(recent), scale), t)
        for ev in events:
            if ev["type"] in ("pick", "pick?", "repick", "placed"):
                pt = ev.get("point")
                rows.append([ev["t"], camera, ev["type"], ev.get("item", ""), ev["trackId"],
                             "" if pt is None else round(pt[0] / W, 4), "" if pt is None else round(pt[1] / H, 4)])
                print(f"{cfg} {name} {ev['t']:7.2f}s {ev['type']:<7} item {ev.get('item')} #{ev['trackId']}"
                      f" ({ev.get('by', '')})", flush=True)
    wall = time.perf_counter() - t0
    cap.release()
    if demo is not None:
        demo.close()
        print(f"demo video: {os.path.join(out_dir, 'demo.mp4')}")
    write_tracks(os.path.join(out_dir, "tracks.csv"), tracks)
    with open(os.path.join(out_dir, "events.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "camera", "type", "item", "person", "x", "y"])
        w.writerows(rows)
    info = {"config": cfg, "video": video, "src": source_id(video), "frames": n, "video_s": round(idx / src_fps, 1),
            "wall_s": round(wall, 1), "fps": fps, "commit": COMMIT, "partial": seconds is not None,
            "video_out": want_video}   # drawing and encoding the demo slows the run: not a timing
    with open(os.path.join(out_dir, "run.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    print(f"== {cfg} {name}: {n} frames, {idx / src_fps:.0f} s of video in {wall:.0f} s, {len(rows)} events")
    return out_dir


# ---------------------------------------------------------------- the three on one picture
# tracks.csv: a row per item in hand per analysed frame, one more when its way ends; the
# same for every config (today's from its positions/*.csv), so one drawing shows them all
TRACK_FIELDS = ["time_s", "item", "x", "y", "x1", "y1", "x2", "y2", "state"]
COLOURS = {"videomae": (255, 140, 30), "videomae_sam": (40, 40, 230), "de_xuat": (60, 200, 60)}  # BGR
SHORT = {"videomae": "VideoMAE", "videomae_sam": "VideoMAE+Hands23+SAM", "de_xuat": "De xuat"}


def track_rows(trails, t, W, H, ended):
    """b564e45's trails at time t -> tracks.csv rows (normalized)."""
    out = []
    for tr in trails:
        if not tr.path or (not tr.active and tr.item.id in ended):
            continue
        if tr.active:
            ended.discard(tr.item.id)
            x, y = tr.path[-1][1:]
            state = "held"
        else:
            x, y = tr.end if tr.end is not None else tr.path[-1][1:]
            state = tr.state
            ended.add(tr.item.id)
        box = tr.box if tr.box is not None else (tr.held[3] if tr.held is not None and tr.active else None)
        b = ["", "", "", ""] if box is None else [round(box[0] / W, 4), round(box[1] / H, 4),
                                                  round(box[2] / W, 4), round(box[3] / H, 4)]
        out.append([round(t, 3), tr.item.id, round(x / W, 4), round(y / H, 4)] + b + [state])
    return out


def write_tracks(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(TRACK_FIELDS)
        w.writerows(rows)


def start_of(video):
    """When a recording started (epoch s), as tools/run_cameras.py reads it: its .json, else
    the time in its name, else 0 (today's positions are on that clock)."""
    import re
    side = os.path.splitext(video)[0] + ".json"
    if os.path.isfile(side):
        return float(json.load(open(side, encoding="utf-8"))["startedAt"])
    m = re.search(r"(\d{8}_\d{6})", os.path.basename(video))
    return time.mktime(time.strptime(m.group(1), "%Y%m%d_%H%M%S")) if m else 0.0


def proposed_tracks(out_dir, video):
    """Today's positions/*.csv of a run_cameras run -> tracks.csv rows, video seconds."""
    import glob
    t0 = start_of(video)
    rows = []
    for p in glob.glob(os.path.join(out_dir, "positions", "*.csv")):
        for r in csv.DictReader(open(p, encoding="utf-8-sig")):
            state = {"held": "held"}.get(r["state"], r["state"])
            rows.append([round(int(r["time_ms"]) / 1000 - t0, 3), r["item"], r["x"], r["y"],
                         r.get("box_x1", ""), r.get("box_y1", ""), r.get("box_x2", ""), r.get("box_y2", ""), state])
    rows.sort(key=lambda r: r[0])
    return rows


def load_tracks(path):
    rows = []
    for r in csv.DictReader(open(path, encoding="utf-8-sig")):
        box = None if r["x1"] in ("", None) else tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2"))
        rows.append((float(r["time_s"]), r["item"], float(r["x"]), float(r["y"]), box, r["state"]))
    return rows


LEGEND = {"videomae": "Chỉ VideoMAE",
          "videomae_sam": "VideoMAE + Hands23 + SAM 2.1",
          "de_xuat": "Đề xuất (Hands23 + VitTrack + YOLOE + nền kép)"}
FONT = "C:/Windows/Fonts/arial.ttf"


def make_legend(configs, W):
    """What each line is, in Vietnamese (PIL: OpenCV draws no diacritics) -> a BGR picture.
    Today's config is listed too when not run here: a saved clip has it drawn in, amber."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    rows = [(COLOURS[c], LEGEND[c]) for c in configs]
    if "de_xuat" not in configs:
        rows.append(((0, 200, 255), "Đề xuất (có sẵn trong clip, vàng; trắng khi đã đặt)"))
    size = max(13, round(W / 60))
    font = ImageFont.truetype(FONT, size)
    head = ImageFont.truetype(FONT, size, index=0)
    pad, sw, gap = size // 2, size, size // 3
    lines = [("Đường đi của từng cấu hình", None)] + [(name, col) for col, name in rows]
    width = max(int(font.getlength(t)) for t, _ in lines) + sw + gap + 3 * pad
    lh = size + gap
    img = Image.new("RGB", (width, pad * 2 + lh * len(lines)), (20, 20, 20))
    d = ImageDraw.Draw(img)
    for n, (text, col) in enumerate(lines):
        y = pad + n * lh
        if col is None:
            d.text((pad, y), text, font=head, fill=(255, 255, 255))
            continue
        d.rectangle([pad, y + size // 4, pad + sw, y + size // 4 + max(4, size // 4)], fill=col[::-1])
        d.text((pad + sw + gap, y), text, font=font, fill=(255, 255, 255))
    return np.array(img)[:, :, ::-1].copy()


def overlay(video, tracks, out, fps=15):
    """The video as it is (no one's drawing), every config's items on it in its colour:
    the way, the box while held, a ring where it was taken, a dot where it was put down
    (a square: carried out); a legend top left."""
    import av
    import cv2
    import numpy as np
    cap = cv2.VideoCapture(video)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25
    W, H = int(cap.get(3)), int(cap.get(4))
    step = max(1, round(src_fps / fps))
    k = max(1, round(W / 1280))            # line and text size: 1 up to ~1900 px wide
    outc = av.open(out, mode="w")
    st = outc.add_stream("libx264", rate=round(src_fps / step))
    st.width, st.height, st.pix_fmt = W - W % 2, H - H % 2, "yuv420p"
    st.options = {"crf": "22", "preset": "veryfast"}
    legend_img = None
    seen = {c: {} for c in tracks}          # config -> item -> {"path", "box", "state", "t"}
    at = {c: 0 for c in tracks}
    idx = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        idx += 1
        if idx % step:
            continue
        t = idx / src_fps
        for cfg, rows in tracks.items():
            while at[cfg] < len(rows) and rows[at[cfg]][0] <= t:
                tt, item, x, y, box, state = rows[at[cfg]]
                it = seen[cfg].setdefault(item, {"path": [], "box": None, "state": "held", "t": tt})
                if state == "held":
                    it["path"].append((int(x * W), int(y * H)))
                    it["box"] = box
                else:
                    it["end"] = (int(x * W), int(y * H))
                it["state"], it["t"] = state, tt
                at[cfg] += 1
        for cfg in tracks:
            col = COLOURS[cfg]
            for item, it in seen[cfg].items():
                pts = it["path"]
                if len(pts) > 1:
                    arr = np.int32(pts)
                    cv2.polylines(img, [arr], False, (0, 0, 0), 2 * k + 2, cv2.LINE_AA)
                    cv2.polylines(img, [arr], False, col, 2 * k, cv2.LINE_AA)
                if pts:
                    cv2.circle(img, pts[0], 7 * k, (0, 0, 0), k + 2, cv2.LINE_AA)
                    cv2.circle(img, pts[0], 7 * k, col, k + 1, cv2.LINE_AA)
                if it["state"] == "held" and t - it["t"] < 0.5:
                    if it["box"] is not None:
                        b = it["box"]
                        p1, p2 = (int(b[0] * W), int(b[1] * H)), (int(b[2] * W), int(b[3] * H))
                        cv2.rectangle(img, p1, p2, (0, 0, 0), 2 * k + 2)
                        cv2.rectangle(img, p1, p2, col, 2 * k)
                        tag_at = (p1[0], p1[1] - 6 * k)
                    else:
                        tag_at = (pts[-1][0] + 8 * k, pts[-1][1] - 8 * k) if pts else None
                elif it.get("end") is not None:
                    x, y = it["end"]
                    if it["state"] == "placed":
                        cv2.circle(img, (x, y), 7 * k, (0, 0, 0), -1, cv2.LINE_AA)
                        cv2.circle(img, (x, y), 6 * k, col, -1, cv2.LINE_AA)
                    else:
                        cv2.rectangle(img, (x - 7 * k, y - 7 * k), (x + 7 * k, y + 7 * k), (0, 0, 0), -1)
                        cv2.rectangle(img, (x - 6 * k, y - 6 * k), (x + 6 * k, y + 6 * k), col, -1)
                    tag_at = (x + 9 * k, y + 4 * k)
                else:
                    tag_at = None
                if tag_at is not None:
                    tag = f"{SHORT[cfg]} #{item}"
                    for c, th in (((0, 0, 0), 3 * k), (col, k)):
                        cv2.putText(img, tag, tag_at, cv2.FONT_HERSHEY_SIMPLEX, 0.45 * k, c, th, cv2.LINE_AA)
        # the legend, bottom right (drawn once, pasted on every frame)
        if legend_img is None:
            legend_img = make_legend(list(tracks), W)
        lh_, lw_ = legend_img.shape[:2]
        m = max(6, W // 160)
        y0, x0 = H - lh_ - m, W - lw_ - m
        roi = img[y0:y0 + lh_, x0:x0 + lw_]
        img[y0:y0 + lh_, x0:x0 + lw_] = (0.25 * roi + 0.75 * legend_img).astype(np.uint8)
        img = img[:st.height, :st.width]
        for packet in st.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(img), format="bgr24")):
            outc.mux(packet)
    for packet in st.encode():
        outc.mux(packet)
    outc.close()
    cap.release()
    print(f"three on one picture: {out}")


def score(out_dir, truth):
    subprocess.run([sys.executable, os.path.join(HERE, "score.py"), os.path.join(out_dir, "events.csv"),
                    os.path.join(BACK, truth)], check=True)


# ---------------------------------------------------------------- one video of your own, every config
ALL = ("videomae", "videomae_sam", "de_xuat")
TITLES = {**TITLE, "de_xuat": "De xuat: Hands23 + VitTrack + YOLOE + nen kep"}


def run_proposed(video, camera, out_dir, seconds, want_video):
    """Today's server on `video` (tools/run_cameras.py, models in step: the same result every
    run) -> out_dir/events.csv, run.json, demo.mp4 with want_video."""
    import glob
    import shutil
    import cv2
    os.makedirs(out_dir, exist_ok=True)
    cmd = [sys.executable, os.path.join(HERE, "run_cameras.py"), video, "--names", camera, "--out", out_dir]
    if seconds is not None:
        cmd += ["--seconds", str(seconds)]
    if want_video:
        cmd += ["--video", os.path.join(out_dir, "demo.mp4")]
    t0 = time.perf_counter()
    # the settings the paper's de_xuat ran with (defaults since 2026-12-06: hands.min_held 2, follow.unseen_s 20)
    subprocess.run(cmd + ["--", "--sync-models", "--set", "hands.min_held=1", "follow.unseen_s=0"], check=True, cwd=BACK)
    wall = time.perf_counter() - t0
    runs = sorted(glob.glob(os.path.join(out_dir, "cameras_*", "events.csv")), key=os.path.getmtime)
    shutil.copy(runs[-1], os.path.join(out_dir, "events.csv"))
    cap = cv2.VideoCapture(video)
    video_s = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 25)
    cap.release()
    with open(os.path.join(out_dir, "run.json"), "w", encoding="utf-8") as f:
        json.dump({"config": "de_xuat", "video": video, "src": source_id(video), "video_s": round(min(video_s, seconds or video_s), 1),
                   "wall_s": round(wall, 1), "with_loading": True, "partial": seconds is not None,
                   "video_out": want_video}, f, indent=1)


def side_by_side(paths, out, titles):
    """The configs' demo videos next to each other (640 x 360 each), 15 frames a second,
    each showing its newest frame at that moment of the video (their frame rates may
    differ), from the start until the shortest ends."""
    import av
    import cv2
    import numpy as np
    ins = [av.open(p) for p in paths]
    gens = [c.decode(video=0) for c in ins]
    nxt = [next(g, None) for g in gens]            # the next frame of each, not shown yet
    cur = [None] * len(paths)
    outc = av.open(out, mode="w")
    st = outc.add_stream("libx264", rate=15)
    st.width, st.height, st.pix_fmt = 640 * len(paths), 360, "yuv420p"
    st.options = {"crf": "24", "preset": "veryfast"}
    n = written = 0
    while True:
        tt = n / 15
        for k, g in enumerate(gens):
            while nxt[k] is not None and (nxt[k].time or 0.0) <= tt + 1e-6:
                cur[k], nxt[k] = nxt[k], next(g, None)
        n += 1
        if any(f is None for f in cur):              # one has not begun yet
            if all(f is None for f in nxt):
                break
            continue
        panels = []
        for f, title in zip(cur, titles):
            p = cv2.resize(f.to_ndarray(format="bgr24"), (640, 360), interpolation=cv2.INTER_AREA)
            (tw, th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(p, (640 - tw - 14, 22), (640, 22 + th + 12), (40, 40, 40), -1)
            cv2.putText(p, title, (640 - tw - 7, 22 + th + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1,
                        cv2.LINE_AA)
            panels.append(p)
        img = np.hstack(panels)
        for packet in st.encode(av.VideoFrame.from_ndarray(img, format="bgr24")):
            outc.mux(packet)
        written += 1
        if any(f is None for f in nxt):              # one has ended
            break
    for packet in st.encode():
        outc.mux(packet)
    outc.close()
    for c in ins:
        c.close()
    print(f"side by side ({written} frames): {out}")


VIDEO_EXT = (".mp4", ".avi", ".mkv", ".mov")


def source_id(video):
    """Which video a run was of: its full path and size (a run is redone for another file,
    even of the same name)."""
    p = os.path.abspath(video)
    return [os.path.normcase(p), os.path.getsize(p)]


def inputs(paths):
    """--input files and folders -> [(video, its truth.csv or None)]: a folder gives every
    video in it; a video's truth is the .csv of its name next to it (lab.mp4 -> lab.csv,
    or truth_lab.csv), if there."""
    videos = []
    for p in paths:
        p = os.path.abspath(p)
        if os.path.isdir(p):
            videos += sorted(os.path.join(p, f) for f in os.listdir(p) if f.lower().endswith(VIDEO_EXT))
        elif os.path.isfile(p):
            videos.append(p)
        else:
            sys.exit(f"no such video or folder: {p}")
    out = []
    for v in videos:
        stem = os.path.splitext(v)[0]
        cands = [stem + ".csv", os.path.join(os.path.dirname(v), "truth_" + os.path.basename(stem) + ".csv")]
        out.append((v, next((c for c in cands if os.path.isfile(c)), None)))
    return out


def compare(a):
    """--input VIDEO|FOLDER ...: every config in turn on each video -> its folder, a table
    (scored where a truth is found or given), with --video one video of them side by side;
    then compare.csv over all of them. A config already run on a video is not run again
    (--redo to run it again)."""
    configs = a.configs or list(ALL)
    todo = inputs(a.input)
    if a.truth and len(todo) == 1:
        todo = [(todo[0][0], os.path.abspath(a.truth))]
    print(f"{len(todo)} video(s), configs {', '.join(configs)}")
    rv = None
    table = [["video", "config", "picks", "puts", "pick_found", "pick_true", "pick_reported", "pick_F1",
              "put_found", "put_true", "put_reported", "put_F1", "run_min"]]
    for video, truth in todo:
        name = a.name if a.name and len(todo) == 1 else os.path.splitext(os.path.basename(video))[0]
        root = os.path.join(OUT, "input", name)
        for cfg in configs:
            d = os.path.join(root, cfg)
            done = all(os.path.isfile(os.path.join(d, f)) for f in ("run.json", "events.csv")) and (
                cfg == "de_xuat" or os.path.isfile(os.path.join(d, "tracks.csv")))   # older runs: no tracks
            if done:                        # of this very video (a name alone is not enough: another
                with open(os.path.join(d, "run.json"), encoding="utf-8") as f:   # file of the same name)
                    done = json.load(f).get("src") == source_id(video)
            if done and not a.redo and (not a.video or os.path.isfile(os.path.join(d, "demo.mp4"))):
                print(f"\n######## {cfg} on {name}: done before (--redo to run again)")
            else:
                print(f"\n######## {cfg} on {name}")
                if cfg == "de_xuat":
                    run_proposed(video, a.camera, d, a.seconds, a.video)
                else:
                    rv = rv or load_old(snapshot())
                    run_one(rv, cfg, name, video, a.camera, a.device, a.fps, a.seconds, a.video, out_dir=d)
            if truth:
                score(d, truth)
        print(f"\n{name}" + (f"  (truth: {os.path.basename(truth)})" if truth else "  (no truth: counts only)"))
        print(f"  {'config':<14}{'picks':>7}{'puts':>6}"
              + (f"{'pick R/P':>12}{'F1':>6}{'put R/P':>12}{'F1':>6}" if truth else "") + f"{'run':>10}")
        for cfg in configs:
            d = os.path.join(root, cfg)
            with open(os.path.join(d, "events.csv"), encoding="utf-8-sig") as f:
                kinds = [r["type"] for r in csv.DictReader(f)]
            picks = sum(k in ("pick", "pick?", "repick") for k in kinds)
            puts = sum(k in ("placed", "put") for k in kinds)
            r = json.load(open(os.path.join(d, "run.json"), encoding="utf-8"))
            line = f"  {cfg:<14}{picks:>7}{puts:>6}"
            row = [name, cfg, picks, puts] + [""] * 8 + [round(r["wall_s"] / 60, 1)]
            if truth:
                s = json.load(open(os.path.join(d, "score.json"), encoding="utf-8"))
                (pf, pt_, pr), (uf, ut, ur) = counts(s, "pick"), counts(s, "put")
                line += (f"{f'{pf}/{pt_} {pf}/{pr}':>12}{f1(pf, pt_, pr):>6}"
                         f"{f'{uf}/{ut} {uf}/{ur}':>12}{f1(uf, ut, ur):>6}")
                row[4:12] = [pf, pt_, pr, f1(pf, pt_, pr), uf, ut, ur, f1(uf, ut, ur)]
            print(line + f"{r['wall_s'] / 60:>7.1f} min")
            table.append(row)
        if a.video:
            paths = [os.path.join(root, c, "demo.mp4") for c in configs]
            if all(os.path.isfile(p) for p in paths) and len(paths) > 1:
                side_by_side(paths, os.path.join(root, "so_sanh.mp4"), [TITLES[c] for c in configs])
            tracks = {}
            for cfg in configs:
                d = os.path.join(root, cfg)
                if cfg == "de_xuat":
                    write_tracks(os.path.join(d, "tracks.csv"), proposed_tracks(d, video))
                tracks[cfg] = load_tracks(os.path.join(d, "tracks.csv"))
            overlay(video, tracks, os.path.join(root, "chong.mp4"))
            if a.save_dir:                  # a copy where the case videos are, to open for a demo
                import shutil
                os.makedirs(a.save_dir, exist_ok=True)
                dst = os.path.join(a.save_dir, name + ".mp4")
                shutil.copy(os.path.join(root, "chong.mp4"), dst)
                print(f"saved: {dst}")
    os.makedirs(os.path.join(OUT, "input"), exist_ok=True)
    with open(os.path.join(OUT, "input", "compare.csv"), "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows(table)
    print(f"\nevery video, every config: {os.path.join(OUT, 'input', 'compare.csv')}")
    print("(run times: drawing the demo slows them; today's config counts its model loading too)")


def summary(names):
    """Pooled recall / precision / F1 of picks and puts per config -> summary.csv."""
    lines = [["config", "video", "pick_found", "pick_true", "pick_reported", "put_found", "put_true",
              "put_reported", "wall_s", "video_s"]]
    for cfg in CONFIGS:
        tot = [0] * 6 + [0.0, 0.0]
        for name in names:
            d = os.path.join(OUT, cfg, name)
            sj, rj = os.path.join(d, "score.json"), os.path.join(d, "run.json")
            if not (os.path.isfile(sj) and os.path.isfile(rj)):
                continue
            s, r = json.load(open(sj, encoding="utf-8")), json.load(open(rj, encoding="utf-8"))
            row = counts(s, "pick") + counts(s, "put") + [r["wall_s"], r["video_s"]]
            lines.append([cfg, name + (" (partial)" if r.get("partial") else "")] + row)
            tot = [a + b for a, b in zip(tot, row)]
        lines.append([cfg, "all"] + tot)
    with open(os.path.join(OUT, "summary.csv"), "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows(lines)
    print(f"\n{'config':<14}{'video':<16}{'pick R':>10}{'pick P':>10}{'F1':>6}{'put R':>10}{'put P':>10}{'F1':>6}"
          f"{'run':>9}")
    for ln in lines[1:]:
        pf, pt_, pr, uf, ut, ur, wall, vs = ln[2:]
        print(f"{ln[0]:<14}{ln[1]:<16}{f'{pf}/{pt_}':>10}{f'{pf}/{pr}':>10}{f1(pf, pt_, pr):>6}"
              f"{f'{uf}/{ut}':>10}{f'{uf}/{ur}':>10}{f1(uf, ut, ur):>6}{f'{wall / 60:.1f} min':>9}")


def counts(s, kind):
    """[found, true, reported] of picks or puts, every camera, from score.py's score.json."""
    e = s["events"][f"(all)/{kind}"]
    return [e["found"], e["true"], e["reported"]]


def f1(found, true, reported):
    return f"{2 * found / (true + reported):.2f}" if true + reported else "-"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="*", default=None, choices=ALL,
                    help="default: the two old ones on the manifest, all three with --input")
    ap.add_argument("--input", nargs="+", help="videos of your own, or folders of them: every config in turn "
                                               "on each (compare)")
    ap.add_argument("--truth", help="with one --input video: its truth.csv (score.py's format); else each "
                                    "video's <name>.csv or truth_<name>.csv next to it is used when there")
    ap.add_argument("--name", help="with one --input video: its output folder's name (default: the file's)")
    ap.add_argument("--redo", action="store_true", help="with --input: run again what was run before")
    ap.add_argument("--save-dir", help="with --input --video: also copy each chong.mp4 here as <name>.mp4")
    ap.add_argument("--camera", default="Camera 3", help="with --input: the camera name the truth uses")
    ap.add_argument("--videos", nargs="*", help="names in the manifest (default: all)")
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--fps", type=float, default=15, help="frames analysed a second (the server's)")
    ap.add_argument("--seconds", type=float, default=None, help="stop each video after this many seconds")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--summary", action="store_true", help="only print the table of the runs done")
    ap.add_argument("--video", action="store_true",
                    help="also write <config>/<video>/demo.mp4 (slower: its run time is not a timing)")
    a = ap.parse_args()
    if a.input:
        compare(a)
        return
    man = json.load(open(a.manifest, encoding="utf-8"))
    names = a.videos or [k for k in man if k != "cameras"]
    if not a.summary:
        rv = load_old(snapshot())
        for cfg in [c for c in (a.configs or CONFIGS) if c in CONFIGS]:
            for name in names:
                out_dir = run_one(rv, cfg, name, man[name]["videos"][0], man["cameras"][0], a.device, a.fps,
                                  a.seconds, a.video)
                score(out_dir, man[name]["truth"])
    summary(names)


if __name__ == "__main__":
    main()
