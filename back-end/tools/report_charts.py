"""
report_charts.py — the charts for the thesis report, from what the server
collected: the item positions (data/positions/<day>.csv) and the clips
(data/clips.json). One look for every chart (light, print-ready PNG), and a
summary.md with the numbers behind each one (the table view of every chart).

    python tools/report_charts.py                        (from back-end/)
    python tools/report_charts.py --camera "Camera 3" --from 2026-11-19 --out data/report

Charts (the numbers are the report's):
    01 picks by hour of day                 when the lab is busy
    02 how long items are held (CDF)        mostly short, a long tail
    03 how a journey ends                   put down / carried out / still held
    04 where items are picked up / put down heatmaps on the camera's picture
    05 a few journeys drawn                 the item's way, start and end
    06 put down how far from where taken    put back in place, or moved
    07 where each path point came from      Hands23 / its box (VitTrack) / the hand
    08 path points per second               how densely a journey is followed
    10 clips reviewed Correct / Wrong       precision so far, with its 95 % interval
    11 journeys per person id               how often one person was split into many ids

Filters (say them in the report): journeys held less than --min-hold s are
dropped (mostly a pick that was not one); --camera keeps those cameras only.
Data collected while the system was being built: not a controlled study.
"""

import argparse
import collections
import csv
import glob
import json
import math
import os
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BACK_END = os.path.dirname(HERE)

# ------------------------------------------------------------------ the look
# The validated default palette (dataviz skill, light mode): categorical slots
# in fixed order, one-hue sequential ramps, status colors only for a state.
SURFACE = "#fcfcfb"
INK, INK_2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]          # blue, orange, aqua: all-pairs validated
GOOD, CRITICAL = "#0ca30c", "#d03b3b"               # status: Correct / Wrong
BLUES = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
ORANGES = ["#fcfcfb", "#fde3d7", "#f9c2a8", "#f4a07a", "#eb6834", "#c9501f", "#a03e17", "#6f2b10"]
WIDTH_IN = 6.5                                      # a report page's text width
DPI = 200


def setup_style():
    names = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Segoe UI", "Arial", "DejaVu Sans") if f in names), "DejaVu Sans")
    plt.rcParams.update({
        "font.family": family, "font.size": 9,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "text.color": INK, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 10,
        "axes.labelsize": 9, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 8,
        "xtick.major.size": 0, "ytick.major.size": 0,
    })


def vn(v, digits=1):
    """6.2 -> "6,2" (the report's decimals)."""
    return f"{v:.{digits}f}".replace(".", ",")


def picture_axes(ax, bg):
    """An axis that shows the camera's picture in 0-1 coordinates at its own
    aspect ratio (x right, y down, as the CSV)."""
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    if bg is not None:
        ax.imshow(bg, extent=(0, 1, 1, 0), alpha=0.6)
    ax.set_xlim(0, 1)
    ax.set_ylim(1, 0)
    ax.set_aspect((bg.shape[0] / bg.shape[1]) if bg is not None else 9 / 16)


def subtitle(ax, text):
    """A muted line under the title: what the reader should take away."""
    ax.text(0, 1.01, text, transform=ax.transAxes, fontsize=8, color=INK_2, va="bottom")


def note(fig, text):
    fig.text(0.01, 0.01, text, fontsize=7, color=MUTED, ha="left", va="bottom")


def save(fig, out, name, made):
    path = os.path.join(out, name)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    made.append(name)


# ------------------------------------------------------------------ the data
def load_journeys(positions_dir, cameras, day_from, day_to):
    """Rows of data/positions/<day>.csv -> {(camera id, item): journey}."""
    journeys = {}
    for path in sorted(glob.glob(os.path.join(positions_dir, "*.csv"))):
        day = os.path.basename(path)[:10]
        if (day_from and day < day_from) or (day_to and day > day_to):
            continue
        with open(path, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                if cameras and r["camera"] not in cameras:
                    continue
                key = (r["camera_id"], r["item"])
                j = journeys.get(key)
                if j is None:
                    j = journeys[key] = {"camera": r["camera"], "camera_id": r["camera_id"], "item": r["item"],
                                         "person": r["person"], "rows": []}
                j["rows"].append((int(r["time_ms"]), float(r["x"]), float(r["y"]), r["source"], r["state"]))
                if r["person"]:
                    j["person"] = r["person"]
    for j in journeys.values():
        rows = sorted(j["rows"])
        j["rows"] = rows
        j["t0"], j["t1"] = rows[0][0], rows[-1][0]
        j["hold_s"] = (j["t1"] - j["t0"]) / 1000
        j["end"] = rows[-1][4]
        j["pick"] = rows[0][1:3]
        j["put"] = rows[-1][1:3] if j["end"] == "placed" else None
    return journeys


def background(cameras_json, clips_dir, camera_id, given):
    """The camera's picture for charts 04 / 05: --background, else a frame
    from the camera now (nothing drawn on it), else the first frame of its
    newest clip (paths may be drawn there); None when there is none."""
    if given:
        img = cv2.imread(given)
        return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    try:
        with open(cameras_json, encoding="utf-8") as f:
            url = next((c["url"] for c in json.load(f) if c["id"] == camera_id and c.get("source") == "rtsp"), None)
    except (OSError, ValueError):
        url = None
    if url:
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG, [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000,
                                                     cv2.CAP_PROP_READ_TIMEOUT_MSEC, 8000])
        ok, frame = cap.read() if cap.isOpened() else (False, None)
        cap.release()
        if ok:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    clips = sorted(glob.glob(os.path.join(clips_dir, camera_id, "*", "*.mp4")), key=os.path.getmtime)
    frames = []
    for path in clips[-40:]:
        cap = cv2.VideoCapture(path)
        ok, frame = cap.read()
        cap.release()
        if ok and (not frames or frame.shape == frames[0].shape):
            frames.append(frame)
    if not frames:
        return None
    # each clip has its person and its drawn items somewhere else: the median keeps the room
    picked = frames[:: max(1, len(frames) // 15)][:15]
    still = np.median(np.stack(picked), axis=0).astype(np.uint8)
    print(f"background: median of {len(picked)} clips' first frames (the camera could not be read now; "
          f"--background <photo> for a picture of the empty room)")
    return cv2.cvtColor(still, cv2.COLOR_BGR2RGB)


def wilson(k, n, z=1.96):
    """95 % Wilson interval of k successes in n."""
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


# ------------------------------------------------------------------ the charts
def bar_labels(ax, bars, fmt="{:,.0f}"):
    for b in bars:
        h = b.get_height()
        if h > 0:
            ax.text(b.get_x() + b.get_width() / 2, h, fmt.format(h).replace(",", "."), ha="center",
                    va="bottom", fontsize=7, color=INK_2)


def chart_hours(js, out, made, summary):
    hours = collections.Counter(int(__import__("time").strftime("%H", __import__("time").localtime(j["t0"] / 1000)))
                                for j in js)
    counts = [hours.get(h, 0) for h in range(24)]
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 2.8))
    bars = ax.bar(range(24), counts, width=0.7, color=SERIES[0], edgecolor=SURFACE, linewidth=1)
    bar_labels(ax, bars)
    ax.set_xticks(range(24), [f"{h}" for h in range(24)])
    ax.set_xlabel("Giờ trong ngày")
    ax.set_ylabel("Số lần lấy đồ")
    ax.set_title("Số lần lấy đồ theo giờ trong ngày", pad=22)
    peak = max(range(24), key=lambda h: counts[h])
    subtitle(ax, f"{sum(counts)} lần lấy; nhiều nhất lúc {peak}–{peak + 1} giờ ({counts[peak]} lần)")
    save(fig, out, "01_lay_do_theo_gio.png", made)
    summary.append(("01 Số lần lấy theo giờ", [f"{h} giờ: {c}" for h, c in enumerate(counts) if c]))


def chart_hold(js, out, made, summary):
    holds = np.sort([j["hold_s"] for j in js])
    cdf = np.arange(1, len(holds) + 1) / len(holds)
    med, p90 = np.median(holds), np.percentile(holds, 90)
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 2.8))
    ax.plot(holds, cdf * 100, color=SERIES[0], linewidth=2)
    ax.set_xscale("log")
    ax.grid(True, axis="both", color=GRID, linewidth=0.6)
    for v, label in ((med, "trung vị"), (p90, "90 %")):
        ax.axvline(v, color=AXIS, linewidth=1, linestyle=(0, (3, 3)))
        ax.text(v, 4, f" {label}: {vn(v)} s", fontsize=7, color=INK_2, va="bottom")
    ax.set_xlabel("Thời gian cầm (giây, thang log)")
    ax.set_ylabel("% hành trình ≤ thời gian này")
    ax.set_ylim(0, 102)
    ax.set_title("Một món đồ được cầm trong bao lâu", pad=22)
    subtitle(ax, f"{len(holds)} hành trình; một nửa ngắn hơn {vn(med)} s, 90 % ngắn hơn {p90:.0f} s; "
                 f"dài nhất {holds[-1]:.0f} s")
    save(fig, out, "02_thoi_gian_cam.png", made)
    summary.append(("02 Thời gian cầm", [f"trung vị {vn(med)} s", f"90 %: {vn(p90)} s", f"dài nhất {holds[-1]:.0f} s"]))


END_VI = {"placed": "Đặt xuống", "gone": "Mang ra khỏi hình", "held": "Vẫn đang cầm"}


def chart_ends(js, out, made, summary):
    c = collections.Counter(j["end"] for j in js)
    keys = [k for k in ("placed", "gone", "held") if c.get(k)]
    n = sum(c.values())
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 2.0))
    y = np.arange(len(keys))[::-1]
    bars = ax.barh(y, [c[k] for k in keys], height=0.55, color=[SERIES[i] for i in range(len(keys))],
                   edgecolor=SURFACE, linewidth=1)
    ax.set_yticks(y, [END_VI[k] for k in keys])
    ax.grid(True, axis="x", color=GRID, linewidth=0.6)
    ax.grid(False, axis="y")
    for b, k in zip(bars, keys):
        ax.text(b.get_width(), b.get_y() + b.get_height() / 2, f"  {c[k]} ({c[k] / n:.0%})", va="center",
                fontsize=8, color=INK_2)
    ax.set_xlim(0, max(c.values()) * 1.18)
    ax.set_xlabel("Số hành trình")
    ax.set_title("Một hành trình kết thúc thế nào", pad=22)
    subtitle(ax, f"{n} hành trình: {c.get('placed', 0) / n:.0%} được đặt xuống trong khung hình")
    save(fig, out, "03_ket_thuc_hanh_trinh.png", made)
    summary.append(("03 Kết thúc hành trình", [f"{END_VI[k]}: {c[k]} ({vn(c[k] / n * 100)} %)" for k in keys]))


def density(points, bins_x=64, bins_y=36, sigma=1.4):
    h, _, _ = np.histogram2d([p[1] for p in points], [p[0] for p in points], bins=[bins_y, bins_x],
                             range=[[0, 1], [0, 1]])
    if sigma:
        k = int(3 * sigma) * 2 + 1
        h = cv2.GaussianBlur(h.astype(np.float32), (k, k), sigma)
    return h / h.max() if h.max() > 0 else h


def chart_heatmaps(js, bg, camera, out, made, summary):
    picks = [j["pick"] for j in js]
    puts = [j["put"] for j in js if j["put"] is not None]
    aspect = (bg.shape[0] / bg.shape[1]) if bg is not None else 9 / 16
    img_h = WIDTH_IN * 0.48 * aspect                   # each picture is 48 % of the width
    fig_h = img_h + 1.05
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN, fig_h))
    for ax, pts, ramp, title in ((axes[0], picks, BLUES, f"Chỗ lấy ({len(picks)})"),
                                 (axes[1], puts, ORANGES, f"Chỗ đặt ({len(puts)})")):
        picture_axes(ax, bg)
        h = density(pts)
        cmap = LinearSegmentedColormap.from_list("ramp", ramp)
        alpha = np.clip(h * 1.6, 0, 0.85)                  # empty cells stay see-through
        rgba = cmap(h)
        rgba[..., 3] = alpha
        ax.imshow(rgba, extent=(0, 1, 1, 0), interpolation="bilinear")
        ax.set_aspect((bg.shape[0] / bg.shape[1]) if bg is not None else 9 / 16)
        ax.set_title(title, fontsize=9, pad=4)
    fig.suptitle(f"Đồ được lấy và đặt ở đâu — {camera}", x=0.01, ha="left", fontsize=11, fontweight="bold")
    note(fig, "Màu đậm hơn: nhiều lần hơn ở chỗ đó (chuẩn hoá theo chỗ nhiều nhất của từng hình). "
              "Không cần vẽ vùng trước: đồ ở bất cứ đâu trong khung hình.")
    fig.subplots_adjust(left=0.01, right=0.99, top=1 - 0.62 / fig_h, bottom=0.36 / fig_h, wspace=0.04)
    save(fig, out, "04_heatmap_lay_dat.png", made)
    summary.append(("04 Heatmap chỗ lấy / chỗ đặt", [f"{camera}: {len(picks)} chỗ lấy, {len(puts)} chỗ đặt"]))


def chart_paths(js, bg, camera, out, made, summary):
    # three clear journeys: put down at least 0.2 away from where taken, held 3-60 s,
    # the straightest ways (a hand turning an item on the spot draws a scribble)
    def shape(j):
        p = np.array([(r[1], r[2]) for r in j["rows"]])
        steps = np.hypot(*np.diff(p, axis=0).T) if len(p) > 1 else np.zeros(1)
        way = float(steps.sum())
        return (len({(round(x, 2), round(y, 2)) for x, y in p}),               # distinct places
                math.dist(j["pick"], j["put"]) / way if way > 0 else 0.0,        # 1 = a straight line
                float(steps.max()))                                              # its biggest jump
    cands = []
    for j in js:
        d = math.dist(j["pick"], j["put"]) if j["put"] else 0.0
        if 0.2 <= d <= 0.55 and 4 <= j["hold_s"] <= 40:
            places, straight, jump = shape(j)
            # a way with a curve, not a scribble, and no jump (a box that leapt to something else)
            if places >= 12 and 0.3 <= straight <= 0.85 and jump <= 0.12:
                cands.append((places, j))
    cands = [j for _, j in sorted(cands, key=lambda c: c[0], reverse=True)]
    chosen = []
    for j in cands:                                   # not three of the same moment
        if all(abs(j["t0"] - k["t0"]) > 10 * 60_000 for k in chosen):
            chosen.append(j)
        if len(chosen) == 3:
            break
    if not chosen:
        return
    aspect = (bg.shape[0] / bg.shape[1]) if bg is not None else 9 / 16
    fig, ax = plt.subplots(figsize=(WIDTH_IN, WIDTH_IN * aspect + 1.4))
    picture_axes(ax, bg)
    import time as _t
    lines = []
    for color, j in zip(SERIES, chosen):
        xs, ys = [r[1] for r in j["rows"]], [r[2] for r in j["rows"]]
        ax.plot(xs, ys, color=SURFACE, linewidth=4, solid_capstyle="round")      # a ring so it reads on the picture
        ax.plot(xs, ys, color=color, linewidth=2, solid_capstyle="round")
        ax.scatter([xs[0]], [ys[0]], s=46, color=color, edgecolor=SURFACE, linewidth=1.5, zorder=5, marker="o")
        ax.scatter([xs[-1]], [ys[-1]], s=52, color=color, edgecolor=SURFACE, linewidth=1.5, zorder=5, marker="s")
        when = _t.strftime("%d/%m %H:%M", _t.localtime(j["t0"] / 1000))
        label = (f"Món {j['item']} · người #{j['person'] or '?'} · {when} · cầm {j['hold_s']:.0f} s · "
                 f"dời {vn(math.dist(j['pick'], j['put']), 2)} khung hình")
        lines.append(label)
        ax.plot([], [], color=color, linewidth=2, label=label)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.01), ncol=1, fontsize=7.5, handlelength=1.6)
    ax.set_title(f"Hành trình của ba món đồ — {camera}", pad=22)
    subtitle(ax, "● chỗ lấy   ■ chỗ đặt   đường: vị trí của món trong lúc được cầm")
    save(fig, out, "05_duong_di.png", made)
    summary.append(("05 Ba hành trình tiêu biểu", lines))


def chart_moved(js, out, made, summary):
    d = np.array([math.hypot(j["put"][0] - j["pick"][0], j["put"][1] - j["pick"][1]) for j in js if j["put"]])
    if len(d) == 0:
        return
    near = float(np.mean(d <= 0.15))
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 2.8))
    top = max(0.6, float(np.percentile(d, 99.5)))
    ax.hist(np.clip(d, 0, top), bins=np.linspace(0, top, 31), color=SERIES[0], edgecolor=SURFACE, linewidth=1)
    ax.set_xlim(0, top)
    ax.axvline(0.15, color=INK_2, linewidth=1, linestyle=(0, (3, 3)))
    ax.text(0.155, ax.get_ylim()[1] * 0.92, f"0,15: ngưỡng \"không về chỗ cũ\"\n≤ 0,15: {near:.0%}   > 0,15: {1 - near:.0%}",
            fontsize=7, color=INK_2, va="top")
    ax.set_xlabel("Khoảng cách từ chỗ lấy tới chỗ đặt (theo chiều rộng / cao khung hình, 0–1)")
    ax.set_ylabel("Số hành trình")
    ax.set_title("Đồ được đặt lại gần chỗ cũ hay bị dời đi", pad=22)
    subtitle(ax, f"{len(d)} lần đặt xuống; trung vị {vn(np.median(d), 2)}: phần lớn được đặt lại gần như đúng chỗ lấy")
    save(fig, out, "06_khoang_cach_lay_dat.png", made)
    summary.append(("06 Khoảng cách lấy → đặt", [f"{len(d)} lần đặt", f"≤ 0,15 (gần chỗ cũ): {vn(near * 100)} %",
                                                  f"trung vị {vn(np.median(d), 3)}"]))


SOURCE_VI = {"hands23": "Hands23 thấy vật", "box": "Khung vật (VitTrack)", "hand": "Theo bàn tay"}


def chart_sources(js, out, made, summary):
    import time as _t
    by_day = collections.defaultdict(collections.Counter)
    for j in js:
        for r in j["rows"]:
            by_day[_t.strftime("%d/%m", _t.localtime(r[0] / 1000))][r[3]] += 1
    days = sorted(by_day, key=lambda d: (d[3:], d[:2]))
    keys = ["hands23", "box", "hand"]
    total = collections.Counter()
    for d in days:
        total.update(by_day[d])
    n = sum(total.values())
    cols = ["Tất cả"] + days
    shares = {k: [total[k] / n * 100] + [by_day[d][k] / max(1, sum(by_day[d].values())) * 100 for d in days]
              for k in keys}
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 0.9 + 0.38 * len(cols)))
    y = np.arange(len(cols))[::-1]
    left = np.zeros(len(cols))
    for i, k in enumerate(keys):
        vals = np.array(shares[k])
        ax.barh(y, vals, left=left, height=0.6, color=SERIES[i], edgecolor=SURFACE, linewidth=1.5,
                label=SOURCE_VI[k])
        for yy, l0, v in zip(y, left, vals):
            if v >= 7:
                ax.text(l0 + v / 2, yy, f"{v:.0f}%", ha="center", va="center", fontsize=7,
                        color="#ffffff" if i < 2 else INK)
        left += vals
    ax.set_yticks(y, cols)
    ax.set_xlim(0, 100)
    ax.grid(False)
    ax.set_xlabel("% điểm trên đường đi")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.28 if len(cols) < 4 else -0.18), ncol=3)
    ax.set_title("Mỗi điểm trên đường đi lấy từ đâu", pad=22)
    subtitle(ax, f"{n:,} điểm".replace(",", ".") + f": model thấy chính món đồ "
                 f"{(total['hands23'] + total['box']) / n:.0%} thời gian, chỉ {total['hand'] / n:.0%} phải theo bàn tay")
    save(fig, out, "07_nguon_diem.png", made)
    summary.append(("07 Nguồn của điểm vị trí", [f"{SOURCE_VI[k]}: {total[k]} ({vn(total[k] / n * 100)} %)" for k in keys]))


def chart_rate(js, out, made, summary):
    rates = np.array([len(j["rows"]) / j["hold_s"] for j in js if j["hold_s"] >= 2])
    if len(rates) == 0:
        return
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 2.8))
    top = int(min(20, math.ceil(np.percentile(rates, 99.5)) + 1))
    ax.hist(np.clip(rates, 0, top), bins=np.arange(0, top + 0.5, 1), color=SERIES[0], edgecolor=SURFACE, linewidth=1)
    ax.set_xlim(0, top)
    med = float(np.median(rates))
    ax.axvline(med, color=INK_2, linewidth=1, linestyle=(0, (3, 3)))
    ax.text(med - 0.2, ax.get_ylim()[1] * 0.95, f"trung vị {vn(med)} điểm/s", fontsize=7, color=INK_2, va="top",
            ha="right")
    ax.set_xlabel(f"Số điểm vị trí mỗi giây của một hành trình (≥ {top} gộp vào cột cuối)")
    ax.set_ylabel("Số hành trình")
    ax.set_title("Một hành trình được theo dày đến đâu", pad=22)
    subtitle(ax, f"{len(rates)} hành trình cầm ≥ 2 s; camera gửi 25 khung hình/s, phân tích tối đa 15 khung hình/s")
    save(fig, out, "08_mat_do_diem.png", made)
    summary.append(("08 Mật độ điểm", [f"trung vị {vn(med)} điểm/s", f"10 %: {vn(np.percentile(rates, 10))}",
                                         f"90 %: {vn(np.percentile(rates, 90))}"]))


def chart_reviews(clips, out, made, summary):
    good = sum(1 for c in clips if c.get("review") == "confirmed")
    bad = sum(1 for c in clips if c.get("review") == "false_alarm")
    pending = sum(1 for c in clips if c.get("review", "pending") == "pending")
    n = good + bad
    p, lo, hi = wilson(good, n)
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 2.6))
    bars = ax.bar([0, 1], [good, bad], width=0.5, color=[GOOD, CRITICAL], edgecolor=SURFACE, linewidth=1)
    bar_labels(ax, bars)
    ax.set_xticks([0, 1], ["Đúng", "Sai"])
    ax.set_ylabel("Số clip")
    ax.set_xlim(-0.6, 2.9)
    ax.text(1.65, max(good, bad, 1) * 0.55,
            f"Tỉ lệ đúng: {p:.0%}\nKhoảng tin cậy 95 %:\n{lo:.0%} – {hi:.0%}\n\nĐã đánh giá {n} / {n + pending} clip",
            fontsize=8, color=INK, va="center")
    ax.set_title("Clip được người xem đánh giá", pad=22)
    subtitle(ax, "Mỗi clip là một hành trình; người xem bấm Đúng / Sai trên trang Clips hoặc trong Telegram")
    if n < 100:
        ax.text(0, -0.2, f"Mới {n} clip được đánh giá: khoảng tin cậy còn rộng. Cần đánh giá thêm "
                         f"(≥ 100–200 clip) trước khi kết luận.", transform=ax.transAxes, fontsize=7, color=MUTED)
    save(fig, out, "10_danh_gia_clip.png", made)
    summary.append(("10 Đánh giá clip", [f"Đúng {good}, Sai {bad}, chưa đánh giá {pending}",
                                           f"tỉ lệ đúng {vn(p * 100)} % (95 %: {vn(lo * 100)} – {vn(hi * 100)} %)"]))


def chart_people(js, out, made, summary):
    per = collections.Counter(j["person"] for j in js if j["person"])
    buckets = [("1", 1, 1), ("2–5", 2, 5), ("6–20", 6, 20), ("> 20", 21, 10 ** 9)]
    ids = [sum(1 for v in per.values() if lo <= v <= hi) for _, lo, hi in buckets]
    journeys = [sum(v for v in per.values() if lo <= v <= hi) for _, lo, hi in buckets]
    total = max(1, sum(journeys))
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 2.8))
    x = np.arange(len(buckets))
    bars = ax.bar(x, ids, width=0.55, color=SERIES[0], edgecolor=SURFACE, linewidth=1)
    bar_labels(ax, bars)
    ax.set_xticks(x, [f"{b[0]} hành trình\n({k / total:.0%} hành trình)" for b, k in zip(buckets, journeys)])
    ax.set_xlabel("Một id người có bao nhiêu hành trình (trong ngoặc: phần hành trình thuộc các id đó)")
    ax.set_ylabel("Số id người")
    ax.set_title("Mỗi id người có bao nhiêu hành trình", pad=22)
    subtitle(ax, f"{len(per)} id người, {ids[0]} id chỉ có một hành trình; so với số người thật dùng lab "
                 f"để biết bao nhiêu người bị tách")
    save(fig, out, "11_hanh_trinh_moi_id.png", made)
    summary.append(("11 Hành trình mỗi id người", [f"{len(per)} id"] +
                    [f"{b[0]} hành trình: {i} id, {k} hành trình" for b, i, k in zip(buckets, ids, journeys)]))


# ------------------------------------------------------------------ main
def parse_windows(texts):
    """['2026-11-19 13:10-17:14', ...] -> [(start ms, end ms), ...] in local time."""
    import time as _t
    spans = []
    for w in texts:
        day, hours = w.split()
        start, end = hours.split("-")
        to_ms = lambda hm: int(_t.mktime(_t.strptime(f"{day} {hm}", "%Y-%m-%d %H:%M")) * 1000)
        spans.append((to_ms(start), to_ms(end)))
    return spans


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(BACK_END, "data"), help="the server's data dir")
    ap.add_argument("--out", default=None, help="where the PNGs go (default <data>/report)")
    ap.add_argument("--camera", action="append", default=[],
                    help="keep this camera only (repeat for several); default: every camera")
    ap.add_argument("--from", dest="day_from", default=None, help="first day, YYYY-MM-DD")
    ap.add_argument("--to", dest="day_to", default=None, help="last day, YYYY-MM-DD")
    ap.add_argument("--min-hold", type=float, default=1.0, help="drop journeys held less than this many s")
    ap.add_argument("--background", default=None, help="a picture of the camera for charts 04 / 05")
    ap.add_argument("--window", action="append", default=[], metavar="'YYYY-MM-DD HH:MM-HH:MM'",
                    help="every chart keeps only journeys picked up, and clips started, in these windows "
                         "(repeat for several): e.g. only while the camera was in the lab")
    ap.add_argument("--view-window", action="append", default=[], metavar="'YYYY-MM-DD HH:MM-HH:MM'",
                    help="charts 04 / 05 keep only journeys picked up in these windows (repeat for several): "
                         "the times the camera looked the way --background shows. A camera turned or moved "
                         "elsewhere puts its points on the wrong spot of the picture")
    a = ap.parse_args()

    out = a.out or os.path.join(a.data, "report")
    os.makedirs(out, exist_ok=True)
    setup_style()
    journeys = load_journeys(os.path.join(a.data, "positions"), set(a.camera), a.day_from, a.day_to)
    if not journeys:
        sys.exit("no journeys in data/positions for these filters")
    windows = parse_windows(a.window)
    inside = lambda ms: not windows or any(s <= ms < e for s, e in windows)
    journeys = {k: j for k, j in journeys.items() if inside(j["t0"])}
    if not journeys:
        sys.exit("no journeys in the windows")
    all_n = len(journeys)
    js = [j for j in journeys.values() if j["hold_s"] >= a.min_hold]
    try:
        with open(os.path.join(a.data, "clips.json"), encoding="utf-8") as f:
            clips = json.load(f)
    except FileNotFoundError:
        clips = []
    clips = [c for c in clips if inside(c.get("startedAt", 0))]
    if a.camera:
        ids = {j["camera_id"] for j in js}
        clips = [c for c in clips if c.get("cameraId") in ids or set(c.get("cameraIds") or []) & ids]

    # the picture charts are per camera: the busiest one
    busiest = collections.Counter(j["camera_id"] for j in js).most_common(1)[0][0]
    cam_js = [j for j in js if j["camera_id"] == busiest]
    cam_name = cam_js[0]["camera"]
    if a.view_window:
        spans = parse_windows(a.view_window)
        cam_js = [j for j in cam_js if any(s <= j["t0"] < e for s, e in spans)]
        print(f"charts 04 / 05: {len(cam_js)} journeys in the view windows")
        if not cam_js:
            sys.exit("no journeys in the view windows")
    bg = background(os.path.join(a.data, "cameras.json"), os.path.join(a.data, "clips"), busiest, a.background)

    made, summary = [], []
    chart_hours(js, out, made, summary)
    chart_hold(js, out, made, summary)
    chart_ends(js, out, made, summary)
    chart_heatmaps(cam_js, bg, cam_name, out, made, summary)
    chart_paths(cam_js, bg, cam_name, out, made, summary)
    chart_moved(js, out, made, summary)
    chart_sources(js, out, made, summary)
    chart_rate(js, out, made, summary)
    chart_reviews(clips, out, made, summary)
    chart_people(js, out, made, summary)

    days = sorted({__import__("time").strftime("%Y-%m-%d", __import__("time").localtime(j["t0"] / 1000)) for j in js})
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("# Số liệu của các biểu đồ\n\n")
        f.write(f"- Dữ liệu: {days[0]} → {days[-1]} ({len(days)} ngày), camera: "
                f"{', '.join(sorted({j['camera'] for j in js}))}\n")
        f.write(f"- Hành trình: {len(js)} (bỏ {all_n - len(js)} hành trình cầm dưới {a.min_hold:g} s)\n")
        f.write(f"- Clip: {len(clips)}\n- Thu trong lúc đang xây dựng hệ thống, không phải một đợt thu có kiểm soát.\n")
        if a.window:
            f.write(f"- Chỉ các hành trình / clip trong {'; '.join(a.window)}\n")
        if a.view_window:
            f.write(f"- Biểu đồ 04 / 05: chỉ các hành trình trong {'; '.join(a.view_window)} "
                    f"(lúc camera nhìn đúng góc của ảnh nền)\n")
        f.write("\n")
        for title, lines in summary:
            f.write(f"## {title}\n\n" + "".join(f"- {line}\n" for line in lines) + "\n")
    print(f"{len(made)} charts and summary.md in {out}")
    for name in made:
        print("  ", name)


if __name__ == "__main__":
    main()
