"""The two design diagrams of the SSRC paper. Same look as fig_ch3.py, but the paper leaves
out keeping ids across cameras (ReID, Registry): one camera's view of an item's journey.

    back-end/.venv/Scripts/python.exe docs/bao-cao/_nguon/fig_ssrc.py docs/bao-cao/hinh
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"mathtext.fontset": "stix", "font.family": "Times New Roman", "font.size": 10.5})
BLUE, ORANGE, GREEN, RED = "#2a78d6", "#eb6834", "#1baf7a", "#d03b3b"
INK, MUTED, LINE = "#1f1f1f", "#666666", "#9a9a9a"
PB, PO, PG, PGR = "#e3eefb", "#fde9df", "#ddf4ea", "#f2f2f2"
W = 6.3


def canvas(h, xmax=10, ymax=None):
    fig = plt.figure(figsize=(W, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax if ymax else h / W * xmax)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, fill="#ffffff", edge=LINE, bold=False, size=10, lw=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fill, ec=edge, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, x1, y1, x2, y2, label=None, lx=0.0, ly=0.0, two=False, size=9):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="<|-|>" if two else "-|>", color=MUTED, lw=1.1, shrinkA=0, shrinkB=0))
    if label:
        ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, ha="center", va="center", fontsize=size,
                color=MUTED, style="italic", linespacing=1.15, bbox=dict(fc="white", ec="none", pad=0.6))


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=200, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def architecture():
    """Drawn 6.3 in wide but printed one column wide (x0.55): type 1.3x the usual, short lines."""
    fs = 1.3
    fig, ax = canvas(5.6, 10, 8.9)
    B = lambda *a, size=10, **k: box(*a, size=size * fs, **k)
    B(ax, 0.05, 6.9, 2.0, 0.8, "Camera IP 1\n(RTSP)", fill=PGR)
    B(ax, 0.05, 5.8, 2.0, 0.8, "Camera IP 2\n(RTSP)", fill=PGR)
    B(ax, 0.05, 3.2, 2.0, 1.0, "ESP32\n+ DHT11", fill=PGR)
    ax.add_patch(FancyBboxPatch((2.4, 0.2), 5.3, 8.4, boxstyle="round,pad=0.02,rounding_size=0.1",
                                fc="#fafafa", ec=INK, lw=1.4))
    ax.text(5.05, 8.3, "Máy chủ (GPU RTX 4050)", ha="center", fontsize=11 * fs, fontweight="bold")
    B(ax, 2.6, 6.75, 4.9, 1.2, "CameraWorker (mỗi camera)\nhiển thị ≤ 25 fps\nphân tích ≤ 15 fps", fill=PB, edge=BLUE)
    B(ax, 2.6, 5.75, 4.9, 0.8, "YOLOv8n-pose (theo lô)\n+ ByteTrack", fill=PB, edge=BLUE)
    B(ax, 2.6, 4.35, 4.9, 1.2, "Theo đồ vật (ItemTracker)\nHands23 · VitTrack\nYOLOE · nền kép", fill=PO, edge=ORANGE)
    B(ax, 2.6, 3.0, 2.35, 1.15, "Cảm biến\nngưỡng, trễ", fill=PG, edge=GREEN)
    B(ax, 5.15, 3.0, 2.35, 1.15, "Clip MP4\ncó vẽ\nđường đi", fill=PO, edge=ORANGE)
    B(ax, 2.6, 1.85, 2.35, 0.95, "Notifier", fill="#ffffff")
    B(ax, 5.15, 1.85, 2.35, 0.95, "WebSocket", fill="#ffffff")
    B(ax, 2.6, 0.4, 4.9, 1.25, "Lưu trữ: camera, clip, cảm biến,\nthông báo, vị trí món đồ (CSV)", fill=PGR, size=9.5)
    B(ax, 0.05, 1.85, 2.0, 0.95, "Telegram", fill=PGR)
    B(ax, 7.95, 1.85, 2.0, 0.95, "Trình duyệt\n(React)", fill=PGR)
    arrow(ax, 2.05, 7.3, 2.6, 7.3)
    arrow(ax, 2.05, 6.2, 2.6, 6.95)
    arrow(ax, 2.05, 3.7, 2.6, 3.7)
    arrow(ax, 5.05, 6.75, 5.05, 6.55)
    arrow(ax, 5.05, 5.75, 5.05, 5.55)
    arrow(ax, 6.3, 4.35, 6.3, 4.15)
    arrow(ax, 3.8, 3.0, 3.8, 2.8)
    arrow(ax, 6.3, 3.0, 6.3, 2.8)
    arrow(ax, 2.6, 2.32, 2.05, 2.32)
    arrow(ax, 7.5, 2.32, 7.95, 2.32, two=True)
    save(fig, "ssrc_kien_truc.png")


def states():
    fig, ax = canvas(3.6, 10, 5.7)
    box(ax, 0.1, 2.4, 1.7, 0.9, "Chưa cầm", fill=PGR, bold=True)
    box(ax, 3.0, 2.4, 2.0, 0.9, "Đang cầm\n(held)", fill=PO, edge=ORANGE, bold=True)
    box(ax, 7.6, 4.2, 2.3, 0.9, "Đã đặt xuống\n(placed)", fill=PG, edge=GREEN, bold=True)
    box(ax, 7.6, 2.4, 2.3, 0.9, "Người cầm khuất\n(chờ)", fill="#ffffff", bold=True)
    box(ax, 7.6, 0.3, 2.3, 0.9, "Ra khỏi hình\n(gone)", fill="#f9dede", edge=RED, bold=True)
    arrow(ax, 1.8, 2.85, 3.0, 2.85, "Hands23 thấy cầm\n≥ 50 % trong 2 s", lx=-0.15, ly=0.62)
    arrow(ax, 5.0, 3.1, 7.6, 4.6, "thấy tay trống, hoặc\nkhung nằm yên (nền kép),\nhoặc tay đứng yên + chỗ đổi", lx=-0.35, ly=0.5)
    arrow(ax, 5.0, 2.75, 7.6, 2.75, "mô hình tư thế mất người cầm", ly=0.25)
    ax.annotate("", xy=(5.0, 2.55), xytext=(7.6, 2.55), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.1))
    ax.text(6.3, 1.95, "bàn tay quay lại nhặt\n→ nối tiếp đường cũ", ha="center", fontsize=9, color=MUTED, style="italic")
    arrow(ax, 8.75, 2.4, 8.75, 1.2, "chỗ cuối hết chuyển động\n20 s (tối đa 180 s)", lx=-1.6, ly=-0.3)
    save(fig, "ssrc_trang_thai_mon.png")


# ------------------------------------------------------------ small plots at the paper's column width
COL = 3.45                          # in: one IEEE column, so the type stays 7-8 pt in print
SRC = {"hands23": BLUE, "box": ORANGE, "hand": GREEN}   # the same colours as the point-source chart


def small_style():
    plt.rcParams.update({"font.size": 7.5, "axes.linewidth": 0.6, "axes.edgecolor": LINE,
                         "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 7, "ytick.labelsize": 7.5})


def timeline():
    """Which model runs when, over 2 s of one camera: the pose model on every analysed frame,
    Hands23 about 4 times a second on its own thread (~150 ms each), VitTrack on every frame and
    restarted on each Hands23 box, YOLOE only when both lost the item; below, where each path
    point then comes from."""
    small_style()
    fps, T = 15, 2.0
    ticks = [i / fps for i in range(int(T * fps))]
    h23_start = [0.02, 0.27, 0.52, 0.77, 1.02, 1.27, 1.52, 1.77]
    h23_len, lost = 0.15, (1.17, 1.45)                             # the item hidden in the hand
    fig, ax = plt.subplots(figsize=(COL, 2.05))
    rows = ["YOLOv8n-pose\n+ ByteTrack", "Hands23", "VitTrack", "YOLOE", "Nguồn điểm"]
    y = {r: len(rows) - 1 - i for i, r in enumerate(rows)}
    for t in ticks:
        ax.add_patch(plt.Rectangle((t, y[rows[0]] - 0.28), 0.019, 0.56, fc=BLUE, ec="none", alpha=0.75))
    results = []
    for s in h23_start:
        ax.add_patch(plt.Rectangle((s, y["Hands23"] - 0.28), h23_len, 0.56, fc=PB, ec=BLUE, lw=0.7))
        done = s + h23_len
        if not (lost[0] <= done <= lost[1]):
            results.append(done)
            ax.annotate("", xy=(done, y["VitTrack"] + 0.3), xytext=(done, y["Hands23"] - 0.3),
                        arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=0.6, mutation_scale=6))
    for t in ticks:
        if lost[0] <= t <= lost[1]:
            continue
        restart = any(0 <= t - r < 1 / fps for r in results)
        ax.add_patch(plt.Rectangle((t, y["VitTrack"] - 0.28), 0.012, 0.56, fc=BLUE if restart else ORANGE,
                                   ec="none"))
    ax.add_patch(plt.Rectangle((lost[0] + 0.02, y["YOLOE"] - 0.28), 0.06, 0.56, fc=MUTED, ec="none", alpha=0.8))
    ax.text(lost[0] + 0.1, y["YOLOE"], "cả hai mất vật", va="center", fontsize=6.5, color=MUTED, style="italic")
    for t in ticks:
        src = ("hand" if lost[0] <= t <= lost[1] else
               "hands23" if any(0 <= t - r < 1 / fps for r in results) else "box")
        ax.add_patch(plt.Rectangle((t, y["Nguồn điểm"] - 0.28), 1 / fps, 0.56, fc=SRC[src], ec="white", lw=0.4))
    ax.set_yticks([y[r] for r in rows], rows)
    ax.set_xlim(0, T)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("Thời gian (s)", fontsize=7.5, color=INK)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(fc=BLUE, label="Hands23 thấy vật"), Patch(fc=ORANGE, label="khung VitTrack"),
                       Patch(fc=GREEN, label="theo bàn tay")],
              loc="upper center", bbox_to_anchor=(0.45, -0.32), ncol=3, frameon=False, fontsize=6.8,
              handlelength=1.2, columnspacing=1.0)
    fig.subplots_adjust(left=0.2, right=0.98, top=0.98, bottom=0.3)
    fig.savefig(os.path.join(OUT, "ssrc_dong_thoi_gian.png"), dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def hysteresis():
    """Eq. (1) on a made-up but typical sequence: Hands23 every 0.25 s, the item held 2.0-7.0 s,
    missed now and then (flicker) and one false 'holding' before; r_h over the last 2 s, enter at
    0.5, leave at 0.2, the leave confirmed after 1.5 s."""
    import numpy as np
    small_style()
    obs_t = np.arange(0, 11.01, 0.25)
    hold = (obs_t >= 2.0) & (obs_t < 7.0)
    for t in (3.5, 3.75, 5.5, 6.25):                # flicker: the hand model misses the item
        hold[np.isclose(obs_t, t)] = False
    hold[np.isclose(obs_t, 1.0)] = True             # one false 'holding'
    r = np.array([hold[(obs_t > t - 2.0) & (obs_t <= t)].mean() for t in obs_t])
    state, start, low_since, spans = False, None, None, []
    for t, v in zip(obs_t, r):
        if not state and v >= 0.5:
            state, start = True, t
        elif state:
            if v <= 0.2:
                low_since = t if low_since is None else low_since
                if t - low_since >= 1.5:
                    spans.append((start, low_since, t))      # held from, let go at, confirmed at
                    state, low_since = False, None
            else:
                low_since = None
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(COL, 2.1), sharex=True, gridspec_kw={"height_ratios": [1, 2.4]})
    a1.scatter(obs_t, np.ones_like(obs_t), s=10, c=[BLUE if h else "#ffffff" for h in hold],
               edgecolors=BLUE, linewidths=0.6, zorder=3)
    a1.set_yticks([1], ["Hands23:\ncầm vật?"])
    a1.set_ylim(0.5, 1.5)
    a2.step(obs_t, r, where="post", color=INK, lw=1.0)
    for v, label in ((0.5, "vào 0,5"), (0.2, "ra 0,2")):
        a2.axhline(v, color=RED if v == 0.5 else GREEN, lw=0.8, ls=(0, (4, 3)))
        a2.text(0.1, v + 0.03, label, ha="left", va="bottom", fontsize=6.5, color=MUTED)
    for s, e, c in spans:
        for a in (a1, a2):
            a.axvspan(s, e, color=ORANGE, alpha=0.18, lw=0)
            a.axvspan(e, c, color=ORANGE, alpha=0.07, lw=0)
        a2.annotate("", xy=(c, 0.06), xytext=(e, 0.06),
                    arrowprops=dict(arrowstyle="<|-|>", color=MUTED, lw=0.6, mutation_scale=5))
        a2.text((e + c) / 2 + 0.2, 0.1, "chờ 1,5 s", ha="center", fontsize=6.3, color=MUTED)
        a2.text((s + e) / 2, 0.92, "đang cầm", ha="center", fontsize=7, color=ORANGE, fontweight="bold")
    a2.set_ylabel(r"$r_h(t)$", fontsize=8, color=INK)
    a2.set_ylim(0, 1.05)
    a2.set_xlim(0, 11)
    a2.set_xlabel("Thời gian (s)", fontsize=7.5, color=INK)
    for a in (a1, a2):
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        a.tick_params(length=2)
    a1.spines["left"].set_visible(False)
    a1.tick_params(axis="y", length=0)
    fig.subplots_adjust(left=0.2, right=0.98, top=0.97, bottom=0.17, hspace=0.12)
    fig.savefig(os.path.join(OUT, "ssrc_tre_cam.png"), dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def dual_background():
    """Fig. ch2 'nền kép' redrawn one column wide."""
    small_style()
    fig, ax = plt.subplots(figsize=(COL, 1.55))
    rows = ["Khác nền dài hạn ($F_L$)", "Khác nền ngắn hạn ($F_S$)", "Kết luận"]
    y = {r: 2 - i for i, r in enumerate(rows)}
    h = 0.5
    # carried in from 1 s, put down at 3 s; the short-term background takes it in ~1.5 s later,
    # the long-term one ~13 s later (alphas 0.15 and 0.005 at 15 fps)
    ax.broken_barh([(1, 15)], (y[rows[0]] - h / 2, h), fc=BLUE)
    ax.broken_barh([(1, 3.5)], (y[rows[1]] - h / 2, h), fc=BLUE)
    ax.broken_barh([(1, 3.5)], (y[rows[2]] - h / 2, h), fc="#c9c9c9")
    ax.broken_barh([(4.5, 11.5)], (y[rows[2]] - h / 2, h), fc=ORANGE)
    ax.text(10.25, y[rows[2]], "tiền cảnh tĩnh: vật mới nằm yên", ha="center", va="center",
            fontsize=6.8, color="white", fontweight="bold")
    for t, lab, ha, dx in [(3, "đặt\nxuống", "right", -0.2), (4.5, "nền ngắn hạn\nđã nhận vật", "left", 0.2),
                           (16, "nền dài hạn\nnhận vật", "left", 0.2)]:
        ax.axvline(t, color=MUTED, lw=0.6, ls=(0, (3, 3)))
        ax.text(t + dx, 2.4, lab, ha=ha, va="bottom", fontsize=6.3, color=MUTED, linespacing=1.0)
    ax.set_yticks([y[r] for r in rows], rows)
    ax.set_xlim(0, 20)
    ax.set_ylim(-0.4, 3.1)
    ax.set_xlabel("Thời gian (s)", fontsize=7.5, color=INK)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=2)
    fig.savefig(os.path.join(OUT, "ssrc_nen_kep.png"), dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def operating():
    """The operating data of the lab only (Camera 3, 19/11/2026 until 19:40, before it was moved):
    (a) how long an item is held, (b) how far from where it was taken it is put down,
    (c) where each path point came from. Same numbers as report_charts.py --window."""
    import numpy as np
    back_end = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "back-end"))
    sys.path.insert(0, back_end)
    from tools.report_charts import load_journeys, parse_windows
    import collections
    spans = parse_windows(["2026-11-19 00:00-19:40"])
    js = [j for j in load_journeys(os.path.join(back_end, "data", "positions"), {"Camera 3"}, None, None).values()
          if any(s <= j["t0"] < e for s, e in spans) and j["hold_s"] >= 1.0]
    holds = np.sort([j["hold_s"] for j in js])
    dist = np.array([np.hypot(j["put"][0] - j["pick"][0], j["put"][1] - j["pick"][1]) for j in js if j["put"]])
    src = collections.Counter(r[3] for j in js for r in j["rows"])
    n_src = sum(src.values())
    small_style()
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(COL, 3.5), gridspec_kw={"height_ratios": [1.25, 1.25, 0.42]})
    # (a) hold time, CDF on a log axis
    a1.plot(holds, np.arange(1, len(holds) + 1) / len(holds) * 100, color=BLUE, lw=1.3)
    a1.set_xscale("log")
    med, p90 = np.median(holds), np.percentile(holds, 90)
    for v, lab in ((med, "trung vị"), (p90, "90 %")):
        a1.axvline(v, color=MUTED, lw=0.6, ls=(0, (3, 3)))
        a1.text(v * 1.08, 6, f"{lab}: {v:.1f} s".replace(".", ","), fontsize=6.5, color=MUTED)
    a1.set_ylabel("% hành trình", fontsize=7, color=INK)
    a1.set_xlabel("(a) Thời gian cầm (s, thang log)", fontsize=7.5, color=INK, labelpad=1)
    a1.set_ylim(0, 102)
    # (b) pick -> put-down distance
    top = 0.6
    a2.hist(np.clip(dist, 0, top), bins=np.linspace(0, top, 31), color=BLUE, edgecolor="white", lw=0.4)
    a2.axvline(0.15, color=MUTED, lw=0.6, ls=(0, (3, 3)))
    near = float(np.mean(dist <= 0.15))
    a2.text(0.16, a2.get_ylim()[1] * 0.8, f"≤ 0,15: {near:.1%}".replace(".", ","), fontsize=6.5, color=MUTED)
    a2.set_xlim(0, top)
    a2.set_ylabel("Số lần đặt", fontsize=7, color=INK)
    a2.set_xlabel("(b) Khoảng cách chỗ lấy – chỗ đặt (tỉ lệ khung hình; ≥ 0,6 gộp vào cột cuối)",
                  fontsize=7.5, color=INK, labelpad=1)
    # (c) path point sources
    left = 0.0
    for k, lab in (("hands23", "Hands23 thấy vật"), ("box", "khung VitTrack"), ("hand", "theo bàn tay")):
        v = src[k] / n_src * 100
        a3.barh([0], [v], left=left, height=0.7, color=SRC[k], edgecolor="white", lw=0.6)
        a3.text(left + v / 2, 0, f"{lab}\n{v:.1f} %".replace(".", ","), ha="center", va="center", fontsize=6.3,
                color="white" if k != "hand" else INK, linespacing=1.0)
        left += v
    a3.set_xlim(0, 100)
    a3.set_yticks([])
    a3.set_xlabel("(c) Nguồn của điểm vị trí (%)", fontsize=7.5, color=INK, labelpad=1)
    for a in (a1, a2, a3):
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        a.tick_params(length=2)
    a3.spines["left"].set_visible(False)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.99, bottom=0.08, hspace=0.62)
    fig.savefig(os.path.join(OUT, "ssrc_van_hanh.png"), dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"operating: {len(js)} journeys, hold median {med:.1f} p90 {p90:.1f}, {len(dist)} put-downs "
          f"{near:.3f} near (median {np.median(dist):.3f}), sources "
          + ", ".join(f"{k} {src[k] / n_src:.3f}" for k in ("hands23", "box", "hand")))


architecture()
states()
dual_background()
operating()
timeline()
hysteresis()
print("ok")
