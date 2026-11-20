"""Explanatory figures for chapter 2 (theory): COCO keypoints, ByteTrack, dual background."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"mathtext.fontset": "stix", "font.family": "Times New Roman", "font.size": 11, "axes.edgecolor": "#888888"})
BLUE, ORANGE, GREEN, INK, MUTED, LINE = "#2a78d6", "#eb6834", "#1baf7a", "#1f1f1f", "#666666", "#9a9a9a"
W = 6.3


# ---------------------------------------------------------------- 2.1 keypoints
def keypoints():
    pts = {0: (0, 9.0), 1: (0.25, 9.25), 2: (-0.25, 9.25), 3: (0.55, 9.1), 4: (-0.55, 9.1),
           5: (1.3, 7.8), 6: (-1.3, 7.8), 7: (1.75, 6.0), 8: (-1.75, 6.0), 9: (2.0, 4.3), 10: (-2.0, 4.3),
           11: (0.8, 4.6), 12: (-0.8, 4.6), 13: (0.9, 2.4), 14: (-0.9, 2.4), 15: (1.0, 0.3), 16: (-1.0, 0.3)}
    edges = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6), (5, 7), (6, 8),
             (7, 9), (8, 10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6)]
    names = ["mũi", "mắt trái", "mắt phải", "tai trái", "tai phải", "vai trái", "vai phải", "khuỷu tay trái",
             "khuỷu tay phải", "cổ tay trái", "cổ tay phải", "hông trái", "hông phải", "đầu gối trái",
             "đầu gối phải", "cổ chân trái", "cổ chân phải"]
    fig = plt.figure(figsize=(W, 4.3))
    ax = fig.add_axes([0.02, 0.03, 0.42, 0.94])
    for a, b in edges:
        ax.plot([pts[a][0], pts[b][0]], [pts[a][1], pts[b][1]], color=LINE, lw=2, zorder=1, solid_capstyle="round")
    for k, (x, y) in pts.items():
        wrist = k in (9, 10)
        ax.scatter([x], [y], s=110 if wrist else 60, color=ORANGE if wrist else BLUE, zorder=2,
                   edgecolors="white", linewidths=1.5)
        dx = 0.32 if x >= 0 else -0.32
        if k in (1, 2):
            dx, dy = (0.12 if k == 1 else -0.12), 0.32
        elif k == 0:
            dx, dy = 0.0, -0.4
        else:
            dy = 0
        ax.text(x + dx, y + dy, str(k), ha="center" if dx == 0 else ("left" if dx > 0 else "right"), va="center", fontsize=10, color=INK)
    ax.set_xlim(-3.2, 3.2)
    ax.set_ylim(-0.2, 10)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(-3.1, 9.7, "phải", color=MUTED, fontsize=10)
    ax.text(3.1, 9.7, "trái", color=MUTED, fontsize=10, ha="right")
    tx = fig.add_axes([0.47, 0.03, 0.52, 0.94])
    tx.axis("off")
    for i, n in enumerate(names):
        col, row = divmod(i, 9)
        wrist = i in (9, 10)
        tx.text(col * 0.5, 0.93 - row * 0.105, f"{i:>2}  {n}", fontsize=11,
                color=ORANGE if wrist else INK, fontweight="bold" if wrist else "normal", va="center")
    tx.text(0.5, 0.93 - 8 * 0.105 + 0.03, "Màu cam: cổ tay, dùng\nđể tìm bàn tay",
            fontsize=10, color=MUTED, va="top")
    fig.savefig(os.path.join(OUT, "h2_1_coco_keypoints.png"), dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- 2.2 ByteTrack
def box(ax, x, y, w, h, text, fill="#ffffff", edge=LINE, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fill, ec=edge, lw=1.3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10.5, color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, x1, y1, x2, y2, label=None, side="right"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.2, shrinkA=0, shrinkB=0))
    if label:
        ax.text((x1 + x2) / 2 + (0.08 if side == "right" else -0.08), (y1 + y2) / 2, label,
                ha="left" if side == "right" else "right", va="center", fontsize=9.5, color=MUTED, style="italic")


def bytetrack():
    fig = plt.figure(figsize=(W, 5.0))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis("off")
    pale_b, pale_o, pale_g = "#e3eefb", "#fde9df", "#ddf4ea"
    box(ax, 0.3, 6.6, 3.3, 1.0, "Các track từ frame t − 1\n(Kalman dự đoán vị trí ở t)", bold=True)
    box(ax, 4.2, 6.6, 5.5, 1.0, "Các khung người phát hiện ở frame t\n(kèm điểm tin cậy)", bold=True)
    box(ax, 4.2, 4.9, 2.0, 0.9, "Điểm cao\n(≥ ngưỡng cao)", fill=pale_b, edge=BLUE)
    box(ax, 7.7, 4.9, 2.0, 0.9, "Điểm thấp\n(giữa hai ngưỡng)", fill=pale_o, edge=ORANGE)
    arrow(ax, 5.2, 6.6, 5.2, 5.8)
    arrow(ax, 8.7, 6.6, 8.7, 5.8)
    box(ax, 0.3, 3.2, 5.9, 0.9, "Ghép lần 1: track ↔ khung điểm cao\n(IoU + thuật toán Hungarian)", fill=pale_b, edge=BLUE)
    arrow(ax, 1.95, 6.6, 1.95, 4.1)
    arrow(ax, 5.2, 4.9, 5.2, 4.1)
    box(ax, 0.3, 1.6, 2.4, 0.9, "Khung điểm cao chưa\nghép → track mới", fill=pale_g, edge=GREEN)
    arrow(ax, 1.5, 3.2, 1.5, 2.5)
    box(ax, 3.2, 1.6, 6.5, 0.9, "Ghép lần 2: track còn lại ↔ khung điểm thấp (IoU)", fill=pale_o, edge=ORANGE)
    arrow(ax, 4.6, 3.2, 4.6, 2.5, "track chưa ghép")
    arrow(ax, 8.7, 4.9, 8.7, 2.5)
    box(ax, 0.3, 0.15, 5.2, 0.9, "Track vẫn chưa ghép → giữ ở trạng thái\n“mất dấu” một thời gian rồi xoá")
    box(ax, 5.9, 0.15, 3.8, 0.9, "Khung điểm thấp chưa ghép\n→ bỏ (thường là nhiễu)")
    arrow(ax, 4.6, 1.6, 4.6, 1.05)
    arrow(ax, 8.7, 1.6, 8.7, 1.05)
    fig.savefig(os.path.join(OUT, "h2_2_bytetrack.png"), dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- 2.3 dual background
def dual_background():
    fig, ax = plt.subplots(figsize=(W, 2.9))
    fig.subplots_adjust(left=0.30, right=0.98, top=0.86, bottom=0.2)
    rows = ["Khác nền dài hạn ($F_L$)", "Khác nền ngắn hạn ($F_S$)", "Kết luận"]
    y = {r: 2 - i for i, r in enumerate(rows)}
    h = 0.5
    # the object is carried in from 1 s, put down at 3 s; short-term absorbs it ~1.5 s later, long-term ~13 s later
    ax.broken_barh([(1, 15)], (y[rows[0]] - h / 2, h), fc=BLUE)
    ax.broken_barh([(1, 3.5)], (y[rows[1]] - h / 2, h), fc=BLUE)
    ax.broken_barh([(1, 3.5)], (y[rows[2]] - h / 2, h), fc="#c9c9c9")
    ax.broken_barh([(4.5, 11.5)], (y[rows[2]] - h / 2, h), fc=ORANGE)
    ax.text(2.75, y[rows[2]], "đang\ndi chuyển", ha="center", va="center", fontsize=9, color=INK, linespacing=1.0)
    ax.text(10.25, y[rows[2]], "tiền cảnh tĩnh: vật mới nằm yên", ha="center", va="center",
            fontsize=10, color="white", fontweight="bold")
    for t, lab, ha, dx in [(3, "đặt xuống", "right", -0.15), (4.5, "nền ngắn hạn\nđã nhận vật", "left", 0.15),
                           (16, "nền dài hạn\ncũng nhận vật", "left", 0.15)]:
        ax.axvline(t, color=MUTED, lw=0.8, ls=(0, (3, 3)))
        ax.text(t + dx, 2.62, lab, ha=ha, va="bottom", fontsize=9, color=MUTED, linespacing=1.0)
    ax.set_yticks([y[r] for r in rows], rows)
    ax.set_xlim(0, 20)
    ax.set_ylim(-0.5, 3.3)
    ax.set_xlabel("thời gian (giây)")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.savefig(os.path.join(OUT, "h2_3_nen_kep.png"), dpi=200)
    plt.close(fig)


keypoints()
bytetrack()
dual_background()
print("ok", OUT)
