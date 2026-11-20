"""Design diagrams for chapter 3: architecture, item states, use cases, sequences, data model."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyBboxPatch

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


def box(ax, x, y, w, h, text, fill="#ffffff", edge=LINE, bold=False, size=10, lw=1.2, ha="center", r=0.06):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.02,rounding_size={r}", fc=fill, ec=edge, lw=lw))
    tx = x + w / 2 if ha == "center" else x + 0.12
    ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=size, color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, x1, y1, x2, y2, label=None, lx=0.0, ly=0.0, dashed=False, color=MUTED, two=False, size=9, ha="center"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="<|-|>" if two else "-|>", color=color, lw=1.1,
                                ls=(0, (4, 3)) if dashed else "-", shrinkA=0, shrinkB=0))
    if label:
        ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, ha=ha, va="center", fontsize=size,
                color=MUTED, style="italic", linespacing=1.15,
                bbox=dict(fc="white", ec="none", pad=0.6))


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=200)
    plt.close(fig)


# ------------------------------------------------------------ 3.1 architecture
def architecture():
    fig, ax = canvas(5.6, 10, 8.9)
    # inputs
    box(ax, 0.1, 6.9, 1.9, 0.8, "Camera IP 1\n(RTSP)", fill=PGR)
    box(ax, 0.1, 5.8, 1.9, 0.8, "Camera IP 2\n(RTSP)", fill=PGR)
    box(ax, 0.1, 3.2, 1.9, 1.0, "ESP32 + DHT11\n(Wi-Fi)", fill=PGR)
    # server
    ax.add_patch(FancyBboxPatch((2.4, 0.2), 5.3, 8.4, boxstyle="round,pad=0.02,rounding_size=0.1",
                                fc="#fafafa", ec=INK, lw=1.4))
    ax.text(5.05, 8.33, "Máy chủ xử lý (Python, GPU RTX 4050)", ha="center", fontsize=11, fontweight="bold")
    box(ax, 2.6, 6.85, 4.9, 1.05, "CameraWorker (mỗi camera một bộ)\nđọc RTSP · hiển thị ≤ 25 fps · phân tích ≤ 15 fps", fill=PB, edge=BLUE)
    box(ax, 2.6, 5.75, 2.35, 0.85, "Engine GPU\nYOLOv8n-pose\n+ ByteTrack", fill=PB, edge=BLUE, size=9)
    box(ax, 5.15, 5.75, 2.35, 0.85, "Registry (OSNet-AIN)\nid người, id món chung", fill=PB, edge=BLUE, size=9)
    box(ax, 2.6, 4.45, 4.9, 1.05, "Theo đồ vật (ItemTracker)\nHands23 · YOLOE + VitTrack · nền kép", fill=PO, edge=ORANGE)
    box(ax, 2.6, 3.2, 2.35, 1.0, "Cảm biến\nHTTP :8766 · UDP\nngưỡng, trễ", fill=PG, edge=GREEN, size=9.5)
    box(ax, 5.15, 3.2, 2.35, 1.0, "Clip: vòng đệm 10 s\nClipJoiner · MP4", fill=PO, edge=ORANGE, size=9.5)
    box(ax, 2.6, 1.95, 2.35, 1.0, "Notifier\n(Telegram Bot API)", fill="#ffffff", size=9.5)
    box(ax, 5.15, 1.95, 2.35, 1.0, "WebSocket\n127.0.0.1:8765", fill="#ffffff", size=9.5)
    box(ax, 2.6, 0.4, 4.9, 1.3, "Lưu trữ data/: cameras.json · clips.json + MP4\nsensors.json · sensor_events.jsonl · notify.json\nidentities.npz · positions/*.csv", fill=PGR, size=9)
    # outputs
    box(ax, 0.1, 1.95, 1.9, 1.0, "Telegram\n(người nhận)", fill=PGR)
    box(ax, 8.1, 2.0, 1.8, 0.9, "Trình duyệt\n(React)", fill=PGR)
    # arrows
    arrow(ax, 2.0, 7.3, 2.6, 7.3)
    arrow(ax, 2.0, 6.2, 2.6, 6.95)
    arrow(ax, 2.0, 3.7, 2.6, 3.7)
    arrow(ax, 3.8, 6.85, 3.8, 6.6)
    arrow(ax, 3.8, 5.75, 3.8, 5.5)
    arrow(ax, 6.3, 5.5, 6.3, 5.75)
    arrow(ax, 6.3, 4.45, 6.3, 4.2)
    arrow(ax, 3.8, 3.2, 3.8, 2.95)
    arrow(ax, 6.3, 3.2, 6.3, 2.95)
    arrow(ax, 2.6, 2.45, 2.0, 2.45)
    arrow(ax, 7.5, 2.45, 8.1, 2.45, two=True)
    save(fig, "h3_1_kien_truc.png")


# ------------------------------------------------------------ 3.2 item states
def states():
    fig, ax = canvas(3.6, 10, 5.7)
    box(ax, 0.1, 2.4, 1.7, 0.9, "Chưa cầm", fill=PGR, bold=True)
    box(ax, 3.0, 2.4, 2.0, 0.9, "Đang cầm\n(held)", fill=PO, edge=ORANGE, bold=True)
    box(ax, 7.6, 4.2, 2.3, 0.9, "Đã đặt xuống\n(placed)", fill=PG, edge=GREEN, bold=True)
    box(ax, 7.6, 2.4, 2.3, 0.9, "Chờ người quay lại\n(≤ 60 s)", fill="#ffffff", bold=True)
    box(ax, 7.6, 0.3, 2.3, 0.9, "Mang ra ngoài\n(gone)", fill="#f9dede", edge=RED, bold=True)
    arrow(ax, 1.8, 2.85, 3.0, 2.85, "Hands23 thấy cầm\n≥ 50 % trong 2 s", lx=-0.15, ly=0.62)
    arrow(ax, 5.0, 3.1, 7.6, 4.6, "thấy tay trống, hoặc\nkhung nằm yên (nền kép),\nhoặc tay đứng yên + chỗ đổi", lx=-0.35, ly=0.5)
    arrow(ax, 5.0, 2.75, 7.6, 2.75, "người rời mọi khung hình", ly=0.25)
    ax.annotate("", xy=(5.0, 2.55), xytext=(7.6, 2.55), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.1))
    ax.text(6.3, 1.95, "quay lại (cùng người)\n→ nối tiếp đường cũ", ha="center", fontsize=9, color=MUTED, style="italic")
    arrow(ax, 8.75, 2.4, 8.75, 1.2, "quá 60 s", lx=0.5)
    # self loop: carried to another camera
    ax.annotate("", xy=(4.5, 3.3), xytext=(3.5, 3.3),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.1, connectionstyle="arc3,rad=-1.6"))
    ax.text(4.0, 4.55, "sang camera khác:\ngiữ id, theo tiếp", ha="center", fontsize=9, color=MUTED, style="italic")
    save(fig, "h3_2_trang_thai_mon.png")


# ------------------------------------------------------------ 3.3 use cases
def actor(ax, x, y, name):
    ax.add_patch(plt.Circle((x, y + 0.55), 0.13, fc="white", ec=INK, lw=1.1))
    ax.plot([x, x], [y + 0.42, y + 0.1], color=INK, lw=1.1)
    ax.plot([x - 0.2, x + 0.2], [y + 0.32, y + 0.32], color=INK, lw=1.1)
    ax.plot([x, x - 0.16], [y + 0.1, y - 0.15], color=INK, lw=1.1)
    ax.plot([x, x + 0.16], [y + 0.1, y - 0.15], color=INK, lw=1.1)
    ax.text(x, y - 0.3, name, ha="center", va="top", fontsize=9.5, linespacing=1.1)


def usecases():
    fig, ax = canvas(6.6, 10, 10.5)
    ax.add_patch(FancyBboxPatch((2.0, 0.2), 6.0, 10.1, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc="#fcfcfc", ec=INK, lw=1.2))
    ax.text(5.0, 10.0, "Hệ thống theo dõi đồ vật trong phòng lab", ha="center", fontsize=10.5, fontweight="bold")
    ucs = {
        "login": (5.0, 9.35, "Đăng nhập, đổi mật khẩu"),
        "monitor": (5.0, 8.6, "Xem giám sát trực tiếp"),
        "clips": (5.0, 7.85, "Xem, tải clip"),
        "sensors": (5.0, 7.1, "Xem cảm biến"),
        "review": (5.0, 6.35, "Đánh giá clip Đúng / Sai"),
        "trigger": (5.0, 5.6, "Kích hoạt cảm biến giả lập"),
        "cams": (5.0, 4.85, "Quản lý camera"),
        "smanage": (5.0, 4.1, "Quản lý cảm biến"),
        "notify": (5.0, 3.35, "Cấu hình thông báo"),
        "users": (5.0, 2.6, "Quản lý tài khoản"),
        "receive": (5.0, 1.75, "Nhận thông báo,\nđánh giá qua Telegram"),
        "reading": (5.0, 0.8, "Gửi số đo môi trường"),
    }
    for k, (x, y, t) in ucs.items():
        ax.add_patch(Ellipse((x, y), 3.6, 0.6 if "\n" not in t else 0.78, fc=PB if k not in ("receive", "reading") else PG,
                             ec=BLUE if k not in ("receive", "reading") else GREEN, lw=1.1))
        ax.text(x, y, t, ha="center", va="center", fontsize=9.5, linespacing=1.1)
    actor(ax, 0.8, 8.0, "Viewer")
    actor(ax, 0.8, 5.6, "Operator")
    actor(ax, 0.8, 3.1, "Admin")
    actor(ax, 9.2, 2.5, "Người nhận\nTelegram")
    actor(ax, 9.2, 0.85, "ESP32")
    # generalization: Admin -> Operator -> Viewer (hollow triangle arrows)
    for (x1, y1, x2, y2) in [(0.8, 3.95, 0.8, 4.95), (0.8, 6.45, 0.8, 7.35)]:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0, fc="white"))
    def link(ax_x, ax_y, k):
        x, y, _ = ucs[k]
        ax.plot([ax_x, x - 1.8], [ax_y, y], color=LINE, lw=0.9)
    for k in ("login", "monitor", "clips", "sensors"):
        link(1.05, 8.35, k)
    for k in ("review", "trigger"):
        link(1.05, 5.95, k)
    for k in ("cams", "smanage", "notify", "users"):
        link(1.05, 3.45, k)
    ax.plot([8.95, 6.8], [2.85, 1.75], color=LINE, lw=0.9)
    ax.plot([8.95, 6.8], [1.2, 0.8], color=LINE, lw=0.9)
    save(fig, "h3_3_usecase.png")


# ------------------------------------------------------------ sequences
def sequence(name, parts, msgs, h, notes=()):
    """parts: names; msgs: (from, to, text, dashed) by index; a self message when from == to."""
    n = len(parts)
    fig, ax = canvas(h, 10, h / W * 10)
    top = h / W * 10 - 0.25
    xs = [0.75 + i * (8.5 / (n - 1)) for i in range(n)]
    bw = min(1.35, 8.5 / (n - 1) - 0.1)
    for x, p in zip(xs, parts):
        box(ax, x - bw / 2, top - 0.75, bw, 0.75, p, fill=PB, edge=BLUE, size=9)
        ax.plot([x, x], [0.15, top - 0.75], color=LINE, lw=0.9, ls=(0, (4, 3)))
    y = top - 1.15
    step = (top - 1.15 - 0.35) / max(1, len(msgs) - 1 + sum(1 for m in msgs if m[0] == m[1]) * 0.5)
    for i, (a, b, text, dashed) in enumerate(msgs):
        label = f"{i + 1}. {text}"
        if a == b:
            x = xs[a]
            ax.annotate("", xy=(x + 0.02, y - step * 0.55), xytext=(x + 0.02, y),
                        arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0,
                                        connectionstyle="bar,angle=0,fraction=-0.35"))
            right = x > 6.5
            ax.text(x - 0.15 if right else x + 0.38, y - step * 0.27, label, ha="right" if right else "left",
                    va="center", fontsize=8.6, color=INK, bbox=dict(fc="white", ec="none", pad=0.4))
            y -= step * 1.5
        else:
            ax.annotate("", xy=(xs[b], y), xytext=(xs[a], y),
                        arrowprops=dict(arrowstyle="-|>", color=INK if not dashed else MUTED, lw=1.0,
                                        ls=(0, (4, 3)) if dashed else "-", shrinkA=0, shrinkB=0))
            mid = (xs[a] + xs[b]) / 2
            ax.text(mid, y + 0.05, label, ha="center", va="bottom", fontsize=8.6,
                    color=INK if not dashed else MUTED, bbox=dict(fc="white", ec="none", pad=0.3))
            y -= step
    save(fig, name)


def sequences():
    sequence("h3_4_seq_hanh_trinh.png",
             ["Camera IP", "CameraWorker", "Engine\n(pose)", "ItemTracker\n(Hands23…)", "Registry\n(ReID)",
              "Clip\n(ClipJoiner)", "Trình duyệt"],
             [(0, 1, "khung hình (RTSP)", False),
              (1, 6, "camera_frame + JPEG (≤ 25 fps)", False),
              (1, 2, "khung mới nhất (≤ 15 fps)", False),
              (2, 1, "người, khớp xương, track id", True),
              (1, 3, "người + khung hình", False),
              (3, 3, "Hands23 thấy cầm → lấy", False),
              (3, 4, "id người? id món?", False),
              (4, 3, "id chung mọi camera", True),
              (1, 6, "item_event: lấy", False),
              (1, 5, "bắt đầu clip từ 1 s trước", False),
              (3, 3, "thấy tay trống → đặt", False),
              (1, 6, "item_event: đặt", False),
              (5, 5, "sau 2 s: ghép, mã hoá MP4", False),
              (5, 6, "clip_saved", False)], 6.2)
    sequence("h3_5_seq_cam_bien.png",
             ["ESP32", "Sensor HTTP\n(:8766)", "Sensors", "Lưu trữ", "Trình duyệt", "Notifier", "Telegram"],
             [(0, 1, "UDP “LAB-SENSORS?”", False),
              (1, 0, "địa chỉ, cổng", True),
              (0, 1, "POST số đo + token", False),
              (1, 1, "kiểm tra token", False),
              (1, 2, "số đo {value, unit}", False),
              (1, 0, "204 (đã nhận)", True),
              (2, 2, "so ngưỡng; 2 lần liên tiếp; trễ 3 %", False),
              (2, 4, "sensor_reading", False),
              (2, 3, "ghi sự kiện (vượt ngưỡng)", False),
              (2, 4, "sensor_event", False),
              (2, 5, "báo vượt ngưỡng", False),
              (5, 6, "sendMessage (chống spam)", False)], 5.4)
    sequence("h3_6_seq_danh_gia.png",
             ["Trình duyệt", "Máy chủ\n(WebSocket)", "Lưu trữ", "Notifier", "Telegram", "Người nhận"],
             [(3, 4, "sendVideo + nút Đúng / Sai", False),
              (4, 5, "tin nhắn kèm clip", False),
              (5, 4, "bấm “Đúng”", False),
              (3, 4, "getUpdates (long polling)", False),
              (4, 3, "callback_query", True),
              (3, 3, "chat có trong danh sách?", False),
              (3, 2, "review = confirmed", False),
              (1, 0, "clip_changed", False),
              (3, 4, "answerCallbackQuery", False),
              (0, 1, "review_clip (đánh giá trên web)", False),
              (1, 2, "lưu review, người, thời điểm", False),
              (1, 0, "reply ok + clip_changed", True)], 5.0)


# ------------------------------------------------------------ 3.7 data model
def entity(ax, x, y, w, title, fields, fill=PB, edge=BLUE):
    lh = 0.33
    h = 0.45 + lh * len(fields)
    ax.add_patch(FancyBboxPatch((x, y - h), w, h, boxstyle="square,pad=0", fc="white", ec=edge, lw=1.1))
    ax.add_patch(FancyBboxPatch((x, y - 0.45), w, 0.45, boxstyle="square,pad=0", fc=fill, ec=edge, lw=1.1))
    ax.text(x + w / 2, y - 0.225, title, ha="center", va="center", fontsize=9.5, fontweight="bold")
    for i, f in enumerate(fields):
        ax.text(x + 0.08, y - 0.45 - lh * (i + 0.5), f, ha="left", va="center", fontsize=8.6,
                fontweight="bold" if f.startswith("PK") else "normal")
    return (x, y, w, h)


def rel(ax, x1, y1, x2, y2, a, b):
    ax.plot([x1, x2], [y1, y2], color=MUTED, lw=1.0)
    ax.text(x1 + (0.12 if x2 >= x1 else -0.12), y1 + (0.12 if y2 >= y1 else -0.12), a, fontsize=8.5, color=MUTED,
            ha="left" if x2 >= x1 else "right", va="center")
    ax.text(x2 + (-0.12 if x2 >= x1 else 0.12), y2 + (-0.12 if y2 >= y1 else 0.12), b, fontsize=8.5, color=MUTED,
            ha="right" if x2 >= x1 else "left", va="center")


def data_model():
    fig, ax = canvas(7.4, 10, 11.75)
    entity(ax, 0.1, 11.6, 2.9, "Camera  (cameras.json)",
           ["PK id", "name, location", "source: rtsp | usb", "url (mật khẩu ẩn khi gửi)", "enabled, note, createdAt"])
    entity(ax, 3.55, 11.6, 3.0, "Clip  (clips.json + MP4)",
           ["PK id", "FK cameraId, cameraName", "trigger: item | sensor", "startedAt, endedAt, durationMs",
            "review, reviewedBy, reviewedAt", "description, sensorName", "cameraIds, parts", "file, sizeBytes"])
    entity(ax, 7.1, 11.6, 2.8, "ClipItem  (trong Clip)",
           ["PK id (id món chung)", "no (số trong ngày)", "trackId (id người)", "state: held|placed|gone",
            "pickOffsetMs, endOffsetMs", "path, end (0–1)", "pickCameraId, endedIn"], fill=PO, edge=ORANGE)
    entity(ax, 0.1, 7.95, 2.9, "Sensor  (sensors.json)",
           ["PK id", "name, location, type", "feed: sim | external", "FK cameraId (có thể rỗng)",
            "intervalS, threshold", "thresholdLow, enabled", "token (bí mật)"], fill=PG, edge=GREEN)
    entity(ax, 0.1, 4.0, 2.9, "SensorEvent  (.jsonl)",
           ["PK id", "FK sensorId, sensorName", "kind: triggered | cleared", "      | offline | online",
            "value, message, ts"], fill=PG, edge=GREEN)
    entity(ax, 3.55, 6.5, 3.0, "PositionRow  (positions/*.csv)",
           ["time_ms, time", "FK camera_id, camera", "item (id món), person", "x, y (0–1)",
            "box_x1, box_y1, box_x2, box_y2", "source: hands23|box|hand", "state: held|placed|gone"], fill=PO, edge=ORANGE)
    entity(ax, 7.1, 7.95, 2.8, "Identity  (identities.npz)",
           ["PK person id", "ngoại hình theo camera", "  (20 lần nhìn, float16)", "cặp id từng cùng khung",
            "id người / món tiếp theo"])
    entity(ax, 7.1, 4.6, 2.8, "NotifySettings  (notify.json)",
           ["enabled, afterHours", "digestAt, cooldownMinutes", "offlineMinutes, diskMinGb", "recipients[]"])
    entity(ax, 7.1, 2.25, 2.8, "Recipient  (trong notify)",
           ["PK id, chatId", "kinds[], images", "quietFrom, quietTo"])
    entity(ax, 3.55, 2.25, 3.0, "User  (trình duyệt)",
           ["PK id, username", "fullName, role", "locked, createdAt", "mật khẩu: SHA-256 + salt"], fill=PGR, edge=LINE)
    rel(ax, 3.0, 10.9, 3.55, 10.9, "1", "n")
    rel(ax, 6.55, 10.9, 7.1, 10.9, "1", "n")
    rel(ax, 1.5, 9.5, 1.5, 7.95, "0..1", "n")
    rel(ax, 1.5, 5.19, 1.5, 4.0, "1", "n")
    rel(ax, 2.6, 9.5, 3.9, 6.5, "1", "n")
    rel(ax, 8.5, 8.85, 8.5, 7.95, "", "")
    ax.text(8.4, 8.4, "trackId = person id", fontsize=8.5, color=MUTED, style="italic", ha="right")
    rel(ax, 8.5, 2.83, 8.5, 2.25, "1", "n")
    ax.plot([7.1, 6.55], [9.3, 6.0], color=MUTED, lw=1.0, ls=(0, (4, 3)))
    ax.text(6.95, 7.0, "item = id", fontsize=8.5, color=MUTED, style="italic", ha="right")
    save(fig, "h3_7_du_lieu.png")


architecture()
states()
usecases()
sequences()
data_model()
print("ok")
