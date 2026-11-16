# Hand–object tracking — theo dõi đồ vật qua camera

Đồ án tốt nghiệp. Hệ thống camera kiểu đầu ghi (NVR) cho phòng lab: server tự đọc nhiều camera RTSP cùng lúc. Khi một người cầm một món đồ lên (trên bàn, tủ, kệ), server theo món đó: vẽ đường đi trong lúc nó được cầm, đánh dấu chỗ nó bị lấy đi và chỗ nó được đặt xuống, rồi cắt một clip cho mỗi hành trình. Trình duyệt chỉ để xem, quản lý camera, clip, cảm biến IoT và tài khoản.

## Các model

| Model | Việc |
|---|---|
| YOLOv8n-pose + ByteTrack | Người, 17 khớp xương, id theo dõi |
| VideoMAE-Base fine-tune trên Something-Something v2 | Lúc bàn tay nhặt và lúc đặt một vật (2 s video quanh từng bàn tay) |
| Hands23 (Faster R-CNN, detectron2) | Tay nào đang cầm vật, khung của vật trong tay |
| YOLOE-11s-seg, SAM 2.1 tiny, VitTrack | Khung món hàng khi Hands23 chưa thấy, theo khung từng frame |

Chi tiết và số đo: `back-end/tracking/README.md`.

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `back-end/` | Server (Python, WebSocket, GPU): `server.py`, `engine.py` (pose), `following.py`, `cameras.py`, `store.py`, `sensors.py`, `skeleton.py`; `tracking/` là phần theo đồ vật; `model/` chứa `yolov8n-pose.pt` (các trọng số khác tự tải, không commit). |
| `front-end/` | Giao diện web (React 19, TypeScript, Vite, Tailwind CSS). |

Tài liệu chi tiết: `front-end/CLAUDE.md` (kiến trúc, giao thức) và `front-end/plan/plan.md` (thiết kế, số đo; các phần về Shopformer và cảnh báo là lịch sử).

## Chạy

Cần Python 3.12, Node.js 22 và pnpm; GPU NVIDIA.

**1. Server**

```powershell
cd back-end
py -3.12 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python.exe server.py
```

Hands23 cần thêm detectron2 (build từ source) và file weights trong `back-end/third_party/`: xem `back-end/tracking/README.md`. Thiếu thì server vẫn chạy, chỉ dùng VideoMAE.

Đợi dòng `listening ws://127.0.0.1:8765`. Camera, clip và cảm biến được lưu trong `back-end/data/` (không có trong repo).

**2. Web**

```powershell
cd front-end
copy .env.example .env
pnpm install
pnpm dev
```

Mở http://localhost:5173, đăng nhập lần đầu bằng `admin` / `admin123` rồi đổi mật khẩu.

## Lưu ý bảo mật

Server chưa có đăng nhập nên chỉ nghe trên `127.0.0.1`. Không mở ra mạng LAN trước khi thêm đăng nhập ở server.
