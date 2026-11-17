# Hand–object tracking — theo dõi đồ vật qua camera

Đồ án tốt nghiệp. Hệ thống camera kiểu đầu ghi (NVR) cho phòng lab: server tự đọc nhiều camera RTSP cùng lúc. Khi một người cầm một món đồ lên (trên bàn, tủ, kệ), server theo món đó: vẽ đường đi trong lúc nó được cầm, đánh dấu chỗ nó bị lấy đi và chỗ nó được đặt xuống, rồi cắt một clip cho mỗi hành trình. Trình duyệt chỉ để xem, quản lý camera, clip, cảm biến IoT và tài khoản.

## Bối cảnh

Đề tài bắt đầu bằng việc dựng lại **Shopformer** (CVPR 2025 Workshops), model phát hiện hành vi trộm đồ trong cửa hàng chỉ từ khung xương người, rồi chạy nó trên camera thật. Khi đánh giá, điểm bất thường của model gần như không tách được cửa sổ có trộm với cửa sổ bình thường (AUC khoảng 0,49 trên tập PoseLift, theo cửa sổ 12 frame; chi tiết trong `front-end/plan/plan.md` §7.14). Lý do chính: model chỉ nhìn tư thế, không nhìn thấy món đồ, nên không biết món nào đã được cầm lên và đi đâu.

Vì vậy đề tài đổi sang một câu hỏi cụ thể và kiểm chứng được hơn: **ai đã cầm món nào lên, mang đi đâu, và đặt xuống ở đâu**. Môi trường đích cũng đổi từ cửa hàng sang **phòng lab**: đồ nằm ở bất cứ đâu, trên bàn, tủ hay kệ, không có vùng kệ cố định để vẽ trước. Phần Shopformer và mọi cảnh báo đã được gỡ khỏi repo này (lịch sử còn trong repo cũ `Shopformer-reconstruction`).

## Mục đích

- Tự động ghi lại **hành trình của từng món đồ** qua camera sẵn có: chỗ bị lấy đi, đường đi trong tay, chỗ được đặt xuống, người cầm.
- Lưu **clip cho mỗi hành trình** (từ trước lúc lấy đến sau lúc đặt, có vẽ đường đi), để xem lại khi cần tìm một món đồ hoặc kiểm tra ai đã dùng nó.
- Không gắn thẻ hay cảm biến lên đồ vật, không phải vẽ vùng trước: chỉ dùng hình ảnh và các model nhận diện hành động tay, tay cầm vật.
- Chạy **2 camera** cùng lúc trên một GPU laptop (RTX 4050): Hands23 (~150 ms mỗi lần nhìn) là phần hết GPU trước, nên server mặc định chỉ bật tối đa 2 camera (`--max-cameras`). Kèm giao diện web để theo dõi trực tiếp, xem clip và quản lý camera, cảm biến, tài khoản.

## Các model

| Model | Việc | Tham khảo |
|---|---|---|
| YOLOv8n-pose + ByteTrack | Người, 17 khớp xương (COCO), id theo dõi | [1] [2] [3] |
| VideoMAE-Base fine-tune trên Something-Something v2 | Lúc bàn tay nhặt và lúc đặt một vật (2 s video quanh từng bàn tay) | [4] [5] |
| Hands23 (Faster R-CNN, detectron2) | Tay nào đang cầm vật, khung của vật trong tay | [6] [7] |
| YOLOE-11s-seg (prompt-free) | Khung + mặt nạ món đồ quanh bàn tay khi Hands23 chưa thấy | [8] |
| SAM 2.1 tiny | Làm khít khung món đồ, lúc tìm thấy và lúc đặt xuống | [9] |
| VitTrack | Theo khung món đồ từng frame (CPU) | [10] |
| Nền kép (không học máy) | Món đồ vừa đặt xuống và nằm yên | [11] |

Chi tiết và số đo: `back-end/tracking/README.md`.

## Cấu trúc

| Thư mục | Nội dung |
|---|---|
| `back-end/` | Server (Python, WebSocket, GPU). `server.py` là file chạy; `nvr/` hệ thống camera (`cameras.py` đọc camera và cắt clip, `store.py` lưu `data/`, `sensors.py` cảm biến IoT); `pose/` người và khung xương (`engine.py` YOLOv8-pose trên GPU, `skeleton.py`); `tracking/` theo đồ vật (`item_tracker.py`, các model, `following.py` nối vào server); `tools/` công cụ chạy tay (`record_camera.py`, `run_video.py`, `selftest.py`); `model/` chứa `yolov8n-pose.pt` (các trọng số khác tự tải, không commit). |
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

## Tài liệu tham khảo

1. G. Jocher, A. Chaurasia, J. Qiu. *Ultralytics YOLOv8*, 2023. Mã nguồn và trọng số: [github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics).
2. Y. Zhang và cộng sự. *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*. ECCV 2022. [arXiv:2110.06864](https://arxiv.org/abs/2110.06864).
3. T.-Y. Lin và cộng sự. *Microsoft COCO: Common Objects in Context*. ECCV 2014. [arXiv:1405.0312](https://arxiv.org/abs/1405.0312).
4. Z. Tong, Y. Song, J. Wang, L. Wang. *VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training*. NeurIPS 2022. [arXiv:2203.12602](https://arxiv.org/abs/2203.12602). Trọng số đã dùng: [MCG-NJU/videomae-base-finetuned-ssv2](https://huggingface.co/MCG-NJU/videomae-base-finetuned-ssv2).
5. R. Goyal và cộng sự. *The "something something" video database for learning and evaluating visual common sense*. ICCV 2017. [arXiv:1706.04261](https://arxiv.org/abs/1706.04261).
6. T. Cheng, D. Shan, A. Hassen, R. Higgins, D. Fouhey. *Towards A Richer 2D Understanding of Hands at Scale* (Hands23). NeurIPS 2023. [Bài báo](https://proceedings.neurips.cc/paper_files/paper/2023/hash/612a7948f3294a02a63d970566ca8536-Abstract.html), [trang dự án](https://fouheylab.eecs.umich.edu/~dandans/projects/hands23/), [mã nguồn](https://github.com/EvaCheng-cty/hands23_detector).
7. Y. Wu, A. Kirillov, F. Massa, W.-Y. Lo, R. Girshick. *Detectron2*, 2019. [github.com/facebookresearch/detectron2](https://github.com/facebookresearch/detectron2).
8. A. Wang, L. Liu, H. Chen, Z. Lin, J. Han, G. Ding. *YOLOE: Real-Time Seeing Anything*. ICCV 2025. [arXiv:2503.07465](https://arxiv.org/abs/2503.07465), [mã nguồn](https://github.com/THU-MIG/yoloe).
9. N. Ravi và cộng sự. *SAM 2: Segment Anything in Images and Videos*. 2024. [arXiv:2408.00714](https://arxiv.org/abs/2408.00714), [mã nguồn](https://github.com/facebookresearch/sam2).
10. OpenCV Zoo. *VitTrack* (object tracking), 2023. [opencv_zoo/models/object_tracking_vittrack](https://github.com/opencv/opencv_zoo/tree/main/models/object_tracking_vittrack).
11. F. Porikli, Y. Ivanov, T. Haga. *Robust Abandoned Object Detection Using Dual Foregrounds*. EURASIP Journal on Advances in Signal Processing, 2008, Article ID 197875. [doi:10.1155/2008/197875](https://doi.org/10.1155/2008/197875).

Bối cảnh ban đầu của đề tài (không còn dùng trong code): N. Rashvand, G. Alinezhad Noghre, A. Danesh Pazho, B. Rahimi Ardabili, H. Tabkhi. *Shopformer: Transformer-Based Framework for Detecting Shoplifting via Human Pose*. CVPR 2025 Workshops. [arXiv:2504.19970](https://arxiv.org/abs/2504.19970), [mã nguồn](https://github.com/TeCSAR-UNCC/Shopformer); đánh giá trên tập dữ liệu PoseLift. Trọng số và mã các model trên thuộc giấy phép riêng của từng tác giả; repo này không kèm trọng số trừ `yolov8n-pose.pt`.
