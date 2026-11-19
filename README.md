# Hand–object tracking — theo dõi đồ vật qua camera

Đồ án tốt nghiệp. Đây là hệ thống camera kiểu đầu ghi (NVR) cho phòng lab. Server tự đọc các camera RTSP cùng lúc. Khi một người cầm một món đồ lên (trên bàn, tủ hay kệ), server theo món đó:

- đánh dấu chỗ nó bị lấy đi;
- vẽ đường đi trong lúc nó được cầm;
- đánh dấu chỗ nó được đặt xuống hoặc bị mang ra khỏi hình;
- cắt một clip cho mỗi hành trình.

Một người và một món giữ nguyên id khi đi từ camera này sang camera khác. Trình duyệt chỉ để xem, và để quản lý camera, clip, cảm biến IoT và tài khoản.

## Bối cảnh

Đề tài bắt đầu bằng việc dựng lại **Shopformer** (CVPR 2025 Workshops), một model phát hiện trộm đồ trong cửa hàng chỉ từ khung xương người, rồi chạy nó trên camera thật. Khi đánh giá, điểm bất thường của model gần như không tách được cửa sổ có trộm với cửa sổ bình thường: AUC khoảng 0,49 trên tập PoseLift, tính theo cửa sổ 12 frame (chi tiết trong `front-end/plan/plan.md` §7.14). Lý do chính là model chỉ nhìn tư thế, không nhìn thấy món đồ, nên không biết món nào đã được cầm lên và đi đâu.

Vì vậy đề tài chuyển sang một câu hỏi cụ thể và kiểm chứng được hơn: **ai đã cầm món nào lên, mang đi đâu, và đặt xuống ở đâu**. Môi trường cũng chuyển từ cửa hàng sang **phòng lab**: đồ nằm ở bất cứ đâu, không có vùng kệ cố định để vẽ trước. Phần Shopformer và mọi cảnh báo đã được gỡ khỏi repo này; lịch sử còn trong repo cũ `Shopformer-reconstruction`.

## Hệ thống làm gì

- **Hành trình của từng món đồ:** chỗ lấy, đường đi trong tay, chỗ đặt xuống (hoặc mang ra khỏi hình), và ai cầm. Hệ thống không gắn thẻ hay cảm biến lên đồ và không cần vẽ vùng trước; chỉ dùng hình ảnh.
- **Qua nhiều camera:**
  - mỗi người có một id dùng chung cho mọi camera;
  - một món mang từ camera này sang camera kia giữ nguyên id, và đường đi được theo tiếp ở camera mới;
  - id được nhớ qua lần khởi động lại server.
- **Clip:**
  - mỗi hành trình một clip, từ 1 s trước lúc lấy đến 2 s sau lúc đặt, có vẽ đường đi;
  - hành trình đi qua nhiều camera được ghép thành **một clip**, cắt sang camera đang thấy món, tên camera in ở góc hình;
  - người xem đánh dấu clip Đúng / Sai trên trang Clips.
- **Dữ liệu để phân tích:** vị trí của món đang cầm ở mỗi frame được ghi ra CSV (`data/positions/<ngày>.csv`).
- **Thông báo Telegram:** chỉ những gì đáng biết. Không gửi từng lần lấy / đặt (quá nhiều, có lần nhầm) mà gửi:
  - món bị mang ra khỏi mọi camera, kèm ảnh, clip và nút Đúng / Sai;
  - có người lấy đồ ngoài giờ;
  - cảm biến kích hoạt;
  - sự cố hệ thống: camera mất hình, ổ đĩa sắp đầy, server bật / dừng;
  - một tin tóm tắt cuối ngày.

  Mỗi người nhận chọn loại tin, có ảnh hay chỉ chữ, và giờ im lặng (xem [Thông báo Telegram](#thông-báo-telegram)).
- **Giao diện web:**
  - lưới camera trực tiếp có vẽ khung người và đường đi;
  - trang Clips;
  - quản lý camera, cảm biến IoT (cửa, chuyển động, cổng từ, cân kệ, nhiệt độ) và tài khoản phân quyền.
- **Phần cứng:** 2 camera cùng lúc trên một GPU laptop (RTX 4050). Hands23 (~150 ms mỗi lần nhìn) là phần dùng hết GPU trước, nên server mặc định chỉ bật tối đa 2 camera (`--max-cameras`).

## Cách hoạt động

```
camera RTSP ──► CameraWorker (mỗi camera một cái: hiển thị ≤ 25 fps, phân tích ≤ 15 fps)
                 │
                 ├─► GPU: YOLOv8-pose cho mọi camera trong một batch, ByteTrack riêng từng camera
                 │
                 ├─► theo đồ vật (CPU + GPU, không chặn vòng camera):
                 │     Hands23: tay nào đang cầm vật, vật ở đâu        → lấy / đặt
                 │     YOLOE + VitTrack: khung của chính món đồ          → đường đi
                 │     nền kép: món mới nằm yên                         → đặt (dự phòng)
                 │     OSNet-AIN + Registry chung: ai là ai qua camera   → id người, id món
                 │
                 ├─► trình duyệt: ảnh JPEG + người + món
                 └─► clip MP4 cho mỗi hành trình (ghép nhiều camera), CSV vị trí
```

**Một món từ lúc lấy đến lúc đặt:**

1. **Lấy:** Hands23 thấy bàn tay của một người đang cầm một vật. Chỗ vật được thấy lần đầu là chỗ lấy.
2. **Theo:** điểm trên đường đi được lấy theo thứ tự ưu tiên:
   - tâm khung vật mà Hands23 thấy (khoảng 4 lần/s);
   - khung VitTrack giữa các lần đó; VitTrack được khởi động lại trên khung của Hands23 mỗi lần, nên không trượt sang kệ hay bàn phía sau;
   - khung YOLOE khi cả hai đều mất;
   - đầu bàn tay đang cầm, khi vật bị che.
3. **Đặt:** Hands23 **thấy bàn tay trống**. Nếu không thấy tay, hệ thống không kết luận gì; lúc đó lần đặt được bắt bằng khung vật nằm yên (nền kép) hoặc bàn tay đứng yên ở một chỗ đã đổi khác.
4. **Mang ra khỏi hình:** đường đi được cắt về **chỗ thấy chính vật lần cuối**. Nếu người mang món quay lại trong 60 s, đường cũ được nối tiếp.

**Qua nhiều camera** (`tracking/identity.py`):

- **Nhận lại người:** người mới được so ngoại hình (OSNet-AIN) với người ở từng camera. Kèm thêm vài bằng chứng:
  - track mới bắt đầu ngay chỗ một người vừa mất;
  - người đang hiện ở camera kia (các camera chồng nhau);
  - hai camera cùng thấy một lần lấy, hoặc cùng thấy một món trong tay, kèm màu của món.
- **Không gộp nhầm:** hai id từng cùng có mặt trong một khung hình thì không bao giờ bị gộp.
- **Theo món qua camera:** món đang cầm được theo ở mọi camera thấy người cầm; đặt xuống ở một camera thì kết thúc ở mọi camera.

Chi tiết, các luật và tham số: [`back-end/tracking/README.md`](back-end/tracking/README.md).

## Các model

| Model | Việc | Tham khảo |
|---|---|---|
| YOLOv8n-pose + ByteTrack | Người, 17 khớp xương (COCO), id theo dõi trong một camera | [1] [2] [3] |
| Hands23 (Faster R-CNN, detectron2) | Tay nào đang cầm vật, khung của vật trong tay: lúc lấy, lúc đặt | [4] [5] |
| YOLOE-11s-seg (prompt-free) | Khung + mặt nạ món đồ quanh bàn tay khi Hands23 chưa thấy | [6] |
| VitTrack | Theo khung món đồ từng frame (CPU) | [7] |
| OSNet-AIN x0.25 (ReID) | Ngoại hình người, để nhận lại một người ở camera khác | [8] [9] |
| Nền kép (không học máy) | Món đồ vừa đặt xuống và nằm yên | [10] |

Hai model khác từng được dùng và **đã gỡ ngày 2026-11-19**:
- **VideoMAE-SSv2** [11] [12], xem video quanh bàn tay để báo lúc nhặt và lúc đặt;
- **SAM 2.1** [13], làm khít khung của vật.

Lý do gỡ: trên video lab có mốc ghi tay, Hands23 một mình bắt đủ y như khi có cả hai, mà VideoMAE lại là nguồn chính của lần lấy đoán nhầm ở camera đặt sát bàn.

## Kết quả đo hiện có

**Video lab** (Camera 3, 3 phút, một người; mốc ghi tay 6 lần lấy, 6 lần đặt; đoạn 95–170 s, bộ hiện tại đo lại tới 178 s; thời gian chạy đo khi server khác đang dùng chung GPU, chỉ để so sánh tương đối):

| Cấu hình | Lấy | Đặt | Sự kiện thừa | Thời gian chạy offline |
|---|---|---|---|---|
| Có VideoMAE + SAM (trước khi gỡ) | 6/6 | 6/6 | 1 món suy ra | 23 phút |
| **Bộ model hiện tại** | **6/6** | **6/6** | **0** | **~3 phút** |
| Chỉ VideoMAE (đo trước đó) | 5/6 | 5/6 | 0 | |

- **Bỏ từng luật dự phòng** (tay đứng yên, khung nằm yên, bỏ khung bám nhầm, nối lại id người): kết quả vẫn 6/6, 6/6. Video này không có cảnh nào cần đến các luật đó (vật bị che, VitTrack trượt, đổi id giữa chừng), nên con số này **chưa** cho biết luật nào thừa.
- **ReID** (OSNet-AIN, khoảng cách 1 − cosine giữa trung bình các lần nhìn): cùng một người 0,01–0,12, hai người khác nhau 0,20–0,54. Camera chỉ thấy nửa thân người làm khoảng cách này kém tin cậy hơn nhiều.

**Chưa có:** số đo trên bản quay **2 camera** có ghi tay đáp án. Các ngưỡng nhận người và món qua camera mới chỉnh theo quan sát trực tiếp. `tools/score.py` đã sẵn để chấm khi có dữ liệu (xem [Công cụ](#công-cụ)).

## Cấu trúc

| Đường dẫn | Nội dung |
|---|---|
| `back-end/server.py` | Server (Python, WebSocket): đọc camera, chạy model, gửi hình, lưu clip |
| `back-end/nvr/` | Hệ thống camera: `cameras.py` (đọc camera, cắt và ghép clip), `store.py` (lưu `data/`), `sensors.py` (cảm biến IoT), `positions.py` (CSV vị trí món), `notify.py` (thông báo Telegram) |
| `back-end/pose/` | `engine.py` (YOLOv8-pose trên GPU, batch cho mọi camera), `skeleton.py` (hình học thân người) |
| `back-end/tracking/` | Theo đồ vật: `item_tracker.py` (ai lấy món nào), `follow.py` (đường đi, đặt xuống), `hand_model.py` (Hands23), `item_models.py` (YOLOE, VitTrack), `identity.py` (id người và món qua camera), `reid_model.py` (OSNet-AIN), `following.py` (nối vào server) |
| `back-end/tools/` | Công cụ chạy tay (xem dưới) |
| `back-end/model/` | Trọng số; chỉ `yolov8n-pose.pt` có trong repo, các file khác tự tải khi chạy lần đầu |
| `front-end/` | Giao diện web (React 19, TypeScript, Vite, Tailwind CSS) |

Tài liệu chi tiết:
- [`back-end/tracking/README.md`](back-end/tracking/README.md): model, luật, tham số, số đo, cột CSV;
- [`front-end/CLAUDE.md`](front-end/CLAUDE.md): kiến trúc, giao thức WebSocket;
- `front-end/plan/plan.md`: thiết kế ban đầu; các phần về Shopformer và cảnh báo là lịch sử.

## Cài đặt và chạy

Cần Python 3.12, Node.js 22, pnpm và GPU NVIDIA.

**1. Server**

```powershell
cd back-end
py -3.12 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python.exe server.py
```

- **Hands23** cần thêm detectron2 (build từ source) và file weights trong `back-end/third_party/`; cách cài trong [`back-end/tracking/README.md`](back-end/tracking/README.md). Thiếu Hands23 thì server vẫn chạy nhưng không báo được lần lấy nào, chỉ còn pose.
- **Trọng số YOLOE, VitTrack, OSNet-AIN** tự tải lần đầu. Với máy không có mạng, tải trước bằng `python -m tracking.item_models --fetch` (chạy trong `back-end/`).
- Đợi dòng `listening ws://127.0.0.1:8765` là server đã sẵn sàng.

Các cờ hay dùng:

| Cờ | Tác dụng |
|---|---|
| `--debug-identity` | In mọi quyết định id người / món qua camera, kèm khoảng cách và lý do không gộp |
| `--debug-timing` | Mỗi 5 s: fps và số ms của từng bước, cho từng camera |
| `--no-cross-camera` | Id riêng từng camera: không ReID, không ghép clip |
| `--no-log-positions` | Không ghi CSV vị trí món |
| `--item-path-keep 3`, `--item-keep 120` | Số giây đường đi / chấm của món đã xong còn hiện trên hình |
| `--reid-model x1_0` | Model ReID lớn hơn (mặc định `x0_25`) |
| `--pose-trt` | Pose chạy bằng TensorRT (build trước bằng `tools/export_trt.py`) |
| `--max-cameras 2`, `--camera-fps 15`, `--display-fps 25` | Số camera chạy cùng lúc, số frame phân tích mỗi giây, số frame hiển thị trên Monitor mỗi giây (tới mức camera gửi; clip vẫn 15) |

**2. Thông báo Telegram (tuỳ chọn)**

Xem [Thông báo Telegram](#thông-báo-telegram).

**3. Web**

```powershell
cd front-end
copy .env.example .env
pnpm install
pnpm dev
```

Mở http://localhost:5173, đăng nhập lần đầu bằng `admin` / `admin123`, rồi đổi mật khẩu.

## Thông báo Telegram

1. Trong Telegram, nhắn cho **@BotFather**: `/newbot`, đặt tên, rồi chép token nó đưa.
2. Chép `back-end/.env.example` thành `back-end/.env` và điền `TELEGRAM_BOT_TOKEN=<token>`. File `.env` không bao giờ được commit.
3. Khởi động lại `server.py`. Log in `[notify] Telegram bot @<tên>`.
4. Từng người (hoặc một nhóm có thêm bot) gửi `/start` cho bot. Bot trả lời chat id, và chat đó hiện ở trang **Notifications** (chỉ admin thấy) để thêm vào danh sách.
5. Trên trang Notifications, cho mỗi người nhận chọn:
   - loại tin muốn nhận;
   - có ảnh / clip hay chỉ chữ;
   - giờ im lặng (tin vẫn đến nhưng không kêu).
6. Đặt giờ "ngoài giờ", giờ gửi tin tóm tắt, rồi bấm **Send a test** để thử.

| Loại tin | Khi nào | Nội dung |
|---|---|---|
| Món bị mang ra ngoài | Hành trình kết thúc `gone`: người cầm không hiện ở camera nào trong 60 s | Món, người, lấy ở đâu lúc nào, ra khỏi hình ở đâu; clip (≤ 45 MB) hoặc ảnh; nút **Đúng / Sai** đánh giá clip ngay trong Telegram |
| Lấy đồ ngoài giờ | Có lần lấy trong khung giờ đặt (ví dụ 22:00–06:00), hoặc vào cuối tuần | Camera, giờ, món, người; ảnh có vẽ đường đi |
| Cảm biến kích hoạt | Cửa, chuyển động, cổng từ, cân kệ, nhiệt độ vượt ngưỡng | Tên, giá trị; ảnh của camera gắn với cảm biến |
| Hệ thống | Camera mất hình quá N phút (rồi có lại), ổ đĩa còn dưới N GB, server bật / dừng | Camera nào, từ lúc nào, vì sao |
| Tóm tắt cuối ngày | Một lần mỗi ngày, vào giờ đặt | Số lần lấy / đặt theo camera, số clip (chưa đánh giá), món bị mang ra ngoài, món không về chỗ cũ, lấy đồ ngoài giờ |

- **Chống spam:** cùng một loại tin cho cùng một camera / cảm biến chỉ gửi tối đa một lần trong mỗi khoảng chờ (mặc định 5 phút). Các lần bị giữ lại được đếm và ghi vào tin kế tiếp.
- **Bảo mật:** chỉ những chat nằm trong danh sách mới bấm được nút Đúng / Sai.
- **Quyền riêng tư:** ảnh và clip người thật được gửi lên máy chủ Telegram. Người nhận nào không nên nhận hình thì chọn "Text only".
- **Zalo chưa hỗ trợ:** muốn gửi tự động phải dùng Zalo Official Account (cần đăng ký, người nhận phải quan tâm OA, chỉ gửi được trong khoảng 7 ngày sau lần họ tương tác, ngoài khoảng đó phải dùng ZNS có phí).

## Công cụ

Chạy trong `back-end/`, bằng `.venv\Scripts\python.exe tools\<tên>.py`:

| Công cụ | Việc |
|---|---|
| `record_camera.py "Camera 3" "Lab" --seconds 180` | Ghi hình thô của một hay nhiều camera cùng lúc, chung một đồng hồ (mỗi file kèm `.json` ghi giờ frame đầu) |
| `run_video.py VIDEO --start 95 --end 178` | Chạy offline trên một video, cho cùng kết quả mỗi lần; xuất video có vẽ và `events.jsonl` |
| `run_cameras.py A.mp4 B.mp4 --debug-identity` | Chạy offline nhiều bản ghi qua đúng code của server (id qua camera, clip ghép); xuất `events.csv` |
| `score.py events.csv truth.csv` | So với đáp án ghi tay (`time_s,camera,type,item,person`): độ chính xác lấy / đặt theo camera, và mỗi món / mỗi người giữ được một id hay bị tách, bị gộp |
| `export_trt.py` | Build engine TensorRT cho pose rồi đo tốc độ (tắt server trước) |
| `selftest.py` | 20 tình huống tổng hợp, không cần GPU |

## Hạn chế

- **Dữ liệu đánh giá còn ít:** mới có một video lab một người; chưa có bản quay 2 camera có đáp án. Các ngưỡng nhận người và món qua camera là ước lượng.
- **Camera chỉ thấy một phần người** (đặt sát bàn): ReID kém, nên việc ghép người qua camera phải dựa vào bằng chứng lấy đồ và cầm đồ. Đặt camera cao, nhìn xuống, thấy cả người và tay thì cho kết quả tốt hơn nhiều.
- **Lấy hoặc đặt khi tay bị thân người che hoàn toàn:** không model nào thấy. Lần đặt có thể được bắt bằng luật nền kép; lần lấy thì bị sót.
- **VitTrack** vẫn có thể trượt khi Hands23 không thấy vật trong thời gian dài.
- **Tốc độ:** 2 camera trên RTX 4050 laptop đạt khoảng 5–12 fps; VRAM gần đầy.

## Bảo mật và dữ liệu cá nhân

- Server chưa có đăng nhập nên chỉ nghe trên `127.0.0.1`. Không mở ra mạng LAN trước khi thêm đăng nhập ở server.
- `back-end/data/` chứa mật khẩu camera (`cameras.json`, dạng rõ), clip quay người thật, ngoại hình người (`identities.npz`), chuyển động (`positions/`) và danh sách người nhận thông báo (`notify.json`). Token bot Telegram nằm trong `back-end/.env`. Thư mục này **không bao giờ được commit**. Clip cũ tự xoá sau `--keep-days` ngày (mặc định 30), trừ clip đã đánh dấu Đúng.

## Tài liệu tham khảo

1. G. Jocher, A. Chaurasia, J. Qiu. *Ultralytics YOLOv8*, 2023. [github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics).
2. Y. Zhang và cộng sự. *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*. ECCV 2022. [arXiv:2110.06864](https://arxiv.org/abs/2110.06864).
3. T.-Y. Lin và cộng sự. *Microsoft COCO: Common Objects in Context*. ECCV 2014. [arXiv:1405.0312](https://arxiv.org/abs/1405.0312).
4. T. Cheng, D. Shan, A. Hassen, R. Higgins, D. Fouhey. *Towards A Richer 2D Understanding of Hands at Scale* (Hands23). NeurIPS 2023. [Bài báo](https://proceedings.neurips.cc/paper_files/paper/2023/hash/612a7948f3294a02a63d970566ca8536-Abstract.html), [trang dự án](https://fouheylab.eecs.umich.edu/~dandans/projects/hands23/), [mã nguồn](https://github.com/EvaCheng-cty/hands23_detector).
5. Y. Wu, A. Kirillov, F. Massa, W.-Y. Lo, R. Girshick. *Detectron2*, 2019. [github.com/facebookresearch/detectron2](https://github.com/facebookresearch/detectron2).
6. A. Wang, L. Liu, H. Chen, Z. Lin, J. Han, G. Ding. *YOLOE: Real-Time Seeing Anything*. ICCV 2025. [arXiv:2503.07465](https://arxiv.org/abs/2503.07465), [mã nguồn](https://github.com/THU-MIG/yoloe).
7. OpenCV Zoo. *VitTrack* (object tracking), 2023. [opencv_zoo/models/object_tracking_vittrack](https://github.com/opencv/opencv_zoo/tree/main/models/object_tracking_vittrack).
8. K. Zhou, Y. Yang, A. Cavallaro, T. Xiang. *Omni-Scale Feature Learning for Person Re-Identification*. ICCV 2019. [arXiv:1905.00953](https://arxiv.org/abs/1905.00953).
9. K. Zhou, Y. Yang, A. Cavallaro, T. Xiang. *Learning Generalisable Omni-Scale Representations for Person Re-Identification* (OSNet-AIN). TPAMI 2021. [arXiv:1910.06827](https://arxiv.org/abs/1910.06827). Mã và trọng số: [torchreid](https://github.com/KaiyangZhou/deep-person-reid) (MIT); bản đã dùng tải từ [LibreYOLO/LibreReID-osnet](https://huggingface.co/LibreYOLO/LibreReID-osnet), có kiểm SHA-256.
10. F. Porikli, Y. Ivanov, T. Haga. *Robust Abandoned Object Detection Using Dual Foregrounds*. EURASIP Journal on Advances in Signal Processing, 2008, Article ID 197875. [doi:10.1155/2008/197875](https://doi.org/10.1155/2008/197875).

Đã dùng trước đây, nay đã gỡ khỏi code:

11. Z. Tong, Y. Song, J. Wang, L. Wang. *VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training*. NeurIPS 2022. [arXiv:2203.12602](https://arxiv.org/abs/2203.12602). Trọng số: [MCG-NJU/videomae-base-finetuned-ssv2](https://huggingface.co/MCG-NJU/videomae-base-finetuned-ssv2).
12. R. Goyal và cộng sự. *The "something something" video database for learning and evaluating visual common sense*. ICCV 2017. [arXiv:1706.04261](https://arxiv.org/abs/1706.04261).
13. N. Ravi và cộng sự. *SAM 2: Segment Anything in Images and Videos*. 2024. [arXiv:2408.00714](https://arxiv.org/abs/2408.00714).
14. N. Rashvand, G. Alinezhad Noghre, A. Danesh Pazho, B. Rahimi Ardabili, H. Tabkhi. *Shopformer: Transformer-Based Framework for Detecting Shoplifting via Human Pose*. CVPR 2025 Workshops. [arXiv:2504.19970](https://arxiv.org/abs/2504.19970), [mã nguồn](https://github.com/TeCSAR-UNCC/Shopformer); đánh giá trên tập PoseLift. Đây là bối cảnh ban đầu của đề tài.

Trọng số và mã của các model trên thuộc giấy phép riêng của từng tác giả. Repo này không kèm trọng số, trừ `yolov8n-pose.pt`.
