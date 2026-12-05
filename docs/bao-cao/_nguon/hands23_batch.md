# Tối ưu mô hình tay Hands23 khi chạy 2 camera (05/12/2026)

Ghi chú số liệu để viết báo cáo. Số gốc: `hands23_batch.json` (đo sạch) và
`hands23_batch_server_on.json` (đo khi server live còn chạy). Công cụ đo: `back-end/tools/hands_bench.py`.

## 1. Vấn đề

Log chạy thật cũ (`back-end/data/timing1cam.jsonl`, `timing2cam.jsonl`), so 1 camera với 2 camera:

| Chỉ số (p50) | 1 camera | 2 camera |
|---|---|---|
| Hands23: thời gian một lượt nhìn | 166 ms | 276–282 ms |
| Hands23: tuổi khung hình khi có kết quả | 218 ms | 396–408 ms |
| Pose (`engine_ms`) | 36 ms | 58–65 ms |
| Khung hình được phân tích / giây / camera | 13,7 | 10,3–11,2 |
| GPU sử dụng | 38 % | 40 % |

GPU chỉ dùng khoảng 40 % mà thời gian vẫn tăng, nên chỗ nghẽn là hàng đợi chứ không phải sức tính của GPU.
Với cách cũ, mỗi camera có một luồng Hands23 riêng, và hai luồng tranh nhau một khoá. Việc thu nhỏ ảnh
1080p xuống cạnh ngắn 480 px (PIL bilinear của detectron2, khoảng 24 ms trên CPU) lại nằm trong khoá,
nên GPU phải chờ CPU.

## 2. Thay đổi (`back-end/tracking/hand_model.py`)

- Chỉ còn một luồng chạy Hands23 cho mọi camera (`_Batcher`), thay cho một luồng mỗi camera.
- Thu nhỏ ảnh ngay khi camera gửi khung hình, trong một thread pool riêng, ngoài khoá. Việc này chạy song
  song với lượt nhìn đang chạy trên GPU.
- Có thể gộp nhiều camera vào một batch (`MAX_BATCH > 1`): backbone X101-FPN và RPN chạy chung một batch,
  còn ROI head của Hands23 chạy riêng từng ảnh, vì code gốc chỉ nhận một ảnh (`pred_instances[0]`).
  Mặc định tắt (`MAX_BATCH = 1`), xem mục 4.
- Các tham số chỉnh được bằng `--set` (server.py / run_cameras.py):

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `hand_model.LOOKS_PER_S` | 4,0 | số lượt nhìn tối đa mỗi giây cho mỗi camera |
| `hand_model.MIN_SIZE` | 480 | cạnh ngắn của ảnh đưa vào mô hình (px) |
| `hand_model.MAX_BATCH` | 1 | số khung hình tối đa mỗi lượt nhìn |
| `hand_model.BATCH_WAIT_MS` | 0 | thời gian chờ gom batch (ms) |
| `hand_model.FAST_RESIZE` | False | thu nhỏ ảnh bằng OpenCV INTER_AREA thay cho PIL |

Chạy offline (`--sync-models`, run_video, ssrc_experiments) vẫn đi đúng đường cũ: một ảnh mỗi lần, resize
bằng PIL. Vì vậy số liệu trong bài SSRC và các chương trước không đổi.

## 3. Thiết lập đo

- **Máy:** RTX 4050 Laptop 6 GB; AMD (16 luồng); Windows 11; Python 3.12; torch 2.6.0+cu124; OpenCV 5.0.
- **Mô hình:** Hands23 Faster R-CNN X101-32x8d FPN (detectron2), FP16, cạnh ngắn 480, tối đa 4 lượt/giây/camera.
- **Dữ liệu:** 2 video quay cùng lúc từ Camera 1 và Camera 2, 1920×1080, 15 fps
  (`22d050b924bf_20261121_224316.mp4`, `652a75df50f5_20261121_224316.mp4`).
- **Phát lại:** mỗi video có một luồng, phát theo thời gian thật. Mỗi camera gửi 10 khung hình/giây.
  Camera 2 nhanh hơn 8 % để pha hai camera trượt qua mọi vị trí, như ngoài thực tế (10,3 và 11,2 fps).
- **Thời lượng:** mỗi chế độ 120 s, bỏ 5 s đầu.
- **Chỉ đo Hands23:** không chạy pose, YOLOE, ReID.
- **GPU:** đo sạch khi server đã tắt; GPU rảnh (0 %), chỉ có VS Code hiển thị trong danh sách tiến trình.
- **Ba chế độ:**
  - *legacy*: cách cũ, mỗi camera một luồng, resize trong khoá.
  - *serial*: cách mới, mặc định.
  - *batch*: cách mới với `MAX_BATCH = 4`.

## 4. Kết quả

### 4.1 Kết quả nhận dạng không đổi

Chạy 40 cặp khung hình (80 lượt nhìn) theo cách cũ (từng ảnh) và cách mới (cả cặp trong một batch):

- Số tay giống nhau ở 80/80 lượt nhìn.
- Bên tay, trạng thái chạm và trạng thái cầm giống nhau ở 80/80 lượt nhìn.
- IoU khung tay: nhỏ nhất 0,9994, trung bình 0,9998.

Thu nhỏ ảnh bằng OpenCV (`FAST_RESIZE`) nhanh hơn (khoảng 8 ms so với 24 ms), nhưng làm đổi kết quả ở
4/80 lượt nhìn (IoU trung bình 0,981). Vì vậy tùy chọn này để tắt.

### 4.2 Hai camera, chỉ Hands23 trên GPU (đo sạch)

"Gửi → kết quả" là thời gian từ lúc camera gửi khung hình đến lúc có kết quả.

| Chế độ | Lượt/giây (Cam1 / Cam2) | Gửi → kết quả p50 (ms) | Gửi → kết quả p95 (ms) | Trung bình (ms) | GPU bận | Thời gian mô hình / lượt p50 |
|---|---|---|---|---|---|---|
| legacy | 3,34 / 3,61 | 89,5 / 86,8 | 155,0 / 153,6 | 98,9 / 97,4 | 45,8 % | 62,1 ms |
| serial (mặc định) | 3,34 / 3,61 | 87,8 / 82,5 | 140,8 / 130,1 | 93,9 / 90,4 | 45,3 % | 61,6 ms |
| batch (`MAX_BATCH` 4) | 3,37 / 3,61 | 89,7 / 84,1 | 140,9 / 139,8 | 96,5 / 93,2 | 45,8 % | 62,8 ms |

### 4.3 Hai camera, server live cùng chạy trên GPU (GPU bị tranh chấp)

Đo trong 45 s mỗi chế độ, trước khi tắt server. Số này phản ánh tình huống thật, nhưng phụ thuộc tải của server
lúc đo.

| Chế độ | Gửi → kết quả p50 (ms) | Gửi → kết quả p95 (ms) | Trung bình (ms) |
|---|---|---|---|
| legacy | 157,3 / 148,3 | 470,9 / 371,1 | 194,4 / 186,5 |
| serial | 139,5 / 132,1 | 222,5 / 216,3 | 149,8 / 143,2 |
| batch | 143,3 / 137,5 | 236,2 / 232,0 | 155,4 / 149,3 |

### 4.4 Batch hai ảnh so với hai lần một ảnh (cùng cặp khung hình, đo sạch)

| Cách chạy | p50 (ms) | Trung bình (ms) |
|---|---|---|
| Hai lần một ảnh | 160,5 | 165,5 |
| Một batch hai ảnh | 150,5 | 154,7 |

Batch chỉ nhanh hơn khoảng 6 %.

## 5. Nhận xét

1. **Kết quả nhận dạng giữ nguyên** (80/80), và số lượt nhìn mỗi giây không đổi. Thay đổi chỉ tác động lên
   độ trễ.
2. **Đuôi độ trễ (p95) giảm.**
   - Khi chỉ có Hands23: giảm 9–15 % (154 → 130–141 ms).
   - Khi có tải của server: giảm 42–53 % (371–471 → 216–222 ms).

   Lợi ích lớn hơn khi GPU càng bận, vì cách cũ để GPU chờ CPU resize trong khoá, và hai luồng camera tranh
   nhau khoá đó.
3. **Gộp batch không đáng làm trên RTX 4050 Laptop.** Thời gian GPU gần như tỉ lệ với số ảnh: một batch hai
   ảnh chỉ nhanh hơn khoảng 6 %, mà camera đến trước phải chờ camera sau. Vì vậy mặc định là *serial*. Batch
   được giữ làm tùy chọn cho GPU lớn hơn.
4. **Hands23 không làm GPU quá tải khi chạy một mình.** GPU chỉ bận khoảng 46 % với khoảng 7 lượt/giây cho cả
   hai camera (62 ms mỗi lượt). Thời gian 276–282 ms đo được trên server trước đây chủ yếu là thời gian chờ:
   chờ các mô hình khác trên GPU (pose, YOLOE, ReID) và chờ camera kia.

## 6. Giới hạn

- Phép đo chỉ chạy Hands23. Mức cải thiện trên toàn hệ thống cần đo lại bằng server với `--timing-log`.
  Log giờ tự ghi mức dùng GPU, rồi tóm tắt bằng `tools/latency_report.py`; dòng `hands23` có thêm thời gian
  mô hình, thời gian resize và số khung hình mỗi lượt nhìn.
- Số ở mục 4.3 phụ thuộc tải của server lúc đo. Chúng chỉ minh họa xu hướng, không phải phép đo lặp lại được.
- Chỉ đo một cặp video (lab, 21/11/2026, buổi tối).

## 7. Chạy lại

```
cd back-end
# tắt server trước (GPU dùng chung)
python tools/hands_bench.py data/recordings/22d050b924bf_20261121_224316.mp4 data/recordings/652a75df50f5_20261121_224316.mp4 --seconds 120 --report ../docs/bao-cao/_nguon/hands23_batch.json
# thử tham số khác: --set hand_model.LOOKS_PER_S=3 hand_model.MIN_SIZE=400
```

Mỗi lượt nhìn được ghi chi tiết trong `back-end/tools/out/hands_bench_<giờ>/timing_<chế độ>.jsonl`. Thư mục
`tools/out` nằm ngoài git. Lần đo sạch: `hands_bench_20261205_150221`; lần đo khi server còn chạy:
`hands_bench_20261205_144909`.

## 8. Đo cả hệ thống sau thay đổi (05/12/2026, server chạy thật)

**Cách đo:**

- Lệnh: `server.py --timing-log data/timing_2cam_20261205.jsonl`, chạy khoảng 11 phút, bỏ 60 s đầu.
- Camera: Camera 1 và Camera 2 (RTSP `stream1`, 1080p). Lúc đo có khoảng 3 người trong hình, đang cầm 3–5 món.
- Tóm tắt: `tools/latency_report.py`, bản sao kết quả ở `timing_2cam_20261205.report.json`.

**Kết quả:**

| Chỉ số | Camera 1 | Camera 2 |
|---|---|---|
| Khung hình camera gửi / được phân tích / hiển thị (fps) | 21,9 / 6,95 / 21,2 | 21,7 / 6,88 / 21,0 |
| Khung hình bị bỏ | 68 % | 68 % |
| Kết quả một khung hình, p50 / p95 (ms) | 131 / 268 | 131 / 268 |
| Pose `engine_ms`, p50 / p95 (ms) | 58 / 124 | 58 / 125 |
| Theo dõi món `items_ms`, p50 / p95 (ms) | 42 / 114 | 42 / 117 |
| Hands23: lượt nhìn mỗi giây | 2,01 | 1,98 |
| Hands23: gửi → kết quả, p50 / p95 (ms) | 258 / 730 | 276 / 734 |
| Hands23: thời gian mô hình, p50 / p95 (ms) | 148 / 476 | 154 / 478 |
| Hands23: thời gian resize, p50 (ms) | 22,8 | 22,8 |

- **GPU:** p50 26 %, p95 54 %, bộ nhớ tối đa 4,2 GB.
- **CPU (mẫu 10 s):** server dùng khoảng 9,2/16 luồng logic; cả máy bận 81 %; server chiếm 166 luồng và 2,6 GB RAM.

**Nhận xét:**

- Khi cả hệ thống chạy, **chỗ nghẽn là CPU chứ không phải GPU**. GPU chỉ dùng 26 % (p50), trong khi CPU của máy
  bận 81 %.
- Hands23 mất 148 ms mỗi lượt nhìn, so với 62 ms khi chạy một mình. Phần chênh là thời gian GPU chờ CPU
  (khởi chạy kernel, phần hậu xử lý bằng Python của Hands23) và chờ các mô hình khác.
- Mỗi camera gửi khoảng 22 fps ở 1080p, nhưng chỉ khoảng 7 fps được phân tích. Phần còn lại vẫn phải giải mã
  trên CPU rồi bỏ đi.
- Log cũ `timing2cam.jsonl` đo với camera khác (Camera 3 + Home), cảnh khác và số người khác, nên không so
  trực tiếp với lần đo này được. Muốn so trước/sau thì phải đo cùng camera và cùng cảnh.

## 9. CPU của server đi đâu, và cắt mặt nạ theo khung người (05/12/2026)

### 9.1 Đo CPU của server

Dùng py-spy lấy mẫu server đang chạy (2 camera, có người): 30 s, 50 mẫu/giây/luồng, được 5296 mẫu.
Con số này chỉ gồm các luồng Python và phần mã native do Python gọi. Các luồng thuần native không nằm trong đó,
ví dụ luồng giải mã của FFmpeg hay luồng OpenMP của torch.

| Hàm (mức lá) | Mẫu | Tỉ lệ | Việc |
|---|---|---|---|
| `Tone.apply` (nvr/tone.py) | 673 | 12,7 % | chỉnh màu (LUT) cho mọi khung 1080p đã giải mã, ~22 fps × 2 camera |
| conv / linear / batch_norm (torch) | ~690 | ~13 % | pose, ReID, Hands23 |
| `PerMessageDeflate.encode` (websockets) | 379 | 7,2 % | nén deflate các khung JPEG gửi cho trình duyệt (JPEG gần như không nén thêm được) |
| `StreamSource._run` (cameras.py) | 344 | 6,5 % | đọc và giải mã RTSP |
| `display_jpeg` (cameras.py) | 268 | 5,1 % | nén JPEG để hiển thị |
| `encode_segments` + `decode` (cameras.py) | 328 | 6,2 % | ghi clip (giải mã lại JPEG, mã hoá x264) |
| Hậu xử lý Python của Hands23 (`get_PF`, `_inference_z`) | 271 | 5,1 % | |
| Numpy trên cả khung (`lab`, `scene`, `_moved_scene`, `person_mask`) | 281 | 5,3 % | |
| `_sample_self` (lấy màu áo từng người) | 70 | 1,3 % | |

### 9.2 Thay đổi

Trong `tracking/item_tracker.py`, `_sample_self` và `_torso_pixels` trước đây vẽ mặt nạ lên một ảnh trống bằng
cả khung hình rồi quét toàn bộ, cho từng người ở từng khung. Giờ chúng chỉ vẽ trong vùng bao quanh các điểm
khớp, nới thêm 4 px (`_pixels_under`).

- Thứ tự các điểm ảnh lấy ra giống hệt cách cũ, nên mẫu ngẫu nhiên 400 điểm ảnh (seed 0) cũng giống hệt.
- Người sát hoặc vượt ra ngoài mép hình vẫn đi đường cũ, để cách cắt nét vẽ ở mép không đổi.

**Kiểm tra:** 5000 bộ khung xương ngẫu nhiên trên ảnh 640×360, có cả người nằm ngoài mép. Cả 5000 cho mảng điểm
ảnh giống hệt cách cũ. Selftest đạt 72/72.

**Tốc độ (người nằm trọn trong hình):** 1,10 ms còn 0,42 ms mỗi người mỗi khung hình. Với 3 người, mỗi camera
tiết kiệm khoảng 2 ms mỗi khung.

**Nhận xét:** lợi ích nhỏ, khoảng 1 % CPU, vì phần này vốn chỉ chiếm 1,3 % số mẫu. Các chỗ đáng giảm hơn,
cũng không làm đổi kết quả, là:

- tắt nén deflate cho WebSocket gửi khung hình (7,2 %);
- giảm `Tone.apply`, ví dụ hạ fps của camera hoặc chỉ chỉnh màu những khung thật sự được dùng (12,7 %).

## 10. Tắt nén WebSocket và đo lại theo số người (05/12/2026)

### 10.1 Thay đổi

`server.py` gọi `websockets.serve(..., compression=None)`, tức không dùng permessage-deflate nữa. Hầu hết dữ liệu
gửi đi là JPEG, vốn đã nén sẵn.

Đã kiểm tra: một client có đề nghị nén vẫn kết nối được, không có phần mở rộng nén nào được bật, và dữ liệu vẫn
đến bình thường.

### 10.2 Cách so sánh

- **Trước:** `data/timing_2cam_20261205.jsonl`. Code đã có thay đổi Hands23 (mục 2), chưa cắt mặt nạ và chưa
  tắt nén. Chạy khoảng 40 phút.
- **Sau:** `data/timing_2cam_20261205b.jsonl`. Code có cả cắt mặt nạ (mục 9) và tắt nén. Chạy 10 phút.
- Cả hai dùng cùng 2 camera và cùng phòng, bỏ 60 s đầu, nhưng là hai thời điểm khác nhau nên cảnh khác nhau.
  Vì vậy so theo từng mức số người trong khung hình.
- Số liệu: `timing_2cam_before_after_crop_nodeflate.json`.

### 10.3 Kết quả

Các cột là p50 (ms) của một khung hình; "người" là bước theo dõi người của item tracker.

| Người trong hình | Kết quả, trước | Kết quả, sau | Theo dõi món, trước | Theo dõi món, sau | Bước "người", trước | Bước "người", sau |
|---|---|---|---|---|---|---|
| 2 | 119,9 | 120,2 | 32,5 | 30,4 | 9,7 | 8,4 |
| 3 | 145,5 | 126,9 | 46,9 | 38,8 | 12,4 | 9,6 |
| 4 | 149,7 | 135,6 | 52,9 | 41,9 | 13,6 | 10,7 |
| 5 | 159,5 | 139,5 | 58,2 | 50,2 | 16,1 | 11,8 |

Fps được phân tích của mỗi camera (p50 trên các cửa sổ 10 s):

| Người trong hình | Trước | Sau | Ghi chú |
|---|---|---|---|
| 3 | 6,7 | 8,2 | |
| 4 | 6,9 | 7,25 | |
| 5+ | 6,4 | 7,5 | chỉ 7 cửa sổ 10 s, mẫu ít |
| 2 | 9,6 | 8,4 | chỉ 19 cửa sổ 10 s |

- **CPU của server** (mẫu 10 s): 9,2 core trước, 6,4 core sau. Đây là hai thời điểm khác nhau nên chỉ tham khảo.
- **GPU:** p50 27 % trước, 28 % sau.

### 10.4 Nhận xét

- Với 3–5 người, thời gian ra kết quả một khung giảm 10–13 % (khoảng 14–20 ms). Bước "người" giảm 21–27 %.
- Fps được phân tích tăng ở các mức 3–5 người.
- Mức 6 người ở lần "sau" chỉ có 38 khung hình, nên bỏ qua.
- Vẫn còn một giới hạn: mỗi camera xử lý tuần tự, chạy xong pose (~60 ms) rồi mới theo dõi món (40–50 ms), sau
  đó mới nhận khung tiếp theo. Vì vậy fps xấp xỉ 1000 / (pose + theo dõi món).

## 11. Chạy gối nhau pose và theo dõi món đồ (05/12/2026)

### 11.1 Thay đổi

Trong `nvr/cameras.py` (`CameraWorker.run`), pose của khung N+1 chạy trong lúc khung N đang đi qua phần theo dõi
món đồ (`following.apply`).

- Mỗi camera chỉ có tối đa một pose đang chạy. Pose engine chỉ giữ khung mới nhất của mỗi camera, nên một khung
  đang chờ sẽ bị khung mới hơn thay thế.
- Phần theo dõi món đồ vẫn xử lý từng khung một, đúng thứ tự.
- Pose và phần theo dõi món đồ không dùng chung trạng thái: ByteTrack thuộc `Session`, còn `SessionItems` thuộc
  phần theo dõi.
- Cờ `--no-overlap` đưa về cách cũ, tuần tự.
- Log thời gian có thêm hai trường:
  - `overlap`;
  - `pose_ms`: từ lúc gửi khung đến lúc pose xong. `engine_ms - pose_ms` là thời gian chờ phần theo dõi món đồ
    của khung trước.
- Chạy offline (`run_video`, `run_cameras`, `--sync-models`) không đi qua vòng này, nên số liệu của bài SSRC
  không đổi.

### 11.2 Cách đo

- **Gối nhau:** `data/timing_2cam_20261205c.jsonl`, 15,3 phút, 20 737 khung.
- **Tuần tự:** `data/timing_2cam_20261205b.jsonl`, 28,9 phút, 23 589 khung. Đây là lần chạy ngay trước, cùng code,
  chỉ khác chế độ chạy.
- Cả hai dùng cùng 2 camera, cùng phòng, cùng buổi chiều, bỏ 60 s đầu, và cùng giới hạn `--camera-fps 15`.
- Số liệu: `timing_2cam_overlap_vs_sequential.json`.

### 11.3 Kết quả

**Fps được phân tích của mỗi camera:**

| Số người trong hình | Tuần tự | Gối nhau | Mức tăng |
|---|---|---|---|
| Trung bình mọi lúc | 6,79 | 11,29 | +66 % |
| 2 | 7,7 | 11,1 | +44 % |
| 3 | 7,2 | 11,85 | +65 % |
| 4 | 6,8 | 11,55 | +70 % |
| 5 trở lên | 6,65 | 12,2 | +83 % |

**Thời gian một khung, tính bằng ms (p50, tuần tự → gối nhau):**

| Số người | Ra kết quả | Pose | Theo dõi món đồ |
|---|---|---|---|
| 2 | 138,3 → 127,7 | 63,7 → 66,8 | 42,1 → 37,4 |
| 3 | 143,8 → 128,8 | 66,0 → 66,1 | 45,7 → 40,2 |
| 4 | 151,4 → 135,6 | 69,0 → 67,3 | 49,9 → 43,1 |
| 5 | 155,4 → 139,6 | 69,2 → 70,5 | 52,7 → 43,4 |
| 6 | 157,0 → 146,4 | 72,1 → 72,8 | 52,1 → 49,0 |

**Tài nguyên:**

- GPU: p50 22 % khi chạy tuần tự, 25 % khi chạy gối nhau.
- CPU khi gối nhau: server dùng 9,4 core trên 16; cả máy bận 73 %.

### 11.4 Nhận xét

- Fps được phân tích tăng khoảng 1,7 lần, lên khoảng 11–12 fps mỗi camera, và gần như không còn giảm khi đông
  người. Trước đây từ 2 lên 5 người fps giảm từ 7,7 xuống 6,65; giờ giữ ở 11–12.
- Thời gian ra kết quả của một khung không tăng mà còn giảm 8–10 %. `engine_ms` gần bằng `pose_ms`, tức là khung
  gần như không phải chờ phần theo dõi món đồ của khung trước.
- Mức trần bây giờ là khoảng 1000 / max(pose, theo dõi món đồ) ≈ 1000 / 70 ≈ 14 fps, sát với giới hạn
  `--camera-fps 15`.
- **Giới hạn của phép đo:**
  - Hai lần đo ở hai khoảng thời gian liền nhau, không phải cùng lúc, nên cảnh khác nhau. Vì vậy mới so theo số
    người.
  - Phép A/B chạy liền nhau thứ hai (gối nhau rồi `--no-overlap`) bị hỏng: server không dừng được giữa chừng, nên
    lần chạy `--no-overlap` không có dữ liệu.

### 11.5 Đo A/B liền nhau (05/12/2026, khoảng 17:10–17:35)

**Cách đo:**

- **Tuần tự** (`--no-overlap`): `data/timing_2cam_20261205e.jsonl`, 10,4 phút, 11 757 khung.
- **Gối nhau:** `data/timing_2cam_20261205f.jsonl`, 10,2 phút, 11 748 khung. Chạy ngay sau pha tuần tự.
- Cả hai server đều bật bằng PowerShell nên dừng êm bằng Ctrl+C được.
- Số liệu: `timing_2cam_overlap_ab.json`.

**Kết quả:**

| | Tuần tự | Gối nhau |
|---|---|---|
| fps phân tích trung bình mỗi camera | 9,36 | 9,63 |
| fps khi có 4 người | 9,0 | 11,3 (+26 %) |
| fps khi có 5 người trở lên | 9,1 | 9,0 |
| Pose `pose_ms` p50, 4 / 5 / 6 người (ms) | 58 / 64 / 64 | 69 / 85 / 91 |
| Theo dõi món `items_ms` p50, 4 / 5 / 6 người (ms) | 35 / 36 / 39 | 40 / 58 / 65 |
| CPU server, mẫu 10 s (core) | 10,5 | 7,1 |
| CPU cả máy | 82 % | 93 % |
| GPU p50 | 33 % | 18 % |

**Nhận xét:**

- Hai pha có cảnh rất khác nhau.
  - Ở pha gối nhau, phần lớn thời gian có 5–6 người trong hình. Phần theo dõi món nặng hơn hẳn: 58–65 ms, so với
    35–39 ms ở pha tuần tự.
  - Cả máy bận 93 %, trong khi server chỉ dùng 7,1 core. Các chương trình khác, chủ yếu là trình duyệt, chiếm phần
    còn lại.
  - Pose vì vậy chậm đi: 85–91 ms so với 64 ms.
- Ở mức 4 người, mức có nhiều dữ liệu ở cả hai pha, chạy gối nhau tăng fps 26 %.
- Ở mức 5 người trở lên, CPU đã bão hoà (93 %), không còn chỗ cho hai bước chạy song song nên fps không tăng.
- **Kết luận chung của mục 11:** chạy gối nhau chỉ tăng fps khi CPU còn dư.
  - Khi CPU còn dư (máy khoảng 73 %, mục 11.3), fps tăng +44 % đến +83 %.
  - Khi CPU đã bão hoà (93 %), gần như không tăng.
  - Muốn có so sánh công bằng cho báo cáo, cần phát lại cùng một cặp video qua đúng vòng `CameraWorker`, để hai
    chế độ nhận cùng đầu vào và cùng tải máy. Phép đo này chưa làm.

## 12. Chạy gối nhau: phát lại cùng video qua vòng camera của server (05/12/2026, 17:38–18:05)

### 12.1 Cách đo

- **Công cụ:** `back-end/tools/overlap_bench.py`.
  - Dùng đúng `CameraWorker` của server, gồm cả vòng `run()` và `_show()`.
  - Nguồn RTSP được thay bằng video phát theo thời gian thật với tốc độ gốc của video. Luồng đọc chỉ giữ khung
    mới nhất, như `StreamSource`, và áp tone của từng camera lấy từ `data/cameras.json`.
  - Hai chế độ nhận y hệt cùng hình ảnh.
- **Thứ tự chạy:** xen kẽ tuần tự → gối nhau → gối nhau → tuần tự, để máy có chậm lúc nào thì cũng không dồn vào
  một chế độ. Mỗi lần chạy hết cả đoạn video.
- **Loại trừ:** bỏ 10 s đầu. Server live tắt trong lúc đo.
- **Cấu hình:** `--camera-fps 15`, `--display-fps 25`, các tham số khác để mặc định.
- **Máy:** RTX 4050 Laptop, CPU AMD 16 luồng.
- **Hai cặp video:**
  - **Đông người:** `22d050b924bf_20261205_173509.mp4` + `652a75df50f5_20261205_173509.mp4` (Camera 1 + 2),
    quay lúc 17:35 ngày 05/12, 1080p, 22 fps (gần với tốc độ camera gửi thật), 178,5 s mỗi lần chạy. Mỗi camera
    thấy 2–3 người, có lúc 4–5. Không có đáp án.
  - **V21:** `22d050b924bf_20261121_224316.mp4` + `652a75df50f5_20261121_224316.mp4` (Camera 3 + 4), quay ngày
    21/11, 1080p, 15 fps, 146,7 s mỗi lần chạy, chủ yếu 1 người. Có đáp án `data/experiments/truth_V21.csv`
    (9 lần lấy, 9 lần đặt ở Camera 3), chấm bằng `tools/score.py` với dung sai mặc định.
- **Số liệu:** `overlap_replay_dong_nguoi.json`, `overlap_replay_V21.json`. Chi tiết nằm trong
  `back-end/tools/out/overlap_bench_20261205_173822/` và `overlap_bench_20261205_175108/`.

### 12.2 Cặp video đông người

| Lần chạy | fps phân tích (Cam 1 / Cam 2) | Ra kết quả p50 (ms) | Pose p50 (ms) | Theo dõi món p50 (ms) | CPU (core) | GPU p50 |
|---|---|---|---|---|---|---|
| tuần tự 1 | 8,06 / 8,22 | 136 / 136 | 60 / 60 | 49 / 49 | 10,58 | 27,5 % |
| gối nhau 1 | 12,95 / 12,78 | 147 / 147 | 65 / 66 | 53 / 54 | 10,71 | 29 % |
| gối nhau 2 | 12,09 / 11,77 | 148 / 149 | 70 / 70 | 51 / 53 | 10,91 | 28 % |
| tuần tự 2 | 9,06 / 8,94 | 127 / 126 | 56 / 48 | 45 / 53 | 10,89 | 31 % |
| **Trung bình tuần tự** | **8,57** | | | | 10,74 | |
| **Trung bình gối nhau** | **12,40 (+45 %)** | | | | 10,81 | |

Fps phân tích theo số người camera thấy (p50 trên các cửa sổ 5 s, trung bình 2 lần chạy):

| Số người | Tuần tự | Gối nhau | Mức tăng |
|---|---|---|---|
| 2 (42 cửa sổ) | 8,8 | 12,75 | +45 % |
| 3 (21 cửa sổ) | 7,9 | 12,2 | +54 % |
| 4 (6 cửa sổ, ít mẫu) | 9,4 | 12,7 | +35 % |

### 12.3 Cặp video V21 (ít người, video 15 fps)

| Lần chạy | fps phân tích (Cam 3 / Cam 4) | Ra kết quả p50 (ms) | Lấy đồ: đúng / hệ thống báo / thật (F1) | Đặt đồ: đúng / báo / thật (F1) |
|---|---|---|---|---|
| tuần tự 1 | 12,22 / 12,25 | 104 / 102 | 5 / 6 / 9 (0,67) | 3 / 5 / 9 (0,43) |
| gối nhau 1 | 14,61 / 14,55 | 77 / 87 | 5 / 5 / 9 (0,71) | 3 / 6 / 9 (0,40) |
| gối nhau 2 | 14,31 / 14,41 | 71 / 83 | 7 / 8 / 9 (0,82) | 6 / 10 / 9 (0,63) |
| tuần tự 2 | 12,99 / 12,97 | 96 / 93 | 5 / 7 / 9 (0,63) | 5 / 7 / 9 (0,63) |

- **fps:** trung bình 12,6 khi tuần tự, 14,5 khi gối nhau (+15 %). Video chỉ có 15 fps nên đây gần như là trần.
- **F1 lấy đồ trung bình:** 0,65 khi tuần tự, 0,77 khi gối nhau.
- **F1 đặt đồ trung bình:** 0,53 khi tuần tự, 0,52 khi gối nhau.
- Hai lần chạy cùng một chế độ lệch nhau nhiều: số sự kiện là 17 và 39 khi tuần tự, 24 và 40 khi gối nhau.
  Phân tích thời gian thực không lặp lại được, vì khung nào được phân tích phụ thuộc vào độ bận của máy. Chỉ có
  9 sự kiện thật cho mỗi loại, nên **không kết luận được chế độ nào chính xác hơn**. Chỉ có thể nói gối nhau
  không làm kết quả kém đi rõ rệt.
- Các con số độ chính xác này đo ở thời gian thực, không so được với số offline trong bài SSRC. Bản offline chạy
  mọi khung hình với `--sync-models`.

### 12.4 Nhận xét

1. Cùng hình ảnh, cùng tải máy, chạy gối nhau tăng fps phân tích lên **khoảng 1,45 lần khi đông người**
   (8,6 → 12,4 fps mỗi camera). Mức tăng lớn nhất khi có 3 người (+54 %). Với video ít người 15 fps, fps tăng
   +15 % lên sát trần 15.
2. CPU gần như không đổi (10,7 → 10,8 core) và GPU cũng vậy. Chạy gối nhau dùng phần thời gian trước đây bị chờ,
   không đòi thêm tài nguyên.
3. Thời gian ra kết quả của một khung:
   - Với cặp đông người, khi gối nhau p50 tăng khoảng 10–20 ms (147 so với 127–136 ms). Pose chậm hơn một chút vì
     chạy cùng lúc với phần theo dõi món, cả hai tranh CPU.
   - Với V21 (ít người) thì p50 lại giảm (71–87 so với 93–104 ms).
4. Phép đo này công bằng hơn mục 11.3 và 11.5, vì hai chế độ nhận cùng hình ảnh. Mục 11.3 (+66 %, đo trên
   camera thật) có lẽ đã được lợi thêm từ việc cảnh khác nhau giữa hai lần đo.

## 13. Hạ fps camera từ 22 xuống 15: mô phỏng bằng phát lại (05/12/2026, 18:34–18:48)

### 13.1 Cách đo

Lúc đo, máy không ở mạng lab nên không đổi trực tiếp được fps của camera. Thay vào đó:

- Lấy cặp video đông người `*_20261205_173509.mp4` (22 fps).
- Nén lại thành hai bản, 22 fps và 15 fps, theo cùng một cách (libx264, crf 18, preset veryfast; ở mỗi mốc
  1/fps giây lấy khung mới nhất). Nội dung và chất lượng hình của hai bản như nhau.
- Phát lại qua `tools/overlap_bench.py` ở chế độ gối nhau (mặc định), theo thứ tự 22 → 15 → 15 → 22, mỗi lần
  178 s.
- Server có `--camera-fps 15`, tức phân tích tối đa 15 khung/giây mỗi camera.

Số liệu nằm ở `camera_fps_15_vs_22.json`; video và kết quả từng lần chạy ở `back-end/tools/out/fps_test/`.

### 13.2 Kết quả

| Nguồn | fps phân tích (Cam 1 / Cam 2) | CPU server (core) | Ra kết quả p50 / p95 (ms) | Pose p50 (ms) | Theo dõi món p50 (ms) |
|---|---|---|---|---|---|
| 22 fps, lần 1 | 13,05 / 12,46 | 10,76 | 140–145 / 222–252 | 66–68 | 47–52 |
| 15 fps, lần 1 | 11,76 / 11,99 | 10,12 | 153–164 / 273–286 | 70–71 | 52–58 |
| 15 fps, lần 2 | 13,08 / 13,09 | 10,95 | 134–136 / 236–241 | 65–67 | 48–49 |
| 22 fps, lần 2 | 13,98 / 13,88 | 10,85 | 130–131 / 200 | 62–63 | 44–45 |
| **Trung bình 22 fps** | **13,34** | **10,80** | **136 / 219** | 64,7 | 46,9 |
| **Trung bình 15 fps** | **12,48** | **10,54** | **147 / 259** | 68,2 | 51,5 |

### 13.3 Nhận xét

- **Hạ fps camera xuống 15 không có lợi.**
  - CPU chỉ giảm khoảng 0,26 core (−2,4 %), nằm trong mức dao động giữa các lần chạy.
  - fps phân tích lại thấp hơn (12,5 so với 13,3), độ trễ p95 tăng khoảng 40 ms.
- **Lý do:** việc giải mã H.264 1080p và chỉnh tone cho khung thừa chỉ tốn một phần nhỏ CPU, khoảng 0,3 core
  cho 2 camera. Trong khi đó, với nguồn 15 fps, mỗi lần phân tích xong vòng xử lý phải chờ khung mới, lâu nhất
  66 ms. Với nguồn 22 fps thì lâu nhất 45 ms, nên luôn có khung mới hơn sẵn sàng.
- **Kết luận:** giữ camera ở fps hiện tại (khoảng 22). Gợi ý ở mục 8 ("hạ fps camera để giảm CPU giải mã") đã
  được kiểm chứng là không đáng làm.
- **Giới hạn:**
  - Chỉ chạy 2 lần mỗi mức. Hai lần 15 fps lệch nhau khoảng 1,2 fps, tức mức chênh giữa 22 và 15 nằm trong
    khoảng dao động.
  - Đây là phát lại từ file, không phải đổi cài đặt trên camera thật. Camera thật ở 15 fps có thể nén khác đi,
    ví dụ cách đặt khung I.

## 14. `--display-fps` 25 so với 15: phát lại (05/12/2026, 18:52–19:06)

### 14.1 Cách đo

- Video: cặp đông người `*_20261205_173509.mp4` (22 fps).
- Chạy bằng `tools/overlap_bench.py`, chế độ gối nhau, thêm tham số server `--display-fps 25` hoặc `15`.
- Thứ tự chạy: 25 → 15 → 15 → 25, mỗi lần 178 s.
- Không có trình duyệt nào xem, nên không đo phần gửi khung qua WebSocket và phần trình duyệt giải mã và vẽ hình.
- Số liệu: `display_fps_15_vs_25.json`. Từng lần chạy: `back-end/tools/out/display_test/`.

### 14.2 Kết quả

| `--display-fps` | fps phân tích mỗi camera | CPU server (core, từng lần) | Ra kết quả p50 / p95 (ms) | Pose p50 (ms) | Theo dõi món p50 (ms) |
|---|---|---|---|---|---|
| 25 | 12,89 | 10,66 (10,50; 10,82) | 144 / 227 | 68,3 | 50,1 |
| 15 | 12,69 | 10,36 (10,31; 10,40) | 144 / 244 | 68,4 | 49,4 |

### 14.3 Nhận xét

- Hạ fps hiển thị xuống 15 tiết kiệm khoảng 0,3 core CPU của server (−2,8 %). Phần tiết kiệm đến từ việc nén
  JPEG ít hơn: mỗi camera 15 thay vì 25 lần mỗi giây.
- fps phân tích và độ trễ gần như không đổi; chênh lệch nằm trong mức dao động giữa các lần chạy.
- Khi chạy thật có người mở trang Monitor thì tiết kiệm được nhiều hơn:
  - Server gửi ít khung qua WebSocket hơn.
  - Trình duyệt giải mã và vẽ ít khung hơn. Lần đo 05/12, trình duyệt chạy cùng máy đã chiếm khoảng 3,5 core.
  - Phép phát lại này không đo được phần đó.
- Đổi lại, hình trên trang Monitor kém mượt hơn (15 thay vì 25 khung/giây).
- **Kết luận:** lợi ích cho server nhỏ. Chỉ đáng dùng khi trình duyệt xem Monitor chạy trên cùng máy với server
  và CPU đang thiếu.

## 15. Đo lại cả hệ thống sau mọi tối ưu: chạy thật 2 camera (05/12/2026, khoảng 19:20–19:31)

### 15.1 Cách đo

- Server chạy thật với 2 camera RTSP (khoảng 22–23 fps), có đủ các tối ưu ở mục 1–12:
  - Hands23 dùng một worker chung.
  - Mặt nạ cắt theo khung người.
  - Tắt nén WebSocket.
  - Chạy gối nhau.
- `--display-fps` để mặc định là 25.
- Bật `--timing-log data/timing_2cam_20261205g.jsonl` trong 11,0 phút, thu được 11 074 khung đã phân tích.
- Báo cáo `tools/latency_report.py`: `timing_2cam_20261205_cuoi.report.json`.
- So với lần đo đầu ngày (trước mọi tối ưu, chạy tuần tự, 40,8 phút): `timing_2cam_final_vs_before.json`.

### 15.2 Kết quả từng camera

| | Camera 1 | Camera 2 |
|---|---|---|
| fps gửi / phân tích / hiển thị | 22,74 / 8,51 / 20,77 | 23,04 / 8,39 / 20,82 |
| Ra kết quả p50 / p95 (ms) | 160 / 343 | 159 / 343 |
| Pose (engine) p50 (ms) | 77 | 78 |
| Theo dõi món p50 (ms) | 57 | 55 |
| Hands23: số lần nhìn/s | 1,18 | 1,15 |
| Hands23: ms p50 / p95 | 524 / 1062 | 526 / 1050 |
| Hands23: thời gian mô hình p50 (ms) | 317 | 317 |
| Hands23: thời gian đổi cỡ ảnh p50 (ms) | 24 | 24 |
| Trễ báo lấy món p50 / p95 | 1,4 s / 38,4 s | 1,3 s / 6,2 s |

GPU: p50 19 %, p95 58 %, bộ nhớ tối đa 4513 MiB.

### 15.3 So với đầu ngày, theo số người trong khung

| Số người | fps phân tích p50, đầu ngày (số cửa sổ 10 s) | fps phân tích p50, sau tối ưu (số cửa sổ 10 s) |
|---|---|---|
| 2 | 9,6 (53) | 9,0 (73) |
| 3 | 6,7 (130) | 9,3 (47) |
| 4 | 6,9 (191) | 9,2 (5) |
| 5+ | 6,4 (100) | 5,0 (4) |
| **Trung bình mỗi camera** | **6,71** | **8,45** |

### 15.4 Nhận xét

- fps phân tích trung bình mỗi camera tăng từ 6,71 lên 8,45 (+26 %). Lúc có 3 người tăng từ 6,7 lên 9,3 (+39 %).
- Mức này thấp hơn phép phát lại ở mục 12 (12,4 fps), vì hai lần đo khác nhau ở các điểm sau:
  - Cảnh khác nhau: lần này chủ yếu có 2–3 người. Nhóm 4 và 5+ người chỉ có 5 và 4 cửa sổ, quá ít để kết luận.
  - Hands23 chậm bất thường. Thời gian mô hình p50 là 317 ms, so với 148 ms lúc server chạy ở mục 6 và 62 ms
    khi chạy một mình. Nhiều khả năng do tranh GPU/CPU với pose, YOLOE và trình duyệt chạy cùng máy.
  - Pose cũng chậm hơn: p50 khoảng 75 ms, so với khoảng 68 ms trong phép phát lại.
- Hai cách lấy mẫu CPU cho kết quả khác nhau, nên chưa dùng số CPU của lần này:
  - Mẫu 5 s bằng Get-Process: python 10,3 core, trình duyệt 1,1 core.
  - `cpu.sh`: 4,3 core, máy 17 %. Mẫu này có lẽ rơi vào lúc vắng hoặc lấy nhầm tiến trình.
- Trễ báo lấy món p95 của Camera 1 là 38,4 s, nhưng chỉ có 15 sự kiện. Đây là giá trị ngoại lai, nên xem lại sự
  kiện đó trước khi dùng số p95 này.
- **Kết luận cho báo cáo:**
  - Số chính để so tối ưu là phép phát lại công bằng ở mục 12.
  - Lần chạy thật này xác nhận hệ thống sau tối ưu nhanh hơn trong vận hành thật, nhưng mức tăng phụ thuộc vào
    cảnh.
