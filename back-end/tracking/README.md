# tracking: theo món đồ từ lúc lấy đến lúc đặt

Phần theo đồ vật của server: package `tracking` trong `back-end/`. Server chạy nó qua `tracking/following.py` cho mọi camera, trừ khi chạy `--no-follow`. Nó dùng `pose/` (`engine`, `skeleton`) và trọng số trong `back-end/model/`. Các script chạy offline nằm ở `back-end/tools/` (`run_video.py`, `selftest.py`).

| File | Việc |
|---|---|
| `item_tracker.py` | Mỗi người đã lấy những món nào; gộp sự kiện của hai model; nối lại track id bị đổi |
| `action_model.py` | VideoMAE trên SSv2: lúc nhặt, lúc đặt |
| `hand_model.py` | Hands23: tay nào đang cầm vật, vật ở đâu |
| `follow.py` | Đường đi của từng món, chỗ đặt xuống, vẽ lên hình (`draw`) |
| `item_models.py` | YOLOE, SAM 2.1, VitTrack: khung của chính món hàng |
| `palette.py` | Màu (Lab) của quần áo và món hàng |
| `following.py` | Nối vào server: mỗi camera một `ItemTracker`, kết quả vào `items` của frame |
| `../tools/run_video.py` | Chạy offline trên một file video |
| `../tools/selftest.py` | 10 tình huống tổng hợp, không cần GPU |

## Lúc nào lấy, lúc nào đặt: model hành động (`action_model.py`, mặc định trên server)

Một **model video** quyết định lúc nào bàn tay **nhặt** một vật và lúc nào **đặt** nó xuống: VideoMAE (Tong et al., NeurIPS 2022) fine-tune trên **Something-Something v2** (174 hành động tay–vật; `MCG-NJU/videomae-base-finetuned-ssv2` trên HuggingFace, tự tải ~350 MB lần đầu).

- Cứ 0,5 s, với **từng bàn tay** của từng người: lấy 2 s video gần nhất (16 frame), cắt vùng vuông quanh đường đi của đầu bàn tay (lề 0,5 thân, cạnh ≥ 1 thân), đưa vào model.
- Cộng xác suất các lớp thành hai điểm: **PICK** ("Picking … up", "Taking … from …", "Taking … out of …", …) và **PUT** (mọi "Putting …", "Dropping … onto/next to …", "Laying … on the table").
- Đỉnh của PICK ≥ 0,2 → `pick` (bắt đầu theo món từ tay đó); đỉnh của PUT ≥ 0,3 → `placed` (món tay đó đang cầm nằm ở chỗ đầu bàn tay). Một sự kiện mỗi người trong 2,5 s; id người bị đổi giữa chừng thì nối lại theo vị trí.
- Hai track id trên cùng một thân người (tracker thấy một người thành hai): cùng loại sự kiện trong 2,5 s, cách nhau dưới 1,5 thân, chỉ tính một lần.
- Đặt xuống mà không thấy lúc nhặt (model sót) → món được dựng lại từ đường tay 3 s trước (`pick?` + `placed`).
- Nhặt món mới bằng bàn tay vẫn còn "cầm" món trước (model sót lúc đặt, YOLOE/VitTrack không thấy món đó trong tay) → món trước kết thúc `placed` (`inferred`) ở chỗ tay ngay trước lần nhặt mới, thay vì bám theo tay đến khi người rời đi.
- Đường đi giữa hai sự kiện vẫn do `follow` (tay, YOLOE/VitTrack) vẽ; luật đặt xuống của `follow` vẫn chạy song song.

**Đo trên video phòng lab** (Camera 3, 1280x720, 3 phút: 90 s gõ phím, rồi 6 lần nhặt và 6 lần đặt cái bát và tượng): nhặt 5/6, đặt 5/6, **0 sự kiện giả**; 90 s gõ phím không sinh món nào (PICK cao nhất 0,13). Luật cũ "với tay + so bề mặt" (đã gỡ) trên cùng video: khoảng 2/6, kèm 3 món thừa. Cắt cả khung hình thay vì quanh tay: điểm chỉ ~0,1, gần như không bắt được gì. Model chạy ~35 ms mỗi cửa sổ (fp16, RTX 4050).

Thêm (không có đáp án đếm tay, xem bằng mắt): 5 clip Camera 1 (15 phút, người ngồi sát webcam) chỉ sinh 1 cặp `pick?`/`placed` (lúc người cúi sát camera); clip Camera 3 lúc 00:55 (3 phút dọn bát, túi gấu bông, cuộn băng dính) ra các cặp nhặt/đặt khớp với cảnh.

## Vật trong tay: model bàn tay Hands23 (`hand_model.py`, mặc định cùng model hành động)

Hands23 (Cheng, Shan et al., NeurIPS 2023) là model ảnh tĩnh. Mỗi frame, với từng bàn tay, nó cho: tay trái/phải, trạng thái chạm, khung của vật đang tiếp xúc, và vật đó đang *cầm* hay chỉ *chạm*.

- **Chạy:** khoảng 4 frame/s mỗi camera và chỉ khi có người. Trên server, model chạy ở một luồng riêng, nên vòng 15 fps của camera không phải chờ ~150 ms. `run_video.py` chạy inline để lần nào cũng ra cùng kết quả. Model dùng fp16, cạnh ngắn 480.
- **Gán tay cho người:** theo cổ tay gần nhất (≤ 0,8 thân). Pose hay mất cổ tay bị thân che, nên nếu không khớp thì gán theo khung người chứa bàn tay.
- **`HoldWatch`:** xét các lần nhìn trong 2 s. Có vật được cầm trong ≥ 50% số lần thì bắt đầu cầm, xuống ≤ 20% thì thôi cầm. Một lần thôi cầm phải chờ 1,5 s: nếu cầm lại trong lúc đó, gần chỗ cũ, thì vẫn là cùng một lần cầm (model nhấp nháy, thân che tay một lúc).
  - Bắt đầu cầm sinh `pick`, ở chỗ vật được thấy lần đầu, tức chỗ hàng bị lấy đi.
  - Trong lúc cầm, đường đi là tâm khung vật (`Follower.held_at`). Đầu bàn tay, VitTrack và luật "tay đứng yên" tạm nghỉ.
  - Thôi cầm sinh `placed`, ở trung vị 3 vị trí cuối của vật.
- **Gộp với VideoMAE:**
  - Hai model cùng báo nhặt trong vòng 3 s thì chỉ tính một món.
  - VideoMAE báo đặt trước thì món kết thúc ở vị trí Hands23 thấy vật lần cuối (nếu trong vòng 1 s), không phải ở đầu bàn tay.
  - Khi Hands23 không thấy tay (bị thân che), VideoMAE vẫn tự bắt nhặt/đặt.
- **Thiếu code, detectron2 hoặc weights:** server in lý do (`[hands] Hands23 off: …`) rồi chạy chỉ với VideoMAE.

**Đo trên video lab:** nhặt 6/6, đặt 6/6 (VideoMAE một mình được 5/6 và 5/6). Có 3 sự kiện không khớp với các mốc ghi tay, nhưng xem lại hình thì đều là thao tác thật mà bản ghi tay đã bỏ sót:
- 97–102 s thực ra là 2 cặp lấy/đặt: cốc trắng, rồi một vật đưa lên tủ trên.
- 179,5 s là lúc cầm cái bát lên ngay trước khi video hết.

Khi chạy kiểu server (luồng nền), món xuất hiện khoảng 1 s sau lúc lấy thật.

**Vẽ** (giao diện `ItemTrails` và clip `follow.draw` vẽ giống nhau):
- vòng đỏ có dấu X ở chỗ lấy;
- đường amber khi đang cầm;
- chấm xanh "put down here" ở chỗ đặt.

Đường của món đã xong hiện thêm 15 s (`path_keep_s`), sau đó chỉ còn chấm có số món, giữ trong `--item-keep` s.

**Cài đặt** (không commit, nằm trong `third_party/`; làm cho từng venv chạy server):

- detectron2 build từ `third_party/detectron2`:
  - chạy trong `vcvars64`, với `CUDA_VISIBLE_DEVICES=-1` để chỉ build phần C++ CPU (nvcc 12.3 không nhận MSVC 14.44);
  - cần `ninja`, cài bằng `pip install --no-build-isolation -e third_party/detectron2`;
  - model vẫn chạy trên GPU qua torchvision.
- Code `third_party/hands23_detector` cần thêm `parso`. Dòng `from os import O_NONBLOCK` (chỉ có trên Linux, không dùng tới) đã được comment lại.
- Weights `third_party/hands23_detector/model_weights/model_hands23.pth` (468 MB, sha256 `b3d2ff96…723c`), mở bằng `torch.load(weights_only=True)`. Host của tác giả có chứng chỉ TLS hết hạn từ 2025-05-08.

## Theo vật thể sau khi lấy (`follow.py`)

Sau mỗi lần lấy (sự kiện `pick`), món hàng được theo tiếp:

| Bước | Cách làm |
|---|---|
| Đường đi | Ưu tiên tâm khung vật Hands23 thấy trong tay (`held_at`); không có thì khung của `item_models` (dưới); không có nữa thì đầu bàn tay đã lấy (cổ tay đẩy thêm 0,35 cẳng tay), lấy lại cả các vị trí tay từ trước khi `pick` được xác nhận (~1 s). Mỗi điểm là trung vị 5 vị trí gần nhất; điểm nhảy quá nhanh bị bỏ (khung xương nhảy, không phải món hàng). |
| Đặt xuống | VideoMAE báo đặt, hoặc Hands23 thấy tay thôi cầm. Khi không model nào báo: tay đứng yên ≥ 0,3 s rồi rời đi, và chỗ đó so với ảnh nền (cập nhật ở chỗ không có người che) đổi ≥ 8 % điểm ảnh, sau 1 s vẫn còn đổi → `placed`, điểm kết thúc là tâm phần đã đổi. |
| Mang ra khỏi hình | Người rời khung hình khi vẫn cầm món: `gone` (sự kiện `carried_out`). |

Server gửi các món này trong `items` của mỗi frame (đường đi chuẩn hoá 0–1, tối đa 80 điểm). Đường của món đã xong hiện thêm 15 s, sau đó chỉ còn chấm có số món, giữ trong `--item-keep` s. Mỗi hành trình được cắt thành một clip (`trigger: "item"`), từ 1 s trước lúc lấy tới 2 s sau lúc đặt, đường đi được vẽ lên video. Video của `run_video.py` cũng vẽ đường đi.

### Khung của chính món hàng (`item_models.py`, mặc định bật)

Khi Hands23 chưa cho khung vật (tay bị che, model chưa chắc):

| Bước | Model / phương pháp | Vai trò |
|---|---|---|
| 1. Vật ở đâu | **YOLOE-11s prompt-free** (Wang et al., 2025) tìm khung + mặt nạ vật trong vùng quanh bàn tay, cắt từ **frame gốc** (không phải bản 640 px) | Chọn khung gần đầu bàn tay nhất, cỡ bằng một món hàng (0,06–0,8 chiều dài thân) |
| 2. Khung chính xác | Mặt nạ của chính YOLOE-seg; **SAM 2.1 tiny** (Ravi et al., 2024), prompt bằng khung, chỉ khi mặt nạ YOLOE thiếu hoặc vô lý | Mặt nạ món hàng → khung khít + tâm. SAM ~150 ms trên RTX 4050 laptop nên **chỉ chạy khi cần và lúc đặt xuống** |
| 3. Theo từng frame | **VitTrack** (OpenCV Zoo, 2023), ONNX 0,7 MB, ~5 ms/frame trên CPU | Khung món hàng mỗi frame kèm điểm tin cậy. Điểm < 0,3, hoặc khung đang di chuyển mà cách tay > 1,5 chiều dài thân → bỏ, 1 s sau tìm lại |
| 4. Đặt xuống, nằm yên | **Nền kép** (Porikli et al., "Robust Abandoned Object Detection Using Dual Foregrounds", 2008) | Khung đứng yên ≥ 1 s, tay cách khung ≥ 0,6 chiều dài thân ≥ 0,4 s, và ≥ 25 % điểm ảnh trong khung là "static foreground" (khác nền chậm, đã thuộc nền nhanh) → `placed`; SAM cho chỗ món hàng nằm |

Server gửi thêm `box` (khung món hàng) và `label` (tên YOLOE đoán, thường sai nên giao diện không hiện) trong `items`.

**Trọng số** nằm ở `back-end/model/` (không commit, trừ `yolov8n-pose.pt`): `yoloe-11s-seg-pf.pt`, `sam2.1_t.pt` (ultralytics tự tải theo tên), `vittrack.onnx` (tự tải từ OpenCV Zoo nếu thiếu, kiểm SHA-256). Máy demo không có mạng: chạy trước `python -m tracking.item_models --fetch` (trong `back-end/`). Server đổi thư mục bằng `--model-dir`. Tắt các model này: server và `run_video.py` `--no-item-models`.

## Các luật của `item_tracker.py`

| Tình huống | Cách xử lý |
|---|---|
| Hai model cùng báo một lần lấy | VideoMAE và Hands23 báo nhặt cùng một người trong vòng 3 s: một món |
| Đặt xuống mà không thấy lúc lấy | VideoMAE báo đặt khi người đó không cầm món nào: món được dựng lại từ đường tay 3 s trước (`pick?` + `placed`) |
| Cùng tay lấy món mới khi món trước chưa thấy đặt | Món trước kết thúc `placed` (`inferred`) ở chỗ tay ngay trước lần lấy mới, thay vì bám theo tay mãi |
| Mất track id | Một id mới xuất hiện gần chỗ người đang cầm món vừa mất id (≤ 3 s) và mặc cùng màu áo (`palette.py`): các món được chuyển sang id mới (`rejoin`, `handover`) |

## Chạy

```powershell
cd E:\KLTN\back-end
$py = "E:\KLTN\back-end\.venv\Scripts\python.exe"
& $py tools\selftest.py                                      # 10 tình huống tổng hợp, không cần GPU
& $py tools\run_video.py VIDEO                               # như server chạy mặc định
& $py tools\run_video.py VIDEO --start 10 --end 60 --quiet   # chỉ in bảng tổng kết
```

**Camera rung hoặc cầm tay:** thêm `--stabilize`. Mỗi frame được căn về frame đầu tiên bằng điểm đặc trưng ORB và homography. Viền đen sinh ra khi warp được coi là chỗ camera không nhìn thấy.

Kết quả nằm trong `tools/out/`:

- `<video>.items.mp4`: video có vẽ khung người (vàng khi đang cầm món), nhãn `#id [món:trạng thái]`, vòng tròn ở chỗ lấy và đường đi của từng món như trên giao diện.
- `<video>.events.jsonl`: các sự kiện `pick`, `pick?`, `placed`, `carried_out`, `put_nothing`, `rejoin`, `handover`, `left`, `end`.
- `<video>.actions.jsonl`: điểm PICK / PUT của mọi lần VideoMAE chấm.

## Hạn chế

- Ngưỡng của VideoMAE và các tham số của Hands23 mới chỉnh trên một video lab 3 phút; cần thêm video có mốc ghi tay để chốt.
- Camera đặt sau lưng: thân người hay che tay, Hands23 mất vật; khi đó VideoMAE bắt lấy/đặt và đường đi đứng yên trong lúc bị che.
- Hands23 ~150 ms mỗi lần nhìn, ~4 lần/giây mỗi camera: vì vậy server chỉ chạy tối đa 2 camera cùng lúc (`--max-cameras 2`); muốn tăng thì đo lại bằng `--debug-timing`.
- Nối id dựa trên vị trí và màu áo. Hai người mặc giống nhau đứng sát nhau vẫn có thể bị trộn.
- Món đã đặt xuống mà được nhặt lên lại sẽ thành một món mới (số mới), không nối với hành trình trước.
