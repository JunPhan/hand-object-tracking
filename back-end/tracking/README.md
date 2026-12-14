# tracking: theo món đồ từ lúc lấy đến lúc đặt

Phần theo đồ vật của server: package `tracking` trong `back-end/`. Server chạy nó qua `tracking/following.py` cho mọi camera, trừ khi chạy `--no-follow`. Nó dùng `pose/` (`engine`, `skeleton`) và trọng số trong `back-end/model/`. Các script chạy offline nằm ở `back-end/tools/` (`run_video.py`, `selftest.py`).

| File | Việc |
|---|---|
| `item_tracker.py` | Mỗi người đã lấy những món nào; nối lại track id bị đổi |
| `hand_model.py` | Hands23: tay nào đang cầm vật, vật ở đâu; lúc lấy, lúc đặt |
| `follow.py` | Đường đi của từng món, chỗ đặt xuống, vẽ lên hình (`draw`) |
| `item_models.py` | YOLOE, VitTrack: khung của chính món hàng |
| `palette.py` | Màu (Lab) của quần áo và món hàng |
| `following.py` | Nối vào server: mỗi camera một `ItemTracker`, kết quả vào `items` của frame |
| `identity.py` | Một id người và một id món cho mọi camera; hành trình của món qua các camera |
| `overlap.py` | Hình học hai góc nhìn (epipolar) giữa hai camera nhìn chung một phần, tự học từ người đi lại: một điểm ở camera 1 là một đường ở camera 2; cùng một người thì mọi khớp xương nằm trên đường của nó |
| `reid_model.py` | OSNet-AIN: vector ngoại hình của một người (ReID) |
| `../tools/run_video.py` | Chạy offline trên một file video |
| `../tools/run_cameras.py` | Chạy offline nhiều video (mỗi camera một video, cùng một khoảng thời gian) qua đúng code của server: id qua camera, clip hành trình, `events.csv` |
| `../tools/score.py` | So `events.csv` với đáp án ghi tay: lấy / đặt (recall, precision) theo camera, mỗi món / mỗi người giữ được một id hay bị tách / bị gộp |
| `../tools/selftest.py` | 20 tình huống tổng hợp, không cần GPU |

## Bộ model

Pose (YOLOv8n-pose + ByteTrack), **Hands23** (lúc lấy, lúc đặt, khung vật trong tay), **YOLOE-11s-pf + VitTrack** (khung của vật khi Hands23 không thấy), **OSNet-AIN x0.25** (nhận lại người qua camera). Hai model từng dùng đã được **gỡ khỏi code ngày 2026-11-19** (còn trong lịch sử git):

- **VideoMAE-Base fine-tune trên Something-Something v2** (Tong et al., NeurIPS 2022), xem 2 s video quanh từng bàn tay để báo lúc nhặt / đặt. Trên video lab (3 phút, 6 lần nhặt, 6 lần đặt): VideoMAE một mình được 5/6 và 5/6, 0 sự kiện giả; VideoMAE + Hands23 được 6/6 và 6/6; **Hands23 một mình cũng 6/6 và 6/6**, các lần nhặt trùng giờ y hệt, không còn món suy ra `pick?` thừa, chạy offline nhanh ~8 lần. Trên camera đặt sát bàn, VideoMAE là nguồn chính của lần lấy đoán nhầm (người gõ phím), phải thêm luật "phải thấy chính vật" để loại. Cái mất đi khi gỡ: lần lấy / đặt mà Hands23 không thấy tay (tay bị thân người che) không còn nguồn nào khác báo; luật tay đứng yên và khung nằm yên vẫn bắt được lần đặt.
- **SAM 2.1 tiny** (Ravi et al., 2024), làm khít khung vật khi mặt nạ YOLOE-seg thiếu và lúc đặt xuống (~150 ms mỗi lần). Mặt nạ của chính YOLOE-seg đã đủ trên video lab.

## Vật trong tay: model bàn tay Hands23 (`hand_model.py`)

Hands23 (Cheng, Shan et al., NeurIPS 2023) là model ảnh tĩnh. Mỗi frame, với từng bàn tay, nó cho: tay trái/phải, trạng thái chạm, khung của vật đang tiếp xúc, và vật đó đang *cầm* hay chỉ *chạm*.

- **Chạy:** khoảng 4 frame/s mỗi camera và chỉ khi có người. Trên server, model chạy ở một luồng riêng, nên vòng phân tích của camera (15 fps) không phải chờ ~150 ms. `run_video.py` chạy inline để lần nào cũng ra cùng kết quả. Model dùng fp16, cạnh ngắn 480.
- **Gán tay cho người:** theo cổ tay gần nhất (≤ 0,8 thân). Pose hay mất cổ tay bị thân che, nên nếu không khớp thì gán theo khung người chứa bàn tay.
- **`HoldWatch`:** xét các lần nhìn trong 2 s. Có vật được cầm trong ≥ 50% số lần thì bắt đầu cầm, xuống ≤ 20% thì thôi cầm. Một lần thôi cầm phải chờ 1,5 s: nếu cầm lại trong lúc đó, gần chỗ cũ, thì vẫn là cùng một lần cầm (model nhấp nháy, thân che tay một lúc).
  - Bắt đầu cầm sinh `pick`, ở chỗ vật được thấy lần đầu, tức chỗ hàng bị lấy đi.
  - Trong lúc cầm, đường đi là tâm khung vật (`Follower.held_at`); VitTrack khởi động lại trên khung đó mỗi lần và cho khung giữa hai lần nhìn. Hands23 không thấy vật quá 0,5 s và không có khung nào: đường đi theo bàn tay đang cầm. Luật "tay đứng yên" tạm nghỉ.
  - Thôi cầm (chỉ khi **thấy** bàn tay trống) sinh `placed`, ở trung vị 3 vị trí cuối của vật; đường đi được cắt về lúc thả.
- **Thiếu code, detectron2 hoặc weights:** server in lý do (`[hands] Hands23 off: …`); khi đó không có lần lấy nào được báo (chỉ còn pose).

**Đo trên video lab:** nhặt 6/6, đặt 6/6. Có 3 sự kiện không khớp với các mốc ghi tay, nhưng xem lại hình thì đều là thao tác thật mà bản ghi tay đã bỏ sót:
- 97–102 s thực ra là 2 cặp lấy/đặt: cốc trắng, rồi một vật đưa lên tủ trên.
- 179,5 s là lúc cầm cái bát lên ngay trước khi video hết.

Khi chạy kiểu server (luồng nền), món xuất hiện khoảng 1 s sau lúc lấy thật.

**Vẽ** (giao diện `ItemTrails` và clip `follow.draw` vẽ giống nhau):
- vòng đỏ có dấu X ở chỗ lấy;
- đường amber khi đang cầm;
- chấm xanh "put down here" ở chỗ đặt.

Đường của món đã xong hiện thêm 3 s (`--item-path-keep`), sau đó chỉ còn chấm có số món, giữ trong `--item-keep` s.

Đường vẽ chỉ thêm điểm khi món đi đủ xa (`--item-path-step`, mặc định 0,5 chiều dài thân, tối đa 6% chiều cao khung) hoặc dừng ở chỗ mới ít nhất `--item-path-dwell` s (mặc định 1 s). Món dùng tại chỗ (chuột, điện thoại trên tay) không còn vẽ thành một đám nét rối; đưa qua lại giữa hai chỗ vẽ chồng lên một đoạn. `--item-path-step 0` vẽ mọi điểm như trước. Chỉ đổi phần vẽ: đường đi đầy đủ vẫn được giữ để tính lấy/đặt.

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
| Đặt xuống | Hands23 thấy bàn tay trống. Khi Hands23 không thấy: tay đứng yên ≥ 0,3 s rồi rời đi, và chỗ đó so với ảnh nền (cập nhật ở chỗ không có người che) đổi ≥ 8 % điểm ảnh, sau 1 s vẫn còn đổi → `placed`, điểm kết thúc là tâm phần đã đổi. |
| Bị che | Vật bị thân người che vẫn được theo bằng bàn tay. Hands23 chỉ báo **thả** khi thấy bàn tay của người đó **trống**; không thấy tay nào của họ (bị che) thì không kết luận gì. |
| Mang ra khỏi hình | Người rời khung hình khi vẫn cầm món: `gone` (sự kiện `carried_out`). Model pose mất dấu người chưa đủ: người ngồi sau lưng ghế cao có thể chỉ được chấm ~0,1. Chừng nào chỗ người đó đứng lần cuối còn chuyển động (≥ 1 % điểm ảnh khác nền nhanh) thì vẫn coi là họ còn ở đó; chỉ `gone` sau khi chỗ đó yên 20 s (tối đa chờ 180 s). Đường đi **cắt về chỗ thấy chính vật lần cuối** (Hands23 hoặc khung vật); đoạn bàn tay đi tiếp ra mép hình mà không thấy vật bị bỏ. Lúc người đã khuất, khung VitTrack còn sót (hay trượt sang kệ phía sau) không được vẽ và không kéo dài đường. Mang vào lại đúng camera đó (trong 60 s, cùng người): **nối tiếp đường cũ**, chỗ lấy vẫn là chỗ lấy thật. |

Server gửi các món này trong `items` của mỗi frame (đường đi chuẩn hoá 0–1, tối đa 80 điểm). Đường của món đã xong hiện thêm 3 s (`--item-path-keep`), sau đó chỉ còn chấm có số món, giữ trong `--item-keep` s. Mỗi hành trình được cắt thành một clip (`trigger: "item"`), từ 1 s trước lúc lấy tới 2 s sau lúc đặt, đường đi được vẽ lên video. Video của `run_video.py` cũng vẽ đường đi.

### Khung của chính món hàng (`item_models.py`, mặc định bật)

Khi Hands23 chưa cho khung vật (tay bị che, model chưa chắc):

| Bước | Model / phương pháp | Vai trò |
|---|---|---|
| 1. Vật ở đâu | **YOLOE-11s prompt-free** (Wang et al., 2025) tìm khung + mặt nạ vật trong vùng quanh bàn tay, cắt từ **frame gốc** (không phải bản 640 px) | Chọn khung gần đầu bàn tay nhất, cỡ bằng một món hàng (0,06–0,8 chiều dài thân) |
| 2. Khung chính xác | Mặt nạ của chính YOLOE-seg | Mặt nạ món hàng → khung khít |
| 3. Theo từng frame | **VitTrack** (OpenCV Zoo, 2023), ONNX 0,7 MB, ~5 ms/frame trên CPU | Khung món hàng mỗi frame kèm điểm tin cậy; khởi động lại mỗi lần Hands23 thấy vật. Điểm < 0,3, hoặc khung đang di chuyển mà cách tay > 1,5 chiều dài thân → bỏ, 1 s sau tìm lại |
| 4. Đặt xuống, nằm yên | **Nền kép** (Porikli et al., "Robust Abandoned Object Detection Using Dual Foregrounds", 2008) | Khung đứng yên ≥ 1 s, tay cách khung ≥ 0,6 chiều dài thân ≥ 0,4 s, và ≥ 25 % điểm ảnh trong khung là "static foreground" (khác nền chậm, đã thuộc nền nhanh) → `placed` ở tâm khung. Tỉ lệ này lấy mức cao nhất từ lúc khung đứng yên, vì nền chậm "nuốt" món đồ sau ~13 s. Khung đứng yên ≥ 8 s thì `placed` dù tay vẫn ở cạnh (người ngồi bên bàn). Người bị mất dấu trong lúc khung đang nằm yên → `placed`, không phải `gone` |

Server gửi thêm `box` (khung món hàng) và `label` (tên YOLOE đoán, thường sai nên giao diện không hiện) trong `items`.

**Thử bỏ từng luật** (video lab 95–178 s, đáp án ghi tay 6 lần lấy / 6 lần đặt, sai lệch cho phép 6 s):

| Cấu hình | Lấy | Đặt | Thừa | Ghi chú |
|---|---|---|---|---|
| Bộ gọn (VitTrack bám Hands23) | 6/6 | 6/6 | 0 | đặt lần 4 lúc 133,5 s (mốc 131) |
| VitTrack không bám Hands23 | 6/6 | 6/6 | 0 | đặt lần 4 lúc 130,0 s |
| Bỏ luật tay đứng yên + chỗ đổi khác | 6/6 | 6/6 | 0 | giống hệt bộ gọn |
| Bỏ luật khung nằm yên (nền kép) | 6/6 | 6/6 | 0 | giống hệt |
| Bỏ luật bỏ khung bám nhầm đồ có sẵn | 6/6 | 6/6 | 0 | giống hệt |
| Bỏ nối lại track id (`rejoin`, `handover`) | 6/6 | 6/6 | 0 | giống hệt |

Trên video này Hands23 quyết định mọi lần lấy và đặt; các luật còn lại không đổi kết quả. Đó **không** phải bằng chứng chúng thừa: video có một người, không bị che, không đổi track id lúc đang cầm, nên không có tình huống nào để các luật dự phòng phải ra tay (vật bị che lúc đặt xuống, VitTrack trượt, người bị mất id giữa chừng). Cần quay thêm cảnh có các tình huống đó (và cảnh 2 camera) rồi chấm bằng `tools/score.py` mới biết luật nào nên gỡ.

**VitTrack bám theo Hands23:** mỗi lần Hands23 thấy vật trong tay, VitTrack khởi động lại trên đúng khung đó; giữa hai lần nhìn (~4 lần/s) VitTrack cho khung từng frame (khung rời xa chỗ Hands23 thấy thì bỏ, chờ lần nhìn sau); Hands23 mất vật thì VitTrack đi tiếp từ một khung vừa đúng, YOLOE chỉ tìm khi cả hai đều mất. Trước đó VitTrack chỉ khởi động từ YOLOE và hay trượt sang kệ, bàn, laptop phía sau.

**Trọng số** nằm ở `back-end/model/` (không commit, trừ `yolov8n-pose.pt`): `yoloe-11s-seg-pf.pt` (ultralytics tự tải theo tên), `vittrack.onnx` (tự tải từ OpenCV Zoo nếu thiếu, kiểm SHA-256). Máy demo không có mạng: chạy trước `python -m tracking.item_models --fetch` (trong `back-end/`). Server đổi thư mục bằng `--model-dir`. Tắt các model này: server và `run_video.py` `--no-item-models`.

## Các luật của `item_tracker.py`

| Tình huống | Cách xử lý |
|---|---|
| Mất track id | Một id mới xuất hiện gần chỗ người đang cầm món vừa mất id (≤ 3 s) và mặc cùng màu áo (`palette.py`): các món được chuyển sang id mới (`rejoin`, `handover`) |

## Vị trí món theo thời gian (`data/positions/<ngày>.csv`)

Lúc server chạy, mỗi frame được phân tích, mỗi món đang được cầm ghi một dòng vào file CSV của ngày đó (`nvr/positions.py`). Khi món được đặt xuống hoặc bị mang ra khỏi hình thì ghi thêm một dòng kết thúc. Một người cầm một món ra khoảng 5–15 dòng mỗi giây; lúc không ai cầm gì thì không ghi. Món chưa được xác nhận là vật thật thì dòng của nó được giữ chờ: xác nhận được thì ghi, bị bỏ vì là lần lấy đoán nhầm thì xoá, nên file không có món "ma". Tắt bằng `server.py --no-log-positions`. `tools/run_cameras.py` cũng ghi vào `<out>/positions/`.

| Cột | Ý nghĩa | Vì sao chọn |
|---|---|---|
| `time_ms` | Giờ của frame theo đồng hồ server, mili giây kể từ 1970 | Mọi camera chạy trên cùng một đồng hồ, nên ghép, sắp xếp và tính khoảng thời gian giữa các camera được ngay. Lấy giờ của frame, không lấy giờ ghi file, để vị trí khớp đúng lúc nó xảy ra. Dạng số nguyên thì tính tốc độ và độ trễ dễ, không phải đọc chuỗi ngày giờ. |
| `time` | Cùng thời điểm đó, giờ địa phương dạng `YYYY-mm-dd HH:MM:SS.mmm` | Để người đọc (và Excel) xem được ngay, đối chiếu với clip và với mốc ghi tay khi đánh giá. Có cả hai cột để không phải đổi qua lại. |
| `camera_id`, `camera` | Id và tên camera | `x, y` chỉ có nghĩa trong ảnh của một camera, nên mỗi dòng phải biết là camera nào. Id không đổi khi đổi tên camera nên dùng để lọc và ghép; tên để người đọc. |
| `item` | Id của món, giống nhau ở mọi camera | Là khoá để gom các dòng của một hành trình, kể cả khi món đi qua nhiều camera. Cùng id với `items` trong clip, nên nối được CSV với clip. |
| `person` | Id người đang cầm, giống nhau ở mọi camera (trống khi chưa nhận ra) | Để biết ai cầm món nào, đếm số món mỗi người lấy, và thấy lúc món đổi tay. |
| `x`, `y` | Vị trí món trong ảnh của camera đó, tỉ lệ 0–1 tính từ mép trái / mép trên | Tỉ lệ thay vì pixel vì mỗi camera một độ phân giải (1920×1080, 1280×720) và ảnh gửi giao diện là 960×540: cùng một điểm cho cùng giá trị ở mọi kích thước, muốn ra pixel chỉ cần nhân lại. Đây cũng là hệ toạ độ giao diện và clip đang dùng. Là tâm của món, lấy từ nguồn tốt nhất đang có (xem `source`). |
| `box_x1`, `box_y1`, `box_x2`, `box_y2` | Khung của món, cùng hệ 0–1 (trống khi không có khung) | Một điểm không cho biết món to hay nhỏ, gần hay xa. Khung cho phép cắt lại đúng món trong video, kiểm tra model có khung đúng không, và về sau so khung với nhãn ghi tay (IoU). |
| `source` | Vị trí lấy từ đâu: `hands23` (model bàn tay thấy vật trong tay), `box` (khung của YOLOE / VitTrack), `hand` (chỉ có bàn tay đang cầm) | Ba nguồn có độ chính xác khác nhau: `hand` chỉ là đầu bàn tay, có thể lệch khỏi món vài chục pixel. Có cột này thì khi phân tích lọc được dòng chắc chắn, và đo được mỗi nguồn được dùng bao nhiêu lần (ví dụ để đánh giá Hands23 và YOLOE). |
| `state` | `held` khi đang cầm; `placed` (đặt xuống) hoặc `gone` (mang ra khỏi hình) ở dòng kết thúc | Dòng kết thúc cho biết hành trình kết thúc ở đâu và vì sao, không phải đoán từ dòng cuối. Tách được thời gian cầm (từ dòng đầu đến dòng kết thúc) với chỗ món nằm lại. |

Mỗi ngày một file để file không lớn mãi, xoá dữ liệu cũ theo ngày được, và mở bằng Excel không bị chậm. File mới ghi kèm BOM UTF-8 để Excel đọc đúng tên camera tiếng Việt.

Những gì không đưa vào, và lý do:
- Không có toạ độ trong phòng (mét): mỗi camera nhìn một góc, muốn có hệ toạ độ chung phải hiệu chỉnh từng camera trên sơ đồ lab.
- Không lưu ảnh và vector ngoại hình: file chỉ cần đủ để phân tích chuyển động, không chứa thứ nhận diện được người.

File vẫn ghi lại chuyển động của người thật, nên nằm trong `data/` và không bao giờ commit.

## Qua nhiều camera (`identity.py`, `reid_model.py`, mặc định trên server)

Mỗi camera có ByteTrack riêng, nên track id của camera này không có nghĩa gì với camera kia. `identity.Registry` dùng chung cho mọi camera của server:

| Việc | Cách làm |
|---|---|
| Ngoại hình | **OSNet-AIN x0.25** (Zhou et al., ICCV 2019; TPAMI 2021), huấn luyện trên MSMT17 + DukeMTMC + CUHK03 (torchreid, MIT). Bản AIN có instance normalization nên hợp với camera chưa từng gặp. Ảnh người 256×128 → vector 512 chiều. Trọng số 1 MB `osnet_ain_x0_25.pt`, tự tải, kiểm SHA-256; nhẹ nhất vì GPU đã bận với Hands23. Bản lớn `--reid-model x1_0` (9 MB): trên video lab, cùng một người 95 % lần nhìn cách nhau ≤ 0,27 (x0.25: ≤ 0,34); hai người khác nhau như nhau ở cả hai bản. Chạy trên một luồng riêng cho mọi camera. Chỉ lấy ảnh người cao ≥ 12 % khung, không bị mép trái/phải cắt, không bị người khác che > 30 %. |
| Id người | Track mới chờ 3 lần nhìn (tối đa 3 s), rồi so trung bình vector với ngoại hình của từng người *ở từng camera* (với trung bình, hoặc với 3 lần nhìn giống nhất khi gần hơn: người quay lưng không giống trung bình nhưng giống chính lưng họ lúc trước) (ánh sáng và góc mỗi camera khác nhau). Lấy id của người gần nhất nếu khoảng cách (1 − cosine) < 0,18 và người kế tiếp xa hơn ít nhất 0,04; không thì là người mới. Người đang có mặt trong chính camera đó không được xét. Trên video lab: cùng người 0,01–0,12, hai người khác nhau 0,20–0,54. Camera chỉ thấy một phần người (thân người trên bàn) thường thấy nhiều người gần bằng nhau. Khi đó: chọn người **đang hiện ở camera khác ngay lúc đó** (hai camera chồng nhau); nếu các ứng viên chưa từng cùng có mặt trong một khung hình và giống nhau thì đó là một người bị chia nhiều id: gộp về id cũ nhất. Hai id từng cùng có mặt trong một khung hình thì được nhớ mãi là hai người khác nhau. Track được `item_tracker` nối lại (`rejoin`, `handover`) giữ id cũ. Người vắng 15 phút thì bị quên. |
| Khi ngoại hình không đủ | Camera chỉ thấy một phần người (camera đặt trên bàn chỉ thấy thân và tay) thì ReID so không ra. Khi đó dựa vào việc các camera cùng thấy: (1) **cùng cầm một món**: hai camera mỗi bên có đúng một món đang cầm, hai món được lấy cách nhau ≤ 5 s và cùng được cầm ≥ 1,5 s, thì là một món trong một bàn tay (lấy cách nhau lâu hơn, ví dụ một camera mất dấu rồi bắt lại: vẫn ghép khi mỗi camera chỉ có một món, màu giống ≥ 0,55 và cùng cầm ≥ 3 s; 08/12 hộp xanh cầm 95 s ở Camera 1, bắt lại sau 75 s ở Camera 2): gộp id món (camera sau đổi sang số của camera trước) và id người; (2) **cùng thấy lấy đồ**: hai camera thấy lấy đồ cách nhau ≤ 3 s, chỉ một cặp như vậy; hai món được nối chờ, và chỉ gộp khi **cả hai đã thấy được chính vật** (lần lấy đoán nhầm bị bỏ thì liên kết cũng bỏ). Ngoại hình người khác hẳn thì không gộp, trừ khi hai món giống nhau rõ (≥ 0,7): camera chỉ thấy nửa thân làm ReID lệch; (3) **mang đồ sang**: một người mới vào khung (≤ 10 s) đã cầm sẵn đồ, trong lúc có một món bị mang ra khỏi mọi khung hình chưa quá 60 s: giữ id người và id món. Gộp về id cũ hơn; ngoại hình của người đó ở từng camera được giữ lại, nên lần sau camera đó nhận ra ngay. Không bao giờ gộp hai người từng cùng có mặt trong một khung hình, hoặc có ngoại hình khác hẳn nhau (khoảng cách > 0,55). Đếm số món đang cầm chứ không đếm số người: người ngồi yên không làm luật bị tắt, nhưng hai món cùng đang cầm ở một camera thì không biết món nào, nên không gộp. In mọi quyết định: `server.py --debug-identity`. |
| Vị trí qua hai camera (`overlap.py`, từ 2026-12-08; epipolar từ 2026-12-09) | Ngoại hình không tách được người giữa hai góc máy (cùng một người ở hai camera cách nhau 0,19–0,29, hai người khác nhau có khi 0,14; 08/12 một lần nối sai giữ cả ngày: #5498 là áo trắng ở Camera 2 nhưng là áo khoác xám ở Camera 1). Vị trí thì tách được. **Học gì**: ma trận cơ bản F của cặp camera (hình học epipolar): một điểm ở khung này là một *đường* ở khung kia, đúng với mọi độ cao (ngồi, đứng, giơ tay) và mọi căn phòng, không cần mặt sàn. Một người là 17 khớp xương COCO (mũi, vai, hông, gối…; hai camera gọi tên khớp như nhau): cùng một người thì mọi khớp nằm sát đường của nó, người khác thì lệch. 09/12 bản trước (homography, mỗi người một điểm) sai ở lab: người ngồi người đứng, và mẫu (người ngồi hàng bàn sau) dồn cả Camera 1 vào một dải của Camera 2. **Mẫu: hai người chuyển động giống nhau**, không chấm điểm bằng tay và không bao giờ theo id: hai khung cùng lúc (≤ 0,15 s), trong 2 s mỗi người dịch ≥ 0,06 chiều cao khung, tốc độ của hai người tương quan ≥ 0,6 và hơn mọi cách ghép khác của mỗi người ≥ 0,2; lấy các khớp thấy ở cả hai (≥ 6). Hai camera chỉ nhìn chung một phần: người đi ở chỗ chỉ Camera 1 thấy và người khác đi ở Camera 2 không bắt đầu, dừng, rẽ cùng lúc (09/12: cách cũ "mỗi khung một người đang đi" sai 4/5 mẫu). 08/12 bản đầu học từ "cùng id ở hai camera" và học đúng cái nối sai cần sửa. **Fit**: lưới 8×8 theo khung thứ nhất, mỗi ô ≤ 40 mẫu mới nhất; mẫu cũ hơn 12 h (so với mẫu mới nhất) bị bỏ (camera hay được dời). Khi ≥ 30 mẫu trải ≥ 4 ô ở cả hai khung: RANSAC trên các khớp (tối đa 300 mẫu, ở luồng riêng, camera không phải chờ), mẫu khớp khi trung vị khoảng cách tới đường ≤ 0,02 chiều cao khung. Dùng khi khớp ≥ 60 % mẫu, hoặc ≥ 25 mẫu và ≥ 2 lần mức của chính các mẫu đó ghép xáo trộn (09/12, 10 phút ở lab: 98 mẫu, khớp 48 %, xáo trộn 11 %, dùng được sau 2,5 phút; 0,03 thì xáo trộn khớp 22 %). Hai camera cùng độ cao nhìn ngang về phía nhau thì đường gần như nằm ngang, ghép bừa cũng khớp nhiều: không đạt, vẫn dựa vào ngoại hình. Dung sai = max(0,02; 3 × trung vị). So hai người cần ≥ 4 khớp thấy ở cả hai. Chỉ nói về những chỗ mẫu khớp đã đi qua (ô và các ô quanh có ≥ 2 mẫu khớp): vùng chung. **Camera bị dời**: mỗi 0,5 s, khớp của từng người được so với người ở camera kia, xem có *ai* nằm trên các đường của nó không (không cần đúng id, nên id sai không bị tưởng là camera dời); Có người chỉ một camera thấy (sau vách, ở mép vùng chung) nên bản đồ đúng cũng không lần nào cũng thấy: mỗi lần kiểm tra được so với **tỉ lệ thấy thường lệ** của cặp camera (trung bình chạy khoảng 300 lần). 10 lần gần nhất dưới 50 % tỉ lệ thường lệ thì tạm không dùng; 60 lần dưới 30 % thường lệ thì xoá mẫu và học lại; tỉ lệ thường lệ dưới 25 % (bản đồ sai?) cũng học lại. 08/12 trước khi sửa: một người chỉ Camera 2 thấy làm 5 lần gần nhất không bao giờ đủ 4 lần thấy, và (3)–(4) không chạy lần nào. **Dùng vào**: (1) track mới khớp với *một* người ở camera kia (≤ 1 dung sai, người gần thứ hai xa gấp ≥ 2) 3 khung liền, người đó không có trong khung này, ngoại hình không khác hẳn (≤ 0,55): lấy id người đó (có người ở đó chưa có id thì chờ, tối đa 6 s); (2) khi so ngoại hình, bỏ qua người đang hiện ở camera kia tại chỗ khác (cách > 3 dung sai); (3) hai camera cùng thấy một chỗ, hai id khác nhau, 2 s liền: gộp nếu chưa từng cùng khung, không thì track được gán sau lấy id của track kia (id đó đang ở người khác trong khung đó thì track kia lấy id của track này nếu id này rảnh ở khung bên kia, ví dụ #5498 ở Camera 1 và ở người đối diện bàn ở Camera 2, người ở Camera 1 là #5691 ở Camera 2: thành #5691 ở cả hai; cả hai id đều đang ở người khác thì track được quyết lại); (4) một id ở hai chỗ cách xa nhau 2 s liền: track được gán sau bị quyết lại và không được lấy lại id đó; (5) hai id ở hai chỗ khác nhau 3 s liền: ghi là hai người (không bao giờ gộp); (6) ghép món / cùng thấy lấy đồ: người cầm ở hai chỗ khác nhau thì không ghép. (3)–(4) chỉ chạy khi 10 lần kiểm tra gần nhất thấy người đúng chỗ ít nhất 60 % tỉ lệ thường lệ. Mẫu lưu cùng `identities.npz`. In: `[overlap] ... map learned`. Tắt: `--ablate overlap`. Xem bản đồ học từ bản ghi Monitor: `python tools/overlap_check.py <log> [--record]`. |
| Hình dạng món | Mỗi 0,3 s lấy màu trong khung của món (histogram hue × saturation 18 × 4 và value 8 bin, làm mượt), lưu riêng cho từng camera. Hai camera cùng có món đang cầm, lấy cách nhau ≤ 5 s, cùng được cầm ≥ 1,5 s: cặp món giống nhau nhất (độ trùng histogram ≥ 0,55, hơn cặp khác ≥ 0,1) là một món; chưa có hình dạng thì chỉ ghép khi mỗi camera có đúng một món. Lon đen logo xanh nhìn từ hai phía vẫn giống nhau, nên không phụ thuộc việc ReID nhận được người ở camera chỉ thấy nửa thân. |
| Nhớ qua lần khởi động | `data/identities.npz`: ngoại hình mỗi người ở từng camera (20 lần nhìn gần nhất, float16), các cặp id từng cùng có mặt trong một khung hình, số id người / món tiếp theo, mẫu của bản đồ vị trí. Lưu mỗi phút và khi tắt server, đọc lại khi bật. Người vắng quá 12 giờ thì bị quên. File này mô tả ngoại hình người thật: nằm trong `data/`, không commit. |
| Id món | Đánh số chung cho mọi camera. Hai camera chồng nhau cùng thấy một người lấy đồ trong vòng 3 s: một món (camera sau đổi sang số của camera trước). |
| Hành trình | Món đang cầm thì mọi camera thấy người cầm đều theo nó, bắt đầu từ bàn tay (`carried_in`, `from` = camera nó đến từ); khi Hands23 thấy vật trong tay thì biết là tay nào. Chỉ món mà camera gốc đã thấy chính vật (Hands23 thấy trong tay, hoặc có khung của vật) mới được chuyển; Camera mới phải thấy vật trong 3 s, không thì bỏ, không báo gì, và 10 s sau mới thử lại. Mỗi người mang sang tối đa 2 món. Đặt xuống ở một camera: kết thúc ở mọi camera (`endedIn`). Ra khỏi mọi khung hình: chờ người đó xuất hiện lại ở camera nào trong 60 s, quá thì `gone`. |
| Clip | `nvr/cameras.ClipJoiner`: clip của các camera có chung món trên một hành trình được ghép thành **một clip** (chỉ ghép clip của camera khác; clip kế tiếp của cùng camera vẫn là clip riêng). Ở mỗi thời điểm, clip hiện camera đang thấy món trong tay; nó ở lại camera đang hiện chừng nào camera đó còn thấy, và mỗi đoạn dài ít nhất 1 s. Tên camera in ở góc hình. Khoảng không camera nào quay thì bị bỏ. Clip mang `parts` (camera nào từ giây nào) và `cameraIds`. Clip chỉ được lưu khi hành trình đã xong, nên món bị mang ra khỏi hình thì clip lưu chậm thêm tối đa 60 s. |

Tắt phần này: `server.py --no-cross-camera` (id theo từng camera, mỗi camera clip riêng như trước). `run_video.py` và nút "Test connection" chỉ có một luồng, nên luôn dùng id riêng.

## Chạy

```powershell
cd E:\KLTN\back-end
$py = "E:\KLTN\back-end\.venv\Scripts\python.exe"
& $py tools\selftest.py                                      # 20 tình huống tổng hợp, không cần GPU
& $py tools\run_video.py VIDEO                               # như server chạy mặc định
& $py tools\run_video.py VIDEO --start 10 --end 60 --quiet   # chỉ in bảng tổng kết

# nhiều camera: ghi cùng lúc (mỗi file kèm .json ghi giờ frame đầu), rồi chạy lại cùng nhau
& $py tools\record_camera.py "Camera 1" "Camera 2" --seconds 180
& $py tools\run_cameras.py data\recordings\<id1>_<giờ>.mp4 data\recordings\<id2>_<giờ>.mp4 --debug-identity

# chấm điểm: ghi tay truth.csv (time_s,camera,type,item,person; type pick|put) khi xem lại bản ghi
& $py tools\score.py tools\out\cameras_<giờ>\events.csv truth.csv

# pose bằng TensorRT (tắt server trước): build engine, đo, rồi chạy server với --pose-trt
& $py tools\export_trt.py
```

`run_cameras.py` in ra mỗi camera đang thấy những ai (`#id` chung, `#?` khi chưa quyết), mỗi quyết định id kèm khoảng cách (`--debug-identity`), các sự kiện của món và các clip (clip hành trình ghi "Cam 1 → Cam 2"). Clip nằm ở `tools/out/cameras_<giờ>/`. Tuỳ chọn của server đặt sau `--`, ví dụ `-- --no-item-models`.

**Camera rung hoặc cầm tay:** thêm `--stabilize`. Mỗi frame được căn về frame đầu tiên bằng điểm đặc trưng ORB và homography. Viền đen sinh ra khi warp được coi là chỗ camera không nhìn thấy.

Kết quả nằm trong `tools/out/`:

- `<video>.items.mp4`: video có vẽ khung người (vàng khi đang cầm món), nhãn `#id [món:trạng thái]`, vòng tròn ở chỗ lấy và đường đi của từng món như trên giao diện.
- `<video>.events.jsonl`: các sự kiện `pick`, `placed`, `carried_out`, `carried_in`, `rejoin`, `handover`, `left`, `end`.

## Hạn chế

- Các tham số của Hands23 mới chỉnh trên một video lab 3 phút; cần thêm video có mốc ghi tay để chốt.
- Camera đặt sau lưng: thân người hay che tay, Hands23 mất vật. Đường đi theo bàn tay, nhưng lần lấy hay đặt xảy ra hoàn toàn sau lưng người thì không model nào thấy (VideoMAE từng bắt được một phần, đã gỡ).
- Hands23 ~150 ms mỗi lần nhìn, ~4 lần/giây mỗi camera: vì vậy server chỉ chạy tối đa 2 camera cùng lúc (`--max-cameras 2`); muốn tăng thì đo lại bằng `--debug-timing`.
- Trong một camera, nối id dựa trên vị trí và màu áo. Hai người mặc giống nhau đứng sát nhau vẫn có thể bị trộn.
- Ngưỡng ReID 0,18 mới chỉnh trên một video lab có một người ngồi sát camera, chưa đo trên hai camera thật (cắt đôi video đó thành hai "camera" không thay được: nửa bên kia chỉ thấy cánh tay). Cần ghi hai camera cùng lúc rồi chạy `run_cameras.py --debug-identity` để chỉnh. Hai người mặc gần giống nhau (khoảng cách ~0,2) có thể bị gộp làm một; đổi áo hay đổi góc nhìn quá khác thì thành người mới. Cần quay hai camera thật cùng lúc để chỉnh lại.
- Món đi sang camera khác chỉ được theo tiếp nếu người cầm được nhận lại. Nếu người đó đã bỏ món ở chỗ không camera nào thấy, camera kia vẫn theo bàn tay của họ cho đến khi có lần đặt xuống hoặc họ ra khỏi hình.
- Món đã đặt xuống mà được nhặt lên lại sẽ thành một món mới (số mới), không nối với hành trình trước.
