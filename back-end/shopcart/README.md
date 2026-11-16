# shopcart: theo món hàng từ lúc lấy đến lúc đặt

Phần theo vật thể của server, nằm trong `back-end/`. Server nạp `cart.py` từ thư mục này qua `back-end/sf_cart.py` cho mọi camera, trừ khi chạy `--no-follow`. Các script offline ở đây (`cart_video.py`, `cart_selftest.py`) chỉ **đọc** thư mục cha `back-end/` (`sf_engine`, `sf_body`, trọng số trong `back-end/model/`), không ghi gì vào đó, trừ khi tải trọng số còn thiếu vào `back-end/model/`.


## Lúc nào lấy, lúc nào đặt: model hành động (`cart_action.py`, mặc định trên server)

Thay cho luật "với tay + so bề mặt", một **model video** quyết định lúc nào bàn tay **nhặt** một vật và lúc nào **đặt** nó xuống: VideoMAE (Tong et al., NeurIPS 2022) fine-tune trên **Something-Something v2** (174 hành động tay–vật; `MCG-NJU/videomae-base-finetuned-ssv2` trên HuggingFace, tự tải ~350 MB lần đầu).

- Cứ 0,5 s, với **từng bàn tay** của từng người: lấy 2 s video gần nhất (16 frame), cắt vùng vuông quanh đường đi của đầu bàn tay (lề 0,5 thân, cạnh ≥ 1 thân), đưa vào model.
- Cộng xác suất các lớp thành hai điểm: **PICK** ("Picking … up", "Taking … from …", "Taking … out of …", …) và **PUT** (mọi "Putting …", "Dropping … onto/next to …", "Laying … on the table").
- Đỉnh của PICK ≥ 0,2 → `pick` (bắt đầu theo món từ tay đó); đỉnh của PUT ≥ 0,3 → `placed` (món tay đó đang cầm nằm ở chỗ đầu bàn tay). Một sự kiện mỗi người trong 2,5 s; id người bị đổi giữa chừng thì nối lại theo vị trí.
- Hai track id trên cùng một thân người (tracker thấy một người thành hai): cùng loại sự kiện trong 2,5 s, cách nhau dưới 1,5 thân, chỉ tính một lần.
- Đặt xuống mà không thấy lúc nhặt (model sót) → món được dựng lại từ đường tay 3 s trước (`pick?` + `placed`).
- Nhặt món mới bằng bàn tay vẫn còn "cầm" món trước (model sót lúc đặt, YOLOE/VitTrack không thấy món đó trong tay) → món trước kết thúc `placed` (`inferred`) ở chỗ tay ngay trước lần nhặt mới, thay vì bám theo tay đến khi người rời đi.
- Đường đi giữa hai sự kiện vẫn do `cart_follow` (tay, YOLOE/VitTrack) vẽ; luật đặt xuống của `cart_follow` vẫn chạy song song.

**Đo trên video phòng lab** (Camera 3, 1280x720, 3 phút: 90 s gõ phím, rồi 6 lần nhặt và 6 lần đặt cái bát và tượng): nhặt 5/6, đặt 5/6, **0 sự kiện giả**; 90 s gõ phím không sinh món nào (PICK cao nhất 0,13). Luật cũ trên cùng video: khoảng 2/6, kèm 3 món thừa. Cắt cả khung hình thay vì quanh tay: điểm chỉ ~0,1, gần như không bắt được gì. Model chạy ~35 ms mỗi cửa sổ (fp16, RTX 4050).

Thêm (không có đáp án đếm tay, xem bằng mắt): 5 clip Camera 1 (15 phút, người ngồi sát webcam) chỉ sinh 1 cặp `pick?`/`placed` (lúc người cúi sát camera); clip Camera 3 lúc 00:55 (3 phút dọn bát, túi gấu bông, cuộn băng dính) ra các cặp nhặt/đặt khớp với cảnh.

## Vật trong tay: model bàn tay Hands23 (`cart_hands.py`, mặc định cùng model hành động)

Hands23 (Cheng, Shan et al., NeurIPS 2023) là model ảnh tĩnh. Mỗi frame, với từng bàn tay, nó cho: tay trái/phải, trạng thái chạm, khung của vật đang tiếp xúc, và vật đó đang *cầm* hay chỉ *chạm*.

- **Chạy:** khoảng 4 frame/s mỗi camera và chỉ khi có người. Trên server, model chạy ở một luồng riêng, nên vòng 15 fps của camera không phải chờ ~150 ms. `cart_video.py` chạy inline để lần nào cũng ra cùng kết quả. Model dùng fp16, cạnh ngắn 480.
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

**Vẽ** (giao diện `ItemTrails` và clip `cart_follow.draw` vẽ giống nhau):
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

`--no-actions` (server) dùng lại luật cũ; `cart_video.py --actions` để thử offline (ghi thêm `<video>.actions.jsonl`: điểm của mọi lần chấm).

## Món hàng ở bất cứ đâu (`--surfaces anywhere`, mặc định trên server)

Môi trường đích là phòng lab: đồ có thể nằm trên bàn, trên tủ, trên kệ. Server mặc định coi **cả khung hình là một mặt đặt đồ**, nên không cần vẽ vùng kệ (`CartTracker(anywhere=True)`, `cart_video.py --anywhere`):

- Một lần **với tay** là cánh tay duỗi ra ở bất cứ đâu, với cùng điều kiện như trước: cổ tay chắc, cách hông ≥ 0,5 thân, khuỷu ≥ 110° khi hông bị che.
- Khi tay rút về, chỗ tay vừa với được so trước/sau (Lab + SSIM): có món mất thì là `pick`, có món đúng màu xuất hiện thì là `placed` (chứ không phải "trả lên kệ").
- Đường đi của món chỉ hiện **sau khi** đã xác nhận lấy, và hiện cả đoạn tính từ lúc tay rời chỗ đó. Ở chế độ này mỗi lần duỗi tay đều mở một lần kiểm, phần lớn không lấy gì, nên không vẽ đường tạm để tránh line hiện rồi mất.
- Lần đặt xuống mà luật theo tay đã bắt rồi thì lúc so trước/sau chỗ đó không bị đếm thêm thành lần lấy mới.

`--surfaces zones` giữ cách cũ: chỉ trong các vùng kệ của camera, dùng cho video cửa hàng UCF-Crime.

## Theo vật thể sau khi lấy (`cart_follow.py`, mặc định trên server)

Sau mỗi lần lấy (sự kiện `pick`), món hàng được theo tiếp:

| Bước | Cách làm |
|---|---|
| Đường đi | Món hàng nằm ở đầu bàn tay đã lấy nó (cổ tay đẩy thêm 0,35 cẳng tay). Đường đi bắt đầu từ chỗ lấy trên kệ, cộng các vị trí tay từ lúc tay rời kệ (lấy lại từ lịch sử, vì `pick` chỉ được xác nhận sau ~1 s). Khi màu món hàng hiện ở tay kia thì đi theo tay kia. Mỗi điểm là trung vị 5 vị trí tay gần nhất; điểm nhảy xa hơn 1,5 chiều dài thân bị bỏ (khung xương nhảy, không phải món hàng). |
| Đặt xuống | Tay đứng yên ≥ 0,3 s ở ngoài kệ: giữ lại ảnh nền của chỗ đó (ảnh nền toàn khung, chỉ cập nhật ở chỗ không có người che). Tay rời đi (hoặc mất dấu) thì so chỗ đó lúc này với ảnh nền: đổi ≥ 8 % điểm ảnh, sau 1 s vẫn còn đổi (món hàng nằm yên), và khi biết màu món hàng thì điểm ảnh mới phải mang màu đó → `placed`, điểm kết thúc là tâm phần đã đổi. Không đổi, hoặc 6 s không nhìn thấy lại → bỏ, tiếp tục theo tay. |
| Kết thúc khác | Trả lên kệ (`returned`, tại chỗ trên kệ), thanh toán (`paid`), người mang ra khỏi hình (`gone`), hai tay trống mà không thấy đặt xuống (`lost`, tại vị trí cầm cuối cùng). |

Trong lúc một chỗ vừa rời tay còn chờ phân xử, giỏ hàng không kết luận "tay trống". Món đã `placed` không còn tính là món mở, nên đặt hàng xuống ở chỗ không có vùng kệ không còn bị tính là "tay trống".

Server gửi các món này trong `items` của mỗi frame (đường đi chuẩn hoá 0–1, tối đa 80 điểm; đường đã kết thúc còn hiện `--item-keep` giây). Mỗi hành trình được cắt thành một clip (`trigger: "item"`), từ 1 s trước lúc lấy tới 2 s sau lúc đặt, đường đi được vẽ lên video. Video của `cart_video.py` cũng vẽ đường đi.

### Có model nhìn thấy chính món hàng (`cart_vision.py`, mặc định bật)

| Bước | Model / phương pháp | Vai trò |
|---|---|---|
| 1. Tay cầm vật, vật ở đâu | Khung xương (cổ tay) + so kệ trước/sau (`cart_shelf`) cho **lúc** lấy; **YOLOE-11s prompt-free** (Wang et al., 2025) tìm khung + mặt nạ vật trong vùng quanh bàn tay, cắt từ **frame gốc** (không phải bản 640 px) | Chọn khung gần đầu bàn tay nhất, cỡ bằng một món hàng (0,06–0,8 chiều dài thân), mang màu đã rời kệ |
| 2. Khung chính xác | Mặt nạ của chính YOLOE-seg; **SAM 2.1 tiny** (Ravi et al., 2024), prompt bằng khung, chỉ khi mặt nạ YOLOE thiếu hoặc vô lý | Mặt nạ món hàng → khung khít + tâm. SAM ~150 ms trên RTX 4050 laptop nên **chỉ chạy khi cần và lúc đặt xuống**, không chạy mỗi frame |
| 3. Theo từng frame | **VitTrack** (OpenCV Zoo, 2023), ONNX 0,7 MB, ~5 ms/frame trên CPU | Khung món hàng mỗi frame kèm điểm tin cậy. Điểm < 0,3, hoặc khung đang di chuyển mà cách tay > 1,5 chiều dài thân → bỏ, 1 s sau tìm lại |
| 4. Đặt xuống, nằm yên | **Nền kép** (Porikli et al., "Robust Abandoned Object Detection Using Dual Foregrounds", 2008) | Khung đứng yên ≥ 1 s, tay cách khung ≥ 0,6 chiều dài thân ≥ 0,4 s, và ≥ 25 % điểm ảnh trong khung là "static foreground" (khác nền chậm, đã thuộc nền nhanh) → `placed`; SAM cho chỗ món hàng nằm |

Khi có khung, đường đi là tâm khung món hàng thay vì đầu bàn tay. Khi chưa có khung (model không tìm thấy, tracker mất dấu) thì quay về cách dùng bàn tay ở trên. Server gửi thêm `box` (khung món hàng) và `label` (tên YOLOE đoán) trong `items`.

**Vì sao chọn như vậy (đã thử trên máy này):**
- Hand–object detector của Shan et al. (CVPR 2020) cần Faster R-CNN biên dịch CUDA cho PyTorch cũ, không chạy được trên Windows/torch 2.6.
- YOLO-World và YOLOE có prompt cần CLIP cài từ git. Bản prompt-free không cần text encoder (từ vựng 4585 lớp có sẵn).
- SAM 2 cho mỗi frame quá chậm (154 ms fp16), nên giao việc theo từng frame cho VitTrack.

**Trọng số** nằm ở `back-end/model/` (không commit, trừ `yolov8n-pose.pt`): `yoloe-11s-seg-pf.pt`, `sam2.1_t.pt` (ultralytics tự tải theo tên), `vittrack.onnx` (tự tải từ OpenCV Zoo nếu thiếu, kiểm SHA-256). Máy demo không có mạng: chạy trước `python shopcart/cart_vision.py --fetch`. Server đổi thư mục bằng `--model-dir`. Tắt model: server và `cart_video.py`: `--no-item-models`.

**Đo trên Shoplifting001 (320x240):** model tìm ra khung cho cả 4 món được lấy, nhưng tracker hay mất dấu vì món hàng chỉ vài pixel, và tên YOLOE đoán thường sai ("mechanical fan", "waistband"). Vì vậy tên chỉ hiện kèm dấu "?". Camera 720p trở lên sẽ tốt hơn nhiều.

Hạn chế: món đã đặt xuống mà bị nhặt lên lại ở ngoài vùng kệ thì không được theo tiếp (chỉ lấy từ vùng kệ mới mở hành trình). Tay đứng yên trên một món khác cùng màu rồi rời đi có thể bị hiểu là đặt xuống.

## Các khối của `cart.py`

Mỗi người (một track id của một camera) có danh sách các món đã lấy.

| Bước | Module | Cách làm |
|---|---|---|
| Lấy hàng (`--no-actions`) | `cart_shelf.py` | Giữ ảnh nền, che phần người theo khung xương. Mỗi lần vươn tay, so chỗ đó trước và sau. Thay đổi phải còn nguyên sau 0,8 s mới được tính, để không nhầm với tay áo lướt qua. |
| Màu món hàng | `cart_palette.py` | Các pixel biến mất khỏi chỗ lấy chính là món hàng. Lấy tối đa 3 màu Lab, kênh L giảm một nửa để bớt nhạy với ánh sáng. |
| Đang cầm? | `cart.py` | So vùng bàn tay (sau cổ tay) với màu món hàng. Phải khác màu tay trống và màu quần áo của chính người đó, học lúc họ chắc chắn không cầm gì. |
| Trả hàng | `cart.py` | Chỗ lấy thay đổi và **có thêm** màu của một món đã lấy: món đó đã được trả lại (`returned`). |
| Tay trống | `cart.py` | Cả hai tay thấy rõ, ở ngoài vùng lấy, không mang màu món hàng, liên tục 1 s, và không còn lượt với tay nào chờ phân xử: đường đi kết thúc ở chỗ cầm cuối cùng (`hands_empty`, `lost`). |
| Thanh toán | `cart.py` | Chân đứng trong vùng `checkout`: các món đang cầm coi như đã trả tiền (`paid`). |
| Mất id | `cart.py` | Nếu một id mới xuất hiện gần chỗ một người đang cầm món vừa mất id (≤ 3 s) và mặc cùng màu áo, các món được chuyển sang id mới. |

Không kết luận "tay trống" khi khung bao người chạm mép phần ảnh có nội dung (đã trừ dải đen letterbox và viền đen khi warp), vì đó là lúc người đang đi ra khỏi hình. Chỉ nối lại id khi màu áo giữa hai track khớp nhau.

## Chạy

```powershell
cd E:\KLTN\back-end\shopcart
$py = "E:\KLTN\back-end\.venv\Scripts\python.exe"
& $py cart_selftest.py                                         # 17 tình huống tổng hợp, không cần GPU
& $py cart_video.py VIDEO --actions --anywhere                 # như server chạy mặc định
& $py cart_video.py VIDEO --start 10 --end 60 --quiet          # chỉ in bảng tổng kết
```

**Camera rung hoặc cầm tay:** thêm `--stabilize`. Mỗi frame được căn về frame đầu tiên bằng điểm đặc trưng ORB và homography, nên vùng phải vẽ theo frame đầu tiên. Viền đen sinh ra khi warp được coi là chỗ camera không nhìn thấy.

Kết quả nằm trong `out/`:

- `<video>.cart.mp4`: video có vẽ khung người (vàng khi đang cầm món), nhãn `#id [món:trạng thái]`, vòng tròn ở chỗ lấy và đường đi của từng món như trên giao diện.
- `<video>.events.jsonl`: các sự kiện `pick`, `pick?`, `touch`, `returned`, `hands_empty`, `rejoin`, `handover`, `paid`, `placed`, `carried_out`, `left`, `end`.
- `<video>.actions.jsonl` (với `--actions`): điểm PICK / PUT của mọi lần VideoMAE chấm.

Vùng lấy hàng và vùng thanh toán của từng video (dùng khi không có `--anywhere`) nằm trong `zones.json`, toạ độ chuẩn hoá 0–1.

## Hạn chế

- Video độ phân giải thấp (UCF-Crime 320x240): một món hàng chỉ còn vài pixel, màu dễ trùng với áo. Camera 720p trở lên tốt hơn nhiều.
- Chỗ lấy bày dày đồ nhỏ, cộng với người đứng che phía trước, làm phép so trước/sau có nhiễu (chỉ ảnh hưởng chế độ `--no-actions`).
- Nối id dựa trên vị trí và màu áo. Hai người mặc giống nhau đứng sát nhau vẫn có thể bị trộn.
- Bóc hàng rồi để vỏ lại chỗ cũ thì chỗ đó trông như cũ, nên không bắt được.
- Camera đặt sau lưng: thân người hay che tay, Hands23 mất vật; khi đó VideoMAE bắt lấy/đặt và đường đi đứng yên trong lúc bị che.
