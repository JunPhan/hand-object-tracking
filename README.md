# Hand–object tracking — theo dõi đồ vật qua camera

Đồ án tốt nghiệp. Đây là hệ thống camera kiểu đầu ghi (NVR) cho phòng lab. Server tự đọc các camera RTSP cùng lúc. Khi một người cầm một món đồ lên (trên bàn, tủ hay kệ), server theo món đó:

- đánh dấu chỗ nó bị lấy đi;
- vẽ đường đi trong lúc nó được cầm;
- đánh dấu chỗ nó được đặt xuống hoặc bị mang ra khỏi hình;
- cắt một clip cho mỗi hành trình.

Một người và một món giữ nguyên id khi đi từ camera này sang camera khác. Trình duyệt chỉ để xem, và để quản lý camera, clip, cảm biến IoT và tài khoản.

## 1. Tổng quan về hệ thống

### Giới thiệu tổng quan

Phòng lab là nơi nhiều người dùng chung một kho đồ: dụng cụ, linh kiện, thiết bị đo, bo mạch, cáp. Đồ nằm ở khắp nơi (trên bàn, trong tủ, trên kệ) và được cầm lên, mang đi, đặt lại suốt ngày. Người phụ trách lab cần một hệ thống tự trả lời được câu hỏi: **ai đã lấy món nào, mang đi đâu, và đặt xuống ở đâu**. Hệ thống phải làm được việc đó mà không bắt mọi người ghi sổ, không dán thẻ lên từng món, và không phải tua lại hàng giờ video.

Hệ thống dùng chính các camera IP sẵn có của phòng.
- Server tự đọc camera suốt ngày đêm.
- Khi có người cầm một món lên, server theo món đó: đánh dấu chỗ lấy, vẽ đường đi trong lúc món được cầm, đánh dấu chỗ món được đặt xuống hoặc bị mang ra khỏi hình.
- Mỗi hành trình được cắt thành một clip ngắn có vẽ sẵn đường đi.

Hệ thống cũng giúp người phụ trách lab làm việc nhanh hơn:
- Xem lại một lần lấy đồ chỉ mất vài giây, thay vì tua hàng giờ video.
- Nhận tin Telegram khi có chuyện đáng chú ý: đồ bị mang ra ngoài, có người lấy đồ ngoài giờ, nhiệt độ hoặc độ ẩm trong phòng vượt ngưỡng an toàn cho thiết bị.
- Quản lý camera, cảm biến và tài khoản trên một trang web.

## 2. Vision, Scope và Stakeholders

### 2.1. Tình huống giả định

Phòng lab A101 của một khoa Công nghệ thông tin có khoảng 10-20 sinh viên và nghiên cứu viên ra vào mỗi ngày, cùng vài trăm món đồ dùng chung: bo mạch, cảm biến, camera, cáp, dụng cụ. Phòng đã có camera IP, nhưng camera chỉ ghi hình.
- **Tìm đồ mất nhiều công:** việc mượn trả dựa vào sổ tay và sự tự giác. Đồ hay bị để sai chỗ, hoặc bị mượn mà không trả. Mỗi lần thiếu một món, người phụ trách phải hỏi từng người hoặc tua lại video của cả ngày.
- **Dán thẻ không khả thi:** việc dán thẻ RFID hay mã QR cho từng món đã được cân nhắc. Cách này tốn công dán, phải mua thêm đầu đọc, và đồ nhỏ hoặc đồ mới mua thường bị bỏ sót.
- **Rủi ro về môi trường:** máy chạy GPU cả ngày làm phòng nóng lên; mùa nồm thì độ ẩm cao, dễ làm hỏng mạch điện tử.

Người phụ trách lab vì vậy đặt ra yêu cầu xây dựng một hệ thống:
- dùng lại camera sẵn có;
- tự nhận ra lúc lấy và lúc đặt đồ;
- lưu bằng chứng xem lại nhanh;
- báo khi có chuyện bất thường;
- chạy trên một máy tính trong phòng, không gửi hình người ra ngoài nếu không cần.

### 2.2. Vision

Xây dựng một hệ thống camera thông minh cho phòng lab:
- **Đồ đạc:** biết ai đã cầm món nào lên, mang đi đâu, đặt ở đâu, kèm clip xem lại được trong vài giây. Không gắn thẻ lên đồ, không vẽ vùng trước.
- **Môi trường:** biết nhiệt độ và độ ẩm của phòng.
- **Cảnh báo:** chỉ báo những điều đáng biết.
- **Triển khai:** chạy thời gian thực trên phần cứng phổ thông, và tôn trọng quyền riêng tư của người trong phòng.

### 2.3. Scope

**a. In Scope (Trong phạm vi)**

- Đọc nhiều camera RTSP cùng lúc, 24/7. Webcam USB dùng được để demo.
- Phát hiện lúc một món đồ được **cầm lên** và lúc được **đặt xuống**, ở bất kỳ đâu trong khung hình.
- Theo **đường đi** của món trong tay. Đánh dấu chỗ đặt xuống, hoặc lúc món bị mang ra khỏi hình.
- **Nhận lại người và món qua nhiều camera:** mỗi người, mỗi món có một id dùng chung. Hành trình qua nhiều camera được ghép thành một clip.
- **Clip cho mỗi hành trình:** có vẽ đường đi. Người xem đánh giá Đúng / Sai.
- Ghi **vị trí món đồ** theo từng frame ra CSV để phân tích.
- **Cảm biến IoT:** nhiệt độ và độ ẩm từ ESP32 qua Wi-Fi, cùng các cảm biến giả lập để demo (cửa, chuyển động, cổng từ, cân kệ).
- **Thông báo Telegram:**
  - đồ bị mang ra khỏi mọi camera;
  - có người lấy đồ ngoài giờ;
  - nhiệt độ hoặc độ ẩm vượt ngưỡng, rồi trở lại bình thường;
  - camera hoặc cảm biến mất kết nối;
  - tin tóm tắt cuối ngày.
- **Trang web:**
  - lưới camera trực tiếp, chọn được số ô và kéo thả để đổi chỗ;
  - event log;
  - trang Clips;
  - quản lý camera, cảm biến, thông báo và tài khoản, có phân quyền.

**b. Out of Scope (Ngoài phạm vi)**

- **Xác định danh tính thật** (tên, mã số sinh viên) và nhận diện khuôn mặt: id người chỉ là số ẩn danh.
- **Biết món đồ "là gì":** hệ thống không có danh mục thiết bị. Mỗi lần lấy là một món được đánh số; tên loại do model đoán chỉ để tham khảo.
- **Thay thế hoàn toàn quy trình mượn trả** có ký nhận và đền bù.
- **Chức năng camera nâng cao:** điều khiển PTZ (xoay, nghiêng, zoom) và tự dò camera qua ONVIF.
- **Ứng dụng di động riêng:** trên điện thoại dùng trình duyệt và Telegram.
- **Đăng nhập ở phía server.** Server hiện chỉ phục vụ giao diện trên chính máy chạy nó (127.0.0.1). Đây là việc tiếp theo trước khi mở giao diện ra mạng LAN.

### 2.4. Stakeholders

- **Người phụ trách lab** (quản lý thiết bị)
  - Muốn biết đồ đang ở đâu và ai đã lấy.
  - Nhận cảnh báo khi đồ bị mang ra ngoài, khi có người lấy đồ ngoài giờ, khi phòng quá nóng hoặc quá ẩm.
- **Trợ giảng / kỹ thuật viên**
  - Theo dõi màn hình camera.
  - Xem lại và đánh giá clip là Đúng hay Sai.
- **Sinh viên, nghiên cứu viên dùng lab**
  - Là những người được ghi hình.
  - Cần được biết phòng có camera, và hình của họ không bị dùng sai mục đích.
  - Có lợi khi tìm lại đồ thất lạc.
- **Quản trị hệ thống (Admin)**
  - Thêm và cấu hình camera, cảm biến, người nhận thông báo.
  - Quản lý tài khoản và phân quyền.
  - Vận hành server.
- **Ban quản lý khoa / trường**
  - Đặt quy định về việc lắp camera và lưu giữ dữ liệu cá nhân trong phòng lab.
- **Nhóm phát triển (đồ án)**
  - Cần dữ liệu để đo độ chính xác và cải thiện hệ thống: clip được đánh giá, CSV vị trí, video có đáp án ghi tay.

## 3. Khảo sát hệ thống, xác định người dùng và yêu cầu

### 3.1. Tìm hiểu các hệ thống liên quan

Để xây dựng hệ thống, đồ án đã tham khảo các nhóm giải pháp sau.

| Hệ thống | Làm được gì | Thiếu gì cho bài toán này |
|---|---|---|
| **Ứng dụng của camera / đầu ghi** (Tapo, Ezviz, Hikvision iVMS…) | Ghi hình, phát hiện chuyển động hoặc phát hiện người, báo qua điện thoại | Chỉ biết "có người", không biết món nào bị cầm lên và mang đi đâu |
| **NVR mã nguồn mở** (Frigate…) | Ghi hình, phát hiện vật thể theo loại (người, xe…), clip theo sự kiện | Phát hiện vật đứng trong hình, không biết vật đang nằm trong tay ai; không có khái niệm lấy / đặt |
| **Quản lý tài sản** (Snipe-IT, RFID, mã QR) | Danh mục thiết bị, ghi mượn / trả, biết món nào đang cho ai mượn | Phải dán thẻ và quét tay mỗi lần; không ghi lại lần chỉ dời đồ sang chỗ khác |
| **Cửa hàng không thu ngân** (Amazon Just Walk Out) | Biết ai lấy món nào khỏi kệ | Cần rất nhiều camera, kệ có cảm biến cân và danh mục hàng cố định, không hợp cho phòng lab |
| **Shopformer** (CVPR 2025 Workshops) [14] | Phát hiện trộm trong cửa hàng chỉ từ khung xương người | Không nhìn thấy món đồ. Khi dựng lại và đánh giá, AUC chỉ khoảng 0,49 trên PoseLift (theo cửa sổ 12 frame; `front-end/plan/plan.md` §7.14) |

**Nhận xét chung:**
- Các hệ thống sẵn có hoặc chỉ biết *có người*, hoặc cần *gắn thẻ* lên đồ.
- Shopformer cho thấy chỉ nhìn tư thế người thì không đủ: phải nhìn **chính món đồ trong tay**.
- Các model gần đây làm được việc này mà vẫn chạy được trên một GPU laptop:
  - Hands23 (2023): biết bàn tay nào đang cầm vật;
  - YOLOE (2025): tìm vật bất kỳ mà không cần danh sách loại vật cho trước;
  - OSNet-AIN (ReID): nhận lại người qua nhiều camera.

Đề tài vì vậy chuyển từ hướng "phát hiện trộm từ dáng người trong cửa hàng" sang hướng "theo hành trình của từng món đồ trong phòng lab". Phần Shopformer và các cảnh báo kiểu cửa hàng đã được gỡ khỏi repo này; lịch sử còn trong repo cũ `Shopformer-reconstruction`.

### 3.2. Xác định các nhóm người dùng

Quyền của từng nhóm nằm trong một bảng duy nhất: `front-end/src/domain/permissions.ts`.

**3.2.1. Admin (quản trị hệ thống, người phụ trách lab)**
- Mọi quyền của Operator và Viewer.
- Thêm, sửa, bật tắt, xoá camera và cảm biến; lấy token cho thiết bị ESP32.
- Xoá clip.
- Chọn người nhận và loại tin Telegram.
- Quản lý tài khoản và phân quyền.

**3.2.2. Operator (trợ giảng, kỹ thuật viên)**
- Xem màn hình camera trực tiếp và event log.
- Xem clip và đánh giá Đúng / Sai.
- Xem cảm biến; bấm "Trigger now" trên cảm biến giả lập khi demo.

**3.2.3. Viewer (người được xem)**
- Xem màn hình camera trực tiếp, danh sách camera và cảm biến.
- Xem và tải clip.

**3.2.4. Người nhận thông báo (không cần tài khoản web)**
- Một chat Telegram (một người hoặc một nhóm) do Admin thêm vào.
- Mỗi người nhận chọn loại tin, có ảnh hay chỉ chữ, và giờ im lặng.

### 3.3. Yêu cầu

**Yêu cầu chức năng**

1. **Lấy / đặt đồ:** nhận ra lần lấy và lần đặt đồ chỉ từ hình ảnh, không gắn thẻ, không vẽ vùng trước.
2. **Hành trình của món:** theo đường đi của món trong tay. Kết thúc khi món được đặt xuống hoặc bị mang ra khỏi hình. Nếu người mang món quay lại trong vòng 60 giây thì nối tiếp hành trình cũ.
3. **Qua nhiều camera:** giữ id người và id món qua nhiều camera, và ghép hành trình thành một clip.
4. **Lưu trữ:** lưu clip kèm mô tả và đánh giá Đúng / Sai; tự xoá clip cũ sau 30 ngày, trừ clip đã đánh dấu Đúng.
5. **Cảm biến:** nhận số đo từ cảm biến, báo khi vượt ngưỡng cao hoặc thấp và khi trở lại bình thường.
6. **Thông báo:** gửi Telegram theo loại tin. Mỗi loại tin cho mỗi camera hoặc cảm biến chỉ gửi tối đa một lần trong mỗi khoảng chờ chống spam.
7. **Quản lý:** quản lý camera, cảm biến, thông báo và tài khoản trên web, có phân quyền.

**Yêu cầu phi chức năng**

- **Hiệu năng:** 2 camera trên một laptop RTX 4050. Hình trên màn hình theo đúng tốc độ camera gửi (25 fps); phần phân tích theo kịp ít nhất khoảng 10 fps.
- **Độ chính xác:** đo được bằng đáp án ghi tay (`tools/score.py`). Kết quả hiện có: 6/6 lần lấy và 6/6 lần đặt trên video lab.
- **Độ tin cậy:**
  - Camera mất kết nối thì tự nối lại.
  - Một frame xử lý lỗi không làm dừng camera.
  - Restart server không làm mất id người và vẫn đếm tiếp số món trong ngày.
- **Riêng tư và bảo mật:**
  - Mọi xử lý chạy trên máy trong lab.
  - Không nhận diện khuôn mặt, không lưu tên người.
  - Mật khẩu camera không bao giờ hiện trên giao diện.
  - Thư mục `data/` không bao giờ được commit.
  - Thiết bị cảm biến phải gửi kèm token riêng.
- **Dễ dùng:** chỉ cần trình duyệt. Mọi nút bị khoá đều ghi lý do. ESP32 chỉ cần nạp code một lần, mang qua lại giữa các nơi vẫn tự tìm được server.
- **Mở rộng:** thêm camera hoặc cảm biến ngay trên giao diện. Thiết bị mới chỉ cần gửi số đo theo đúng một giao thức HTTP.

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
- `.venv/`, `third_party/`, `data/` và `.env` không có trong repo. Trên máy mới: tạo venv như trên, chép `back-end/third_party/` (và `.env` nếu dùng Telegram) từ máy cũ rồi build detectron2 lại. Lỗi `.venv\Scripts\python.exe : The module '.venv' could not be loaded` nghĩa là chưa tạo venv hoặc đang không đứng trong `back-end/`.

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
| `report_charts.py --camera "Camera 3"` | Vẽ biểu đồ cho báo cáo từ `data/positions` và `data/clips.json` (giờ lấy đồ, thời gian cầm, cách kết thúc, heatmap chỗ lấy / đặt, đường đi, khoảng cách lấy → đặt, nguồn điểm, mật độ điểm, clip Đúng / Sai, hành trình mỗi id người) ra `data/report/*.png`, kèm `summary.md` ghi số liệu |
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
