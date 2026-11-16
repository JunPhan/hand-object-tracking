# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Tổng quan

Frontend React (đồ án tốt nghiệp) cho hệ thống theo dõi đồ vật qua camera trong phòng lab. Khi một người cầm một món đồ lên (ở bất cứ đâu: bàn, tủ, kệ), server theo món đó: vẽ đường đi trong lúc nó được cầm, và đánh dấu chỗ nó được đặt xuống. Mỗi hành trình là một clip. Hai model chuyên cho hành động tay: **VideoMAE** fine-tune trên Something-Something v2 (lúc nhặt, lúc đặt) và **Hands23** (tay nào đang cầm vật, vật ở đâu). Không có cảnh báo bất thường (model Shopformer và các luật cảnh báo cửa hàng đã được gỡ khỏi repo ngày 2026-11-17).

Mô hình kiểu NVR:
- **Server tự giám sát các camera 24/7:** đọc RTSP (hoặc webcam USB cắm vào máy server để demo), chạy các model và ghi clip ra ổ đĩa.
- **Trình duyệt chỉ để xem:** lưới camera, đường đi của đồ vật, clip; quản lý camera, cảm biến và tài khoản. Đóng tab không làm dừng gì. **Không** có inference nào ở trình duyệt.

Mục tiêu triển khai: 4 camera RTSP cùng lúc; webcam USB chỉ để demo.

Server: `E:\KLTN\back-end\server.py` (WebSocket, mặc định `ws://127.0.0.1:8765`), cùng các module `sf_engine.py` (pose trên GPU), `sf_cart.py` (theo đồ vật, nạp `back-end/shopcart/`), `sf_cameras.py` (camera + clip), `sf_sensors.py` (cảm biến IoT), `sf_store.py` (file dữ liệu), `sf_body.py` (hình học thân người). Trọng số pose và các model nhìn món hàng nằm trong `E:\KLTN\back-end\model` (`yolov8n-pose.pt`, YOLOE / SAM 2 / VitTrack tự tải khi thiếu hoặc tải trước bằng `python shopcart/cart_vision.py --fetch`); VideoMAE tự tải từ HuggingFace lần đầu; Hands23 cần detectron2 build vào venv và weights trong `back-end/third_party/` (không commit, xem `back-end/shopcart/README.md`). Chạy bằng Python 3.12 với các gói trong `requirements.txt` (torch CUDA, ultralytics, transformers, PyAV, websockets); venv sẵn có `E:\Shopformer\Shopformer\.venv` cũng dùng được:

```powershell
E:\Shopformer\Shopformer\.venv\Scripts\python.exe E:\KLTN\back-end\server.py
```

Tham số server (đầy đủ trong docstring đầu file và `--help`):
- Người: `--conf` 0.4 (ngưỡng phát hiện người).
- Theo đồ vật (mặc định bật): `--no-follow` để tắt; `--no-actions` để quay về luật "với tay + so bề mặt" thay cho VideoMAE + Hands23; `--surfaces anywhere` (mặc định: cả khung hình là mặt đặt đồ) hoặc `zones` (chỉ trong vùng vẽ trên Monitor); `--no-item-models` để chỉ dùng bàn tay (không YOLOE / SAM 2 / VitTrack); `--item-keep` 120 (giây món đã xong còn hiện chấm; đường đi chỉ hiện thêm 15 s); `--item-label` `Item moved` (nhãn clip); `--cart-dir` (mặc định `back-end/shopcart`).
- Gỡ lỗi: `--debug-timing` (mỗi 5 s in fps và ms từng bước của mỗi camera), `--debug-reach` (với `--no-actions`).
- Của hệ thống: `--camera-fps` 15 (fps phân tích mỗi camera; Tapo C200 chỉ gửi 15), `--clip-seconds` 10 (clip cảm biến), `--clip-max-seconds` 180, `--keep-days` 30 (tự xoá clip cũ, trừ clip đã đánh giá Correct), `--data-dir` (mặc định `E:\KLTN\back-end\data`), `--batch-wait-ms` 4, `--model-dir`, `--device`, `--host`, `--port`.

Dữ liệu server nằm ở `data/cameras.json` (có mật khẩu RTSP dạng rõ, phải bảo vệ thư mục này), `data/clips.json`, `data/clips/<camera>/<ngày>/*.mp4`, `data/sensors.json`, `data/sensor_events.jsonl` và `data/recordings/` (video ghi bằng `record_camera.py`).

**Server chưa có đăng nhập:** chỉ nghe `127.0.0.1`, không mở ra LAN khi chưa có đăng nhập ở server. `.gitignore` của back-end bỏ qua `data/`, `.venv/`, `third_party/` và các trọng số tự tải.

Bản thiết kế: [plan/plan.md](plan/plan.md) — lộ trình, ranh giới kiến trúc, design spec "Watchfloor", mục 7.10 là kiến trúc giám sát phía server kèm số đo GPU. Các phần nói về Shopformer và cảnh báo trong plan là lịch sử thiết kế, không còn trong code. Đọc trước khi thay đổi UI hoặc kiến trúc.

## Lệnh

Dùng `pnpm` (repo có `pnpm-lock.yaml`).

```bash
pnpm install
pnpm dev        # Vite dev server
pnpm build      # tsc -b (type-check) rồi vite build
pnpm lint       # eslint .
pnpm preview
```

Chưa có test framework cho front-end. Verify bằng cách chạy server + `pnpm dev`. Không có chế độ mock cho phần phát hiện: cần server (GPU) đang chạy. Back-end có `python shopcart/cart_selftest.py` (không cần GPU) và `python shopcart/cart_video.py VIDEO --actions --anywhere` (chạy offline trên một video).

Test không cần camera thật: MediaMTX (`rtsp://…:8554`) cộng mỗi camera một lệnh `ffmpeg -re -stream_loop -1 -i video.mp4 -c:v libx264 -g 30 -f rtsp rtsp://127.0.0.1:8554/shopN`. Nên có `-g` ngắn: `-c:v copy` với GOP dài làm server chờ keyframe tới ~10 s.

## Kiến trúc — ranh giới cách ly

```
src/api/        mọi network I/O: serverClient (kết nối lâu dài tới server), wsClient (phiên test connection),
                AppApi (auth/users = mock localStorage; cameras/clips = server) — không nơi nào khác được gọi
src/capture/    useCanvasFeed (ảnh JPEG → MediaStream cho preview của Test connection)
src/domain/     type + luật thuần dùng chung (User, Camera, Clip, ShelfZone, permissions.ts, cameras.ts), không I/O
src/features/   auth/, app-shell/ (sidebar), live-monitor/ (lưới camera), clips/, cameras/, sensors/, accounts/
src/components/ui/           component thuần: Button, Dialog, ConfirmDialog, Field/Input/Select, Badge, table.ts
```

Quy tắc bắt buộc:
- `api/` và `capture/` không import lẫn nhau và không import từ `features/`.
- Dữ liệu từ server chỉ vào qua `api/serverClient.ts`. Features dùng nó qua các provider (`CameraRegistryProvider`, `WallProvider`, `ClipLibraryProvider`) và hai hook `useCameraFeed` / `useWatchCameras`. Component trong `components/` chỉ nhận props, không gọi WebSocket hay storage.
- Đổi contract với server chỉ được đụng vào `src/api/*` (và `back-end/server.py`).
- File `.tsx` chỉ export component (lint `react-refresh/only-export-components` ở mức error); hook/helper để trong `.ts`.

### Routes, tài khoản, phân quyền

- **Routes (`App.tsx`):**
  - `/login` công khai. Các route còn lại nằm trong chuỗi `RequireAuth` → `CameraRegistryProvider` → `WallProvider` → `ClipLibraryProvider` → `AppShell` (sidebar + `<Outlet/>`).
  - Quyền theo route: `/monitor` cần `monitor.view`, `/clips` cần `clips.view`, `/cameras` cần `cameras.view`, `/sensors` cần `sensors.view`, `/accounts` cần `users.manage`.
  - Route không đủ quyền thì chuyển về trang nhà của role (`homeFor`: cả ba role đều vào `/monitor`).
- **Bảng quyền duy nhất:** `domain/permissions.ts` (`can(role, permission)`).
  - admin: tất cả.
  - operator: xem Monitor, vẽ vùng (`zones.edit`), xem và đánh giá clip.
  - viewer: xem Monitor (không sửa vùng: ở chế độ phóng to chỉ hiện `Surface zones: N`), xem camera, xem cảm biến, xem / tải clip.
  - Chỉ admin thêm / sửa / bật tắt / xoá camera, cảm biến và xoá clip.
  - Admin và operator được bấm `Trigger now` trên cảm biến giả lập (`sensors.test`, để demo).
- **`api/appApi.ts` (`AppApi`):**
  - `auth` và `users` là `mock/mockAppApi.ts`, lưu localStorage (`anomaly.users`, `anomaly.sessions`, `anomaly.session`). Mật khẩu SHA-256 + salt; lần đầu seed `admin` / `admin123`.
  - Mock tự kiểm tra các luật an toàn: không xoá / khoá / hạ quyền chính mình; luôn còn ≥ 1 admin đang hoạt động; tài khoản bị khoá không đăng nhập được; mật khẩu ≥ 8 ký tự; username `a–z0–9._-`, 3–32 ký tự.
  - `cameras` và `clips` là `server/serverAppApi.ts`, gọi server qua `serverClient`. Trước mỗi lời gọi đều kiểm tra quyền bằng `requireSession(permission)` của mock (server chưa kiểm tra).
- **`CameraRegistryProvider`:** giữ danh sách camera từ server và `health` từng camera (`state` connecting/live/error/disabled, `error`, `fps`, `recording`). Tải lại khi có `cameras_changed` hoặc nối lại kết nối; cập nhật `health` theo `camera_status`.
- **`WallProvider`:** log 50 dòng mỗi camera (đổi trạng thái camera, clip đã lưu, cảm biến gắn camera kích hoạt / thôi). Hình không đi qua provider này: chỉ các ô đang hiện trên màn hình mới nhận hình (`useCameraFeed`), và trang nói cho server biết cần hình camera nào (`useWatchCameras` → `watch`).
- **`SensorProvider`** (`features/sensors/`, nằm trong `ClipLibraryProvider`): danh sách cảm biến, reading trực tiếp (`live[id]`: status, triggered, latest, history 150), log sự kiện 200 dòng. Sidebar dùng `triggeredCount`.
- **`ClipLibraryProvider`:** danh sách clip từ server, cập nhật theo `clip_saved` / `clip_changed` / `clip_deleted`, dùng chung cho trang Clips, "Saved clips" ở chế độ phóng to, cột Clips của trang Cameras và số chưa đánh giá cạnh menu Clips.
- **Mật khẩu camera IP không bao giờ hiện ra UI.** Server gửi URL dạng `rtsp://user:***@…`; bảng chỉ hiện host (`IP · 10.0.0.5:554`); lưu lại mà vẫn để `***` nghĩa là giữ mật khẩu cũ. Server che mật khẩu trong log và thông báo lỗi. Test connection của camera đã lưu gửi kèm `cameraId` để server tự điền lại mật khẩu.

### Luồng dữ liệu (phía server, mỗi camera)

1. **Đọc camera.** `sf_cameras.StreamSource` chạy trên thread riêng: RTSP qua FFmpeg TCP (timeout mở/đọc 8 s) hoặc `usb:N` qua DirectShow. Chỉ giữ frame mới nhất; rớt thì tự nối lại.
2. **Giới hạn tốc độ.** `CameraWorker.run` chỉ lấy frame theo `--camera-fps` rồi gửi vào engine chung.
3. **GPU theo lượt (`sf_engine.Engine`).** Mỗi lượt gom frame mới nhất của mọi nguồn và chạy YOLOv8n-pose một lần cho cả nhóm (CUDA stream ưu tiên cao), rồi mỗi camera cập nhật `BYTETracker` riêng. Số đo trên RTX 4050 Laptop: 4 frame gộp 19 ms (từng cái 53 ms).
4. **Theo đồ vật (`sf_cart.apply`, mặc định; `--no-follow` để tắt).** Chạy `cart.CartTracker` của `back-end/shopcart/` ngoài luồng GPU, trên bản thu nhỏ rộng tối đa 640 (các model nhìn món hàng cắt từ frame gốc). Luật và số đo xem `back-end/shopcart/README.md`.
   - **Model hành động (`cart_action.py`):** VideoMAE fine-tune trên Something-Something v2 xem 2 s video cắt quanh từng bàn tay, mỗi 0,5 s, trên luồng riêng (tiền xử lý trên GPU), và quyết định lúc nào nhặt (PICK ≥ 0,2) và lúc nào đặt (PUT ≥ 0,3). Thiếu gói `transformers` thì server tự quay về luật cũ.
   - **Model bàn tay (`cart_hands.py`, Hands23):** khoảng 4 frame/s mỗi camera, trên luồng riêng, chỉ khi có người. Bắt đầu cầm = lấy (ở chỗ vật bị lấy đi); đường đi theo tâm khung vật; thôi cầm = đặt xuống ở chỗ vật nằm. Nếu VideoMAE cũng báo cùng lần lấy thì chỉ tính một lần; Hands23 không thấy tay thì VideoMAE vẫn tự bắt. Thiếu detectron2 hoặc weights thì server in `[hands] Hands23 off: …` rồi chạy chỉ với VideoMAE. Trên video lab: nhặt 6/6, đặt 6/6.
   - **Đồ ở bất cứ đâu (`--surfaces anywhere`, mặc định):** cả khung hình là mặt đặt đồ, không cần vẽ vùng. Vùng vẽ trên trang Monitor chỉ có tác dụng khi chạy `--surfaces zones`; vùng checkout đánh dấu món đã trả tiền.
   - **Model nhìn món hàng (`cart_vision.py`):** YOLOE-11s prompt-free tìm khung món hàng cạnh bàn tay khi Hands23 chưa có khung, SAM 2.1 tiny làm khít khung (chỉ khi cần và lúc đặt), VitTrack (OpenCV, CPU) theo khung mỗi frame.
   - **Theo vật thể (`cart_follow.py`):** đường đi theo khung vật (Hands23, rồi VitTrack), hoặc theo đầu bàn tay khi chưa có khung (trung vị 5 frame, bỏ điểm nhảy). Kết thúc: `placed` (đặt xuống), `returned` (trả về chỗ cũ), `paid`, `gone` (mang ra khỏi hình), `lost` (tay trống mà không thấy đặt). Gửi trong `items` của mỗi frame.
5. **Gửi hình.** Frame đã phân tích được nén JPEG (rộng tối đa 960) và gửi `camera_frame` + JPEG cho các trình duyệt đang xem camera đó. Mỗi kết nối chỉ giữ frame mới nhất: máy xem chậm thì bỏ frame chứ không trễ dần.
6. **Clip.** Server giữ khoảng 10 s JPEG gần nhất (kèm `items` của frame).
   - **Clip hành trình:** khi có món đang được cầm, clip bắt đầu từ 1 s trước lúc lấy và chạy tới 2 s sau khi mọi món trong clip kết thúc (dài tối đa `--clip-max-seconds`). Đường đi được vẽ lên video (`cart_follow.draw`, giống `ItemTrails`). Clip có `trigger: "item"`, `items` (`id, trackId, state, certain, pickOffsetMs, endOffsetMs, path, end`) và `description` tiếng Việt ("Món 1 (người #4): lấy lúc 0:01, đặt lại lúc 0:07").
   - **Clip cảm biến:** cảm biến gắn camera kích hoạt thì cắt clip dài `--clip-seconds`, từ 3 s trước (`trigger: "sensor"`, `sensorName`). Nếu camera đang ghi clip hành trình, clip đó được ghi thêm tên cảm biến.
   - Clip sau không chồng hình lên clip trước. Mã hoá MP4 H.264 bằng PyAV, 15 fps cố định, rồi server gửi `clip_saved`. Tắt / xoá camera hoặc tắt server giữa chừng: đoạn đã ghi vẫn được lưu.
7. **Vùng.** Lưu trong `cameras.json` theo từng camera (`zones` = mặt đặt đồ, `checkoutZones`), áp ngay cho worker đang chạy. Vẽ ở chế độ phóng to của trang Monitor (nút `Edit zones`, phím N/Z/S/Esc, C đổi loại vùng, toạ độ 0–1 của khung hình).

### Cảm biến IoT (`sf_sensors.py`)

- **5 loại:** `door`, `motion` (PIR), `eas_gate` (cổng từ), `shelf_weight` (cân kệ), `temperature`. Nhãn và đơn vị nằm ở `domain/sensors.ts`, khớp `TYPES` trong server.
- **Hợp đồng reading, dùng chung mọi nguồn:** topic `anomaly/sensors/<id>`, payload `{"value": number | bool, "unit"?, "battery"?: 0-100, "ts"?: ms}`. `parse_reading` quyết định `triggered` theo loại:
  - `door`, `motion`, `eas_gate`: `value` true là kích hoạt.
  - `shelf_weight`: kích hoạt khi cân nhẹ hơn mức nền ≥ `threshold` g (mặc định 150). Mức nền tự theo độ trôi chậm và việc bày thêm hàng.
  - `temperature`: kích hoạt khi > `threshold` °C (mặc định 35).
- **Nguồn dữ liệu (`feed`):**
  - `sim`: server tự giả lập thiết bị, cứ `intervalS` giây gửi một reading; nút `Trigger now` giữ trạng thái kích hoạt trong 4 s.
  - `external`: thiết bị (hoặc bridge MQTT sau này) gửi `{"type":"sensor_reading", sensorId, payload}` qua WebSocket.
  - Quá 3 `intervalS` không có reading thì chuyển offline. Chưa có broker MQTT; bridge chỉ việc chuyển mỗi message MQTT thành message trên.
- **Sự kiện:** triggered / cleared / offline / online được ghi vào `sensor_events.jsonl` (giữ 500 dòng gần nhất).
- **Cảm biến gắn camera (`cameraId`):** khi kích hoạt, camera đó cắt clip (xem Clip ở trên). Xoá camera thì các cảm biến đang gắn với nó tự bỏ liên kết.

### Protocol WebSocket (khớp `back-end/server.py`)

- **Request / reply:** request có `requestId`; server trả `{"type":"reply", requestId, ok, data | error}`. Các request:
  - `list_cameras` → danh sách camera kèm `status`.
  - `list_usb` → `[{index, name, usedBy}]`: camera trên máy server theo đúng thứ tự `usb:N` (DirectShow, chỉ liệt kê, không bật camera; camera ảo như điện thoại qua Windows Virtual Camera cũng có).
  - `save_camera {camera}` → tạo mới khi không có `id`; khi sửa, trường nào không gửi thì giữ nguyên; `***` giữ mật khẩu cũ.
  - `delete_camera {id}`, `set_camera_zones {id, zones, checkout?}` (`checkout` không gửi thì giữ nguyên).
  - `watch {cameraIds}` → thay toàn bộ danh sách camera kết nối này đang xem.
  - `list_clips`; `get_clip {id}` → reply `{size, mimeType}` rồi **một** message binary MP4.
  - `review_clip {id, review, reviewedBy}` (`review`: `pending` | `confirmed` = Correct | `false_alarm` = Wrong), `delete_clip {id}`.
  - `list_sensors` → cảm biến kèm `topic`, `status`, `triggered`, `latest`, `history`.
  - `save_sensor {sensor}`, `delete_sensor {id}`, `trigger_sensor {id}` (chỉ cảm biến giả lập), `list_sensor_events`.
  - `sensor_reading {sensorId, payload}` (gửi kèm `requestId` hoặc không đều được).
- **Server tự đẩy xuống:**
  - `camera_frame {cameraId, frameIndex, timestampMs, boxes, items}` + JPEG binary. `items`: `[{id, trackId, state: held|placed|returned|paid|gone|lost, certain, pickT, endT, path: [[x, y]…] (0–1, ≤ 80 điểm, điểm cuối là món hàng lúc này khi đang cầm; món đã xong quá 15 s thì path rỗng), end, box (khung món hàng [x1, y1, x2, y2] hoặc null), label (tên model đoán, có thể sai)}]` (`TrackedItem` ở `domain/types.ts`).
  - `camera_status {cameraId, status}` (`state`, `error`, `fps`, `width`, `height`, `recording`, `lastFrameAt`).
  - `cameras_changed`, `clip_saved {clip}`, `clip_changed {clip}`, `clip_deleted {id}`.
  - `sensor_reading {reading, triggered}`, `sensor_status {sensorId, status}`, `sensor_event {event}`, `sensors_changed`.
- **Test connection** (kết nối riêng, `wsClient`): `start_session {source: {kind: rtsp|usb, url, cameraId?}}` → `session_started`, rồi `stream_frame` + JPEG, `error`; `set_zones {sessionId, zones, checkout?}`, `end_session`.
- **Box:** `x1,y1,x2,y2,conf` chuẩn hoá 0–1, `trackId`, `keypoints` (17 × [x, y, conf] chuẩn hoá). `timestampMs` là đồng hồ server.
- **Hiển thị:** `CameraTile` vẽ JPEG lên canvas và đặt vùng, hộp, skeleton, đường đi trên một "stage" đúng tỉ lệ khung hình (container query units), nên toạ độ 0–1 khớp tuyệt đối với hình.

Cấu hình frontend (`api/config.ts`, đọc từ `.env`; danh sách đầy đủ trong `.env.example`): `VITE_WS_URL` (server).

## Design "Watchfloor"

Style console NVR. Token màu được khai báo trong `@theme` của `src/index.css` (Tailwind v4, không có `tailwind.config.js`): `console`, `plate`, `line`, `ink`, `dim`, `amber`, `alarm`, `placed` (xanh, chỉ cho chỗ món hàng được đặt xuống); font duy nhất IBM Plex Mono. Dùng tên token (`bg-console`, `text-amber`), không dùng mã hex.

Quy tắc từ spec:
- Border 1px, không bo góc, không shadow/gradient.
- Amber cho món đang được cầm (đường đi, khung, số món đang cầm trên OSD) và một action chính trên mỗi màn hình. `alarm` cho lỗi và chỗ món bị lấy đi.
- Chỉ animate: chấm live nhấp nháy, vẽ lại sparkline. Tôn trọng `prefers-reduced-motion`.
- Phải có đủ các state: server không kết nối được (StatusBar đỏ, danh sách camera báo lỗi rồi tự hồi phục), camera đang kết nối, lỗi camera (kèm lý do, server vẫn thử lại), camera tắt, chưa có hình.
- Dưới ~760px (`md`) lưới còn 1 cột, cột bên phải xếp dưới, event log thu còn 3 dòng.
- Copy: câu chủ động, sentence case; chỉ label 10px mới viết hoa.
- **Không có nút "chết".** Nút không dùng được phải nói lý do:
  - Hành động phụ thuộc trạng thái dùng `Button disabledReason="…"`. Nút trông như bị khoá nhưng vẫn focus được, hiện lý do khi rê chuột (`title`) và trong bong bóng khi bấm (`role="status"`).
  - Form không khoá nút submit. Bấm thì kiểm tra rồi báo lỗi ngay dưới ô (`Field error=`).
  - `disabled` thuần chỉ dùng lúc đang gửi request, kèm nhãn nói đang làm gì (`Saving…`, `Connecting…`).
  - Select bị khoá thì có hint / chữ giải thích bên cạnh. Phím tắt không làm được thì cũng báo (ví dụ `notice` của `useZoneDraft`).
  - Lý do dùng chung đặt ở `domain/` (ví dụ `unwatchableReason(camera)`), để các nút nói giống nhau.

## Tính năng hiện có

- **Trang Monitor**
  - Lưới camera: 2×2 khi có tối đa 4 camera, nhiều hơn thì 3 cột và cuộn.
  - Mỗi ô: hình, skeleton + hộp từng người (`#id`), vùng.
  - Vật thể đang được theo (`ItemTrails`): vòng đỏ có dấu X ở chỗ lấy (kèm nhãn `item N taken` khi đang cầm), đường đi amber khi đang cầm kèm khung `item N · #id` quanh món hàng (đúng cỡ khi model thấy nó), trắng nét đứt khi đã kết thúc; chấm xanh (`placed`) + nhãn `put down here` ở chỗ đặt, ô vuông + nhãn cho các kết thúc khác (`put back`, `paid`, `carried out`, `last seen in hand`). Sau 15 s server bỏ đường đi của món đã kết thúc, chỉ còn chấm kèm số món (nhãn đầy đủ khi rê chuột). Clip vẽ giống hệt (`cart_follow.draw`).
  - Thanh **View** dưới `StatusBar` (`OverlayToolbar`, `overlayPrefs.ts`): chọn lớp vẽ đè lên hình cho mọi ô. `People` Skeleton / Box / Off; `Item paths` All / Moving (chỉ món đang được cầm) / Off; `Zones` On / Off (lúc vẽ vùng thì vùng luôn hiện). Mặc định Box · All · On. Lưu theo trình duyệt (`localStorage` `anomaly.overlay`), không ảnh hưởng server hay clip.
  - OSD của ô: tên · vị trí, giờ của frame, `LIVE · 15 FPS` / Connecting / Error / Off, `CLIP` khi đang ghi, số món đang được cầm, độ phân giải.
  - Bấm một ô để phóng to (`?camera=<id>`): kèm `EventLog` và clip của riêng camera đó; vẽ vùng ở chế độ này.
  - `StatusBar`: kết nối server, số camera live / đang bật, tổng frame/s đang phân tích.
- **Sidebar:** chấm amber cạnh Monitor khi có camera live, chấm đỏ cạnh Sensors khi có cảm biến kích hoạt, số clip chưa đánh giá cạnh menu Clips.
- **Trang Clips (`/clips`)**
  - Bảng mọi clip (giờ, camera, độ dài, số món hoặc `sensor`, trạng thái đánh giá), video MP4 tải từ server, thông tin, nút đánh giá.
  - Chi tiết clip có dòng `Items`: mỗi món một nút `taken m:ss` và một nút kết thúc (`put down m:ss`…) để tua tới; dòng `Sensor` khi có cảm biến; dòng `Note` (mô tả tiếng Việt).
  - Lọc theo camera / trạng thái / thời gian. Bộ lọc và clip đang chọn nằm trên URL (`?camera=&review=&period=&clip=`).
  - Đánh giá `Correct` / `Wrong` (server theo đồ vật đúng hay sai; bấm lại để bỏ), ghi người đánh giá và thời điểm. Phím: ↑/↓ hoặc K/J đổi clip, C = Correct, W = Wrong.
  - Tải clip (`.mp4`), xoá clip (admin).
  - Clip của camera đã xoá vẫn giữ tên lúc lưu.
- **Trang Cameras**
  - Danh sách camera, cột Source (`IP · host` hoặc `USB N on the server`), số vùng, số clip (link sang Clips).
  - Trạng thái sống: Live + fps + clip / Connecting / Error + lý do / Off.
  - Admin: thêm / sửa / bật tắt / xoá. Nguồn RTSP (địa chỉ, `***` giữ mật khẩu) hoặc USB trên server (chọn theo tên thiết bị server liệt kê).
  - Camera đăng ký ở bản cũ (còn trong localStorage `anomaly.cameras` của trình duyệt) hiện banner `Import cameras` (`api/mock/legacyCameras.ts`, `features/cameras/ImportLegacyDialog.tsx`).
  - `Test connection`: server mở đúng nguồn đó trên một kết nối riêng, hiện hình và số người đang thấy.
  - Nút Monitor mở camera ở chế độ phóng to.
- **Trang Sensors (`/sensors`)**
  - Lưới thẻ cảm biến: loại, tên · vị trí, trạng thái (Online / Triggered / Offline / Waiting / Off), giá trị lớn, sparkline (dạng bậc cho cảm biến bật/tắt), pin, giờ reading cuối, camera sẽ ghi, topic MQTT (với thiết bị thật). Thẻ đang kích hoạt có viền đỏ.
  - Cột `Sensor events` bên phải; sự kiện kích hoạt có link sang camera đang ghi.
  - Admin: thêm / sửa / bật tắt / xoá. Admin và operator: `Trigger now`.
- **Trang Accounts (admin):** thêm, sửa họ tên / quyền, reset mật khẩu, khoá / mở khoá, xoá.
- **Tài khoản:** đăng nhập / đăng xuất / đổi mật khẩu của mình (sidebar).

**Đã bỏ:** model Shopformer và mọi cảnh báo (điểm số, biểu đồ điểm, banner cảnh báo, luật lấy → cất, điểm nghi ngờ của giỏ hàng, liếc camera, clip theo cảnh báo) cùng trang Test video (2026-11-17; còn trong repo cũ `Shopformer-reconstruction`). Đường cũ trình duyệt tự bắt webcam, tự gửi frame và tự ghi clip vào IndexedDB cũng đã bỏ từ trước.

Ngoài phạm vi (plan mục 11): đăng nhập ở server (việc tiếp theo trước khi mở ra LAN), dò camera ONVIF tự động, điều khiển PTZ, upload file video, firmware ESP32, i18n, inference ở trình duyệt.
