# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Tổng quan

Frontend React (đồ án tốt nghiệp) cho hệ thống theo dõi đồ vật qua camera trong phòng lab. Khi một người cầm một món đồ lên (ở bất cứ đâu: bàn, tủ, kệ), server theo món đó: vẽ đường đi trong lúc nó được cầm, và đánh dấu chỗ nó được đặt xuống. Mỗi hành trình là một clip. Model chính cho hành động tay là **Hands23** (tay nào đang cầm vật, vật ở đâu: lúc lấy, lúc đặt); YOLOE + VitTrack cho khung của vật, OSNet-AIN nhận lại người qua camera. VideoMAE và SAM 2.1 từng dùng, đã gỡ ngày 2026-11-19 (Hands23 một mình bắt đủ trên video lab, VideoMAE đoán nhầm nhiều). Không có cảnh báo bất thường (model Shopformer và các luật cảnh báo cửa hàng đã được gỡ khỏi repo ngày 2026-11-17).

Mô hình kiểu NVR:
- **Server tự giám sát các camera 24/7:** đọc RTSP (hoặc webcam USB cắm vào máy server để demo), chạy các model và ghi clip ra ổ đĩa.
- **Trình duyệt chỉ để xem:** lưới camera, đường đi của đồ vật, clip; quản lý camera, cảm biến và tài khoản. Đóng tab không làm dừng gì. **Không** có inference nào ở trình duyệt.

Mục tiêu triển khai: 2 camera RTSP cùng lúc (cùng chia một GPU; Hands23 hết GPU trước); webcam USB chỉ để demo.

Server: `E:\KLTN\back-end\server.py` (WebSocket, mặc định `ws://127.0.0.1:8765`), cùng các package `nvr/` (`cameras.py` camera + clip, `store.py` file dữ liệu, `sensors.py` cảm biến IoT), `pose/` (`engine.py` pose trên GPU, `skeleton.py` hình học thân người), `tracking/` (theo đồ vật; `following.py` nối vào server) và `tools/` (`record_camera.py` ghi một hay nhiều camera cùng lúc, `run_video.py`, `run_cameras.py` chạy offline nhiều camera, `score.py` chấm điểm theo đáp án ghi tay, `export_trt.py` build engine TensorRT cho pose, `selftest.py`, chạy từ `back-end/`). Trọng số pose và các model nhìn món hàng nằm trong `E:\KLTN\back-end\model` (`yolov8n-pose.pt`, YOLOE / VitTrack / OSNet-AIN tự tải khi thiếu hoặc tải trước bằng `python -m tracking.item_models --fetch`); Hands23 cần detectron2 build vào venv và weights trong `back-end/third_party/` (không commit, xem `back-end/tracking/README.md`). Chạy bằng Python 3.12 với các gói trong `requirements.txt` (torch CUDA, ultralytics, PyAV, websockets); venv sẵn có `E:\Shopformer\Shopformer\.venv` cũng dùng được:

```powershell
E:\Shopformer\Shopformer\.venv\Scripts\python.exe E:\KLTN\back-end\server.py
```

Tham số server (đầy đủ trong docstring đầu file và `--help`):
- Người: `--conf` 0.4 (ngưỡng phát hiện người).
- Theo đồ vật (mặc định bật): `--no-follow` để tắt (chỉ còn pose); `--no-item-models` để chỉ dùng bàn tay (không YOLOE / VitTrack); `--item-keep` 120 (giây món đã xong còn hiện chấm); `--item-path-keep` 3 (giây đường đi của món đã xong còn hiện); `--item-label` `Item moved` (nhãn clip); `--no-cross-camera` để id người / món theo từng camera (không ReID, không ghép clip hành trình); `--reid-model` `x0_25` (OSNet-AIN nhẹ nhất; `x1_0` phân biệt người mặc giống nhau tốt hơn chút); `--debug-identity` in mọi quyết định id người; `--pose-trt` (pose chạy bằng engine TensorRT do `tools/export_trt.py` build). Id người được lưu ở `data/identities.npz` (mỗi phút và khi tắt), bật lại vẫn nhớ. Vị trí món đang cầm được ghi mỗi frame vào `data/positions/<ngày>.csv` (cột và lý do chọn: `back-end/tracking/README.md`); `--no-log-positions` để tắt..
- Gỡ lỗi: `--debug-timing` (mỗi 5 s in fps và ms từng bước của mỗi camera).
- Của hệ thống: `--camera-fps` 15 (fps phân tích mỗi camera), `--display-fps` 25 (fps hình trên Monitor, tới mức camera gửi; Camera 3 chỉnh lên 25 fps ngày 2026-11-19, đo được 24,6; ring và clip vẫn theo `--camera-fps` cho đỡ RAM và dung lượng file), `--clip-seconds` 10 (clip cảm biến), `--clip-max-seconds` 180, `--max-cameras` 2 (số camera được bật cùng lúc; server từ chối bật thêm, `cameras.json` cũ có nhiều camera bật hơn thì chỉ chạy 2 cái đầu), `--keep-days` 30 (tự xoá clip cũ, trừ clip đã đánh giá Correct), `--data-dir` (mặc định `E:\KLTN\back-end\data`), `--batch-wait-ms` 4, `--model-dir`, `--device`, `--host`, `--port`.

- **Thông báo Telegram (`nvr/notify.py`):** token `TELEGRAM_BOT_TOKEN` trong `back-end/.env` (không commit; mẫu `back-end/.env.example`). Gửi (nhiệt độ / độ ẩm: "Nhiệt độ cao … (trên ngưỡng 32 °C)", rồi "đã về bình thường (vượt ngưỡng 25 phút)"; thiết bị cảm biến không có số đo quá `offlineMinutes` thì báo mất kết nối như camera; tóm tắt cuối ngày có thấp nhất / cao nhất / số phút vượt ngưỡng của từng cảm biến): món bị mang ra khỏi mọi camera (clip + nút Đúng/Sai, ghi review như trang Clips; gửi sau 60 s, bỏ nếu món đã quay lại trong tay ai đó ở một camera: `GONE_CONFIRM_S`), lấy đồ ngoài giờ, cảm biến kích hoạt, sự cố hệ thống (camera mất hình, ổ đĩa, server bật/dừng), tóm tắt cuối ngày. Không gửi từng lần lấy/đặt. Người nhận, loại tin, ảnh hay chỉ chữ, giờ im lặng, khoảng chờ chống spam: trang **Notifications** (`/notifications`, quyền `notify.manage`, chỉ admin), lưu ở `data/notify.json`. Request: `get_notify`, `save_notify {settings}`, `test_notify {recipientId?}`.
- **Riêng tư (`nvr/privacy.py`, từ 2026-12-17):** ảnh và clip gửi qua Telegram được làm mờ khuôn mặt; clip lưu trên server thì **không** (là bằng chứng để người phụ trách xem lại). Vị trí mặt lấy từ keypoint mũi / mắt / tai của pose (không thêm model; không thấy mặt thì vùng trên vai, không có keypoint thì phần trên khung người). Mỗi frame của ring / clip mang thêm `faces` (`(t, jpeg, items, faces)`); `encode_segments` ghi `<clip>.faces.json` cạnh MP4 (xoá clip thì xoá theo); lúc gửi Telegram làm một bản mờ `<clip>.telegram.mp4` rồi xoá. Frame không biết mặt ở đâu (phân tích cũ hơn 2 s) bị làm mờ cả hình; clip không có file faces thì chỉ gửi chữ. **Nhật ký truy cập clip:** mỗi lần mở, đánh giá (cả từ Telegram), xoá clip (cả tự xoá sau `--keep-days`, người `system`) ghi vào `data/clip_access.jsonl` (giữ 5000 dòng; cùng người mở lại cùng clip trong 60 s chỉ ghi một lần); tên là tài khoản trình duyệt gửi lên (server chưa có đăng nhập). Admin xem ở nút `Access log` trang Clips (quyền `clips.audit`).

Dữ liệu server nằm ở `data/cameras.json` (có mật khẩu RTSP dạng rõ, phải bảo vệ thư mục này), `data/clips.json`, `data/clips/<camera>/<ngày>/*.mp4`, `data/sensors.json`, `data/sensor_events.jsonl` và `data/recordings/` (video ghi bằng `tools/record_camera.py`).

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

Chưa có test framework cho front-end. Verify bằng cách chạy server + `pnpm dev`. Không có chế độ mock cho phần phát hiện: cần server (GPU) đang chạy. Back-end có `python tools/selftest.py` (không cần GPU) và `python tools/run_video.py VIDEO` (chạy offline trên một video), chạy từ `back-end/`.

Test không cần camera thật: MediaMTX (`rtsp://…:8554`) cộng mỗi camera một lệnh `ffmpeg -re -stream_loop -1 -i video.mp4 -c:v libx264 -g 30 -f rtsp rtsp://127.0.0.1:8554/shopN`. Nên có `-g` ngắn: `-c:v copy` với GOP dài làm server chờ keyframe tới ~10 s.

## Kiến trúc — ranh giới cách ly

```
src/api/        mọi network I/O: serverClient (kết nối lâu dài tới server), wsClient (phiên test connection),
                AppApi (auth/users = mock localStorage; cameras/clips = server) — không nơi nào khác được gọi
src/capture/    useCanvasFeed (ảnh JPEG → MediaStream cho preview của Test connection)
src/domain/     type + luật thuần dùng chung (User, Camera, Clip, TrackedItem, permissions.ts, cameras.ts), không I/O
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
  - operator: xem Monitor, xem và đánh giá clip.
  - viewer: xem Monitor, xem camera, xem cảm biến, xem / tải clip.
  - Chỉ admin thêm / sửa / bật tắt / xoá camera, cảm biến và xoá clip.
  - Admin và operator được bấm `Trigger now` trên cảm biến giả lập (`sensors.test`, để demo).
- **`api/appApi.ts` (`AppApi`):**
  - `auth` và `users` là `mock/mockAppApi.ts`, lưu localStorage (`anomaly.users`, `anomaly.sessions`, `anomaly.session`). Mật khẩu SHA-256 + salt; lần đầu seed `admin` / `admin123`.
  - Mock tự kiểm tra các luật an toàn: không xoá / khoá / hạ quyền chính mình; luôn còn ≥ 1 admin đang hoạt động; tài khoản bị khoá không đăng nhập được; mật khẩu ≥ 8 ký tự; username `a–z0–9._-`, 3–32 ký tự.
  - `cameras` và `clips` là `server/serverAppApi.ts`, gọi server qua `serverClient`. Trước mỗi lời gọi đều kiểm tra quyền bằng `requireSession(permission)` của mock (server chưa kiểm tra).
- **`CameraRegistryProvider`:** giữ danh sách camera từ server và `health` từng camera (`state` connecting/live/error/disabled, `error`, `fps`, `recording`). Tải lại khi có `cameras_changed` hoặc nối lại kết nối; cập nhật `health` theo `camera_status`.
- **`WallProvider`:** log 100 dòng mỗi camera: đổi trạng thái camera; tiếng Việt ngắn, cùng chữ với nhãn trên hình: món được lấy (`Món 12 lấy · #4 · trái`, amber), đặt xuống (`Món 12 đặt lại · #4 · phải · cầm 0:25`, xanh `placed`), mang ra (`Món 7 mang ra · #4 · cầm 1:10`, đỏ), mang vào từ camera khác (`Món 7 vào từ Laptop Webcam · #4`; theo `item_event` của server); clip đã lưu kèm từng món (`Lưu clip · 15s · Món 12 #4 đặt lại 0:07`, `còn cầm` khi clip hết mà món còn trong tay; ≤ 3 món); trạng thái camera (`Camera chạy`, `Đang kết nối…`, `Đã tắt`); cảm biến gắn camera kích hoạt / thôi. `EventLog` cuộn được, mới nhất ở trên. Hình không đi qua provider này: chỉ các ô đang hiện trên màn hình mới nhận hình (`useCameraFeed`), và trang nói cho server biết cần hình camera nào (`useWatchCameras` → `watch`).
- **`SensorProvider`** (`features/sensors/`, nằm trong `ClipLibraryProvider`): danh sách cảm biến, reading trực tiếp (`live[id]`: status, triggered, latest, history 150), log sự kiện 200 dòng. Sidebar dùng `triggeredCount`.
- **`ClipLibraryProvider`:** danh sách clip từ server, cập nhật theo `clip_saved` / `clip_changed` / `clip_deleted`, dùng chung cho trang Clips, "Saved clips" ở chế độ phóng to, cột Clips của trang Cameras và số chưa đánh giá cạnh menu Clips.
- **Mật khẩu camera IP không bao giờ hiện ra UI.** Server gửi URL dạng `rtsp://user:***@…`; bảng chỉ hiện host (`IP · 10.0.0.5:554`); lưu lại mà vẫn để `***` nghĩa là giữ mật khẩu cũ. Server che mật khẩu trong log và thông báo lỗi. Test connection của camera đã lưu gửi kèm `cameraId` để server tự điền lại mật khẩu.

### Luồng dữ liệu (phía server, mỗi camera)

1. **Đọc camera.** `cameras.StreamSource` chạy trên thread riêng: RTSP qua FFmpeg TCP (timeout mở 8 s, đọc 5 s) hoặc `usb:N` qua DirectShow. Chỉ giữ frame mới nhất; rớt thì tự nối lại. Mật khẩu có `@` (hay `/ ? #`) được mã hoá `%40` khi lưu (`store.encode_credentials`; `cameras.json` cũ được sửa một lần lúc server khởi động), vì `redact` chỉ cắt tới `@` đầu tiên.
   - **Watchdog (`CameraWorker._watch`, mỗi 1 s):** camera đang live mà 4 s không có frame phân tích xong thì nói lý do: camera không gửi hình → `connecting` ("The camera sent no picture…"); hình vẫn về nhưng phân tích chậm → vẫn `live`, lý do nằm trong `error` ("The analysis is behind…"). `CameraTile`: `connecting` hoặc `error` (luồng rớt, server đang thử lại) mà đã có hình thì giữ hình cuối mờ đi (không đen); `live` kèm `error` thì hiện dải báo trên hình.
   - Một frame phân tích lỗi (engine, `following.apply`) chỉ bị bỏ qua: trạng thái `error` tới frame tốt kế tiếp, traceback in tối đa mỗi 30 s. Vòng `run()` mà vẫn dừng bất thường thì in lỗi và tự chạy lại sau 3 s.
2. **Hai vòng lặp mỗi camera.** `CameraWorker._show` lấy mọi frame camera gửi (tối đa `--display-fps`; đo Camera 3 ở 25 fps: Monitor 23,7 fps): nén JPEG, gửi lên Monitor, vào ring / clip (bước 5, 6), vẽ đè kết quả phân tích mới nhất (`latest`; `boxes` cũ hơn 1 s thì bỏ, `items` giữ). `CameraWorker.run` phân tích nhanh nhất GPU theo kịp, tối đa `--camera-fps` (engine chung, bước 3–4) và quyết định clip bắt đầu / kết thúc. Hình không bao giờ chờ model: GPU bận thì khung người và đường đi trễ hơn hình 1–2 frame, hình vẫn mượt (đo với phân tích giả 3,5 fps: Monitor vẫn 13 fps). `fps` trong `status` là fps **phân tích**.
3. **GPU theo lượt (`engine.Engine`).** Mỗi lượt gom frame mới nhất của mọi nguồn và chạy YOLOv8n-pose một lần cho cả nhóm (CUDA stream ưu tiên cao), rồi mỗi camera cập nhật `BYTETracker` riêng. Số đo trên RTX 4050 Laptop: 4 frame gộp 19 ms (từng cái 53 ms).
4. **Theo đồ vật (`following.apply`, mặc định; `--no-follow` để tắt).** Chạy `item_tracker.ItemTracker` của `back-end/tracking/` ngoài luồng GPU, trên bản thu nhỏ rộng tối đa 640 (các model nhìn món hàng cắt từ frame gốc). Luật và số đo xem `back-end/tracking/README.md`.
   - **Qua nhiều camera (`tracking/identity.py`, mặc định):** một `Registry` chung cho mọi camera. `trackId` trong `boxes` và `items` là id của người trên mọi camera, nhận lại bằng ReID OSNet-AIN (`tracking/reid_model.py`). Trong lúc đang nhìn một người mới thì `trackId` là `null`, giao diện hiện `#…`. Id món cũng chung cho mọi camera. Người xem đọc **số trong ngày** `no` (Món 1, 2, 3… theo thứ tự được lấy lần đầu hôm nay; `following.DayNumbers`, lưu `data/day_numbers.json`, restart giữa ngày vẫn đếm tiếp, món đang đi lúc nửa đêm giữ số cũ): có trong `items`, `item_event`, item của clip, nhãn trên hình / video clip, event log, mô tả clip, Telegram (`itemNo()` ở front-end; clip cũ không có `no` thì hiện id). Món đang cầm thì camera nào thấy người cầm cũng theo nó (`from`: camera nó đến từ). Đặt xuống ở một camera thì kết thúc ở mọi camera (`endedIn`).
   - **Model bàn tay (`hand_model.py`, Hands23):** khoảng 4 frame/s mỗi camera, trên luồng riêng, chỉ khi có người. Bắt đầu cầm = lấy (ở chỗ vật bị lấy đi); đường đi theo tâm khung vật; thôi cầm (chỉ khi thấy bàn tay trống) = đặt xuống ở chỗ vật nằm. Không thấy tay (bị thân che) thì không kết luận, đường đi theo bàn tay. Một lần "lấy" đúng chỗ món người khác đang cầm (trong 1 s gần nhất, gần hơn 1 thân người hoặc 1 cạnh dài khung vật) là chính món đó, không phải món mới (`item_tracker._held_by_twin`): model pose hay khoanh một cánh tay thò vào từ ngoài hình thành 2–4 người cùng lúc (23/11: một cái bình ra 3 món); món chuyển sang người đang cầm (sự kiện `handover`). **Chạm chứ không lấy** (`follow._touched`, **tắt mặc định**: `follow.Params.touch = False`; ngày 23/11 khi bật, 43–60 % số món biến mất giữa chừng, phần lớn là lần lấy thật, so với ~10 % trước đó): lúc lấy, server nhớ vùng quanh khung vật Hands23 thấy đầu tiên (nới mỗi phía nửa cạnh: vật thường được thấy khi đã nhấc lên, khung nằm trên chỗ nó nằm) như nền nhanh (~2 s) và nền chậm (~13 s) thấy trước khi tay tới. Lần đầu món đã ra khỏi vùng đó và vùng đó lộ ra (≥ 60 %): nếu số điểm ảnh khác trước (so với nền nhanh **hoặc** nền chậm) < 15 % diện tích khung vật thì vật vẫn nằm nguyên: chỉ là chạm, món bị bỏ hẳn (sự kiện `touched`, không đường đi, không clip; camera khác cũng bỏ qua `identity.touched`). Chỉ xét một lần (≤ 15 s sau lúc lấy). Nghi ngờ thì tính là lấy: thà sót một lần chạm còn hơn mất một hành trình thật (23/11: bản đầu so đúng khung vật, điện thoại bị nhấc lên khỏi chỗ trước khi Hands23 thấy, nên bị tính là chạm, mất clip). Số món trong ngày của món bị bỏ thì bị nhảy qua.
   - **Đồ ở bất cứ đâu:** cả khung hình là mặt đặt đồ (bàn, tủ, kệ), không có vùng nào phải vẽ.
   - **Model nhìn món hàng (`item_models.py`):** YOLOE-11s prompt-free tìm khung món hàng cạnh bàn tay khi Hands23 chưa có khung (mặt nạ YOLOE-seg làm khít khung), VitTrack (OpenCV, CPU) theo khung mỗi frame, khởi động lại mỗi lần Hands23 thấy vật.
   - **Theo vật thể (`follow.py`):** đường đi theo khung vật (Hands23, rồi VitTrack), hoặc theo đầu bàn tay khi chưa có khung (trung vị 5 frame, bỏ điểm nhảy). Kết thúc: `placed` (đặt xuống), `gone` (mang ra khỏi hình). Clip của bản cũ còn có thể mang `returned` / `paid` / `lost`. Gửi trong `items` của mỗi frame.
5. **Gửi hình.** Mọi frame (không chỉ frame đã phân tích) được nén JPEG (rộng tối đa 960) và gửi `camera_frame` + JPEG cho các trình duyệt đang xem camera đó. Mỗi kết nối chỉ giữ frame mới nhất: máy xem chậm thì bỏ frame chứ không trễ dần. JSON gửi đi và ghi ra đĩa dùng `store.json_default` (số numpy như khung `float32` của YOLOE → số thường). Một message không gửi được chỉ bị bỏ (in 5 lần đầu), không bao giờ làm dừng `Viewer._pump`: trước đây một khung `float32` làm dừng pump của mọi trình duyệt đang xem, Monitor đơ tới khi tải lại trang.
6. **Clip.** Server giữ khoảng 10 s JPEG gần nhất (kèm `items` lúc đó), mọi frame của `_show`, lấy đều tới `--camera-fps` (15; `cameras.Rate`), nên clip đủ 15 fps cả khi phân tích chậm (`_feed` thêm frame; `_track_clip` trên frame phân tích quyết định bắt đầu / kết thúc).
   - **Clip hành trình:** khi có món đang được cầm, clip bắt đầu từ 1 s trước lúc lấy và chạy tới 3,5 s sau khi mọi món trong clip kết thúc (qua 3 s món còn "đang lắng": clip kết thúc ở chỗ món nằm đã chốt) (dài tối đa `--clip-max-seconds`). Đường đi được vẽ lên video (`follow.draw`, giống `ItemTrails`). Clip có `trigger: "item"`, `items` (`id, trackId, state, certain, pickOffsetMs, endOffsetMs, path, end, name, colour`) và `description` tiếng Việt ("Món 1 (người #4, bottle xanh lá): lấy lúc 0:01, đặt lại lúc 0:07"). `name`: tên YOLOE đặt cho món nhiều lần nhất (`follow.py`, prompt-free, hay sai); `colour`: màu chính, một từ tiếng Việt (`following.item_colour`: trung vị Lab ở 60 % giữa khung món, chroma < 8 là đen / xám / trắng; lúc món được cầm, một màu có sắc (không tính đen / xám / trắng / cam / nâu, là những gì khung lệch sang tóc, tay, bóng thấy) xuất hiện ≥ 25 % số lần nhìn thì thắng, không thì màu thấy nhiều nhất: `main_colour`). Cả hai là đoán, chỉ clip từ 2026-11-23 mới có.
   - **Clip hành trình qua nhiều camera (`ClipJoiner`):** clip của các camera có chung một món đang trên đường được giữ lại, rồi ghép thành một clip khi hành trình xong. Clip cắt sang camera đang thấy món trong tay, tên camera in ở góc hình. Clip có thêm `cameraIds` và `parts` (`[{cameraId, cameraName, offsetMs}]`); trang Clips hiện "Cam A → Cam B" với nút nhảy tới từng đoạn, và lọc theo camera nào trong clip cũng khớp.
   - **Clip cảm biến:** cảm biến gắn camera kích hoạt thì cắt clip dài `--clip-seconds`, từ 3 s trước (`trigger: "sensor"`, `sensorName`). Nếu camera đang ghi clip hành trình, clip đó được ghi thêm tên cảm biến.
   - Clip sau không chồng hình lên clip trước. Mã hoá MP4 H.264 bằng PyAV, `--camera-fps` (15) cố định, rồi server gửi `clip_saved`. Tắt / xoá camera hoặc tắt server giữa chừng: đoạn đã ghi vẫn được lưu.

### Cảm biến IoT (`nvr/sensors.py`)

- **6 loại:** `door`, `motion` (PIR), `eas_gate` (cổng từ), `shelf_weight` (cân kệ), `temperature`, `humidity` (%RH). Nhãn và đơn vị nằm ở `domain/sensors.ts`, khớp `TYPES` trong server.
- **Hợp đồng reading, dùng chung mọi nguồn:** topic `anomaly/sensors/<id>`, payload `{"value": number | bool, "unit"?, "battery"?: 0-100, "ts"?: ms}`. `parse_reading` quyết định `triggered` theo loại:
  - `door`, `motion`, `eas_gate`: `value` true là kích hoạt.
  - `shelf_weight`: kích hoạt khi cân nhẹ hơn mức nền ≥ `threshold` g (mặc định 150). Mức nền tự theo độ trôi chậm và việc bày thêm hàng.
  - `temperature`: kích hoạt khi > `threshold` °C (mặc định 35), hết khi xuống dưới `threshold` − 1 °C.
  - `humidity`: kích hoạt khi > `threshold` % (mặc định 70) hoặc < `thresholdLow` % (mặc định 30, để trống = không có), hết khi vào lại trong ngưỡng 3 % (`HYSTERESIS`: không bật tắt liên tục quanh ngưỡng). `temperature` cũng có `thresholdLow` (mặc định không có).
  - Nhiệt độ / độ ẩm chỉ bắt đầu hoặc hết báo sau **2 lần đọc liên tiếp** cùng kết quả (`CONFIRM_READINGS`: DHT11 thỉnh thoảng đọc lệch một lần). Reading và event mang `alarm`: `high` | `low`.
- **Nguồn dữ liệu (`feed`):**
  - `sim`: server tự giả lập thiết bị, cứ `intervalS` giây gửi một reading; nút `Trigger now` giữ trạng thái kích hoạt trong 4 s.
  - `external`: thiết bị thật. ESP32 trên Wi-Fi gửi `POST http://<máy server>:8766/sensors/<id>` với header `X-Sensor-Token` và payload ở trên (`nvr/sensor_http.py`, mặc định bật ở `--sensor-http 0.0.0.0:8766`, tắt bằng `--sensor-http off`; cổng này chỉ nhận số đo, WebSocket vẫn chỉ ở 127.0.0.1). Mỗi cảm biến có `token` riêng (tạo khi lưu, `sensors.json` cũ được thêm lúc khởi động), không gửi trong `list_sensors`; form sửa cảm biến hỏi `get_sensor_token {id}` → `{token, url}` để hiện địa chỉ và token. Sketch Arduino: `firmware/esp32-lab/` (nhiệt độ + độ ẩm DHT11 chân 13 qua thư viện MKL_DHT, hai cảm biến `temperature` / `humidity`, cảm biến để "" trong secrets.h thì không gửi; `secrets.h` không commit): lưu nhiều mạng Wi-Fi (`WiFiMulti`, vào mạng nào bắt được) và tự tìm server: broadcast UDP `LAB-SENSORS?` tới cổng `--sensor-http`, server trả `LAB-SENSORS <địa chỉ> <cổng>` (địa chỉ theo tuyến về thiết bị, máy có nhiều card mạng vẫn đúng); đổi Wi-Fi hoặc gửi lỗi thì tìm lại. Nạp một lần, mang qua lại nhà / Lab không nhập lại. Một bridge trên chính máy server vẫn có thể gửi `{"type":"sensor_reading", sensorId, payload}` qua WebSocket.
  - Quá 3 `intervalS` không có reading thì chuyển offline. Chưa có broker MQTT; bridge chỉ việc chuyển mỗi message MQTT thành message trên.
- **Sự kiện:** triggered / cleared / offline / online được ghi vào `sensor_events.jsonl` (giữ 500 dòng gần nhất).
- **Cảm biến gắn camera (`cameraId`):** khi kích hoạt, camera đó cắt clip (xem Clip ở trên). Xoá camera thì các cảm biến đang gắn với nó tự bỏ liên kết.

### Protocol WebSocket (khớp `back-end/server.py`)

- **Request / reply:** request có `requestId`; server trả `{"type":"reply", requestId, ok, data | error}`. Các request:
  - `list_cameras` → danh sách camera kèm `status`.
  - `list_usb` → `[{index, name, usedBy}]`: camera trên máy server theo đúng thứ tự `usb:N` (DirectShow, chỉ liệt kê, không bật camera; camera ảo như điện thoại qua Windows Virtual Camera cũng có).
  - `save_camera {camera}` → tạo mới khi không có `id`; khi sửa, trường nào không gửi thì giữ nguyên; `***` giữ mật khẩu cũ; `tone {brightness, contrast, saturation, warmth, tint}` (-100..100, toàn 0 thì bỏ).
  - `preview_tone {id, tone | null}` → hiện màu đó trên camera đang chạy, không lưu (`null`: về màu đã lưu); `auto_tone {id}` → `{warmth, tint}` cân bằng trắng từ hình hiện tại.
  - `delete_camera {id}`.
  - `watch {cameraIds}` → thay toàn bộ danh sách camera kết nối này đang xem.
  - `list_clips`; `get_clip {id, by}` → reply `{size, mimeType}` rồi **một** message binary MP4 (`by`: tài khoản đang xem, cho nhật ký truy cập).
  - `review_clip {id, review, reviewedBy}` (`review`: `pending` | `confirmed` = Correct | `false_alarm` = Wrong), `delete_clip {id, by}`, `delete_clips {ids, by}` → `{deleted, kept}` (xoá nhiều clip, một lần ghi `clips.json`; clip đã đánh giá Correct được giữ lại, nằm trong `kept`).
  - `list_clip_access {limit?}` → nhật ký truy cập clip, mới nhất trước: `[{at, user, action: view|review|delete, clipId, clip, detail}]` (`ClipAccess`).
  - `list_sensors` → cảm biến kèm `topic`, `status`, `triggered`, `latest`, `history`.
  - `save_sensor {sensor}`, `delete_sensor {id}`, `trigger_sensor {id}` (chỉ cảm biến giả lập), `list_sensor_events`.
  - `sensor_reading {sensorId, payload}` (gửi kèm `requestId` hoặc không đều được).
  - `get_sensor_token {id}` → `{token, url}` (url `null` khi server chạy với `--sensor-http off`).
- **Server tự đẩy xuống:**
  - `camera_frame {cameraId, frameIndex, timestampMs, boxes, items}` + JPEG binary. `items`: `[{id, trackId, state: held|placed|gone, certain, pickT, endT, path: [[x, y]…] (0–1, ≤ 80 điểm, điểm cuối là món hàng lúc này khi đang cầm; món đã xong quá `--item-path-keep` (3 s) thì path rỗng), end, moved (luôn true: món chưa rời chỗ lấy quá nửa thân người thì server không gửi, không đánh số, không mở clip; đặt lại tại chỗ mà chưa từng rời thì bỏ hẳn, sự kiện `still`), settling (vừa buông: khung còn theo món thêm 3 s, `follow.Params.settle_s`, rồi mới chốt chỗ nằm và gọi tên; nhãn `settling`), placeUnsure (đặt xuống nhưng ở khung cuối và cạnh đường tay không có gì mới: không biết món nằm đâu; chấm rỗng kèm nhãn `placed?` khi còn đường đi, rồi không vẽ nữa), box (khung món hàng [x1, y1, x2, y2] hoặc null), label (tên model đoán ở lần nhìn mới nhất, có thể sai), name (tên đoán nhiều lần nhất), colour (màu chính, đoán), colourNow + swatch (chữ màu và màu đo được `#rrggbb` ở lần nhìn mới nhất, `following.measure_colour`: ô màu nhỏ cạnh nhãn món đang cầm để kiểm bằng mắt), from (camera món được mang vào từ đó, hoặc null), endedIn (camera nơi hành trình kết thúc, hoặc null)}]` (`TrackedItem` ở `domain/types.ts`).
  - `camera_status {cameraId, status}` (`state`, `error`, `fps`, `width`, `height`, `recording`, `lastFrameAt`).
  - `cameras_changed`, `clip_saved {clip}`, `clip_changed {clip}`, `clip_deleted {id}`.
  - `item_event {cameraId, event {t, type: pick|placed|carried_out|carried_in, item, person, x, y, fromCamera}}`: cho event log của Monitor (`pick?` chưa chắc thì không gửi).
  - `sensor_reading {reading, triggered}`, `sensor_status {sensorId, status}`, `sensor_event {event}`, `sensors_changed`.
- **Test connection** (kết nối riêng, `wsClient`): `start_session {source: {kind: rtsp|usb, url, cameraId?}}` → `session_started`, rồi `stream_frame` + JPEG, `error`; `end_session`.
- **Box:** `x1,y1,x2,y2,conf` chuẩn hoá 0–1, `trackId` (id người chung mọi camera, `null` khi chưa nhận ra), `keypoints` (17 × [x, y, conf] chuẩn hoá). `timestampMs` là đồng hồ server.
- **Hiển thị:** `CameraTile` vẽ JPEG lên canvas và đặt hộp, skeleton, đường đi trên một "stage" đúng tỉ lệ khung hình (container query units), nên toạ độ 0–1 khớp tuyệt đối với hình.

Cấu hình frontend (`api/config.ts`, đọc từ `.env`; danh sách đầy đủ trong `.env.example`): `VITE_WS_URL` (server).

## Design "Watchfloor"

Style console NVR. Token màu được khai báo trong `@theme` của `src/index.css` (Tailwind v4, không có `tailwind.config.js`): `console`, `plate`, `line`, `ink`, `dim`, `amber`, `alarm`, `placed` (xanh, chỉ cho chỗ món hàng được đặt xuống); font duy nhất IBM Plex Mono. Dùng tên token (`bg-console`, `text-amber`), không dùng mã hex.

Quy tắc từ spec:
- Border 1px, không bo góc, không shadow/gradient.
- Amber cho món đang được cầm (đường đi, khung, số món đang cầm trên OSD) và một action chính trên mỗi màn hình. `alarm` cho lỗi và chỗ món bị lấy đi.
- Chỉ animate: chấm live nhấp nháy, vẽ lại sparkline, và khung / chấm của món hàng trượt 150 ms giữa hai frame phân tích (`ItemTrails` `GLIDE`: server phân tích ~8 frame/s mỗi camera, hình chạy tới 25). Tôn trọng `prefers-reduced-motion`.
- Phải có đủ các state: server không kết nối được (StatusBar đỏ, danh sách camera báo lỗi rồi tự hồi phục), camera đang kết nối, lỗi camera (kèm lý do, server vẫn thử lại), camera tắt, chưa có hình.
- Dưới ~760px (`md`) lưới còn 1 cột, cột bên phải xếp dưới, event log thu còn 3 dòng.
- Copy: câu chủ động, sentence case; chỉ label 10px mới viết hoa.
- **Không có nút "chết".** Nút không dùng được phải nói lý do:
  - Hành động phụ thuộc trạng thái dùng `Button disabledReason="…"`. Nút trông như bị khoá nhưng vẫn focus được, hiện lý do khi rê chuột (`title`) và trong bong bóng khi bấm (`role="status"`).
  - Form không khoá nút submit. Bấm thì kiểm tra rồi báo lỗi ngay dưới ô (`Field error=`).
  - `disabled` thuần chỉ dùng lúc đang gửi request, kèm nhãn nói đang làm gì (`Saving…`, `Connecting…`).
  - Select bị khoá thì có hint / chữ giải thích bên cạnh. Phím tắt không làm được thì cũng báo.
  - Lý do dùng chung đặt ở `domain/` (ví dụ `unwatchableReason(camera)`), để các nút nói giống nhau.

## Tính năng hiện có

- **Trang Monitor**
  - Lưới camera: `Layout` Auto (1 / 2 / 2×2 / 3×3 theo số camera) hoặc cố định 1 / 2 / 4 / 9 ô; ô thừa là ô trống (thả camera vào được). Camera không có ô (layout nhỏ hơn số camera) hiện tên ở mục `No tile` trên thanh View, kéo lên một ô để đổi chỗ, và không nhận hình (`watch` chỉ gồm camera có ô). `Off cameras` Show / Hide: ẩn camera đang tắt.
  - Kéo thả ô để đổi thứ tự; bàn phím: Alt+←/→ trên ô. Thứ tự, layout, ẩn camera tắt lưu theo trình duyệt (`localStorage` `anomaly.wall`, `wallPrefs.ts`); camera mới thêm xếp cuối, camera đang ẩn giữ chỗ cũ.
  - Mỗi ô: hình, skeleton + hộp từng người (`#id`).
  - Vật thể đang được theo (`ItemTrails`), nhãn tiếng Việt ngắn: vòng đỏ có dấu X ở chỗ lấy (kèm nhãn `Món N lấy`, hoặc `Món N vào` khi được mang vào từ camera khác, lúc đang cầm), đường đi amber khi đang cầm kèm khung `Món N · #id · màu` (thêm `· từ <camera>`, `· chưa chắc`) quanh món hàng (đúng cỡ khi model thấy nó), trắng nét đứt khi đã kết thúc; chấm xanh + nhãn `đặt lại` ở chỗ đặt, ô vuông + nhãn `mang ra` khi món bị mang ra khỏi hình. Mỗi trạng thái một nhãn: `đặt lại` (placed), `đang đặt` (settling), `đặt lại?` (placeUnsure), `mang ra` (gone), cùng chữ với bảng Clips (`clipSummary`). Video clip (`follow.draw`) và dòng `Items` của chi tiết clip vẫn dùng tên trạng thái tiếng Anh (`placed`, `settling`, `placed?`, `gone`). Sau 3 s (`--item-path-keep`) server bỏ đường đi của món đã kết thúc, chỉ còn chấm kèm số món (nhãn đầy đủ khi rê chuột). Clip vẽ giống hệt (`follow.draw`).
  - Thanh **View** dưới `StatusBar` (`OverlayToolbar`, `overlayPrefs.ts`): chọn lớp vẽ đè lên hình cho mọi ô. `People` Skeleton / Box / Off; `Item paths` All / Moving (chỉ món đang được cầm) / Off; `Item labels` Full / ID (ID: nhãn chỉ còn số món, vòng chỗ lấy không có nhãn; đông người thì nhãn đầy đủ che kín hình). Nhãn món và nhãn `#id` người luôn chữ 8px. Mặc định Box · All · Full. Lưu theo trình duyệt (`localStorage` `anomaly.overlay`), không ảnh hưởng server hay clip.
  - OSD của ô: tên · vị trí, giờ của frame, `LIVE · 15 FPS` / Connecting / Error / Off, `CLIP` khi đang ghi, số món đang được cầm, độ phân giải.
  - Bấm một ô để phóng to (`?camera=<id>`): kèm `EventLog` và clip của riêng camera đó.
  - `StatusBar`: kết nối server, số camera live / đang bật, tổng frame/s đang phân tích. Bên phải: nhiệt độ / độ ẩm của mọi cảm biến `temperature` / `humidity` đang bật (`Temp · <vị trí> 28.7 °C`; đỏ kèm `over limit` khi vượt ngưỡng, mờ kèm `offline`), bấm vào sang trang Sensors.
- **Sidebar:** chấm amber cạnh Monitor khi có camera live, chấm đỏ cạnh Sensors khi có cảm biến kích hoạt, số clip chưa đánh giá cạnh menu Clips.
- **Trang Clips (`/clips`)**
  - Bảng mọi clip (giờ, camera, cột **Description**: tóm tắt một dòng `Món 88 #754 · bottle xanh lá · đặt lại` hoặc `Món 97, 98, 99 +5 · #754, #752` (`domain/clips.ts` `clipSummary`, mô tả đầy đủ khi rê chuột), độ dài, trạng thái đánh giá), video MP4 tải từ server, thông tin, nút đánh giá.
  - **Clip trùng** (`findDuplicates`, tính ở `ClipLibraryProvider`): mọi món của clip đều có trong một clip khác cùng ngày, ở cùng lúc (lúc lấy và lúc kết thúc nằm trong khoảng thời gian của clip kia, lệch ≤ 2 s), và clip kia "lớn hơn" (clip hành trình, rồi nhiều món hơn, rồi dài hơn). Thường là cùng một món được hai camera lưu thành hai clip. Hàng có nhãn `Dup`; chi tiết clip có dòng `Duplicate` kèm nút sang clip được giữ. Cùng id món mà khác lúc (lấy lại sau, mang vào lại) không tính là trùng.
  - Hàng lọc (Search, Camera, Review, When, Day) nằm trên một hàng; tổng số clip (`Clips · N · dung lượng · N not reviewed`) nằm trên hàng lọc; hàng dưới là `Duplicates`, rồi các nút dọn (admin).
  - Dọn trong ngày (admin): ô chọn trên từng hàng (phím X), chọn hết những gì đang hiện, `Select duplicates (N)` (clip trùng trong khung đang lọc, trừ clip Correct), `Delete N clips` (hỏi lại, nói số clip và dung lượng; clip Correct được giữ).
  - Chi tiết clip có dòng `Items`: mỗi món một nút `taken m:ss` và một nút kết thúc (`placed m:ss`, `gone m:ss`, `held` khi clip hết mà món còn trong tay) để tua tới; dòng `Sensor` khi có cảm biến; dòng `Note` (mô tả tiếng Việt).
  - Lọc theo camera / trạng thái / thời gian (`When`, hoặc một ngày `Day`) / trùng (`Duplicates`: Show / Only duplicates / Hide), và ô **Search** (đầu hàng lọc; tìm khi bấm Enter hoặc nút kính lúp, xoá trống ô thì hiện lại mọi clip): mọi từ phải khớp (đầu từ, không dấu: "xanh la" = "xanh lá"; số phải khớp nguyên: `12`, `#754`) với số món, người, tên / màu món, cách kết thúc, camera, cảm biến, mô tả (`clipWords` / `matchesSearch`). Bộ lọc và clip đang chọn nằm trên URL (`?camera=&review=&period=&day=&dup=&q=&clip=`).
  - Đánh giá `Correct` / `Wrong` (server theo đồ vật đúng hay sai; bấm lại để bỏ), ghi người đánh giá và thời điểm. Phím: ↑/↓ hoặc K/J đổi clip, C = Correct, W = Wrong, X = chọn để xoá (admin).
  - Tải clip (`.mp4`), xoá clip (admin).
  - `Access log` (admin, `ClipAccessDialog`): ai đã mở, đánh giá, xoá clip nào, lúc nào (500 dòng gần nhất).
  - Clip của camera đã xoá vẫn giữ tên lúc lưu.
- **Trang Cameras**
  - Danh sách camera, cột Source (`IP · host` hoặc `USB N on the server`), số clip (link sang Clips).
  - Trạng thái sống: Live + fps + clip / Connecting / Error + lý do / Off.
  - Tối đa `MAX_RUNNING_CAMERAS` (2, `domain/cameras.ts`, khớp `--max-cameras`) camera bật cùng lúc: nút `Turn on` bị khoá kèm lý do (`turnOnReason`), camera mới thêm khi đã đủ 2 thì mặc định lưu ở trạng thái Off.
  - Admin: thêm / sửa / bật tắt / xoá. Nguồn RTSP (địa chỉ, `***` giữ mật khẩu) hoặc USB trên server (chọn theo tên thiết bị server liệt kê).
  - Camera đăng ký ở bản cũ (còn trong localStorage `anomaly.cameras` của trình duyệt) hiện banner `Import cameras` (`api/mock/legacyCameras.ts`, `features/cameras/ImportLegacyDialog.tsx`).
  - `Test connection`: server mở đúng nguồn đó trên một kết nối riêng, hiện hình và số người đang thấy.
  - **Màu hình (`Picture colours`, khi sửa camera đang live), cho người không chuyên:** nút `Fix colours` (server tính warmth / tint cho vùng xám, trắng thành xám; cần tường trắng / giấy trong hình), 2 thanh trượt `Brightness` và `Colour` (= warmth), hai đầu ghi chữ (darker/brighter, bluer/warmer), nhấp đúp về giữa; `Undo all` về 0 cả 5 giá trị. Tint, contrast, saturation không có thanh trượt (server vẫn nhận). Hình trực tiếp của camera nằm bên trái (hộp thoại rộng 920 px; `useWatchCameras` + `useCameraFeed`); giữ chuột trên hình (hoặc Space khi hình được focus) xem hình gốc để so. Món đang cầm hiện khung + nhãn trên hình đó, dòng dưới hình ghi màu của nó (`item N · xanh lá ■`; rê chuột lên ô màu thấy màu của lần nhìn mới nhất): cầm một vật màu biết trước để kiểm màu khi chỉnh. Mỗi thay đổi hiện ngay ở đó và trên Monitor (`preview_tone`), chỉ lưu khi bấm Save camera; Cancel trả về màu đã lưu. Server áp màu lên từng frame ngay khi đọc (`nvr/tone.py`, `StreamSource`), nên Monitor, clip và phân tích (màu món hàng) thấy cùng một hình; `tools/record_camera.py` vẫn ghi hình gốc.
  - Nút Monitor mở camera ở chế độ phóng to.
- **Trang Sensors (`/sensors`)**
  - Lưới thẻ cảm biến: loại, tên · vị trí, trạng thái (Online / Triggered / Offline / Waiting / Off), giá trị lớn, sparkline (dạng bậc cho cảm biến bật/tắt), pin, giờ reading cuối, camera sẽ ghi, topic MQTT (với thiết bị thật). Thẻ đang kích hoạt có viền đỏ.
  - Cột `Sensor events` bên phải; sự kiện kích hoạt có link sang camera đang ghi.
  - Admin: thêm / sửa / bật tắt / xoá. Admin và operator: `Trigger now`.
- **Trang Accounts (admin):** thêm, sửa họ tên / quyền, reset mật khẩu, khoá / mở khoá, xoá.
- **Tài khoản:** đăng nhập / đăng xuất / đổi mật khẩu của mình (sidebar).

**Đã bỏ (2026-11-17; còn trong repo cũ `Shopformer-reconstruction`):** model Shopformer và mọi cảnh báo (điểm số, biểu đồ điểm, banner cảnh báo, luật lấy → cất, điểm nghi ngờ của giỏ hàng, liếc camera, clip theo cảnh báo), trang Test video, luật dự phòng "với tay + so bề mặt" (`--no-actions`, `--surfaces`), vùng kệ / vùng checkout và trình vẽ vùng. Đường cũ trình duyệt tự bắt webcam, tự gửi frame và tự ghi clip vào IndexedDB cũng đã bỏ từ trước.

Ngoài phạm vi (plan mục 11): đăng nhập ở server (việc tiếp theo trước khi mở ra LAN), dò camera ONVIF tự động, điều khiển PTZ, upload file video, OTA / firmware ESP32 ngoài sketch DHT mẫu, i18n, inference ở trình duyệt.
