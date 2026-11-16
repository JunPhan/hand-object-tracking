# Shoplifting Watch — Plan thiết kế

> **Ghi chú (2026-11-17):** hệ thống đã chuyển sang theo dõi đồ vật trong phòng lab (VideoMAE + Hands23, xem `front-end/CLAUDE.md` và `back-end/shopcart/README.md`). Model Shopformer, điểm số và mọi cảnh báo nói tới trong tài liệu này đã được gỡ khỏi code; các phần đó giữ lại làm lịch sử thiết kế và số đo.

Tài liệu thiết kế của frontend. Đọc trước khi thay đổi UI hoặc kiến trúc.

- **v1 (đã xong):** màn giám sát một webcam — bắt camera, gửi backend ML, hiển thị điểm, timeline, log, cảnh báo và bounding box theo style "Watchfloor". Ban đầu dựa trên RTFM (chunk video 2s); nay phát hiện dùng **duy nhất Shopformer**, gửi từng frame (mục 7.7).
- **v2 (plan này):** mở rộng thành web quản lý camera chống trộm — giám sát kèm lưu clip bằng chứng, quản lý camera, cảm biến IoT, tài khoản và phân quyền.

## 1. Context

Frontend React cho đồ án tốt nghiệp, phát hiện trộm đồ bằng [Shopformer](https://arxiv.org/abs/2504.19970) (CVPR 2025, pose-only). Server `E:\KLTN\back-end\shopformer_server.py` (trước đây là `E:\anomaly\Shopformer`, trước nữa nằm trong `Dashboard-model`) chạy Shopformer đúng như `demo/shelf_zone_demo` của repo `E:\Shopformer\Shopformer`: nhận từng frame qua WebSocket, trả về người (hộp, skeleton, điểm) cho frame đó và điểm tổng hợp mỗi giây.

Hiện trạng trước v2: app React 19 + Vite + Tailwind v4 chỉ có một trang, chưa có router, đăng nhập hay DB. Backend chỉ có WS server ML, chưa có server CRUD nào.

v2 thêm 4 trang:
- **Giám sát:** lưu clip 10s khi model báo "Shoplifting?" và trong khoảng thời gian đó không lập lại video tránh bị quá tải dữ liệu.
- **Quản lý camera.**
- **Quản lý cảm biến IoT** (BONUS).
- **Quản lý tài khoản:** thêm, xoá, đổi mật khẩu, phân quyền.

Plan này phân tích từng tính năng, bổ sung phần còn thiếu, ước lượng effort, xếp thứ tự làm từ nhanh đến chậm, và mô tả thiết kế để triển khai lần lượt theo phase.

**Giữ nguyên từ v1:**
- Frontend không làm inference. Nó chỉ chụp frame gửi server và (từ v2) ghi clip bằng `MediaRecorder`.
- Mọi I/O đi qua adapter thay thế được (mục 6), để đổi transport hoặc endpoint mà không phải sửa UI.
- Độ trễ vài giây là chấp nhận được; không yêu cầu phản hồi real-time dưới 1 giây.

## 2. Quyết định thiết kế

- **Data:** làm mock trước (localStorage + IndexedDB, đặt sau interface trong `src/api/`), sau đó chuyển sang FastAPI + SQLite. Đổi qua lại bằng `VITE_DATA_BACKEND`.
- **Camera:** webcam/USB qua `getUserMedia`. Máy hay điện thoại nào mở web cũng làm camera được. *(Cập nhật: đã thêm camera IP qua RTSP, xem mục 7.9.)*
- **Giám sát:** mỗi lần xem 1 camera, chọn từ danh sách camera đã đăng ký. Không làm grid.
- **IoT:** chạy giả lập ngay trong app. Interface và contract thiết kế sẵn để sau này cắm MQTT mà không phải sửa UI.

## 3. Phát hiện từ code hiện tại

Ghi lại lúc bắt đầu v2, khi còn chạy RTFM; từ khi chuyển hẳn sang Shopformer (mục 7.7), #1, #3, #4 và #6 không còn áp dụng cho dashboard.

1. *(Server RTFM cũ, nay đã bỏ.)* `Dashboard-model/ws_server_session.py:339` gõ nhầm `ewlse`, gây SyntaxError nên server không chạy được. `ensemble_server.py` import file này nên cũng hỏng theo. Chỉ cần sửa 1 ký tự.
2. `.env` từng bị git track. Từ v2 chỉ commit `.env.example`. Secret (token bot, JWT secret, mật khẩu) chỉ nằm trong env của server và không bao giờ dùng prefix `VITE_`, vì Vite nhúng mọi biến `VITE_*` vào JS gửi xuống trình duyệt.
3. `src/vite-env.d.ts` thiếu `VITE_WS_URL` và `VITE_TRANSPORT`. Nhãn transport trên StatusBar bị hard-code `'mock' | 'rest'` trong `LiveMonitorPage.tsx`, trong khi app thực tế chạy WS.
4. Backend gửi `label: "suspicious" | "normal"`. `ensemble_server.py` gửi thêm cờ `alert` (đã debounce), nhưng `api/types.ts` chưa có field này.
5. Khi có router, rời trang giám sát sẽ unmount `useLiveMonitor`. Camera tắt nhưng WS session không được end, vì `wsClient` là singleton cấp module. Cần đưa phần giám sát lên provider ở cấp shell (E5).
6. Trong luồng chunk hiện tại, chỉ chunk 0 mang header WebM (xem docstring `ws_server_session.py:22-27`). Vì vậy không cắt clip từ các chunk đang gửi được; clip cần recorder riêng (A3).

## 4. Bảng tính năng, xếp theo tốc độ code (nhanh → chậm)

Effort tính bằng giờ công của 1 người code tay, đã quen codebase, gồm cả tự test. Con số dùng để so sánh tương đối giữa các tính năng.

Loại: **YC** = yêu cầu gốc, **BS** = bổ sung (tính năng còn thiếu).

| # | ID | Tính năng | Trang | Loại | Effort | Phụ thuộc |
|---|---|---|---|---|---|---|
| 1 | X2 | Sửa `ewlse` thành `else` | Backend | BS | 5 phút | — |
| 2 | X1 | Gỡ `.env` khỏi git, thêm `.env.example` | Chung | BS | 15 phút | — |
| 3 | X3 | Khai báo type env còn thiếu, hiện đúng nhãn transport | Giám sát | BS | 15 phút | — |
| 4 | A1 | Hiện nhãn "Shoplifting?" khi alert, đọc cờ `alert` từ backend | Giám sát | YC | 30 phút | — |
| 5 | D4 | Khoá / mở khoá tài khoản | Tài khoản | BS | 30 phút | D2 |
| 6 | B3 | Trạng thái thiết bị (đang cắm / không thấy) + số clip | Camera | BS | 30 phút | B1 |
| 7 | A2 | Cảnh báo: beep + browser Notification + nháy title tab + nút tắt tiếng | Giám sát | BS | 1h | — |
| 8 | E5 | Giám sát chạy nền khi chuyển trang, chấm REC/alert ở sidebar | Chung | BS | 1h | E1 |
| 9 | B2 | Gắn webcam (deviceId) + nút Test preview | Camera | YC | 1h | B1 |
| 10 | A6 | Chọn camera đã đăng ký trên trang giám sát, OSD hiện tên thật, clip gắn cameraId | Giám sát | BS | 1h | B1 |
| 11 | A5 | Nối clip vào `useLiveMonitor` (trigger, lưu, dòng log, bộ đếm) | Giám sát | YC | 1h | A3, A4 |
| 12 | D3 | Đổi mật khẩu của chính mình | Tài khoản | YC | 1h | D1 |
| 13 | D5 | Phân quyền: bảng quyền, lọc menu, chặn route, disable nút | Tài khoản | YC | 1h | D1 |
| 14 | A4 | Lưu clip vào IndexedDB, sửa duration WebM | Giám sát | YC | 1.5h | E3 |
| 15 | C3 | Log sự kiện cảm biến + sparkline | IoT | BS | 1.5h | C2 |
| 16 | E1 | Router + AppShell (sidebar, menu user, đăng xuất) | Chung | BS | 2h | — |
| 17 | E3 | Data layer mock: interface `AppApi` + localStorage + IndexedDB | Chung | BS | 2h | — |
| 18 | C1 | Interface `SensorFeed` + simulator + contract MQTT | IoT | YC | 2h | E3 |
| 19 | C4 | *(tuỳ chọn)* Cảm biến (cổng từ EAS / cửa) kích hoạt lưu clip của camera liên kết | IoT | BS | 2h | C1, A5 |
| 20 | E2 | UI kit Watchfloor: Input, Select, Field, Table, Dialog, ConfirmDialog, Badge | Chung | BS | 2.5h | — |
| 21 | B1 | Danh sách + thêm/sửa/xoá camera | Camera | YC | 2.5h | E2, E3 |
| 22 | D1 | Đăng nhập, AuthProvider, route guard, seed admin | Tài khoản | BS | 3h | E1, E3 |
| 23 | C2 | Trang cảm biến: CRUD + bảng giá trị live | IoT | YC | 3h | C1, E2 |
| 24 | D2 | Trang tài khoản: danh sách, thêm, xoá, đổi quyền, reset mật khẩu | Tài khoản | YC | 3.5h | D1, E2 |
| 25 | A7 | Trang Sự kiện: lọc, xem, tải, đánh giá Đúng/Báo nhầm, xoá clip | Giám sát | BS | 3.5h | A4, E2 |
| 26 | A3 | `useClipRecorder`: clip cố định 10s có cả đoạn trước alert, không tạo clip mới trong 10s sau alert, các clip không trùng hình | Giám sát | YC | 4h | — |
| 27 | F | Backend FastAPI + SQLite + `httpAppApi` | Backend | BS | 12.5h | E3 đã ổn định |

**Tổng theo trang:**
- Camera ≈ 5h (nhanh nhất).
- IoT ≈ 6.5h, thêm 2h nếu làm C4.
- Nền tảng ≈ 7.5h.
- Tài khoản ≈ 9h.
- Clip ≈ 10h (khó nhất, rủi ro kỹ thuật cao nhất).
- FastAPI ≈ 12.5h.

Phase 0–5 cộng lại ≈ 40h (khoảng 5 ngày). Tính cả FastAPI thì khoảng 7 ngày.

## 5. Lộ trình

Nguyên tắc: làm phần nhanh trước, tôn trọng thứ tự phụ thuộc, BONUS để cuối.

| Phase | Nội dung | Mục | Effort |
|---|---|---|---|
| 0 | Sửa lỗi + quick wins | X2, X1, X3, A1, A2 | ~2h |
| 1 | Nền tảng (bắt buộc trước mọi trang mới) | E1, E3, E2, E5 | ~7.5h |
| 2 | Camera | B1, B2, B3, A6 | ~5h |
| 3 | Tài khoản | D1, D5, D3, D2, D4 | ~9h |
| 4 | Clip + trang Sự kiện | A3, A4, A5, A7 | ~10h |
| 5 | IoT (BONUS) | C1, C2, C3, (C4 nếu còn thời gian) | ~6.5h |
| 6 | FastAPI: chỉ bắt đầu khi `AppApi` đã ổn sau Phase 2–5 | F | ~12.5h |

Nếu sắp tới ngày demo thì đưa Phase 4 lên ngay sau Phase 1, vì clip là tính năng lõi của đề tài và có rủi ro kỹ thuật cao nhất.

**Tiến độ:** phần lõi của clip được làm trước theo yêu cầu. Đã xong X1, X2, X3, A1, A3, A4 (lưu trong trình duyệt), A5, cùng một danh sách clip tạm trên trang giám sát. Tiếp theo đã xong Phase 1 (E1, E2, E3 bản mock, E5), Phase 2 (B1, B2, B3, A6) và Phase 3 (D1–D5). Sau đó xong camera IP qua RTSP (mục 7.9) và A7 (trang Clips `/clips`, trang nhà của viewer). Chưa làm: A2 (âm thanh / Notification), FastAPI. IoT đã làm (mục 7.11). Vùng kệ của webcam vẫn lưu theo `deviceId`, của camera IP lưu theo bản ghi camera.

Sau mỗi phase: chạy `pnpm build` + `pnpm lint` và đi hết checklist ở mục 10.

**Backlog tuỳ chọn:**
- Dashboard tổng quan (2h).
- Ngưỡng alert riêng cho từng camera (1h).
- `mqttFeed` + script Python publish dữ liệu giả lập (3h).
- Audit log (3h, cần có backend).
- Gửi cảnh báo Discord/Telegram từ server (2h).
- Thumbnail cho clip (1h).
- Xoá code legacy trong `capture/` (15 phút).
- Grid nhiều camera (1–1.5 ngày).
- ~~RTSP~~: đã làm, xem mục 7.9.

## 6. Kiến trúc — ranh giới cách ly

| Thư mục | Trách nhiệm | Không được import |
|---|---|---|
| `src/api/` | Mọi network I/O (fetch, WebSocket, sau này MQTT) và bản mock của chúng (localStorage, IndexedDB, simulator) | `capture/`, `features/` |
| `src/capture/` | Mọi logic camera/media: `getUserMedia`, chụp frame (canvas → WebP), `MediaRecorder` cho clip | `api/`, `features/` |
| `src/domain/` (mới) | Types và luật nghiệp vụ thuần (bảng quyền), không có I/O | mọi thư mục khác |
| `src/features/<tên>/` | Lớp ghép nối cho phần của nó: gọi `api/` và `capture/`, giữ state | — |
| `src/components/ui/` | Component thuần, chỉ nhận props | `api/`, `capture/` |

Quy tắc:
- `features/live-monitor/useLiveMonitor.ts` vẫn là nơi **duy nhất** nối `capture/` với `api/` và state cho luồng giám sát, kể cả việc lưu clip.
- Component UI không gọi `fetch`, `getUserMedia` hay storage; dữ liệu đến qua props hoặc hook.
- Đổi contract backend chỉ được đụng vào `src/api/*`. Có hai ranh giới cắm/rút transport:
  - `DetectionClient` (`api/types.ts`) cho server Shopformer: `startSession`, `sendFrame`, `setShelfZones`, `endSession`, `onPose`, `onResult`. Protocol WS chi tiết nằm trong CLAUDE.md.
  - `AppApi` (`api/appApi.ts`) cho dữ liệu app: auth, users, cameras, clips, sensors.
- File `.tsx` chỉ export component (lint `react-refresh/only-export-components` đang ở mức error). Context và hook `useXxx` đặt trong file `.ts` riêng, Provider đặt trong `.tsx`.

### Cấu trúc thư mục

```
src/domain/          MỚI, thuần (không I/O): types.ts (User, Role, Camera, Clip, Sensor, SensorReading),
                     permissions.ts (bảng quyền + can()). Cả api/ lẫn features/ đều import được.
                     ĐÃ CÓ: types.ts với Clip.
src/api/
  config.ts, types.ts, wsClient.ts   sửa: env mới, field alert?: boolean
  appApi.ts                          interface AppApi {auth, users, cameras, clips, sensors} + createAppApi()
  clipStore.ts                       ĐÃ CÓ: ClipStore + createClipStore(), sau này thành AppApi.clips
  mock/browserClipStore.ts           ĐÃ CÓ: metadata clip trên localStorage, video trên IndexedDB
  mock/localDb.ts                    collection JSON trên localStorage + seed admin
  mock/mockAppApi.ts                 AppApi dựa trên localDb + browserClipStore
  sensors/feed.ts                    SensorFeed + createSensorFeed() + parseReading()
  sensors/simulatorFeed.ts
src/capture/useClipRecorder.ts       ĐÃ CÓ
src/features/
  app-shell/     AppShell.tsx, MonitorProvider.tsx
  auth/          AuthProvider.tsx, LoginPage.tsx, RequireAuth.tsx, ChangePasswordDialog.tsx
  live-monitor/  (sửa) + useAlertNotifier.ts + components/CameraSelect.tsx
                 ĐÃ CÓ: components/ClipList.tsx, ClipPlayerDialog.tsx, clipFormat.ts
  clips/         ClipsPage.tsx, ClipPlayer.tsx
  cameras/       CamerasPage.tsx, CameraFormDialog.tsx, CameraTestPreview.tsx
  sensors/       SensorsPage.tsx, SensorFormDialog.tsx, useSensorFeed.ts
  accounts/      AccountsPage.tsx, UserFormDialog.tsx
src/components/ui/  Input, Select, Field, Table, Dialog, ConfirmDialog, Badge, Sparkline
```

### Routes

- `/login`
- `/monitor` (mặc định cho admin và operator)
- `/clips` (mặc định cho viewer)
- `/cameras`
- `/sensors`
- `/accounts` (chỉ admin)

### Deps mới

- `react-router` (bản mới nhất hiện là 8.x). Dùng declarative mode; kiểm tra lại API khi cài.
- `idb-keyval` 6.x.
- `fix-webm-duration` 1.0.6 (có sẵn types).
- Sau này thêm `mqtt` 5.x.

## 7. Thiết kế kỹ thuật

### 7.1 Data layer mock-first (E3)

- `AppApi` là contract cho FastAPI sau này, map 1:1 với các endpoint REST. UI chỉ gọi `appApi`, không bao giờ chạm trực tiếp vào localStorage hay IndexedDB.
- `createAppApi()` chọn `mockAppApi` hoặc `httpAppApi` theo `VITE_DATA_BACKEND`, cùng pattern với `createClipStore()` hiện có.
- Nơi lưu dữ liệu trong mock:
  - Metadata trong localStorage: `anomaly.users`, `anomaly.cameras`, `anomaly.sensors`, `anomaly.clips`, `anomaly.session`.
  - Blob clip trong IndexedDB.
- Mật khẩu trong mock được hash SHA-256 + salt bằng `crypto.subtle`, chỉ để không lưu plaintext. Hash bcrypt thật làm ở FastAPI.
- Mock kiểm tra quyền bằng chính `domain/permissions.ts`, nên hành vi giữ nguyên khi chuyển sang HTTP.
- Lần chạy đầu, mock tự seed tài khoản `admin` / `admin123` và LoginPage hiện gợi ý này (chỉ khi chạy mock). Server thật seed admin từ biến môi trường `ADMIN_PASSWORD`.

### 7.2 Clip recorder (A3), phần thiết kế lõi

Yêu cầu: khi model báo "Shoplifting?" thì lưu clip **10s**. Trong khoảng thời gian đó không lưu lặp video, để tránh quá tải dữ liệu.

Server chỉ nhận ảnh từng frame và không giữ video, nên clip do trình duyệt ghi bằng MediaRecorder riêng: `src/capture/useClipRecorder.ts`. Cơ chế:

1. Luôn có 2 recorder chờ (standby) chạy lệch nhau. Cứ `VITE_CLIP_DURATION_MS / 2` (5s) mở một cái mới và bỏ cái cũ nhất, nên standby già nhất chưa quá 10s. Bitrate 1 Mbps; đo thực tế một clip 10s ở 640×480 nặng khoảng 550KB.
2. Khi có alert, đoạn hình bị gắn cờ là cửa sổ mà `result` tổng hợp: `[windowStartMs, timestampMs]`. Lấy standby trẻ nhất đã chạy từ trước đoạn đó ít nhất 1s; nếu không có thì lấy standby già nhất. Clip là `[startedAt, startedAt + 10s]`, nên luôn có cả phần hình trước lúc alert — kết quả model về trễ vài giây so với hình.
3. Chống lặp: trong 10s kể từ alert đã mở clip, mọi alert khác trả `busy`. Chúng chỉ cộng vào thống kê của clip đó (`alertCount`, `peakScore`) cho đến khi clip được lưu, không mở clip mới. Alert nói về đoạn hình đã nằm trong clip trước cũng trả `busy`.
4. Khi clip đang ghi, standby còn lại bị dừng để đỡ CPU. Ghi xong thì mở standby mới ngay tại điểm kết thúc. Nếu vụ việc còn kéo dài, clip sau lấy standby cũ nhất, tức cái bắt đầu gần điểm clip trước dừng nhất. Các clip không bao giờ trùng hình. Tuy vậy, giữa hai clip của một vụ dài vẫn có thể hở vài giây — cái giá của quy tắc tối đa 1 clip mỗi 10s.
5. Hết 10s thì stop, chạy `fix-webm-duration` để video seek được, rồi gọi `onClip({ blob, startedAt, endedAt, mimeType, meta })`.

Nơi nối là `useLiveMonitor`:
- Điều kiện alert: `isAlertResult(r) = r.alert ?? r.score >= threshold`. Khi đúng thì gọi `trigger(flaggedFrom, flaggedTo, incident)`.
- Khi `onClip` chạy: lưu qua `ClipStore` (`src/api/clipStore.ts`; hiện là IndexedDB cho video + localStorage cho metadata), rồi thêm dòng log `kind: 'clip'`. Khi có data layer (E3), `ClipStore` trở thành `AppApi.clips`.

Các lưu ý khác:
- Stop hoặc đổi camera khi đang ghi: clip bị cắt ngắn nhưng vẫn được lưu, không mất bằng chứng.
- Standby chỉ lùi được tối đa 10s. Nếu kết quả backend về trễ hơn khoảng 8s so với hình, clip không còn chứa khoảnh khắc bị gắn cờ, và EventLog báo `Clip misses the flagged moment`. Vì vậy cần giữ độ trễ backend thấp.
- Một vụ việc kéo dài sinh nhiều clip 10s nối tiếp, tối đa 1 clip cho mỗi 10s. Dung lượng vì thế không vượt quá mức ghi liên tục ở 1 Mbps.
- Chi phí CPU: 2 encoder standby chạy thường trực, ngoài việc mã hoá frame gửi server.
- Recorder nằm trong `capture/` và không biết gì về api (meta là kiểu generic).
- Trên trang giám sát: danh sách "Saved clips" (4 clip mới nhất) ở cột phải, bấm vào để mở dialog phát hoặc tải clip, `View all` sang trang Clips. OSD hiện chữ `CLIP` khi đang ghi.
- Trang Clips (A7, đã làm): lọc theo camera / trạng thái / thời gian (lưu trên URL), phát, tải, đánh giá `Theft` / `False alarm` (ghi người đánh giá + thời điểm, phím T / F, ↑ / ↓), xoá (admin). Danh sách clip dùng chung qua `ClipLibraryProvider`, sidebar hiện số clip chưa đánh giá.

### 7.3 Giám sát chạy nền (E5) và cảnh báo (A2)

- Chuyển `useLiveMonitor()` từ `LiveMonitorPage` lên `MonitorProvider` nằm trong AppShell. Trang giám sát đọc dữ liệu qua `useMonitor()`.
- Nhờ vậy khi chuyển trang, app vẫn ghi, vẫn chấm điểm, vẫn lưu clip và vẫn báo động. Sidebar hiện chấm REC và trạng thái alert.
- Khi đăng xuất thì gọi `monitor.stop()` trước.
- `LiveMonitorPage` đổi `h-screen` thành `h-full`, vì giờ nằm trong shell.
- `useAlertNotifier` chạy trong provider và chỉ phản ứng lúc cảnh báo bắt đầu:
  - Beep ngắn bằng WebAudio (không cần file âm thanh).
  - Browser Notification, chỉ khi cửa sổ không được focus.
  - Title tab nháy tên nhãn; không nháy khi `prefers-reduced-motion`.
  - Nút `Mute alerts` trên trang giám sát; trạng thái tắt tiếng nhớ trong localStorage (tuỳ chọn riêng của từng người xem).
- Trình duyệt chỉ cho xin quyền Notification và mở AudioContext trong một thao tác của người dùng, nên việc này làm trong handler của nút `Start monitoring`.

### 7.4 Tài khoản + phân quyền (D1–D5)

Bảng quyền đặt một chỗ duy nhất trong `src/domain/permissions.ts`. Menu, route guard, nút bấm và mock API đều dùng chung bảng này.

| Quyền | admin | operator | viewer |
|---|---|---|---|
| Start/stop giám sát | ✓ | ✓ | — |
| Xem clip | ✓ | ✓ | ✓ |
| Đánh giá clip | ✓ | ✓ | — |
| Xoá clip | ✓ | — | — |
| Xem camera / cảm biến | ✓ | ✓ | ✓ |
| Thêm/sửa/xoá camera, cảm biến | ✓ | — | — |
| Quản lý tài khoản | ✓ | — | — |
| Đổi mật khẩu của mình | ✓ | ✓ | ✓ |

Viewer không có menu Giám sát; trang mặc định của viewer là `/clips`.

Quy tắc:
- Username không trùng.
- Mật khẩu tối thiểu 8 ký tự.
- Không được xoá, khoá hay hạ quyền chính mình.
- Luôn còn ít nhất 1 admin đang hoạt động.
- Tài khoản bị khoá không đăng nhập được.

Token lưu trong localStorage. Khi chuyển sang HTTP thì gửi kèm `Authorization: Bearer`.

### 7.5 IoT: chạy giả lập, sẵn đường cho MQTT (C1–C3)

- Interface `SensorFeed { connect(sensors), onReading(cb), onStatus(cb), disconnect() }`, cùng kiểu với `wsClient`. `createSensorFeed()` chọn implementation theo `VITE_SENSOR_FEED=sim|mqtt`.
- Contract chốt ngay từ bây giờ:
  - Topic: `anomaly/sensors/{sensorId}`, lưu trong field `topic` của Sensor.
  - Payload JSON: `{ "value": number|boolean, "unit"?: string, "battery"?: number, "ts": number }`.
- Simulator sinh đúng payload này và đi qua cùng hàm `parseReading(sensor, payload)` (hàm này tính `triggered` theo loại cảm biến). Sau này `mqttFeed.ts` chỉ cần subscribe, `JSON.parse` rồi gọi `parseReading`; UI không phải sửa gì.
- Các loại cảm biến:
  - `door` (cửa).
  - `motion` (PIR).
  - `eas_gate` (cổng từ chống trộm).
  - `shelf_weight` (kệ hàng; khối lượng sụt nghĩa là hàng bị lấy).
  - `temperature`.
- Cảm biến bị coi là offline khi quá 3 chu kỳ không gửi dữ liệu.

### 7.6 FastAPI (Phase 6, tóm tắt; lập plan chi tiết khi tới)

- Đặt ở `anomaly-detection/server/`: FastAPI + SQLModel + SQLite, bcrypt, PyJWT, python-multipart. Clip lưu tại `server/data/clips/{id}.webm`.
- Endpoint map 1:1 với `AppApi`:
  - `/api/auth/{login,me,change-password}`
  - `/api/users[/{id}[/reset-password]]`
  - `/api/cameras`, `/api/sensors`
  - `/api/clips`: upload multipart, `GET /{id}/file`, `PATCH` để đánh giá, `DELETE`.
- `<video src>` không gửi được header Bearer, nên FE fetch file kèm header rồi dùng `URL.createObjectURL`.
- Secret (`APP_SECRET`, `ADMIN_PASSWORD`, sau này token bot Discord/Telegram) chỉ nằm trong env của server, không bao giờ dùng prefix `VITE_`.

### 7.7 Phát hiện: chỉ Shopformer, từng frame

Trước đây frontend gửi chunk WebM 2s (đường làm cho RTFM), nên skeleton / hộp chậm 1–3s so với hình. Nay chỉ còn một đường, đúng vòng lặp `shelf_zone_demo` của Shopformer:
- Trình duyệt chụp từng frame (`useFrameSampler`, WebP q0.95, tối đa `VITE_FRAME_FPS`), gửi ngay; tối đa 2 frame chờ trả lời, server chậm thì bỏ frame.
- Server: YOLOv8-pose + ByteTrack → cổng vùng kệ (cổ tay trong vùng) → cửa sổ 12 frame → cứ 3 frame chấm GCAE + transformer → MSE; trả `pose` ngay cho frame đó, `result` tổng hợp mỗi `--window-ms` (1s).
- Đo trên RTX 4050 với video UCF: overlay trễ trung vị ~40ms (trước 1–3s), cập nhật ~26–29 lần/giây.
- Đã bỏ: RTFM (`ws_server_session.py`, `ensemble_server.py` không còn được dashboard dùng), chunk WebM, REST, mock điểm giả, code gửi clip thô 16 frame.

### 7.8 Env mới

Khai báo ở cả `vite-env.d.ts` và `.env.example`:

```
VITE_DATA_BACKEND=mock
VITE_APP_API_URL=http://localhost:8000
VITE_ALERT_LABEL=Shoplifting?
VITE_FRAME_FPS=30
VITE_CLIP_DURATION_MS=10000
VITE_SENSOR_FEED=sim
VITE_MQTT_URL=ws://localhost:9001
```

### 7.9 Camera IP (RTSP) — đã làm

Trình duyệt không mở được RTSP, nên server phát hiện tự đọc stream. Server gửi về trình duyệt từng ảnh kèm danh sách người trong ảnh đó.

- **Server** (`shopformer_server.py`):
  - `start_session` nhận `source: {kind: "rtsp", url}` (scheme rtsp/rtsps/http/https).
  - `StreamSource` đọc bằng `cv2.VideoCapture(url, CAP_FFMPEG)` qua TCP, timeout 8 s. Chỉ giữ frame mới nhất và tự nối lại khi rớt.
  - `pump_stream` chạy bước frame của `shelf_zone_demo`, rồi gửi `stream_frame` (JSON) kèm JPEG. `result` giữ nguyên như webcam.
  - Mật khẩu trong URL được che khi ghi log và trong thông báo lỗi.
- **Frontend:**
  - `Camera.source` = `device` | `rtsp`, cùng `rtspUrl`. Mock chuẩn hoá lại: mỗi camera chỉ giữ trường của nguồn nó dùng; bản ghi cũ được coi là `device`.
  - `useCanvasFeed` biến ảnh server gửi về thành MediaStream, nên preview, overlay và clip dùng lại nguyên code của webcam.
  - Giờ server được đổi sang giờ trình duyệt để clip đúng đoạn bị gắn cờ.
  - Form camera có chọn nguồn, ô địa chỉ và nút `Test connection`.
  - Mật khẩu không bao giờ hiện trên UI.
  - Vùng kệ của camera IP lưu theo `camera:<id>`.
- **Giới hạn:**
  - Mock lưu URL có mật khẩu trong localStorage; khi làm FastAPI thì chuyển URL về server, trình duyệt chỉ gửi `cameraId`.
  - Mỗi lần xem, server mở một kết nối RTSP; nhiều camera IP giới hạn 2–4 kết nối cùng lúc.
  - Chưa có ONVIF discovery và PTZ.
- **Verify:** MediaMTX + ffmpeg phát video mẫu. E2E `rtsp-e2e.mjs` pass 26/26 mục:
  - Test connection báo sai mật khẩu, lỗi đã che mật khẩu; đúng mật khẩu thì lên hình.
  - Không lộ mật khẩu trên UI.
  - Có frame, lag khoảng 20–40 ms, có overlay, clip 10 s có hình.
  - Chuyển IP ↔ webcam khi đang chạy.
  - Stop được khi camera không trả lời.

### 7.10 Giám sát phía server, 4 camera RTSP cùng lúc — đã làm

**Mục tiêu (chốt 2026-09-30):**
- Camera thật là camera IP qua RTSP, 4 cái chạy cùng lúc. Webcam USB chỉ dùng để demo.
- Server tự giám sát 24/7, không cần mở tab trình duyệt. Trình duyệt chỉ để xem.
- Server mở cả webcam USB (nguồn `usb:N`), nên mọi camera đi chung một đường. Đường cũ trình duyệt tự bắt webcam đã bỏ; code cũ được nén trong `legacy-browser-capture.zip`.
- Dựng bằng cách mở rộng `shopformer_server.py` (websockets). Camera và clip lưu trong file JSON trên server. FastAPI + đăng nhập thật để sau.

**Số đo GPU (RTX 4050 Laptop, chưa vẽ vùng kệ nên ai cũng bị chấm):**

| | 1 camera | 2 camera | 4 camera |
|---|---|---|---|
| Hiện tại (từng frame, từng người) | 55–63 fps | ~21 fps/camera | ~9 fps/camera |

- Mỗi frame: YOLO trung bình 18.8 ms. Mỗi lần chấm 1 người: khoảng 26 ms, gần như là chi phí cố định.
- Chạy gộp:
  - YOLO 4 frame gộp: 19.4 ms, so với 53.3 ms khi chạy từng frame.
  - Chấm 16 người gộp: 28 ms, so với 414 ms khi chấm từng người.
  - Điểm lệch tối đa 3e-4 (sai số số học của GPU); `CostumLoss.calculate` vốn đã trả điểm riêng cho từng mẫu.
- Ước tính: 4 camera đạt khoảng 20–30 fps mỗi camera.

**Thiết kế server:**
- **`sf_engine.py`: một luồng GPU duy nhất, xử lý theo lượt.**
  - Mỗi lượt gom frame mới nhất của mọi nguồn (camera, webcam demo qua trình duyệt, test connection). Chờ thêm vài ms cho các camera khác kịp nhập lượt.
  - Chạy `YOLO.predict` một lần cho cả nhóm. Mỗi nguồn giữ `BYTETracker` riêng, nên id người không lẫn giữa các camera.
  - Lọc người theo vùng kệ giống hệt `shelf_zone_demo`. Người nào đến lượt chấm (đủ 12 frame, mỗi 3 frame chấm một lần) thì chấm gộp một lần qua `CostumLoss.calculate`.
- **`sf_cameras.py`: một worker cho mỗi camera đang bật.**
  - Luồng đọc chỉ giữ frame mới nhất và tự nối lại khi rớt.
  - Giới hạn `--camera-fps` (mặc định 15).
  - Bộ đệm vòng giữ khoảng 12 giây JPEG gần nhất.
  - Khi có alert: cắt clip 10 s tính từ `windowStart`. Alert đến khi clip đang ghi chỉ cập nhật thống kê của clip đó. Clip sau không chồng hình lên clip trước. Luật y như bản ghi trong trình duyệt.
  - Mã hoá MP4 H.264 bằng PyAV (`libx264`, có sẵn trong venv), 15 fps cố định.
- **`sf_store.py`: dữ liệu trên đĩa.**
  - `data/cameras.json`: camera kèm vùng kệ. Mật khẩu RTSP chỉ nằm ở server; gửi ra trình duyệt thì thành `***`, và giữ nguyên `***` khi lưu nghĩa là giữ mật khẩu cũ.
  - `data/clips.json`, và file video ở `data/clips/<camera>/<ngày>/<giờ>_<id>.mp4`.
  - Ghi file theo kiểu atomic.
  - Tự dọn clip cũ hơn `--keep-days` (mặc định 30), trừ clip đã xác nhận là Theft.
- **Giao thức WS (giữ nguyên các message cũ):**
  - Mọi request có `requestId`; server trả `{"type":"reply", requestId, ok, data | error}`.
  - Các request: `list_cameras`, `save_camera`, `delete_camera`, `set_camera_zones`, `watch {cameraIds}`, `list_clips`, `get_clip` (reply kèm file MP4 dạng binary), `review_clip`, `delete_clip`.
  - Server tự đẩy xuống: `camera_frame` + JPEG, chỉ gửi frame mới nhất (máy xem chậm thì bỏ frame chứ không dồn hàng); `camera_result`; `camera_status`; `clip_saved`, `clip_changed`, `clip_deleted`; `cameras_changed`.
- **Chưa có đăng nhập ở server.** Server chỉ nghe `127.0.0.1`. Nếu mở ra mạng LAN thì ai vào được cổng cũng sửa được camera và xoá được clip. Phải có đăng nhập ở server trước khi mở ra LAN.

**Frontend:**
- **Trang Monitor là lưới 2×2.** Mỗi ô: hình, skeleton, vùng kệ, OSD (tên camera, trạng thái, fps, điểm, `CLIP` khi đang ghi, viền đỏ khi cảnh báo). Bấm một ô để phóng to kèm cột điểm / timeline / log, và vẽ vùng kệ ở đó (lưu lên server).
- **Không còn Start/Stop.** Camera bật là server tự chạy. Admin tắt / bật camera ở trang Cameras.
- **Trang Cameras:** nguồn RTSP hoặc USB (chọn index); trạng thái, fps và lỗi lấy trực tiếp từ server.
- **Trang Clips:** đọc từ server; video tải qua `get_clip`.
- **Đường webcam qua trình duyệt:** bỏ khỏi UI. Server vẫn hiểu giao thức cũ.
- **141 clip cũ trong trình duyệt:** không tự chuyển lên server (làm thêm nếu cần).

**Các bước (đã xong cả 5):**
1. Engine gộp lượt + worker camera + ghi clip + kho JSON + giao thức. Kiểm tra bằng 4 luồng MediaMTX (4 video khác nhau): fps mỗi camera, clip MP4 phát được.
2. Frontend: client điều khiển và API camera / clip đi qua server.
3. Lưới 2×2, chế độ phóng to một camera, vẽ vùng kệ lưu trên server.
4. Trang Cameras (RTSP / USB, trạng thái) và trang Clips đọc từ server.
5. Dọn code của đường cũ, cập nhật tài liệu, chạy E2E.

**Kết quả đo:**
- 4 camera RTSP, mặc định `--camera-fps 15`: mỗi camera khoảng 14–15 fps, trễ khoảng 65 ms.
- Để trần 30 fps: mỗi camera 19.4 fps, tổng 77.5 frame/s, so với khoảng 36 frame/s trước khi chạy gộp.
- Clip MP4 H.264 dài đúng 10 s (150 frame), khoảng 190 KB với nguồn 320×240.

**Kiểm tra:**
- Client giao thức `multicam_test.py`: 20/20 mục pass, gồm che mật khẩu, `***`, sai mật khẩu, tắt camera, vùng kệ, clip, đánh giá, xoá.
- E2E trình duyệt `wall-e2e.mjs`: 27/28 mục pass. Mục còn lại là clip 5 s của camera bị xoá giữa lúc đang ghi, đúng luật "tắt giữa chừng vẫn lưu đoạn đã ghi".

**Còn lại:**
- Đăng nhập ở server (trước khi mở ra LAN).
- Chuyển 141 clip cũ từ trình duyệt lên server nếu cần.
- Thử camera IP thật và webcam USB qua server.

### 7.11 IoT — đã làm (C1–C4, trên server)

Theo quyết định ban đầu "giả lập trong app, mở đường cho MQTT", nhưng đặt trên server cho khớp kiến trúc 7.10.

- **Loại cảm biến và hợp đồng:** 5 loại và hợp đồng topic / payload đúng như 7.5. Mục 7.5 định chạy giả lập trong trình duyệt; giờ server chạy giả lập, và thêm đường nhận thiết bị thật: message `sensor_reading` qua WebSocket. Bridge MQTT sau này chỉ việc chuyển tiếp message.
- **C4 (gắn camera):** cảm biến kích hoạt thì camera gắn với nó cắt clip, bắt đầu từ 3 s trước; clip có `trigger` và `sensorName`.
- **Kiểm tra:**
  - Giao thức, `sensor_test.py`: 19/19 PASS (kiểm tra dữ liệu nhập, giả lập, thiết bị gửi qua WebSocket, payload sai, offline, tắt, xoá camera thì bỏ liên kết, clip).
  - Trình duyệt, `sensors-e2e.mjs`: 16/16 PASS (thẻ cảm biến, form báo lỗi, EAS gắn camera ra clip, thiết bị thật rồi offline, quyền operator / viewer, màn hình điện thoại).
- **Còn lại:** broker + bridge MQTT, và firmware ESP32 thật (ngoài phạm vi).

### 7.12 Viewer xem được Monitor (2026-09-30)

Từ 7.10, Monitor chỉ còn là màn hình xem: camera chạy trên server, không còn Start/Stop. Vì vậy quyền `monitor.use` được tách làm hai:
- `monitor.view`: cả 3 role. Viewer vào thẳng `/monitor` sau khi đăng nhập.
- `zones.edit`: chỉ admin và operator, vì vùng kệ quyết định ai được model chấm điểm. Viewer không có nút sửa (và phím N/Z/S không có tác dụng), chỉ thấy vùng kệ vẽ trên hình và dòng `Shelf zones: N`.

### 7.13 Gom server và model vào một thư mục (2026-10-28)

- `Dashboard-model` được đổi tên thành `E:\anomaly\Shopformer`. Code, checkpoint và môi trường RTFM cũ đã chuyển vào Recycle Bin.
- `model/` chứa đúng 13 file code mà server nạp lúc chạy (lấy từ `sys.modules` khi chạy thật), 2 checkpoint kèm file cấu hình, `yolov8n-pose.pt` và `LICENSE` (Apache-2.0). Tổng khoảng 16 MB. Mọi file được so khớp sha256 với bản gốc.
- Kiểm tra: nạp từ `model/` và từ repo gốc cho cùng điểm 0,115397 với cùng một cửa sổ, cùng số người phát hiện; không còn module nào nạp từ `E:\Shopformer\Shopformer`.
- `requirements.txt` ghim phiên bản đã chạy thử (torch 2.6.0 cu124, ultralytics 8.4.150, av 18.1.0, websockets 17.1…). `.gitignore` bỏ qua `data/` vì `cameras.json` có mật khẩu RTSP và `data/clips/` là video người thật.

### 7.14 Đánh giá model trên tập test PoseLift (2026-10-29)

**Bối cảnh:** người dùng thấy model không bắt được hành động cầm hàng rồi cất hàng. Đánh giá dùng đúng hàm chấm điểm của server (`sf_engine.Models.score`) trên 47 clip test PoseLift (4.846 frame, 1.534 frame trộm; nhãn theo từng frame). Script nằm trong scratchpad: `poselift_eval.py`, `poselift_windows.py`, `poselift_baselines.py`.

| Cách đo | AUC-ROC |
|---|---|
| Theo frame (max theo người, làm mượt Gauss, như cách eval của repo) | 0,685 |
| Bộ dò tầm thường "có người trong hình" | 0,665 |
| Theo frame, chỉ tính frame có người | 0,549 |
| Theo cửa sổ 12 frame, đúng cách server báo động | 0,488 |
| Theo cửa sổ, chỉ clip một người | 0,486 |

**Kết luận:**
- Checkpoint đang dùng (`transformer_2tok_e20`, bản tái dựng) gần như không phân biệt được cửa sổ trộm với cửa sổ bình thường. Con số theo frame (0,685, gần mức 0,69 của bài báo) chủ yếu đến từ việc "có người trong hình".
- Ở ngưỡng 0,121: bắt 57 % cửa sổ trộm nhưng báo nhầm 59 % cửa sổ bình thường. Ngưỡng EER là 0,129 (47 % / 53 %).
- Nhiễu toạ độ khớp (1–4 % chiều cao người) không làm AUC thay đổi, nên chất lượng YOLOv8n-pose không phải nguyên nhân chính.

**Lỗi đã sửa:**
- Server chuẩn hoá toạ độ theo kích thước thật của khung hình, trong khi lúc huấn luyện dùng 1280x720. Với camera 4:3, dáng người bị kéo giãn ngang 1/3; điểm số tăng khoảng 2 lần và AUC theo frame giảm từ 0,685 xuống 0,653.
- Nay `Models.score` luôn chuẩn hoá theo 1280x720; đã kiểm tra lại: 1280x720, 640x480 và 320x240 cho cùng kết quả.

**Hạn chế còn lại (chưa sửa):**
- Cổng vùng kệ xoá cửa sổ và điểm ngay khi cổ tay rời vùng (`sf_engine.Session.observe`), nên động tác cất hàng vào túi diễn ra ngoài kệ không bao giờ được chấm.
- Muốn được tính là "ở kệ", cổ tay phải có độ tin cậy > 0,3. Khi camera quay cận mặt hoặc tay bị che, người đó không bao giờ được chấm.
- **Model không đối xứng trái / phải** (kiểm tra 2026-10-29, script `symmetry_test.py`, `symflip_eval.py`, `user_clip_sym.py` trong scratchpad):
  - Lật gương tư thế (đảo x và đổi nhãn khớp trái ↔ phải) làm đổi kết luận ở 40 % cửa sổ PoseLift.
  - Nguyên nhân: lúc huấn luyện `num_transform` = 2 chỉ thêm bản đảo x mà không đổi nhãn trái / phải (tương đương nhìn từ phía sau), nên model chưa từng thấy bản soi gương thật.
  - Thứ tự khớp (`keypoints17_to_coco18`) đúng, và giống hệt lúc huấn luyện, nên không phải lỗi code.
  - Trên clip webcam của người dùng: giơ tay phải báo 75 % cửa sổ, tay trái 66 %, tay để yên 50 %. Phần lớn là do điểm số dao động quanh ngưỡng.
  - Lấy trung bình điểm bản gốc và bản soi gương: AUC 0,460 (bản gốc 0,488), không cải thiện. Trên clip người dùng, chiều lệch còn đảo ngược, vì động tác hai tay thật ra khác nhau (tay trái sát kệ, bị che một phần). Vì vậy chưa áp dụng.

### 7.15 Luật "lấy hàng → cất hàng" (2026-10-29)

**Lý do:** theo 7.14, điểm Shopformer theo từng cửa sổ gần như ngẫu nhiên, và cổng vùng kệ bỏ mất đúng lúc cất hàng. Người dùng chọn cách A: thêm một luật dựa trên vùng kệ, chạy song song với model, cùng khớp xương YOLO.

**Luật (`back-end/sf_conceal.py`, tự kiểm tra: `python sf_conceal.py`, 10/10 tình huống đạt):**
- **Lấy:** cổ tay (conf > 0,3) nằm trong một vùng kệ và cách hông / eo hơn 0,5 chiều dài thân (`REACH`), tức là tay vươn ra. Tay trong vùng kệ mà vẫn ở sát hông thì không tính là lấy, và vẫn được xét là động tác cất.
- **Cất:** trong `--conceal-window` 5 s sau lần chạm kệ cuối, bàn tay đó ở thân liên tục ≥ `--conceal-hold` 0,6 s, theo một trong hai cách:
  - `tucked`: tay nhìn thấy, cách hông / tâm hông / eo ≤ 0,6 × `--conceal-dist` (0,35) chiều dài thân, và khuỷu gập < 150°.
  - `hidden`: cổ tay mất dấu, vị trí thấy lần cuối (≤ 1 s trước) cách thân ≤ 0,35 chiều dài thân, và tay không duỗi thẳng.
- Eo là điểm 0,75 trên đoạn giữa vai → giữa hông. Hông bị khuất thì ước lượng: chiều dài thân = 1,5 × bề rộng vai.
- Mỗi lần lấy chỉ báo một lần. Luật chỉ chạy trên camera có vùng kệ (`--no-conceal` để tắt).
- **Ân hạn kệ:** người có cổ tay trong vùng kệ (vươn ra hay không đều được) vẫn được Shopformer chấm thêm `--shelf-grace` 5 s sau khi rời vùng, để cửa sổ chứa cả động tác cất.

**Tích hợp:**
- `sf_engine.Session`: cửa sổ cảnh báo khi điểm vượt ngưỡng hoặc luật vừa báo. `reason` = `model` | `conceal` | `model+conceal`.
- Clip của alert do luật cất hàng bắt đầu từ 1 s trước lúc lấy (`evidenceStartMs`). Clip ghi `trigger` và `concealed`.
- Box có cờ `conceal` trong 3 s sau khi luật báo.
- **Web:**
  - Hộp đỏ `#id · took & hid an item`.
  - `AlertBanner` / `EventLog` ghi `Took & hid an item`.
  - Chi tiết clip có dòng `Rule`.
  - Camera chưa có vùng kệ thì ghi rõ luật đang tắt.

**Kiểm tra trên video (UCF-Crime, chạy offline đúng vòng lặp server ở 15 fps; script `conceal_video.py` trong scratchpad):**

| Video | Vùng kệ | Luật cất hàng báo | Cửa sổ model báo |
|---|---|---|---|
| Shoplifting001 | kệ bên phải | 3 lần: người áo cam lấy hàng hồng rồi đưa về eo (18,5 s, 21,0 s), rồi cầm hàng ngang eo cạnh người áo trắng đang mở túi (54,9 s) | 13 |
| Shoplifting005 | kệ bên trái | 0 | 10 |
| Normal450 (10 phút, ~65 s có người ở kệ) | kệ giữa | 1 lần: cầm hàng trước bụng để đọc nhãn | 30 |
| Normal314 (38 s) | quầy thu ngân + kệ trước quầy | 0 | 15 |
| Normal759, Normal190, Normal832 | kệ / bàn bày hàng | 0 | 0, 6, 6 |

- Bảng trên là số đo sau khi thêm điều kiện vươn tay `REACH` (cùng ngày).
- 5 video bình thường (~20 phút): luật cất hàng báo nhầm 1 lần, model báo nhầm 57 cửa sổ.
- Bản đầu (chưa có `REACH`) báo thêm ở Normal314 (tay khuất sau quầy) và một lần ở Shoplifting005. Lần ở Shoplifting005 đến từ việc thân người che lên vùng kệ trong ảnh 2D chứ không phải tay thò vào kệ, nên đúng là do may.
- **Clip webcam của người dùng** (101 clip, người đứng ngay mép vùng kệ):
  - Bản đầu báo 5 lần, 3 lần nhầm: tay buông bên hông nằm trong vùng kệ bị tính là lấy, rồi chắp tay trước bụng bị tính là cất.
  - Có `REACH` thì còn 2 lần. Một lần là với tay vào kệ rồi đưa tay về bụng, đúng định nghĩa của luật. Lần kia trong một clip cũ ngày 30/09.
- **Đầu-cuối:** đã chạy qua server thật (cổng 8766, RTSP từ mediamtx). `camera_result` có `reason=conceal`, hộp `conceal` hiện ~3 s, clip đang ghi được đánh dấu `concealed=True`, và web hiện đúng nhãn, banner, dòng `Rule`.

**Ngưỡng cho cảnh demo webcam** (script `replay_clips.py`: chạy lại clip qua đúng vòng xử lý của server, với vùng kệ đã lưu):

| `--threshold` | Tay để yên | Giơ tay phải | Giơ tay trái | PoseLift: bắt được / báo nhầm |
|---|---|---|---|---|
| 0,121 (mặc định) | 41 % | 71 % | 69 % | 57 % / 59 % |
| 0,134 | 20 % | 47 % | 57 % | ~45 % / ~50 % (đo ở 0,132) |
| 0,155 | 10 % | 5 % | 43 % | — |

- Đề xuất cho demo: `--threshold 0.134`. Màu đỏ khi đứng yên giảm một nửa mà hai tay vẫn gần cân bằng.
- Ở 0,155 trở lên, giơ tay phải gần như không bao giờ đỏ trong khi tay trái vẫn đỏ 43 %, tức là lại lệch, chỉ là theo chiều ngược.
- Mặc định 0,121 giữ nguyên cho camera RTSP.

**Hạn chế:**
- Ảnh 2D: tay vươn ra chồng lên vùng kệ trong ảnh vẫn tính là lấy, kể cả khi người đứng trước kệ mà không chạm. Điều kiện `REACH` chỉ loại được trường hợp tay buông sát hông.
- Cầm hàng trước bụng để xem, hoặc tay buông có cầm hàng, khó phân biệt với nhét vào túi / cạp quần.
- Tay bị quầy hay kệ che (`hidden`) dễ báo nhầm. **Không vẽ vùng kệ lên quầy thu ngân:** lấy tiền thừa rồi cho vào túi giống hệt động tác cất hàng.
- Camera chưa có vùng kệ thì luật không chạy.
- Luật đánh dấu để người xem lại clip, không phải kết luận trộm.

## 8. Design spec "Watchfloor"

Style console của đầu ghi NVR: layout dày đặc trên một màn hình, chữ monospace, amber trên nền gần đen, log sự kiện chạy liên tục. Spec này chỉ ràng buộc giao diện (component trong `features/*/components/`, `components/ui/`, theme trong `src/index.css`), không ràng buộc kiến trúc.

### Palette

Token khai báo trong `@theme` của `src/index.css` (Tailwind v4, không có `tailwind.config.js`). Trong component dùng tên token (`bg-console`, `text-amber`), không dùng mã hex.

| Token | Hex | Dùng cho |
|---|---|---|
| `console` | `#101216` | nền trang |
| `plate` | `#0c0e12` | status bar, sidebar, các dải chìm |
| `line` | `#262a33` | mọi border, chỉ 1px |
| `ink` | `#cfd4de` | chữ chính |
| `dim` | `#6d7381` | label, chữ phụ |
| `amber` | `#f0a92a` | điểm số, sparkline, action chính, session id |
| `alarm` | `#ff5a4d` | vạch ngưỡng, trạng thái cảnh báo, chấm REC |

### Chữ

IBM Plex Mono cho toàn bộ app. Đây là console chứ không phải tài liệu, nên chỉ dùng một font là chủ ý.

Cỡ chữ:
- Điểm số: 40px, weight 500.
- Body: 12px.
- Label: 10px viết hoa, tracking `0.16em`.
- OSD: 11px, tracking `0.06em`.

Dùng tabular numerals ở mọi chỗ có số thay đổi.

### Quy tắc

- Border 1px, không bo góc, không shadow, không gradient. Chiều sâu chỉ đến từ hai màu nền `console` và `plate`.
- Amber chỉ dành cho điểm số và **một** action chính trên mỗi màn hình. Nếu có thứ ba màu amber thì một trong số đó đang sai.
- Chỉ được animate: chấm live nhấp nháy, transition độ rộng meter, vẽ lại sparkline. Ngoài ra không gì chuyển động.
- Tôn trọng `prefers-reduced-motion`: bỏ nhấp nháy (kể cả nháy title tab), giữ các transition.
- Không có nút "chết": nút không dùng được phải nói lý do.
  - Rê chuột vào thì hiện tooltip; bấm vào thì hiện bong bóng, hoặc dòng lý do nằm ngay dưới nút (với action chính).
  - Form không khoá nút submit; bấm thì báo lỗi dưới từng ô.
  - Chỉ khoá hẳn lúc đang gửi request, kèm nhãn `Saving…`.
  - Cách làm: `Button disabledReason` (xem CLAUDE.md).

### Layout màn giám sát (v2, nằm trong AppShell)

```
┌────────────┬─────────────────────────────────────────────────────┐
│ ANOMALY    │ ● Camera live / Session a4f1 / Frames 3840 / Lag 41 │  StatusBar
│ DETECTION  ├───────────────────────────────┬─────────────────────┤
│            │ CAM 01 · LOBBY      21:04:38  │ ANOMALY SCORE       │  ScoreReadout
│ ● Monitor  │                               │ 0.14 / 1.00         │
│   Clips  3 │       [ live video ]          ├─────────────────────┤
│   Cameras  │                               │ LAST 60 SECONDS     │  ScoreTimeline
│   Sensors  │ ● REC 04:12  1280×720         ├─────────────────────┤
│   Accounts │                               │ EVENT LOG           │  EventLog
│            │                               ├─────────────────────┤
│ admin      │                               │ [Stop] [Mute] [Copy]│
│ Password   ├───────────────────────────────┴─────────────────────┤
│ Sign out   │ ● Shoplifting? — 21:04:38                           │  AlertBanner
└────────────┴─────────────────────────────────────────────────────┘
```

- Sidebar (nền `plate`): tên app, menu lọc theo quyền (kèm số clip chưa đánh giá), chấm REC khi đang giám sát, chấm alarm khi đang cảnh báo. Cuối sidebar là user hiện tại, `Change password` và `Sign out`.
- Cột trái là feed video. Cột phải (320px) là telemetry. StatusBar nằm ngang phía trên, AlertBanner ghim phía dưới.

### Thành phần màn giám sát

- `CameraPreview`: `<video>` kèm OSD.
  - Góc trên trái: tên camera (lấy từ camera đã đăng ký). Góc trên phải: đồng hồ.
  - Góc dưới trái: `● REC` + thời gian đã chạy (+ `CLIP` khi đang ghi clip). Góc dưới phải: độ phân giải.
  - Chữ OSD 11px mono với text-shadow cứng để đọc được trên mọi khung hình.
  - Scanline 1px, opacity khoảng 3%.
  - Khi cảnh báo: viền đỏ inset 2px.
  - Bounding box từ backend vẽ đè lên video, kèm % confidence.
- `ScoreReadout`: số lớn tabular (`0.14 / 1.00`) và meter phẳng có vạch đỏ ở vị trí ngưỡng. Độ rộng meter transition khoảng 500ms để đọc như một chuyển động liên tục.
- `ScoreTimeline`: sparkline của 60 cửa sổ (60 giây) gần nhất — đường amber, fill amber mờ, vạch ngưỡng đỏ nét đứt. Vẽ bằng SVG polyline tự viết; sẽ tổng quát hoá thành `components/ui/Sparkline`.
- `EventLog`: dòng mới nhất ở trên, tối đa khoảng 7 dòng.
  - Dòng alert màu `alarm` và hiện nhãn, ví dụ `Shoplifting? · 2 objects · 71% confidence`.
  - Ngoài dòng điểm còn có dòng status, dòng error và (từ v2) dòng clip đã lưu.
  - Đây là nơi nhìn vào đầu tiên khi demo trục trặc.
- `AlertBanner`: dải ghim dưới lưới, luôn chiếm chỗ (`visibility: hidden` khi không cảnh báo, không dùng `display: none`) để layout không nhảy. Nền đỏ nhạt, hairline phía trên, chấm nhấp nháy, nhãn + thời điểm.
- `StatusBar`: thanh trên cùng, các mục phân cách bằng `/`: chấm live + trạng thái camera, session id (amber), số frame đã gửi, độ trễ overlay (`Lag X ms`), chip `Shopformer` (chuyển đỏ khi mất kết nối server). Thông tin debug được trình bày như chrome của app, không phải một panel debug.

### State bắt buộc (không chỉ happy path)

- **Idle:** vùng feed hiện placeholder với tên camera và nút `Start monitoring`; cột telemetry mờ, hiện `—` thay cho giá trị.
- **Camera bị từ chối quyền:** giải thích chuyện gì xảy ra và cách sửa ("Camera access is blocked. Allow it in the address bar, then start again."), không để màn trắng.
- **Lỗi camera:** hiện thông báo lỗi.
- **Server không kết nối được:** chip `Shopformer` trên StatusBar chuyển đỏ, log có dòng lỗi, camera vẫn chạy (frame không được gửi cho tới khi có phiên).
- **(v2) Danh sách rỗng:** hiện `—` hoặc một câu hướng dẫn ngắn (ví dụ "No cameras yet. Add one to start monitoring."), không để bảng trống trơn.
- **(v2) Không đủ quyền:** ẩn menu, route bị chặn thì chuyển về trang mặc định của role, nút không có quyền bị disable.

### Trang mới (v2)

- Bảng: border 1px `line`, header là label 10px viết hoa màu `dim`, dòng 12px, số dùng tabular numerals.
- Form nằm trong Dialog: label 10px viết hoa phía trên field; lỗi validate màu `alarm` ngay dưới field.
- Mỗi trang đúng một action amber (ví dụ `Add camera`, `Add user`); các nút còn lại dùng kiểu ghost.
- Thao tác xoá luôn đi qua `ConfirmDialog` nói rõ hậu quả.

### Copy

- Câu chủ động, sentence case; chỉ label 10px mới viết hoa.
- Nút nói rõ điều sẽ xảy ra: `Start monitoring`, `Stop monitoring`, `Copy session id`, `Add camera`, `Delete clip`.
- Copy giữ tiếng Anh cho đồng bộ với UI hiện có.

### Responsive

- Dưới khoảng 760px (`md`), hai cột xếp dọc: feed trước, telemetry sau, event log thu còn 3 dòng.
- AlertBanner vẫn ghim đáy.
- Sidebar chuyển thành thanh ngang trên cùng.

## 9. Code tái sử dụng

- `src/capture/useCamera.ts`: `devices` và `selectDevice` cho form camera và Test preview. Hook này đã lắng nghe `devicechange`.
- `src/features/live-monitor/components/CameraDeviceSelect.tsx`: dropdown chọn thiết bị trong form camera.
- `src/components/ui/Button.tsx`: dùng cho mọi nút.
- `src/features/live-monitor/components/ScoreTimeline.tsx`: tổng quát hoá thành `components/ui/Sparkline.tsx` (thêm min/max/threshold) để dùng cho cảm biến.
- `src/features/live-monitor/components/EventLog.tsx`: thêm `kind: 'clip'`. Nhãn alert lấy từ `apiConfig.alertLabel`.
- `readNumber()` trong `src/api/config.ts`: đọc các env dạng số mới.

## 10. Verification

Sau mỗi phase, `pnpm build` (tsc + vite) và `pnpm lint` phải sạch. Repo chưa có test framework; verify bằng cách chạy app.

Phần phát hiện không có chế độ mock: chạy `shopformer_server.py` (GPU) cùng `pnpm dev`. Muốn test không cần người thật đứng trước camera, cho một video có người (vd. UCF-Crime `E:\data\Shoplifting\*.mp4`) làm nguồn camera.

### Checklist chung (từ v1, vẫn áp dụng)

- Toàn bộ luồng chạy: camera, frame gửi đi, skeleton / hộp trễ dưới ~100 ms (`Lag` trên StatusBar), điểm tổng hợp mỗi giây, timeline cập nhật.
- Khi có người bị nghi: banner hiện, viền preview đỏ, hộp + skeleton người đó đỏ, dòng log đỏ, layout không nhảy.
- Từ chối quyền camera và lỗi API hiện đúng các state ở mục 8, không có màn trắng.
- Stop rồi start lại không rò `MediaStream` track: đèn camera trên tab trình duyệt phải tắt.
- Kiểm tra độ tương phản của `dim` trên `console` ở đúng máy chiếu hoặc laptop dùng để demo. Chữ mono 10px tương phản thấp là lỗi dễ gặp nhất.

### Theo phase

- **Phase 0:** alert hiện "Shoplifting?" trên EventLog và AlertBanner; có beep và Notification.
- **Phase 1:** đang giám sát mà chuyển trang thì REC không bị ngắt, quay lại thì preview chạy tiếp. Stop giám sát thì đèn camera trên tab tắt.
- **Phase 2:** thêm camera gắn với webcam, bấm Test preview, rồi chọn camera đó trên trang giám sát: OSD hiện đúng tên.
- **Phase 3:**
  - Đăng nhập `admin/admin123` rồi tạo một operator.
  - Đăng nhập bằng operator: không thấy menu Tài khoản, gõ thẳng `/accounts` thì bị chặn.
  - Khoá user thì user đó không đăng nhập được.
  - Không xoá được admin cuối cùng.
  - Đổi mật khẩu rồi đăng nhập lại được.
- **Phase 4:**
  - Mỗi vụ bị gắn cờ tạo đúng 1 clip 10s; alert trong 10s sau đó không tạo clip mới. Các clip không trùng khoảng thời gian.
  - Clip phát được và seek được (duration hữu hạn); file tải về mở được bằng trình phát ngoài.
  - Reload trang thì clip vẫn còn.
  - Stop giữa lúc đang ghi vẫn ra clip (ngắn hơn 10s).
- **Phase 5:** thêm cảm biến EAS thì giá trị nhảy live và có dòng log khi trigger. Tắt cảm biến thì trạng thái chuyển sang offline.
- **Tài liệu:** cập nhật `CLAUDE.md` (cây thư mục, danh sách tính năng, và mục "Ngoài phạm vi" giờ đã lỗi thời).

## 11. Ngoài phạm vi

- Dò camera ONVIF tự động, điều khiển PTZ.
- Grid nhiều camera.
- Upload file video để phân tích.
- Firmware ESP32 thật.
- i18n.
- Inference hoặc xử lý video phía client.
- Tối ưu hiệu năng backend ML.
