const fs = require("fs");
const path = require("path");
const { Packer, Table, TableRow, TableCell, Paragraph, WidthType, BorderStyle, AlignmentType, VerticalAlign } = require("docx");
const { p, bullet, chapter, h2, h3, caption, table, figure, makeDoc, run } = require("./report_lib");

function build(FIG, CHARTS) {
const c = [];
const add = (...xs) => xs.flat().forEach((x) => {
  c.push(x);
  if (x instanceof Table) c.push(new Paragraph({ spacing: { before: 0, after: 120, line: 240 }, children: [] }));
});
const B = (t) => [t, { bold: true }];
const I = (t) => [t, { italics: true }];
const chart = (f, cap, w = 560) => figure(path.join(CHARTS, f), cap, w);

// a dashed frame where a screenshot goes, with what to capture
function shot(what, cap) {
  const dash = { style: BorderStyle.DASHED, size: 8, color: "8A8A8A" };
  return [
    new Table({
      width: { size: 9071, type: WidthType.DXA },
      columnWidths: [9071],
      rows: [new TableRow({
        height: { value: 3400, rule: "atLeast" },
        children: [new TableCell({
          width: { size: 9071, type: WidthType.DXA },
          borders: { top: dash, bottom: dash, left: dash, right: dash },
          verticalAlign: VerticalAlign.CENTER,
          margins: { top: 200, bottom: 200, left: 300, right: 300 },
          children: [
            new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 80 }, keepNext: true,
              children: [run("[CHÈN ẢNH CHỤP MÀN HÌNH]", { bold: true, size: 24, color: "6A6A6A" })] }),
            new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, // the frame stays with its caption
              children: [run(what, { italics: true, size: 22, color: "6A6A6A" })] }),
          ],
        })],
      })],
    }),
    caption(cap),
  ];
}

add(chapter(4, "XÂY DỰNG ỨNG DỤNG VÀ KẾT QUẢ THỰC NGHIỆM"));
add(p("Chương này trình bày việc hiện thực hệ thống theo thiết kế ở Chương 3: môi trường phát triển, cấu trúc dự án, cách cài đặt, giao diện các chức năng; sau đó là kết quả thực nghiệm về độ chính xác, hiệu năng và phân tích dữ liệu thu được khi hệ thống chạy thật trong phòng lab."));

// ================================================================== 4.1
add(h2("4.1  Môi trường phát triển và triển khai"));
add(caption("Bảng 4.1  Phần cứng"));
add(table(
  ["Thành phần", "Cấu hình"],
  [
    ["Máy chủ xử lý", "Máy tính xách tay, GPU NVIDIA GeForce RTX 4050 Laptop (6 GB VRAM), Windows 11"],
    ["Camera", "Hai camera IP truyền RTSP, đặt có vùng nhìn chồng lấn trong phòng lab; webcam USB dùng khi trình diễn"],
    ["Thiết bị cảm biến", "Vi điều khiển ESP32 và cảm biến nhiệt độ, độ ẩm DHT11 (chân dữ liệu GPIO 13), cấp nguồn qua USB"],
    ["Mạng", "Mạng Wi-Fi nội bộ của phòng lab; máy chủ, camera và ESP32 cùng một mạng"],
  ],
  [2400, 6671],
));
add(caption("Bảng 4.2  Phần mềm và thư viện chính"));
add(table(
  ["Phần", "Công nghệ, phiên bản"],
  [
    ["Máy chủ", "Python 3.12; PyTorch 2.6 (CUDA 12.4); Ultralytics 8.4 (YOLOv8-pose, YOLOE, ByteTrack); Detectron2 (Hands23); OpenCV 5.0 (giải nén RTSP, VitTrack); PyAV 18 (ghi MP4); websockets 17; NumPy"],
    ["Giao diện", "Node.js 22, pnpm; React 19; TypeScript 6; Vite 8; Tailwind CSS 4"],
    ["Thiết bị IoT", "Arduino IDE, lõi ESP32; thư viện MKL_DHT, WiFiMulti, HTTPClient"],
    ["Thông báo", "Telegram Bot API qua HTTPS"],
    ["Công cụ", "Git, GitHub (kho riêng); Visual Studio Code; matplotlib (vẽ biểu đồ báo cáo)"],
  ],
  [2000, 7071],
));

// ================================================================== 4.2
add(h2("4.2  Cấu trúc dự án"));
add(p("Mã nguồn được tổ chức thành ba phần độc lập: máy chủ (back-end), giao diện web (front-end) và chương trình cho thiết bị cảm biến (firmware). Máy chủ có khoảng 8 700 dòng Python, giao diện khoảng 7 000 dòng TypeScript. Bảng 4.3 mô tả các thư mục chính."));
add(caption("Bảng 4.3  Cấu trúc thư mục của dự án"));
add(table(
  ["Thư mục / tệp", "Nội dung"],
  [
    ["back-end/server.py", "Điểm khởi động máy chủ: WebSocket, đọc tham số dòng lệnh, khởi tạo camera, cảm biến, thông báo"],
    ["back-end/nvr/", "Phần đầu ghi hình: cameras.py (đọc camera, cắt và ghép clip), store.py (lưu trữ), sensors.py và sensor_http.py (cảm biến), positions.py (CSV vị trí), notify.py (Telegram)"],
    ["back-end/pose/", "engine.py (YOLOv8-pose theo lô trên GPU), skeleton.py (hình học thân người)"],
    ["back-end/tracking/", "item_tracker.py (ai lấy món nào), hand_model.py (Hands23), follow.py (đường đi, đặt xuống), item_models.py (YOLOE, VitTrack), identity.py và reid_model.py (định danh qua camera), following.py (nối vào máy chủ)"],
    ["back-end/tools/", "Công cụ chạy tay: ghi hình nhiều camera, chạy ngoại tuyến, chấm điểm, kiểm thử tổng hợp, vẽ biểu đồ báo cáo, xuất TensorRT"],
    ["front-end/src/api/", "Mọi giao tiếp mạng: kết nối WebSocket tới máy chủ"],
    ["front-end/src/domain/", "Kiểu dữ liệu và luật dùng chung (bảng phân quyền, lý do nút bị khoá)"],
    ["front-end/src/features/", "Các trang: auth, live-monitor, clips, cameras, sensors, notifications, accounts, app-shell"],
    ["front-end/src/components/ui/", "Thành phần giao diện dùng chung: nút, hộp thoại, ô nhập"],
    ["firmware/esp32-lab/", "Chương trình ESP32; secrets.h chứa Wi-Fi và mã bí mật, không đưa lên kho mã"],
  ],
  [2900, 6171],
));
add(p(["Giao diện tuân theo một quy tắc ranh giới chặt: chỉ thư mục api/ được giao tiếp mạng; các trang chỉ nhận dữ liệu qua các provider dùng chung; mọi thay đổi giao thức chỉ chạm vào api/ và server.py. Nhờ vậy khi máy chủ thay đổi, phần giao diện cần sửa là nhỏ nhất. Bộ phận định dạng giao diện theo phong cách bảng điều khiển đầu ghi hình (nền tối, viền mảnh, màu hổ phách cho món đang được cầm, đỏ cho cảnh báo, xanh cho chỗ đặt)."]));

// ================================================================== 4.3
add(h2("4.3  Cài đặt và vận hành"));
add(p("Quy trình cài đặt trên một máy mới gồm các bước sau:"));
for (const t of [
  ["Máy chủ: ", "tạo môi trường ảo Python 3.12, cài các thư viện theo requirements.txt (PyTorch bản CUDA 12.4). Detectron2 được biên dịch từ mã nguồn và đặt cùng trọng số Hands23 trong thư mục third_party/; trọng số YOLOE, VitTrack, OSNet-AIN tự tải ở lần chạy đầu và được kiểm tra mã băm SHA-256."],
  ["Thông báo: ", "tạo bot Telegram qua BotFather, ghi mã bot vào tệp .env; người nhận gửi /start cho bot để hiện trong danh sách chờ thêm."],
  ["Giao diện: ", "cài thư viện bằng pnpm và chạy máy chủ phát triển; đăng nhập lần đầu bằng tài khoản quản trị mặc định rồi đổi mật khẩu."],
  ["Thiết bị cảm biến: ", "tạo cảm biến trên trang Sensors để lấy mã cảm biến và mã bí mật, ghi vào secrets.h cùng danh sách mạng Wi-Fi, nạp chương trình một lần."],
]) add(bullet([B(t[0]), t[1]]));
add(p("Máy chủ chạy bằng một lệnh duy nhất; các tham số dòng lệnh cho phép điều chỉnh số camera chạy cùng lúc (mặc định 2), số khung hình phân tích mỗi giây (15), số khung hình hiển thị mỗi giây (25), tắt định danh qua nhiều camera, in chi tiết các quyết định định danh hoặc thời gian của từng bước xử lý để gỡ lỗi."));

// ================================================================== 4.4
add(h2("4.4  Giao diện ứng dụng"));
add(h3("4.4.1  Đăng nhập và khung ứng dụng"));
add(p("Người dùng đăng nhập bằng tên đăng nhập và mật khẩu. Thanh bên trái hiện các trang mà vai trò của người dùng được phép vào, kèm các dấu hiệu nhanh: chấm hổ phách cạnh Monitor khi có camera đang chạy, chấm đỏ cạnh Sensors khi có cảm biến vượt ngưỡng, số clip chưa đánh giá cạnh Clips."));
add(shot("Trang đăng nhập; hoặc khung ứng dụng sau khi đăng nhập (thanh bên trái có các mục Monitor, Clips, Cameras, Sensors, Notifications, Accounts)", "Hình 4.1  Màn hình đăng nhập và khung ứng dụng"));
add(h3("4.4.2  Trang giám sát trực tiếp"));
add(p("Trang Monitor là màn hình chính. Lưới camera có thể chọn số ô (tự động, 1, 2, 4 hoặc 9 ô), kéo thả ô để đổi thứ tự và ẩn các camera đang tắt; lựa chọn được nhớ theo trình duyệt. Trên mỗi ô, hệ thống vẽ khung hoặc khung xương của từng người kèm mã người, vòng đỏ có dấu X ở chỗ món đồ bị lấy, đường đi màu hổ phách khi món đang được cầm cùng khung quanh món đồ, và chấm xanh ở chỗ món được đặt xuống. Thanh trạng thái phía trên cho biết kết nối máy chủ, số camera đang chạy, tổng tốc độ phân tích, cùng nhiệt độ và độ ẩm hiện tại của phòng (chuyển đỏ khi vượt ngưỡng)."));
add(shot("Trang Monitor với 2 camera đang chạy, lúc có người đang cầm một món đồ (thấy vòng đỏ chỗ lấy, đường đi màu hổ phách); thanh trạng thái hiện nhiệt độ, độ ẩm", "Hình 4.2  Trang giám sát trực tiếp"));
add(p("Bấm vào một ô để phóng to camera đó. Bên cạnh hình là nhật ký sự kiện chi tiết (ví dụ: “Món 12 được người #4 cầm lên · tay trái”, “Món 12 được đặt xuống · cầm 0:25”, “Món 7 bị mang ra khỏi hình”, “Món 9 được mang vào từ Camera 1”) và danh sách clip của riêng camera."));
add(shot("Chế độ phóng to một camera: hình lớn, nhật ký sự kiện và danh sách clip của camera bên phải", "Hình 4.3  Chế độ phóng to một camera kèm nhật ký sự kiện"));
add(h3("4.4.3  Trang xem lại và đánh giá clip"));
add(p("Trang Clips liệt kê mọi clip với giờ, camera, độ dài, số món trong clip và trạng thái đánh giá; có bộ lọc theo camera, trạng thái, khoảng thời gian, và bộ lọc được giữ trên địa chỉ trang để chia sẻ. Khi chọn một clip, video phát kèm đường đi đã vẽ sẵn; dòng Items có các nút tua thẳng tới lúc lấy và lúc đặt của từng món; dòng Note là mô tả tiếng Việt do hệ thống sinh ra. Clip đi qua nhiều camera hiện “Cam A → Cam B” với nút nhảy tới từng đoạn. Người xem bấm Correct hoặc Wrong (hoặc phím C, W; phím J, K để chuyển clip) để đánh giá."));
add(shot("Trang Clips: danh sách clip bên trái, một clip đang phát bên phải với dòng Items, Note và hai nút Correct / Wrong", "Hình 4.4  Trang xem lại và đánh giá clip"));
add(h3("4.4.4  Trang quản lý camera"));
add(p("Trang Cameras hiện danh sách camera với nguồn (địa chỉ IP hoặc webcam USB trên máy chủ), trạng thái sống (Live kèm tốc độ, Connecting, Error kèm lý do, Off) và số clip. Admin thêm, sửa, bật tắt, xoá camera; nút Test connection mở đúng nguồn đó trên máy chủ và hiện hình cùng số người đang thấy trước khi lưu. Mật khẩu camera không bao giờ hiện ra: địa chỉ chỉ hiện phần máy, và để nguyên dấu *** khi sửa nghĩa là giữ mật khẩu cũ. Khi đã đủ số camera chạy cùng lúc, nút bật bị khoá kèm lý do."));
add(shot("Trang Cameras: bảng camera; hoặc hộp thoại thêm camera đang Test connection (hiện hình xem trước)", "Hình 4.5  Trang quản lý camera"));
add(h3("4.4.5  Trang cảm biến"));
add(p("Trang Sensors hiện mỗi cảm biến thành một thẻ: loại, tên, vị trí, trạng thái (Online, Triggered, Offline, Waiting, Off), giá trị lớn, biểu đồ nhỏ các số đo gần đây, giờ của số đo cuối; thẻ đang vượt ngưỡng có viền đỏ. Cột bên phải là nhật ký sự kiện cảm biến. Form sửa cảm biến hiện địa chỉ và mã bí mật để nạp vào ESP32."));
add(shot("Trang Sensors với hai thẻ Temperature và Humidity của ESP32 (có biểu đồ nhỏ), cột Sensor events bên phải", "Hình 4.6  Trang cảm biến"));
add(shot("Ảnh chụp thiết bị thật: ESP32 nối với cảm biến DHT11", "Hình 4.7  Thiết bị cảm biến ESP32 và DHT11"));
add(h3("4.4.6  Thông báo Telegram"));
add(p("Trang Notifications (chỉ Admin) cho phép bật tắt thông báo, đặt khung giờ “ngoài giờ”, giờ gửi tin tóm tắt cuối ngày, ngưỡng mất kết nối, dung lượng đĩa tối thiểu và khoảng chống gửi lặp. Mỗi người nhận chọn loại tin muốn nhận, có kèm ảnh, clip hay chỉ chữ (để không gửi hình người ra ngoài khi không cần), và giờ im lặng. Tin “món bị mang ra ngoài” kèm clip và hai nút Đúng / Sai để đánh giá ngay trong Telegram."));
add(shot("Trang Notifications (danh sách người nhận và các loại tin); và ảnh chụp điện thoại một tin Telegram “món bị mang ra ngoài” có clip và nút Đúng / Sai", "Hình 4.8  Cấu hình thông báo và tin nhắn Telegram"));
add(h3("4.4.7  Trang quản lý tài khoản"));
add(p("Trang Accounts (chỉ Admin) cho phép thêm tài khoản, sửa họ tên và vai trò, đặt lại mật khẩu, khoá, mở khoá và xoá. Hệ thống tự kiểm tra các luật an toàn: không được xoá, khoá hay hạ quyền chính mình; luôn còn ít nhất một Admin đang hoạt động; mật khẩu tối thiểu 8 ký tự. Trên toàn bộ giao diện, mọi nút không dùng được đều ghi rõ lý do khi rê chuột hoặc bấm vào, thay vì chỉ bị làm mờ."));
add(shot("Trang Accounts: bảng tài khoản với vai trò Admin / Operator / Viewer", "Hình 4.9  Trang quản lý tài khoản"));


// ================================================================== 4.5 tests
add(h2("4.5  Kiểm thử"));
add(p("Hệ thống được kiểm thử ở hai mức. Mức thứ nhất là bộ kiểm thử tự động cho phần xử lý ở máy chủ: mỗi ca dựng sẵn một chuỗi khung hình tổng hợp (vị trí người, bàn tay, kết quả mô hình giả lập) hoặc một chuỗi số đo, chạy qua đúng mã của máy chủ và so với kết quả mong đợi, không cần GPU hay camera. Bộ kiểm thử được chạy lại sau mỗi thay đổi luật để bảo đảm các trường hợp đã đúng không bị phá vỡ. Mức thứ hai là kiểm thử chức năng trên giao diện, thực hiện bằng tay với camera và thiết bị thật."));
add(h3("4.5.1  Kiểm thử tự động"));
add(p("Bảng 4.4 liệt kê 25 ca kiểm thử tự động theo bốn nhóm: theo dõi món đồ trong một camera (A), định danh và hành trình qua nhiều camera (B), thông báo (C) và cảm biến (D). Lần chạy trên phiên bản cuối cùng cho kết quả 25/25 ca đạt."));
add(caption("Bảng 4.4  Các ca kiểm thử tự động"));
add(table(
  ["Mã", "Tình huống kiểm thử", "Kết quả mong đợi", "KQ"],
  [
    ["A01", "Lấy, mang đi rồi đặt xuống, không thấy lúc thả tay", "Kết luận đặt xuống, đúng chỗ vật nằm", "Đạt"],
    ["A02", "Như A01, có khung của món đồ", "Đặt xuống theo khung vật", "Đạt"],
    ["A03", "Khung VitTrack trượt sang bàn tay lúc đặt", "Vẫn kết luận đặt xuống đúng chỗ", "Đạt"],
    ["A04", "Track id của người đổi trong lúc đang cầm", "Món vẫn được theo, chuyển sang id mới", "Đạt"],
    ["A05", "Lấy rồi đi ra khỏi khung hình", "Món bị mang ra ngoài", "Đạt"],
    ["A06", "Lấy rồi khuất 40 giây, chỗ đó vẫn còn chuyển động (ngồi sau ghế)", "Vẫn đang cầm, không báo mang ra", "Đạt"],
    ["A07", "Đặt xuống, tay vẫn ở cạnh, món nằm yên 8 giây", "Kết luận đặt xuống", "Đạt"],
    ["A08", "Đặt xuống, tay ở cạnh, người bị mất dấu khi món nằm yên", "Đặt xuống, không phải mang ra", "Đạt"],
    ["A09", "Hands23 thấy cầm 1–4 giây có nhấp nháy, tay di chuyển", "Một món, đúng chỗ lấy và chỗ đặt", "Đạt"],
    ["A10", "Thấy vật trong tay rồi bị che, người đi tiếp ra ngoài", "Mang ra; đường đi cắt ở chỗ thấy vật lần cuối", "Đạt"],
    ["A11", "Mang ra rồi quay lại cùng món đồ", "Nối tiếp hành trình cũ, giữ chỗ lấy thật", "Đạt"],
    ["B01", "Một người xuất hiện ở hai camera", "Một mã người", "Đạt"],
    ["B02", "Người giống hệt xuất hiện khi người kia vẫn trong hình", "Mã người khác", "Đạt"],
    ["B03", "Track mới bắt đầu ngay chỗ một người vừa mất, ngoại hình giống", "Nhận ngay là người cũ", "Đạt"],
    ["B04", "Lấy ở camera A, người cầm sang camera B, đặt ở B", "Chỉ mang sang B khi A đã thấy chính vật; đặt ở B thì kết thúc ở cả A", "Đạt"],
    ["B05", "Một lần lấy được hai camera thấy dưới hai mã người", "Gộp thành một người, một món khi cả hai thấy vật", "Đạt"],
    ["B06", "Lấy ở camera C trong lúc camera A có hai món đang cầm", "Không gộp", "Đạt"],
    ["B07", "Một món đang cầm đồng thời ở hai camera", "Một món, một người", "Đạt"],
    ["B08", "Hai người giống nhau, một track chỉ thấy nửa thân gần cả hai", "Chọn người đang hiện ở camera khác", "Đạt"],
    ["B09", "Món bị mang ra khỏi A, người mới ở D đang cầm đồ", "Giữ mã người và mã món cũ", "Đạt"],
    ["B10", "Mỗi camera có hai món đang cầm", "Ghép đúng cặp theo màu món đồ", "Đạt"],
    ["B11", "Lưu định danh rồi khởi động lại", "Đọc lại đủ người; người cũ được nhận lại; mã món đếm tiếp", "Đạt"],
    ["B12", "Món được mang vào từ camera A, đặt ở camera B", "Theo từ bàn tay; kết thúc ở B", "Đạt"],
    ["C01", "Lấy đồ ngoài giờ; món bị mang ra; người nhận bấm Sai; người lạ bấm nút", "Một tin, tin lặp bị giữ; mỗi người nhận một lần sau thời gian chờ, kèm nút; không gửi nếu món quay lại tay; giờ im lặng, chỉ chữ được tôn trọng; ghi đánh giá Sai; người lạ bị từ chối", "Đạt"],
    ["D01", "Thiết bị giả lập gửi số đo qua HTTP", "Tìm được máy chủ qua UDP; số đo trả 204; sai mã bí mật trả 401; báo sau 2 lần đọc liên tiếp, cả ngưỡng cao và thấp; trở lại bình thường có vùng trễ", "Đạt"],
  ],
  [700, 3700, 3971, 700],
));
add(p("Ngoài bộ kiểm thử trên, phần giao diện được kiểm tra kiểu dữ liệu bằng trình biên dịch TypeScript và kiểm tra quy tắc mã bằng ESLint mỗi lần đóng gói; độ chính xác của toàn bộ chuỗi xử lý trên video thật được kiểm tra bằng video có đáp án (mục 4.6.1)."));
add(h3("4.5.2  Kiểm thử chức năng"));
add(p("Bảng 4.5 liệt kê các ca kiểm thử chức năng thực hiện trên giao diện với camera và thiết bị thật. Nhóm chạy lại toàn bộ các ca này trên phiên bản nộp và ghi kết quả vào cột cuối."));
add(caption("Bảng 4.5  Các ca kiểm thử chức năng"));
add(table(
  ["Mã", "Các bước thực hiện", "Kết quả mong đợi", "KQ"],
  [
    ["F01", "Đăng nhập với mật khẩu đúng, mật khẩu sai, tài khoản bị khoá", "Đúng: vào Monitor; sai hoặc bị khoá: báo lỗi, không vào được", "[  ]"],
    ["F02", "Đăng nhập bằng Viewer, mở trang Accounts và Cameras", "Không vào được Accounts; không có nút thêm, sửa, xoá camera", "[  ]"],
    ["F03", "Admin thêm camera RTSP, bấm Test connection", "Hiện hình xem trước và số người đang thấy; lưu xong camera chạy", "[  ]"],
    ["F04", "Đã có 2 camera chạy, bật camera thứ ba", "Nút bật bị khoá và ghi lý do", "[  ]"],
    ["F05", "Sửa camera, để nguyên mật khẩu ***", "Giữ mật khẩu cũ; mật khẩu không hiện ở đâu trên giao diện", "[  ]"],
    ["F06", "Monitor: đổi số ô, kéo thả đổi chỗ, ẩn camera tắt, tải lại trang", "Bố cục và thứ tự được giữ nguyên", "[  ]"],
    ["F07", "Cầm một món trước camera, mang đi rồi đặt xuống", "Vòng đỏ ở chỗ lấy, đường đi màu hổ phách, nhật ký báo lấy và đặt; clip mới xuất hiện ở Clips", "[  ]"],
    ["F08", "Cầm một món đi ra khỏi phòng", "Sau thời gian chờ có tin Telegram kèm clip và nút Đúng / Sai", "[  ]"],
    ["F09", "Ngắt mạng camera rồi nối lại", "Ô giữ hình cuối mờ đi kèm lý do; tự chạy lại khi có mạng", "[  ]"],
    ["F10", "Clips: lọc theo camera, đánh giá bằng phím C / W", "Lọc đúng; đánh giá được lưu và cập nhật trên trình duyệt khác", "[  ]"],
    ["F11", "Đưa ESP32 sang mạng Wi-Fi khác", "Thiết bị tự tìm lại máy chủ, số đo tiếp tục hiện", "[  ]"],
    ["F12", "Làm nóng hoặc làm ẩm cảm biến vượt ngưỡng, rồi để trở lại", "Thẻ cảm biến và thanh trạng thái chuyển đỏ, có tin Telegram; trở lại bình thường có tin báo", "[  ]"],
    ["F13", "Tắt ESP32", "Sau 3 chu kỳ cảm biến chuyển sang offline", "[  ]"],
    ["F14", "Khởi động lại máy chủ giữa ngày", "Mã người được giữ, số món trong ngày đếm tiếp", "[  ]"],
    ["F15", "Admin tự xoá, khoá hoặc hạ quyền chính mình", "Bị từ chối kèm lý do; luôn còn ít nhất một Admin", "[  ]"],
  ],
  [700, 3700, 3971, 700],
));

// ================================================================== 4.6
add(h2("4.6  Kết quả thực nghiệm"));
add(h3("4.6.1  Độ chính xác trên video có đáp án"));
add(p("Bộ dữ liệu đánh giá là một video quay bằng Camera 3 trong phòng lab, dài khoảng 3 phút, có một người thao tác với đồ trên bàn và trên tủ. Người xem ghi tay 6 lần lấy và 6 lần đặt làm đáp án. Hệ thống được chạy ngoại tuyến trên đoạn video này (cho cùng kết quả ở mọi lần chạy) và chấm điểm tự động. Bảng 4.6 so sánh các cấu hình mô hình đã dùng qua các giai đoạn."));
add(caption("Bảng 4.6  So sánh các cấu hình mô hình trên video lab"));
add(table(
  ["Cấu hình", "Lấy", "Đặt", "Sự kiện thừa", "Thời gian chạy"],
  [
    ["Chỉ VideoMAE (giai đoạn đầu)", "5/6", "5/6", "0", "–"],
    ["VideoMAE + Hands23 + SAM 2.1", "6/6", "6/6", "1 món suy ra", "khoảng 23 phút"],
    ["Bộ mô hình hiện tại (Hands23, YOLOE, VitTrack)", "6/6", "6/6", "0", "khoảng 3 phút"],
  ],
  [3871, 900, 900, 1500, 1900],
));
add(p(["Bộ mô hình hiện tại phát hiện đủ ", B("6/6 lần lấy và 6/6 lần đặt"), ", không có sự kiện thừa, và chạy ngoại tuyến nhanh hơn khoảng 8 lần so với khi còn VideoMAE và SAM 2.1. Thời gian chạy được đo khi GPU đang được dùng chung với một tiến trình khác, nên chỉ có ý nghĩa so sánh tương đối. Ngoài các mốc trong đáp án, hệ thống còn báo thêm 3 sự kiện; khi xem lại hình, cả ba đều là thao tác thật mà bản ghi tay đã bỏ sót (một khoảng thực ra có hai cặp lấy, đặt; và một lần cầm cái bát lên ngay trước khi video hết). Điều này cho thấy việc ghi tay đáp án cũng có sai sót và cần được kiểm tra chéo."]));
add(p("Để đánh giá đóng góp của từng luật dự phòng, nhóm lần lượt tắt từng luật và chạy lại trên cùng video (sai lệch cho phép 6 giây), kết quả ở Bảng 4.7."));
add(caption("Bảng 4.7  Kết quả khi bỏ từng luật dự phòng"));
add(table(
  ["Cấu hình", "Lấy", "Đặt", "Thừa"],
  [
    ["Bộ đầy đủ (VitTrack bám theo Hands23)", "6/6", "6/6", "0"],
    ["VitTrack không bám theo Hands23", "6/6", "6/6", "0"],
    ["Bỏ luật bàn tay đứng yên + chỗ đổi khác", "6/6", "6/6", "0"],
    ["Bỏ luật khung nằm yên (nền kép)", "6/6", "6/6", "0"],
    ["Bỏ luật loại khung bám nhầm đồ có sẵn", "6/6", "6/6", "0"],
    ["Bỏ luật nối lại track id", "6/6", "6/6", "0"],
  ],
  [5771, 1100, 1100, 1100],
));
add(p(["Trên video này, Hands23 quyết định mọi lần lấy và đặt, nên bỏ luật nào kết quả cũng không đổi. Kết quả này ", B("không"), " chứng minh các luật dự phòng là thừa: video chỉ có một người, không có lúc bàn tay bị che khi đặt đồ, VitTrack không trượt và người không bị đổi track id, nên không có tình huống nào để các luật đó phải hoạt động. Các luật này được thêm vào từ những lỗi quan sát được khi chạy trên camera thật (Bảng 3.6). Cần quay thêm các cảnh có những tình huống đó, cùng cảnh hai camera có đáp án, để đánh giá chính xác hơn."]));
add(h3("4.6.2  Tái nhận dạng người"));
add(p("Trên video lab, khoảng cách cosine giữa trung bình các lần nhìn của cùng một người nằm trong khoảng 0,01–0,12, còn giữa hai người khác nhau là 0,20–0,54. Ngưỡng 0,18 mà hệ thống dùng nằm giữa hai vùng này. Với bản lớn hơn OSNet-AIN x1.0, 95% các lần nhìn của cùng một người cách nhau không quá 0,27 (bản x0.25 là 0,34), còn khoảng cách giữa hai người khác nhau như nhau ở cả hai bản; vì vậy hệ thống giữ bản x0.25 nhẹ hơn. Khi camera chỉ thấy nửa thân người (camera đặt sát bàn), khoảng cách này kém tin cậy hơn nhiều, nên hệ thống phải dựa vào các bằng chứng lấy đồ, cầm đồ đã trình bày ở mục 3.3.5."));
add(h3("4.6.3  Hiệu năng"));
add(caption("Bảng 4.8  Hiệu năng đo trên RTX 4050 Laptop"));
add(table(
  ["Hạng mục", "Kết quả"],
  [
    ["YOLOv8n-pose, 4 khung hình gộp một lô", "19 ms cho cả lô (so với 53 ms khi chạy riêng từng khung)"],
    ["Hands23 (fp16, cạnh ngắn 480)", "khoảng 150 ms mỗi khung; chạy khoảng 4 lần/giây mỗi camera"],
    ["VitTrack (CPU)", "khoảng 5 ms mỗi khung"],
    ["Hiển thị trên Monitor, camera gửi 25 khung/giây", "23,7 khung/giây"],
    ["Hiển thị khi phân tích bị làm chậm còn 3,5 khung/giây", "vẫn đạt 13 khung/giây (hình không chờ mô hình)"],
    ["Phân tích, 2 camera cùng lúc", "khoảng 5–12 khung/giây mỗi camera; VRAM gần đầy"],
    ["Mật độ điểm vị trí khi chạy thật (Camera 3)", "trung vị 11,5 điểm/giây mỗi hành trình (Hình 4.17)"],
  ],
  [4300, 4771],
));
add(p("Kết quả cho thấy việc tách vòng hiển thị khỏi vòng phân tích đạt mục tiêu: hình luôn mượt theo tốc độ camera, còn tốc độ phân tích phụ thuộc tải GPU. Hands23 là thành phần dùng GPU nhiều nhất, và là lý do hệ thống giới hạn chạy tối đa 2 camera cùng lúc trên phần cứng này."));

// ---------------------------------------------------------------- 4.5.4 operating data
add(h3("4.6.4  Phân tích dữ liệu vận hành"));
add(p(["Phần này phân tích dữ liệu mà hệ thống tự ghi lại khi chạy thật trên Camera 3 trong hai ngày 19 và 20/11/2026: tệp CSV vị trí món đồ và các đánh giá clip. Dữ liệu gồm ", B("1622 hành trình"), ", 958 clip và 25 clip đã được đánh giá. Cần lưu ý dữ liệu được thu trong lúc hệ thống vẫn đang được phát triển và điều chỉnh, không phải một đợt thu có kiểm soát; vì vậy các con số mô tả đặc điểm hoạt động và hành vi của hệ thống, chưa phải độ chính xác cuối cùng. Các biểu đồ được vẽ tự động bằng công cụ report_charts.py, dùng bảng màu đã kiểm tra khả năng phân biệt với người mù màu."]));
add(chart("01_lay_do_theo_gio.png", "Hình 4.10  Số lần lấy đồ theo giờ trong ngày"));
add(p("Hình 4.10 cho thấy nhịp hoạt động của phòng lab: đông nhất vào buổi chiều, cao nhất lúc 15–16 giờ (350 lần), tiếp theo là 14–15 giờ (294) và 16–17 giờ (258). Vẫn có hoạt động vào buổi tối và sau nửa đêm (22 giờ: 65 lần, 23 giờ: 35, 0 giờ: 16, 1 giờ: 10). Đây là cơ sở cho loại thông báo “lấy đồ ngoài giờ”, và khung giờ này nên được đặt theo nội quy của từng phòng lab."));
add(chart("02_thoi_gian_cam.png", "Hình 4.11  Phân bố thời gian cầm một món đồ"));
add(p("Thời gian cầm rất lệch (Hình 4.11, trục ngang thang logarit): trung vị chỉ 6,2 giây, 90% hành trình ngắn hơn 45,5 giây, nhưng có lần kéo dài tới 756 giây. Phần lớn thao tác trong lab là cầm lên, xem, rồi đặt lại; một số ít là mang đồ về chỗ ngồi làm việc. Phân bố này là căn cứ để đặt độ dài tối đa của một clip, và giải thích vì sao báo cáo dùng trung vị thay cho trung bình."));
add(chart("03_ket_thuc_hanh_trinh.png", "Hình 4.12  Cách một hành trình kết thúc"));
add(p("Phần lớn hành trình (1484, chiếm 91,5%) kết thúc bằng việc đặt đồ xuống trong khung hình; 126 hành trình (7,8%) kết thúc vì món đồ bị mang ra khỏi khung hình; 12 hành trình (0,7%) vẫn đang được cầm khi dữ liệu kết thúc (Hình 4.12). Nhóm “mang ra khỏi hình” chính là đối tượng của thông báo quan trọng nhất; với một camera, một phần trong số đó là người mang đồ sang vùng camera không thấy chứ chưa hẳn ra khỏi phòng, đây là lý do cần camera thứ hai có vùng nhìn chồng lấn."));
add(chart("04_heatmap_lay_dat.png", "Hình 4.13  Mật độ chỗ lấy (trái) và chỗ đặt (phải) trên ảnh Camera 3"));
add(p("Hình 4.13 vẽ mật độ chỗ lấy và chỗ đặt chồng lên ảnh thật của phòng lab. Không cần khoanh vùng trước, hệ thống tự cho thấy những vị trí đồ hay được lấy và đặt, tập trung ở mặt bàn làm việc. Đây là minh chứng cho cách tiếp cận “đồ ở bất cứ đâu” của đề tài. Vì toạ độ chỉ có nghĩa với một góc nhìn cố định, hình này chỉ dùng 1276 hành trình ghi lúc Camera 3 nhìn đúng góc của ảnh nền (13:10–17:14 và 17:21–19:24 ngày 19/11, xác định bằng cách so khớp đặc trưng ảnh của từng clip); ngoài các khoảng đó camera đã bị xoay hoặc chuyển sang chỗ khác. Ảnh nền là trung vị khung hình giữa của 314 clip trong cùng góc nhìn, để loại người và các nét vẽ ra khỏi ảnh; khuôn mặt còn sót được làm mờ."));
add(chart("05_duong_di.png", "Hình 4.14  Hành trình của ba món đồ trên Camera 3"));
add(p("Hình 4.14 minh hoạ ba hành trình thật, mỗi hành trình gồm chỗ lấy, đường đi trong tay và chỗ đặt. Ví dụ, món 1387 do người #327 cầm lúc 16:29 ngày 19/11 trong 11 giây và được dời đi khoảng 0,42 chiều rộng khung hình. Công cụ vẽ chọn tự động, trong cùng các khoảng thời gian như Hình 4.13, những hành trình có đường cong tự nhiên, không có điểm nhảy bất thường."));
add(chart("06_khoang_cach_lay_dat.png", "Hình 4.15  Khoảng cách từ chỗ lấy đến chỗ đặt"));
add(p("Trong 1484 lần đặt, 76,8% món đồ được đặt lại trong phạm vi 0,15 khung hình so với chỗ lấy, trung vị khoảng cách chỉ 0,020 (Hình 4.15). Nói cách khác, phần lớn đồ được cầm lên rồi đặt lại gần như đúng chỗ cũ. Ngưỡng 0,15 cũng là ngưỡng mà tin tóm tắt cuối ngày dùng để đếm “món không về chỗ cũ”. Mặt khác, một phần các hành trình rất ngắn, đặt lại đúng chỗ có thể là lần bàn tay chỉ chạm vào đồ mà hệ thống coi là lấy; đây là điểm cần đánh giá thêm."));
add(chart("07_nguon_diem.png", "Hình 4.16  Nguồn của các điểm vị trí trên đường đi"));
add(p("Hình 4.16 cho thấy cách kết hợp nhiều mô hình hoạt động thế nào trong thực tế: 43,1% điểm vị trí đến từ việc Hands23 thấy chính món đồ trong tay, 38,4% từ khung vật của VitTrack giữa các lần Hands23 quan sát, và chỉ 18,5% phải ước lượng theo bàn tay khi vật bị che. Như vậy hệ thống thấy được chính món đồ trong 81,5% thời gian; phần còn lại là nơi đường đi kém chính xác hơn. Tỉ lệ này khác nhau giữa các ngày: ngày 20/11 phần phải theo bàn tay lên tới 43%, cho thấy độ chính xác của đường đi phụ thuộc nhiều vào tư thế người và góc nhìn của camera trong từng buổi."));
add(chart("08_mat_do_diem.png", "Hình 4.17  Mật độ điểm vị trí của mỗi hành trình"));
add(p("Mỗi hành trình có trung vị 11,5 điểm vị trí mỗi giây (10% hành trình dưới 7,7; 90% dưới 14,0), gần với mức tối đa 15 lần phân tích mỗi giây (Hình 4.17). Đây là bằng chứng đo trên dữ liệu thật cho yêu cầu hiệu năng: đường đi của món đồ được cập nhật đủ dày để vẽ mượt và cắt clip chính xác."));
add(chart("10_danh_gia_clip.png", "Hình 4.18  Kết quả đánh giá clip của người xem"));
add(p(["Trong 25 clip đã được đánh giá, 16 clip Đúng và 9 clip Sai, tỉ lệ đúng 64,0% với khoảng tin cậy Wilson 95% là ", B("44,5–79,8%"), " (Hình 4.18). Khoảng tin cậy rất rộng cho thấy số clip đã đánh giá còn quá ít để kết luận; nhóm cần đánh giá thêm khoảng 100–200 clip để khoảng này hẹp lại, và nên ghi kèm lý do của mỗi clip Sai (lấy nhầm, đặt nhầm, báo nhầm mang ra ngoài) để biết cần cải thiện phần nào."]));
add(chart("11_hanh_trinh_moi_id.png", "Hình 4.19  Số hành trình của mỗi mã người"));
add(p("Trong hai ngày, hệ thống tạo ra 250 mã người: 70 mã chỉ có một hành trình, 103 mã có 2–5 hành trình, 68 mã có 6–20 hành trình và 9 mã có trên 20 hành trình (Hình 4.19). Con số 250 lớn hơn nhiều so với số người thật sử dụng phòng lab trong hai ngày, nghĩa là ReID còn tách một người thành nhiều mã, nhất là khi người đó rời đi lâu hơn thời gian ghi nhớ hoặc khi camera chỉ thấy một phần cơ thể. Đây là một hạn chế được nêu ở Chương 5."));
add(h3("4.6.5  Cảm biến môi trường"));
add(p("Thiết bị ESP32 với cảm biến DHT11 đã hoạt động ổn định: tự tìm máy chủ khi đổi mạng, gửi số đo mỗi 30 giây, hiển thị trên thanh trạng thái và trang Sensors, ghi sự kiện và gửi Telegram khi vượt ngưỡng hoặc trở lại bình thường. Việc yêu cầu hai lần đọc liên tiếp và vùng trễ quanh ngưỡng đã loại bỏ hiện tượng báo bật tắt liên tục do cảm biến thỉnh thoảng đọc lệch. Tuy nhiên, phần cảm biến được hoàn thiện sau cùng nên chưa có đủ dữ liệu dài ngày để phân tích xu hướng nhiệt độ, độ ẩm của phòng."));

// ================================================================== 4.7
add(h2("4.7  Đánh giá chung"));
add(caption("Bảng 4.9  Mức độ đạt được so với mục tiêu"));
add(table(
  ["Mục tiêu (mục 1.2.2)", "Kết quả", "Đánh giá"],
  [
    ["Phát hiện lấy, đặt", "6/6 lấy, 6/6 đặt trên video có đáp án; 1622 hành trình khi chạy thật", "Đạt trên dữ liệu kiểm soát; cần thêm dữ liệu khó"],
    ["Theo dõi hành trình", "Đường đi, chỗ đặt, mang ra; 81,5% điểm thấy chính món đồ; clip có vẽ đường đi", "Đạt"],
    ["Theo dõi qua nhiều camera", "Mã người, mã món chung; ghép clip nhiều camera", "Đạt về chức năng; chưa có số đo có đáp án, ReID còn tách mã"],
    ["Thời gian thực", "Hiển thị 23,7/25 khung/giây; phân tích 5–12 khung/giây với 2 camera", "Đạt một phần (phân tích thấp hơn 10 khung/giây khi GPU bận)"],
    ["Môi trường phòng lab", "ESP32 + DHT11, ngưỡng cao/thấp, tự tìm máy chủ", "Đạt"],
    ["Cảnh báo có chọn lọc", "5 loại tin, giờ im lặng, chống gửi lặp, đánh giá trong Telegram", "Đạt"],
    ["Giao diện web", "7 trang, phân quyền 3 vai trò", "Đạt; đăng nhập chưa kiểm tra ở máy chủ"],
    ["Đánh giá được", "Công cụ chấm điểm, kiểm thử 25 tình huống, CSV, biểu đồ", "Đạt; số clip đã đánh giá còn ít"],
  ],
  [2300, 3971, 2800],
));
add(p("Nhìn chung, hệ thống đạt được các mục tiêu đề ra ở mức chức năng và chạy ổn định trên camera thật. Điểm mạnh nổi bật là theo dõi được hành trình của món đồ mà không cần gắn thẻ hay khoanh vùng, và mọi kết quả đều có bằng chứng video để kiểm tra. Hạn chế chính nằm ở quy mô dữ liệu đánh giá (một video có đáp án, 25 clip được đánh giá) và độ ổn định của ReID; các hạn chế này được phân tích ở Chương 5."));

// ================================================================== 4.8
add(h2("4.8  Tiểu kết chương"));
add(p("Chương 4 đã trình bày việc hiện thực hệ thống: môi trường phát triển, cấu trúc dự án, cách cài đặt và giao diện của các chức năng. Kết quả thực nghiệm cho thấy bộ mô hình gọn hiện tại phát hiện đủ mọi lần lấy, đặt trên video có đáp án và nhanh hơn khoảng 8 lần so với bộ mô hình ban đầu; hình hiển thị đạt gần đúng tốc độ camera; dữ liệu vận hành của 1622 hành trình mô tả được nhịp hoạt động của phòng lab và cách hệ thống theo dõi món đồ trong thực tế, đồng thời chỉ ra những điểm cần cải thiện."));

  return c;
}

module.exports = build;

// run alone: node chX.js <out.docx> <figures dir> [<charts dir>]
if (require.main === module) {
  const OUT = process.argv[2];
  Packer.toBuffer(makeDoc(build(process.argv[3], process.argv[4]))).then((buf) => {
    fs.mkdirSync(path.dirname(OUT), { recursive: true });
    fs.writeFileSync(OUT, buf);
    console.log("wrote", OUT);
  });
}
