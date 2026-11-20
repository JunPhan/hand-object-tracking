const fs = require("fs");
const path = require("path");
const { Packer, Table, Paragraph } = require("docx");
const { p, bullet, chapter, h2, h3, caption, table, figure, makeDoc } = require("./report_lib");

function build(FIG, CHARTS) {
const c = [];
const add = (...xs) => xs.flat().forEach((x) => {
  c.push(x);
  if (x instanceof Table) c.push(new Paragraph({ spacing: { before: 0, after: 120, line: 240 }, children: [] }));
});
const B = (t) => [t, { bold: true }];
const I = (t) => [t, { italics: true }];
const fig = (f, cap, w = 560) => figure(path.join(FIG, f), cap, w);
// a use case specification as a two-column table
const spec = (rows) => table(["Mục", "Nội dung"], rows, [2100, 6971]);

add(chapter(3, "PHƯƠNG PHÁP NGHIÊN CỨU VÀ THIẾT KẾ HỆ THỐNG"));
add(p("Chương này trình bày cách các thành phần ở Chương 2 được kết hợp thành một hệ thống hoàn chỉnh. Nội dung gồm: phân tích yêu cầu; kiến trúc tổng thể và luồng xử lý; phương pháp theo dõi hành trình của món đồ, phần cốt lõi của đề tài; các thách thức kỹ thuật gặp phải và cách giải quyết; thiết kế chức năng bằng sơ đồ use case và sơ đồ tuần tự; thiết kế dữ liệu; và phương pháp đánh giá."));

// ================================================================== 3.1
add(h2("3.1  Phân tích yêu cầu"));
add(h3("3.1.1  Tình huống và các bên liên quan"));
add(p("Đề tài lấy bối cảnh một phòng lab của khoa Công nghệ thông tin có khoảng 10–20 sinh viên và nghiên cứu viên ra vào mỗi ngày, cùng vài trăm món đồ dùng chung. Phòng đã có camera IP nhưng camera chỉ ghi hình; việc mượn trả dựa vào sổ tay và sự tự giác; máy chạy GPU cả ngày làm phòng nóng lên, còn mùa nồm thì độ ẩm cao. Người phụ trách lab cần một hệ thống dùng lại camera sẵn có, tự nhận ra lúc lấy và lúc đặt đồ, lưu bằng chứng xem lại nhanh, chỉ báo khi có chuyện đáng chú ý, và chạy trên một máy tính trong phòng. Bảng 3.1 liệt kê các bên liên quan và mối quan tâm của họ."));
add(caption("Bảng 3.1  Các bên liên quan"));
add(table(
  ["Bên liên quan", "Mối quan tâm"],
  [
    ["Người phụ trách lab", "Biết đồ đang ở đâu và ai đã lấy; được báo khi đồ bị mang ra ngoài, khi có người lấy đồ ngoài giờ, khi phòng quá nóng hoặc quá ẩm"],
    ["Trợ giảng, kỹ thuật viên", "Theo dõi màn hình camera; xem lại và đánh giá clip là Đúng hay Sai"],
    ["Sinh viên, nghiên cứu viên", "Là người được ghi hình; cần được biết phòng có camera và hình ảnh không bị dùng sai mục đích; có lợi khi tìm lại đồ thất lạc"],
    ["Quản trị hệ thống", "Cấu hình camera, cảm biến, người nhận thông báo; quản lý tài khoản; vận hành máy chủ"],
    ["Ban quản lý khoa", "Quy định về việc lắp camera và lưu giữ dữ liệu cá nhân"],
    ["Nhóm phát triển", "Có dữ liệu để đo độ chính xác và cải thiện hệ thống"],
  ],
  [2600, 6471],
));
add(h3("3.1.2  Tác nhân và phân quyền"));
add(p("Hệ thống có ba vai trò người dùng web theo mô hình kế thừa quyền: Viewer chỉ xem; Operator có mọi quyền của Viewer và được đánh giá clip; Admin có toàn quyền. Ngoài ra còn hai tác nhân không đăng nhập web: người nhận thông báo Telegram (một người hoặc một nhóm chat do Admin thêm vào) và thiết bị cảm biến ESP32. Quyền của từng vai trò được khai báo ở một bảng duy nhất trong mã nguồn giao diện, để menu, trang và nút bấm đều thống nhất (Bảng 3.2)."));
add(caption("Bảng 3.2  Ma trận phân quyền"));
add(table(
  ["Quyền", "Viewer", "Operator", "Admin"],
  [
    ["Xem giám sát trực tiếp, nhật ký sự kiện", "✓", "✓", "✓"],
    ["Xem, tải clip", "✓", "✓", "✓"],
    ["Xem danh sách camera, cảm biến", "✓", "✓", "✓"],
    ["Đánh giá clip Đúng / Sai", "", "✓", "✓"],
    ["Kích hoạt cảm biến giả lập (demo)", "", "✓", "✓"],
    ["Thêm, sửa, bật tắt, xoá camera và cảm biến", "", "", "✓"],
    ["Xoá clip", "", "", "✓"],
    ["Cấu hình thông báo Telegram", "", "", "✓"],
    ["Quản lý tài khoản và phân quyền", "", "", "✓"],
  ],
  [5271, 1200, 1300, 1300],
));
add(h3("3.1.3  Yêu cầu chức năng"));
add(caption("Bảng 3.3  Yêu cầu chức năng"));
add(table(
  ["Mã", "Yêu cầu", "Mô tả"],
  [
    ["FR1", "Phát hiện lấy, đặt", "Nhận ra lần lấy và lần đặt đồ chỉ từ hình ảnh, ở bất kỳ đâu trong khung hình, không gắn thẻ, không khoanh vùng trước"],
    ["FR2", "Hành trình món đồ", "Theo đường đi của món trong tay; kết thúc khi được đặt xuống hoặc bị mang ra khỏi hình; người mang quay lại trong 60 giây thì nối tiếp hành trình cũ"],
    ["FR3", "Nhiều camera", "Giữ một mã định danh cho mỗi người và mỗi món đồ trên mọi camera; ghép hành trình qua nhiều camera thành một clip"],
    ["FR4", "Lưu bằng chứng", "Lưu clip kèm mô tả, đường đi và đánh giá Đúng/Sai; tự xoá clip cũ sau 30 ngày, trừ clip đã đánh giá Đúng"],
    ["FR5", "Cảm biến môi trường", "Nhận số đo nhiệt độ, độ ẩm; báo khi vượt ngưỡng cao hoặc thấp và khi trở lại bình thường"],
    ["FR6", "Thông báo", "Gửi Telegram theo loại tin: đồ bị mang ra ngoài, lấy đồ ngoài giờ, cảm biến, sự cố hệ thống, tóm tắt cuối ngày; chống gửi lặp"],
    ["FR7", "Quản lý", "Quản lý camera, cảm biến, người nhận thông báo và tài khoản trên web, có phân quyền"],
    ["FR8", "Dữ liệu phân tích", "Ghi vị trí món đồ theo từng khung hình ra tệp CSV để phân tích và vẽ biểu đồ"],
  ],
  [800, 2000, 6271],
));
add(h3("3.1.4  Yêu cầu phi chức năng"));
add(caption("Bảng 3.4  Yêu cầu phi chức năng"));
add(table(
  ["Nhóm", "Yêu cầu"],
  [
    ["Hiệu năng", "Hai camera trên một máy tính xách tay RTX 4050; hình hiển thị theo tốc độ camera gửi (25 khung hình/giây); phân tích theo kịp khoảng 10 khung hình/giây trở lên"],
    ["Độ chính xác", "Đo được bằng đáp án ghi tay và công cụ chấm điểm tự động"],
    ["Độ tin cậy", "Camera mất kết nối thì tự nối lại; một khung hình xử lý lỗi không làm dừng camera; khởi động lại máy chủ không mất mã định danh người và vẫn đếm tiếp số món trong ngày"],
    ["Riêng tư, bảo mật", "Mọi xử lý chạy trên máy trong lab; không nhận diện khuôn mặt, không lưu tên người; mật khẩu camera không hiện trên giao diện; thiết bị cảm biến phải gửi kèm mã bí mật riêng"],
    ["Dễ dùng", "Chỉ cần trình duyệt; mọi nút bị khoá đều ghi lý do; thiết bị ESP32 chỉ nạp chương trình một lần, mang qua lại giữa các mạng vẫn tự tìm được máy chủ"],
    ["Mở rộng", "Thêm camera, cảm biến ngay trên giao diện; thiết bị mới chỉ cần gửi số đo theo một giao thức HTTP thống nhất"],
  ],
  [2000, 7071],
));

// ================================================================== 3.2
add(h2("3.2  Kiến trúc tổng thể"));
add(p(["Hệ thống theo kiến trúc ", B("tập trung ở máy chủ"), " (Hình 3.1). Một máy tính có GPU đặt trong phòng lab đọc trực tiếp luồng RTSP của các camera, chạy toàn bộ mô hình, lưu clip và dữ liệu, gửi thông báo, đồng thời phục vụ giao diện web. Trình duyệt chỉ hiển thị kết quả, không xử lý ảnh. Cách làm này giúp camera chạy liên tục kể cả khi không ai mở giao diện, mọi người xem cùng thấy một kết quả, và hình ảnh không phải gửi ra ngoài phòng lab."]));
add(fig("h3_1_kien_truc.png", "Hình 3.1  Kiến trúc tổng thể của hệ thống", 560));
add(p("Các thành phần chính của máy chủ được tổ chức thành các gói mã nguồn như Bảng 3.5."));
add(caption("Bảng 3.5  Các thành phần của máy chủ"));
add(table(
  ["Gói / tệp", "Thành phần", "Nhiệm vụ"],
  [
    ["server.py", "Máy chủ WebSocket", "Nhận yêu cầu từ giao diện, đẩy hình và sự kiện xuống trình duyệt, khởi tạo các thành phần khác"],
    ["nvr/cameras.py", "CameraWorker, ClipJoiner", "Đọc camera, hai vòng lặp hiển thị và phân tích, vòng đệm hình, cắt và ghép clip"],
    ["pose/engine.py", "Engine", "Chạy YOLOv8n-pose theo lô cho mọi camera, ByteTrack riêng từng camera"],
    ["tracking/", "ItemTracker, Follower, Registry", "Hands23, YOLOE, VitTrack, nền kép, các luật lấy/đặt, mã định danh qua nhiều camera (OSNet-AIN)"],
    ["nvr/sensors.py, sensor_http.py", "Cảm biến", "Nhận số đo qua HTTP, tìm máy chủ qua UDP, so ngưỡng, ghi sự kiện"],
    ["nvr/notify.py", "Notifier", "Gửi Telegram, nút đánh giá, giờ im lặng, chống gửi lặp, tin tóm tắt"],
    ["nvr/store.py, positions.py", "Lưu trữ", "Đọc ghi các tệp JSON, MP4, CSV trong thư mục data/"],
  ],
  [2500, 2400, 4171],
));
add(h3("3.2.1  Hai vòng lặp cho mỗi camera"));
add(p(["Một yêu cầu quan trọng là hình trên màn hình phải mượt dù mô hình chạy chậm. Vì vậy mỗi camera có ", B("hai vòng lặp độc lập"), ". Vòng hiển thị nhận mọi khung hình camera gửi (tối đa 25 khung hình/giây), nén JPEG và gửi lên trình duyệt, đồng thời vẽ đè kết quả phân tích mới nhất. Vòng phân tích lấy khung hình mới nhất, tối đa 15 khung hình/giây, đưa qua các mô hình và quyết định clip bắt đầu, kết thúc. Hình không bao giờ phải chờ mô hình: khi GPU bận, khung người và đường đi chỉ trễ hơn hình 1–2 khung."]));
add(p(["Tốc độ của mỗi vòng được giới hạn bằng thuật toán ", I("thùng token"), " (token bucket): mỗi khoảng 1/fps giây thùng được thêm một token, mỗi khung hình được xử lý tiêu một token. Cách này cho các khung hình cách đều nhau, tránh hiện tượng dồn cục khi đếm số khung theo từng giây. Vòng đệm khoảng 10 giây ảnh JPEG gần nhất cho phép clip bắt đầu từ trước thời điểm lấy đồ."]));
add(h3("3.2.2  Luồng xử lý một khung hình"));
add(p("Ở mỗi lượt phân tích, luồng xử lý diễn ra như sau:"));
for (const t of [
  ["Phát hiện người: ", "khung hình mới nhất của mọi camera được gom thành một lô và đưa qua YOLOv8n-pose một lần; mỗi camera cập nhật ByteTrack riêng để có track id."],
  ["Nhận biết tay – vật: ", "khoảng 4 lần mỗi giây và chỉ khi có người, Hands23 chạy trên một luồng riêng; kết quả được gán cho từng người theo cổ tay gần nhất."],
  ["Khung món đồ: ", "VitTrack cập nhật khung món đồ đang cầm ở mọi khung hình; YOLOE chỉ được gọi khi cả Hands23 và VitTrack đều mất vật."],
  ["Áp luật: ", "ItemTracker cập nhật trạng thái từng món (mục 3.3), sinh sự kiện lấy, đặt, mang ra, mang vào."],
  ["Định danh: ", "Registry gán mã người và mã món chung cho mọi camera (mục 3.3.5)."],
  ["Đầu ra: ", "kết quả được gửi lên giao diện cùng khung hình kế tiếp, ghi ra tệp CSV vị trí, dùng để quyết định cắt clip và gửi thông báo."],
]) add(bullet([B(t[0]), t[1]]));

// ================================================================== 3.3
add(h2("3.3  Phương pháp theo dõi hành trình món đồ"));
add(p(["Mỗi lần một món đồ được cầm lên tạo ra một ", B("hành trình"), ": chỗ lấy, đường đi trong tay, chỗ đặt xuống hoặc thời điểm món đồ bị mang ra khỏi khung hình, và người cầm. Hình 3.2 mô tả các trạng thái của một món đồ trong hệ thống."]));
add(fig("h3_2_trang_thai_mon.png", "Hình 3.2  Các trạng thái của một món đồ", 560));
add(h3("3.3.1  Phát hiện lần lấy"));
add(p(["Kết quả Hands23 trên từng khung hình có thể nhấp nháy, nên hệ thống không kết luận từ một lần nhìn mà xét ", B("các lần nhìn trong 2 giây gần nhất"), " của mỗi bàn tay (bộ HoldWatch). Khi tỉ lệ số lần thấy bàn tay đang cầm vật đạt từ 50% trở lên, bàn tay được coi là bắt đầu cầm và sinh sự kiện lấy. Khi tỉ lệ này giảm xuống 20% trở xuống, bàn tay được coi là thôi cầm. Hai ngưỡng khác nhau tạo ra vùng trễ (hysteresis), tránh việc trạng thái bật tắt liên tục quanh một ngưỡng. Ngoài ra, một lần thôi cầm phải chờ thêm 1,5 giây; nếu bàn tay cầm lại ở gần chỗ cũ trong khoảng đó thì vẫn coi là cùng một lần cầm, vì thân người có thể che tay trong chốc lát."]));
add(p(["Bàn tay được gán cho người có cổ tay gần nhất (không xa hơn 0,8 lần chiều dài thân); nếu mô hình tư thế không thấy cổ tay thì gán theo khung người chứa bàn tay. ", B("Chỗ lấy"), " là nơi vật được thấy lần đầu, tức là chỗ món đồ đã nằm trước khi bị lấy đi. Một lần lấy chỉ được xác nhận là thật khi hệ thống đã thấy chính món đồ (Hands23 thấy vật trong tay hoặc có khung vật); lần lấy chưa xác nhận được giữ chờ và bị huỷ nếu không xác nhận được, nhờ đó giao diện và dữ liệu không có “món ma”."]));
add(h3("3.3.2  Theo đường đi của món đồ"));
add(p("Trong lúc món đồ được cầm, mỗi khung hình phân tích sinh ra một điểm trên đường đi, lấy từ nguồn tốt nhất đang có theo thứ tự ưu tiên:"));
for (const t of [
  ["Tâm khung vật mà Hands23 thấy trong tay ", "(khoảng 4 lần mỗi giây, chính xác nhất)."],
  ["Khung của VitTrack ", "giữa hai lần Hands23 nhìn. VitTrack được khởi động lại trên khung của Hands23 mỗi lần, nên không trôi sang bàn hay kệ phía sau; khung có điểm tin cậy dưới 0,3 hoặc cách bàn tay quá 1,5 lần chiều dài thân thì bị bỏ."],
  ["Khung của YOLOE ", "khi cả hai nguồn trên đều mất vật."],
  ["Đầu bàn tay đang cầm ", "khi vật bị che hoàn toàn: cổ tay được đẩy thêm 0,35 lần cẳng tay theo hướng từ khuỷu đến cổ tay."],
]) add(bullet([B(t[0]), t[1]]));
add(p("Mỗi điểm là trung vị của 5 vị trí gần nhất để khử rung; điểm nhảy quá xa so với tốc độ hợp lý của bàn tay bị bỏ vì thường là do khung xương bị nhận nhầm. Nguồn của mỗi điểm được ghi lại trong tệp CSV, để khi phân tích có thể lọc riêng các điểm chắc chắn."));
add(h3("3.3.3  Phát hiện lần đặt"));
add(p(["Nguồn chính là Hands23 ", B("thấy bàn tay trống"), ": chỗ đặt là trung vị 3 vị trí cuối của vật, và đường đi được cắt về lúc thả. Điều quan trọng là hệ thống chỉ kết luận “đã đặt” khi ", I("thấy"), " bàn tay trống; nếu không thấy bàn tay nào của người đó (bị thân che), hệ thống không kết luận gì và tiếp tục theo vật bằng bàn tay. Khi đó lần đặt được bắt bằng hai luật dự phòng:"]));
for (const t of [
  ["Khung vật nằm yên (nền kép): ", "khung vật đứng yên từ 1 giây trở lên, bàn tay đã rời xa khung (từ 0,6 lần chiều dài thân trong ít nhất 0,4 giây), và ít nhất 25% điểm ảnh trong khung là tiền cảnh tĩnh. Nếu khung đứng yên từ 8 giây trở lên thì kết luận đã đặt dù tay vẫn ở cạnh, trường hợp người ngồi làm việc bên bàn."],
  ["Bàn tay đứng yên rồi rời đi: ", "bàn tay dừng tại một chỗ ít nhất 0,3 giây rồi rời đi, và vùng đó so với ảnh nền đã đổi từ 8% điểm ảnh trở lên, sau 1 giây vẫn còn đổi."],
]) add(bullet([B(t[0]), t[1]]));
add(h3("3.3.4  Món đồ bị mang ra khỏi khung hình"));
add(p(["Khi người đang cầm món đồ rời khỏi khung hình, hành trình không kết thúc ngay. Mô hình tư thế có thể mất dấu một người vẫn còn trong phòng, ví dụ người ngồi sau lưng ghế cao chỉ được chấm điểm khoảng 0,1. Vì vậy, chừng nào chỗ người đó đứng lần cuối vẫn còn chuyển động (ít nhất 1% điểm ảnh khác nền), hệ thống vẫn coi là họ còn ở đó; chỉ khi chỗ đó yên 20 giây (tối đa chờ 180 giây) mới coi là người đã đi. Sau đó hệ thống chờ thêm ", B("60 giây"), ": nếu cùng người đó xuất hiện lại ở bất kỳ camera nào thì hành trình được nối tiếp và chỗ lấy vẫn là chỗ lấy thật; quá thời gian thì món đồ được đánh dấu là đã mang ra ngoài. Đường đi được cắt về chỗ hệ thống thấy chính món đồ lần cuối, bỏ đoạn bàn tay đi tiếp ra mép hình mà không thấy vật. Ngoài ra, nếu người bị mất dấu trong lúc khung vật đang nằm yên thì kết luận là món đồ đã được đặt xuống, không phải bị mang đi."]));
add(h3("3.3.5  Theo dõi qua nhiều camera"));
add(p(["ByteTrack của mỗi camera đánh số riêng, nên hệ thống dùng một bộ ", B("Registry"), " chung cho mọi camera để gán mã người và mã món đồ thống nhất. Với mỗi track mới, Registry chờ 3 lần nhìn (tối đa 3 giây) để lấy vector ngoại hình OSNet-AIN, rồi so với ngoại hình đã lưu của từng người ", I("ở từng camera"), " (vì ánh sáng và góc nhìn mỗi camera khác nhau). Track nhận mã của người gần nhất nếu khoảng cách cosine nhỏ hơn 0,18 và người gần thứ hai xa hơn ít nhất 0,04; ngược lại đó là người mới. Hai mã từng cùng xuất hiện trong một khung hình được ghi nhớ mãi là hai người khác nhau và không bao giờ bị gộp."]));
add(p("Camera đặt thấp chỉ thấy một phần thân người làm cho ngoại hình kém tin cậy. Khi đó Registry dựa thêm vào các bằng chứng từ việc các camera có vùng nhìn chồng lấn:"));
for (const t of [
  ["Cùng cầm một món: ", "hai camera, mỗi bên có đúng một món đang cầm, hai lần lấy cách nhau không quá 5 giây và cùng được cầm ít nhất 1,5 giây, thì đó là một món trong một bàn tay; mã món và mã người được gộp. Khi có nhiều món, các món được ghép theo độ tương đồng màu sắc (lược đồ màu HSV)."],
  ["Cùng thấy lấy đồ: ", "hai camera thấy lấy đồ cách nhau không quá 3 giây; hai món chỉ được gộp khi cả hai đã thấy được chính vật."],
  ["Mang đồ sang: ", "một người mới vào khung hình đã cầm sẵn đồ, trong lúc có một món vừa bị mang ra khỏi mọi khung hình chưa quá 60 giây, thì giữ mã người và mã món cũ."],
]) add(bullet([B(t[0]), t[1]]));
add(p(["Mã định danh được lưu xuống đĩa mỗi phút và khi tắt máy chủ, nên khởi động lại không làm mất mã. Clip của các camera có chung một món trên cùng hành trình được bộ ", B("ClipJoiner"), " ghép thành một clip duy nhất: ở mỗi thời điểm clip hiện camera đang thấy món trong tay, mỗi đoạn dài ít nhất 1 giây, tên camera được in ở góc hình. Để người xem dễ đọc, mỗi món còn được đánh ", B("số thứ tự trong ngày"), " (Món 1, 2, 3…), trong khi mã chung vẫn được giữ ở bên dưới."]));

// ================================================================== 3.4
add(h2("3.4  Các thách thức kỹ thuật và giải pháp"));
add(p("Trong quá trình xây dựng và chạy thử trên camera thật, nhóm gặp nhiều vấn đề không lường trước khi chỉ đọc lý thuyết. Bảng 3.6 tổng hợp các thách thức chính và giải pháp đã áp dụng."));
add(caption("Bảng 3.6  Thách thức kỹ thuật và giải pháp"));
add(table(
  ["Thách thức", "Giải pháp"],
  [
    ["Hands23 mất khoảng 150 ms mỗi khung hình, không theo kịp 15 khung hình/giây", "Chạy Hands23 khoảng 4 lần/giây trên luồng riêng; VitTrack (5 ms, CPU) bổ sung khung vật ở mọi khung hình"],
    ["Kết quả Hands23 nhấp nháy giữa các khung hình", "Cửa sổ 2 giây, ngưỡng vào 50% và ra 20%, chờ 1,5 giây trước khi kết luận thôi cầm"],
    ["VitTrack trôi sang bàn, kệ phía sau", "Khởi động lại trên khung của Hands23 mỗi lần; bỏ khung có điểm thấp hoặc rời xa bàn tay"],
    ["Báo nhầm “mang ra ngoài” khi người ngồi sau ghế bị mất dấu", "Kiểm tra chuyển động ở chỗ người đứng lần cuối; chờ 60 giây trước khi kết luận và gửi thông báo"],
    ["Báo nhầm “mang ra ngoài” khi món đã đặt xuống nhưng tay vẫn ở cạnh", "Luật khung nằm yên từ 8 giây; người mất dấu khi khung đang nằm yên thì coi là đã đặt"],
    ["VideoMAE sinh nhiều lần lấy giả khi người gõ bàn phím", "Gỡ VideoMAE; lần lấy chỉ được xác nhận khi thấy chính món đồ"],
    ["Hình trên màn hình bị giật khi GPU bận", "Tách vòng hiển thị và vòng phân tích; mỗi kết nối chỉ giữ khung hình mới nhất, máy xem chậm thì bỏ khung chứ không trễ dần"],
    ["Màn hình giám sát bị đơ do một giá trị số kiểu numpy không chuyển được sang JSON", "Chuyển kiểu khi tạo JSON; mỗi tin nhắn lỗi chỉ bị bỏ qua, không làm dừng luồng gửi"],
    ["Giới hạn tốc độ theo từng giây làm khung hình dồn cục", "Thay bằng thuật toán thùng token"],
    ["ReID kém khi camera chỉ thấy nửa thân người", "Dùng bằng chứng cùng cầm một món, cùng thấy lấy đồ, mang đồ sang; so màu món đồ"],
    ["DHT11 thỉnh thoảng đọc lệch một lần", "Chỉ đổi trạng thái sau 2 lần đọc liên tiếp; vùng trễ 1 °C với nhiệt độ, 3% với độ ẩm"],
    ["Mang thiết bị ESP32 giữa các mạng phải nạp lại địa chỉ máy chủ", "Lưu nhiều mạng Wi-Fi; tự tìm máy chủ bằng gói tin UDP quảng bá"],
  ],
  [4300, 4771],
));

// ================================================================== 3.5
add(h2("3.5  Thiết kế chức năng"));
add(h3("3.5.1  Sơ đồ use case tổng quát"));
add(p("Hình 3.3 trình bày sơ đồ use case tổng quát của hệ thống. Quan hệ kế thừa giữa các tác nhân thể hiện mô hình phân quyền: Operator làm được mọi việc của Viewer, Admin làm được mọi việc của Operator."));
add(fig("h3_3_usecase.png", "Hình 3.3  Sơ đồ use case tổng quát", 430));
add(h3("3.5.2  Sơ đồ tuần tự"));
add(p("Hình 3.4 mô tả tuần tự xử lý một hành trình món đồ trên một camera, từ khi khung hình đến máy chủ cho tới khi clip được lưu. Lưu ý vòng hiển thị (thông điệp 2) chạy độc lập với vòng phân tích (thông điệp 3 trở đi)."));
add(fig("h3_4_seq_hanh_trinh.png", "Hình 3.4  Sơ đồ tuần tự theo dõi một hành trình", 460));
add(p("Hình 3.5 mô tả việc thiết bị ESP32 tự tìm máy chủ và gửi số đo; Hình 3.6 mô tả việc đánh giá một clip qua Telegram và qua giao diện web."));
add(fig("h3_5_seq_cam_bien.png", "Hình 3.5  Sơ đồ tuần tự gửi số đo cảm biến", 440));
add(fig("h3_6_seq_danh_gia.png", "Hình 3.6  Sơ đồ tuần tự đánh giá clip", 440));

add(h3("3.5.3  Đặc tả các use case chính"));
add(caption("Bảng 3.7  Đặc tả use case “Xem giám sát trực tiếp”"));
add(spec([
  ["Tác nhân", "Viewer, Operator, Admin"],
  ["Mô tả", "Người dùng xem hình trực tiếp của các camera kèm khung người, đường đi của món đồ và nhật ký sự kiện"],
  ["Tiền điều kiện", "Đã đăng nhập; máy chủ đang chạy; có ít nhất một camera đang bật"],
  ["Luồng chính", "1. Người dùng mở trang Monitor.\n2. Giao diện gửi yêu cầu watch với danh sách camera đang có ô hiển thị.\n3. Máy chủ đẩy khung hình JPEG kèm người, món đồ của các camera đó.\n4. Giao diện vẽ hình, khung người, đường đi; nhật ký hiện các sự kiện lấy, đặt, mang ra, mang vào.\n5. Người dùng bấm một ô để phóng to, xem nhật ký và clip của riêng camera đó."],
  ["Luồng phụ", "3a. Mất kết nối máy chủ: thanh trạng thái báo đỏ, giao diện tự nối lại.\n3b. Camera mất hình: ô giữ hình cuối mờ đi kèm lý do; máy chủ tự thử lại."],
  ["Hậu điều kiện", "Người dùng thấy tình trạng hiện tại của phòng lab"],
]));
add(caption("Bảng 3.8  Đặc tả use case “Đánh giá clip Đúng / Sai”"));
add(spec([
  ["Tác nhân", "Operator, Admin (trên web); người nhận Telegram (qua nút bấm)"],
  ["Mô tả", "Người xem xác nhận clip hành trình do hệ thống tạo ra là đúng hay sai"],
  ["Tiền điều kiện", "Clip đã được lưu"],
  ["Luồng chính", "1. Người dùng mở trang Clips, lọc theo camera, trạng thái, thời gian.\n2. Chọn một clip; video phát kèm đường đi và các nút tua tới lúc lấy, lúc đặt.\n3. Bấm Correct hoặc Wrong (hoặc phím C / W).\n4. Máy chủ lưu kết quả, người đánh giá, thời điểm và thông báo clip_changed cho mọi trình duyệt."],
  ["Luồng phụ", "3a. Bấm lại nút đang chọn để bỏ đánh giá.\n3b. Người nhận Telegram bấm Đúng / Sai dưới tin nhắn; máy chủ chỉ chấp nhận chat có trong danh sách người nhận."],
  ["Hậu điều kiện", "Clip mang trạng thái đánh giá; clip Đúng không bị tự xoá sau 30 ngày"],
]));
add(caption("Bảng 3.9  Đặc tả use case “Quản lý camera”"));
add(spec([
  ["Tác nhân", "Admin"],
  ["Mô tả", "Thêm, sửa, bật tắt, xoá camera và kiểm tra kết nối"],
  ["Tiền điều kiện", "Đã đăng nhập với vai trò Admin"],
  ["Luồng chính", "1. Admin mở trang Cameras, bấm thêm camera.\n2. Nhập tên, vị trí, nguồn (địa chỉ RTSP hoặc webcam USB trên máy chủ).\n3. Bấm Test connection: máy chủ mở đúng nguồn đó, hiện hình và số người đang thấy.\n4. Lưu; máy chủ bắt đầu chạy camera nếu camera được bật."],
  ["Luồng phụ", "2a. Thông tin sai định dạng: báo lỗi ngay dưới ô nhập.\n4a. Đã đủ số camera chạy cùng lúc tối đa: camera mới được lưu ở trạng thái tắt, nút bật bị khoá kèm lý do."],
  ["Hậu điều kiện", "Danh sách camera được cập nhật cho mọi trình duyệt; mật khẩu camera không bao giờ hiện trên giao diện"],
]));
add(caption("Bảng 3.10  Đặc tả use case “Gửi số đo môi trường”"));
add(spec([
  ["Tác nhân", "Thiết bị ESP32"],
  ["Mô tả", "Thiết bị đo nhiệt độ, độ ẩm và gửi lên máy chủ theo chu kỳ"],
  ["Tiền điều kiện", "Admin đã tạo cảm biến và nạp mã cảm biến, mã bí mật vào thiết bị"],
  ["Luồng chính", "1. Thiết bị vào một trong các mạng Wi-Fi đã lưu.\n2. Phát gói UDP “LAB-SENSORS?”; máy chủ trả lời địa chỉ và cổng.\n3. Cứ 30 giây, thiết bị gửi POST số đo kèm mã bí mật.\n4. Máy chủ kiểm tra mã, so ngưỡng, cập nhật giao diện; khi vượt ngưỡng hoặc trở lại bình thường thì ghi sự kiện và gửi Telegram."],
  ["Luồng phụ", "3a. Sai mã bí mật: máy chủ từ chối.\n3b. Gửi lỗi hoặc đổi mạng: thiết bị tìm lại máy chủ.\n4a. Quá 3 chu kỳ không có số đo: cảm biến chuyển sang offline."],
  ["Hậu điều kiện", "Số đo mới nhất và lịch sử hiển thị trên trang Sensors và thanh trạng thái"],
]));

// ================================================================== 3.6
add(h2("3.6  Thiết kế dữ liệu"));
add(h3("3.6.1  Tổ chức lưu trữ"));
add(p(["Hệ thống chạy trên một máy, lượng dữ liệu cấu hình nhỏ và chỉ có một tiến trình ghi, nên dữ liệu được lưu dưới dạng ", B("tệp"), " trong thư mục data/ thay vì một hệ quản trị cơ sở dữ liệu: cấu hình ở dạng JSON đọc được bằng mắt, sự kiện ở dạng JSON Lines (mỗi dòng một bản ghi, chỉ ghi nối thêm), vị trí món đồ ở dạng CSV mở được bằng Excel, video ở dạng MP4. Mỗi lần ghi tệp JSON đều ghi ra tệp tạm rồi đổi tên, để mất điện giữa chừng không làm hỏng tệp cũ. Bảng 3.11 liệt kê các tệp dữ liệu."]));
add(caption("Bảng 3.11  Các tệp dữ liệu của hệ thống"));
add(table(
  ["Tệp", "Nội dung"],
  [
    ["cameras.json", "Danh sách camera: tên, vị trí, nguồn, địa chỉ RTSP (kèm mật khẩu), bật/tắt"],
    ["clips.json, clips/<camera>/<ngày>/*.mp4", "Thông tin và video của các clip; clip cũ tự xoá sau 30 ngày trừ clip đã đánh giá Đúng"],
    ["sensors.json", "Danh sách cảm biến, ngưỡng, chu kỳ gửi, camera gắn kèm, mã bí mật"],
    ["sensor_events.jsonl", "Sự kiện cảm biến (vượt ngưỡng, trở lại bình thường, mất kết nối), giữ 500 dòng gần nhất"],
    ["notify.json", "Cấu hình thông báo và danh sách người nhận Telegram"],
    ["identities.npz", "Ngoại hình người theo từng camera (20 lần nhìn gần nhất), các cặp mã từng cùng khung hình, số mã tiếp theo"],
    ["day_numbers.json", "Số thứ tự trong ngày của các món đồ"],
    ["positions/<ngày>.csv", "Vị trí món đồ đang cầm ở mỗi khung hình phân tích"],
    [".env", "Mã bot Telegram (không bao giờ đưa lên kho mã nguồn)"],
  ],
  [3300, 5771],
));
add(p("Thư mục data/ chứa video người thật, ngoại hình người và mật khẩu camera, nên không bao giờ được đưa lên kho mã nguồn. Tài khoản người dùng web hiện được lưu ở trình duyệt (mật khẩu băm SHA-256 kèm salt); việc chuyển đăng nhập về máy chủ là bước tiếp theo trước khi mở giao diện ra mạng LAN (trình bày ở Chương 5)."));
add(h3("3.6.2  Mô hình dữ liệu"));
add(p("Hình 3.7 trình bày các thực thể dữ liệu và quan hệ giữa chúng. Một camera có nhiều clip; mỗi clip hành trình chứa danh sách các món đồ có trong clip kèm đường đi; một cảm biến có thể gắn với một camera để cắt clip khi kích hoạt và có nhiều sự kiện. Mã món đồ trong clip trùng với cột item trong tệp CSV vị trí, và mã người trùng với mã trong Registry, nhờ đó có thể nối dữ liệu giữa các nguồn khi phân tích."));
add(fig("h3_7_du_lieu.png", "Hình 3.7  Mô hình dữ liệu", 520));
add(h3("3.6.3  Tệp vị trí món đồ"));
add(p("Tệp CSV vị trí là nguồn dữ liệu chính cho phần phân tích ở Chương 4. Mỗi khung hình phân tích, mỗi món đang cầm ghi một dòng; khi món được đặt xuống hoặc bị mang ra khỏi hình thì ghi thêm một dòng kết thúc. Các cột được chọn như Bảng 3.12."));
add(caption("Bảng 3.12  Các cột của tệp vị trí món đồ"));
add(table(
  ["Cột", "Ý nghĩa", "Lý do chọn"],
  [
    ["time_ms, time", "Thời điểm của khung hình (mili giây và dạng đọc được)", "Mọi camera dùng chung đồng hồ máy chủ nên ghép, sắp xếp được ngay; cột dạng chữ để đối chiếu với clip"],
    ["camera_id, camera", "Mã và tên camera", "Toạ độ chỉ có nghĩa trong ảnh của một camera"],
    ["item, person", "Mã món đồ, mã người cầm (chung mọi camera)", "Gom các dòng của một hành trình; biết ai cầm món nào"],
    ["x, y", "Vị trí món đồ, tỉ lệ 0–1 theo chiều rộng, chiều cao ảnh", "Không phụ thuộc độ phân giải camera"],
    ["box_x1…box_y2", "Khung món đồ (có thể trống)", "Biết món to hay nhỏ, kiểm tra khung đúng hay sai"],
    ["source", "hands23, box hoặc hand", "Lọc được điểm chắc chắn; đo tần suất dùng mỗi nguồn"],
    ["state", "held; placed hoặc gone ở dòng kết thúc", "Biết hành trình kết thúc ở đâu và vì sao"],
  ],
  [1800, 3400, 3871],
));
add(p("Tệp không chứa ảnh hay vector ngoại hình, chỉ đủ để phân tích chuyển động. Mỗi ngày một tệp để tệp không phình mãi và có thể xoá dữ liệu cũ theo ngày."));
add(h3("3.6.4  Giao thức giao tiếp giữa giao diện và máy chủ"));
add(p("Giao diện và máy chủ trao đổi qua một kết nối WebSocket. Yêu cầu từ giao diện mang mã requestId và được máy chủ trả lời bằng một thông điệp reply; ngoài ra máy chủ chủ động đẩy hình và sự kiện xuống. Các thông điệp chính được liệt kê ở Bảng 3.13."));
add(caption("Bảng 3.13  Các thông điệp WebSocket chính"));
add(table(
  ["Chiều", "Thông điệp", "Nội dung"],
  [
    ["Giao diện → máy chủ", "list_cameras, save_camera, delete_camera", "Quản lý camera"],
    ["Giao diện → máy chủ", "watch", "Danh sách camera cần nhận hình"],
    ["Giao diện → máy chủ", "list_clips, get_clip, review_clip, delete_clip", "Danh sách, tải video, đánh giá, xoá clip"],
    ["Giao diện → máy chủ", "list_sensors, save_sensor, get_sensor_token…", "Quản lý cảm biến"],
    ["Máy chủ → giao diện", "camera_frame + JPEG", "Khung hình, người (khung, khớp xương, mã), món đồ (đường đi, trạng thái)"],
    ["Máy chủ → giao diện", "camera_status", "Trạng thái camera, tốc độ phân tích, lý do lỗi"],
    ["Máy chủ → giao diện", "item_event", "Lấy, đặt, mang ra, mang vào (cho nhật ký sự kiện)"],
    ["Máy chủ → giao diện", "clip_saved, clip_changed, clip_deleted", "Thay đổi trong thư viện clip"],
    ["Máy chủ → giao diện", "sensor_reading, sensor_event, sensor_status", "Số đo và sự kiện cảm biến"],
  ],
  [2100, 3500, 3471],
));
add(p("Mọi toạ độ (khung người, khớp xương, đường đi) được chuẩn hoá về khoảng 0–1, nên giao diện vẽ khớp với hình ở mọi kích thước màn hình. Mỗi kết nối chỉ giữ khung hình mới nhất: trình duyệt chậm sẽ bỏ khung chứ không bị trễ dần."));

// ================================================================== 3.7
add(h2("3.7  Phương pháp đánh giá"));
add(p("Hệ thống được đánh giá theo ba lớp, từ kiểm soát chặt đến điều kiện sử dụng thật:"));
for (const t of [
  ["Kiểm thử tổng hợp: ", "25 tình huống dựng sẵn (lấy, đặt, che khuất, người ngồi sau ghế, mang qua camera…) chạy không cần GPU, dùng để kiểm tra mỗi thay đổi của luật không phá vỡ các trường hợp đã đúng (danh sách ở mục 4.5)."],
  ["Video có đáp án ghi tay: ", "ghi lại video thực tế trong phòng lab bằng công cụ ghi hình nhiều camera cùng đồng hồ; người xem ghi tay thời điểm từng lần lấy, đặt vào tệp đáp án. Công cụ chạy ngoại tuyến xử lý video theo đúng mã của máy chủ và cho cùng kết quả mỗi lần chạy; công cụ chấm điểm so sự kiện với đáp án với sai lệch thời gian cho phép (mặc định 3 giây, 6 giây ở phép thử bỏ luật) và tính precision, recall theo công thức (2.5)–(2.6). Cũng trên bộ dữ liệu này, nhóm so sánh các cấu hình mô hình và lần lượt bỏ từng luật dự phòng để xem đóng góp của mỗi luật."],
  ["Dữ liệu vận hành: ", "khi hệ thống chạy thật, người xem đánh giá Đúng/Sai trên từng clip; tệp CSV ghi vị trí món đồ. Từ hai nguồn này, công cụ vẽ biểu đồ thống kê số lần lấy theo giờ, thời gian cầm, cách hành trình kết thúc, vị trí lấy và đặt thường gặp, nguồn của điểm vị trí, tỉ lệ clip đúng kèm khoảng tin cậy Wilson và số hành trình của mỗi mã người."],
]) add(bullet([B(t[0]), t[1]]));
add(p("Kết quả của các phép đánh giá này được trình bày ở Chương 4."));

// ================================================================== 3.8
add(h2("3.8  Tiểu kết chương"));
add(p("Chương 3 đã trình bày thiết kế của hệ thống: kiến trúc tập trung ở máy chủ với hai vòng lặp cho mỗi camera; phương pháp theo dõi hành trình món đồ gồm phát hiện lấy bằng cửa sổ thời gian có vùng trễ, theo đường đi từ nhiều nguồn có thứ tự ưu tiên, phát hiện đặt bằng bàn tay trống cùng hai luật dự phòng, xử lý món bị mang ra khỏi hình và định danh qua nhiều camera; các thách thức kỹ thuật và giải pháp; thiết kế chức năng, dữ liệu và phương pháp đánh giá. Chương 4 trình bày việc hiện thực hệ thống, giao diện và kết quả thực nghiệm."));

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
