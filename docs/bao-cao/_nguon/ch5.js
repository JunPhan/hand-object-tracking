const fs = require("fs");
const path = require("path");
const { Packer } = require("docx");
const { p, bullet, chapter, h2, h3, makeDoc } = require("./report_lib");

function build() {
  const c = [];
  const add = (...xs) => xs.flat().forEach((x) => c.push(x));
  const B = (t) => [t, { bold: true }];
  const list = (items) => items.forEach((t) => add(bullet([B(t[0]), t[1]])));

  add(chapter(5, "KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN"));

  // ================================================================ 5.1
  add(h2("5.1  Kết quả đạt được"));
  add(h3("5.1.1  Về nghiên cứu"));
  list([
    ["Khảo sát và so sánh các hướng tiếp cận: ", "đề tài đã tìm hiểu các mô hình ước lượng tư thế, theo dõi đa đối tượng, nhận biết tương tác tay – vật, phát hiện vật thể từ vựng mở, theo vết đơn đối tượng, tái nhận dạng người và phát hiện vật bị bỏ lại; đồng thời đối chiếu với các hệ thống giám sát và quản lý tài sản hiện có."],
    ["Chỉ ra giới hạn của hướng chỉ dùng tư thế người: ", "khi dựng lại Shopformer, điểm bất thường gần như không phân biệt được hành vi lấy đồ (AUC khoảng 0,49), vì khung xương không chứa thông tin về món đồ. Kết quả này là cơ sở để đề tài chuyển sang quan sát chính món đồ trong tay."],
    ["Đề xuất phương pháp theo dõi hành trình món đồ: ", "kết hợp Hands23 (chính xác nhưng chậm) với VitTrack (nhanh) và phương pháp nền kép (không cần học máy), cùng các luật làm mượt theo thời gian có vùng trễ, luật chống báo nhầm và cơ chế định danh qua nhiều camera dựa trên cả ngoại hình lẫn bằng chứng hành vi (cùng cầm một món, cùng thấy lấy đồ, mang đồ sang)."],
    ["Xây dựng quy trình đánh giá lặp lại được: ", "video có đáp án ghi tay, chạy ngoại tuyến cho cùng kết quả, chấm điểm tự động, thử bỏ từng luật, kiểm thử tổng hợp và phân tích dữ liệu vận hành bằng biểu đồ."],
  ]);
  add(h3("5.1.2  Về sản phẩm"));
  add(p("Đề tài đã xây dựng được một hệ thống hoàn chỉnh, chạy thật trên camera của phòng lab:"));
  list([
    ["Máy chủ xử lý ", "đọc hai camera RTSP cùng lúc trên một máy tính xách tay RTX 4050; hình hiển thị đạt 23,7/25 khung hình/giây nhờ tách vòng hiển thị khỏi vòng phân tích."],
    ["Theo dõi hành trình món đồ ", "không cần gắn thẻ, không cần khoanh vùng: phát hiện đủ 6/6 lần lấy và 6/6 lần đặt trên video có đáp án, nhanh hơn khoảng 8 lần so với bộ mô hình ban đầu; khi chạy thật đã ghi nhận 1622 hành trình trong hai ngày, với 81,5% điểm vị trí thấy được chính món đồ."],
    ["Bằng chứng video ", "cho mỗi hành trình, có vẽ đường đi, ghép qua nhiều camera thành một clip, kèm mô tả tiếng Việt và đánh giá Đúng/Sai."],
    ["Giao diện web ", "với bảy trang và ba vai trò: giám sát trực tiếp có lưới kéo thả và nhật ký sự kiện chi tiết, xem lại và đánh giá clip, quản lý camera, cảm biến, thông báo và tài khoản."],
    ["Thiết bị IoT ", "ESP32 với cảm biến DHT11 đo nhiệt độ, độ ẩm, tự tìm máy chủ khi đổi mạng, cảnh báo ngưỡng cao và thấp."],
    ["Thông báo Telegram ", "có chọn lọc: món bị mang ra ngoài, lấy đồ ngoài giờ, môi trường vượt ngưỡng, sự cố hệ thống và tin tóm tắt cuối ngày; đánh giá clip ngay trong Telegram."],
    ["Bộ công cụ ", "ghi hình nhiều camera, chạy ngoại tuyến, chấm điểm, kiểm thử 25 tình huống và vẽ biểu đồ báo cáo."],
  ]);
  add(h3("5.1.3  Ý nghĩa thực tiễn"));
  add(p("Hệ thống cho phép người phụ trách phòng lab trả lời câu hỏi “ai đã lấy món nào, mang đi đâu” trong vài giây thay vì tua lại hàng giờ video, tận dụng camera sẵn có mà không phải gắn thẻ cho từng món đồ. Toàn bộ xử lý diễn ra trên một máy trong phòng; người dùng phòng lab chỉ được nhận diện bằng mã ẩn danh, không dùng khuôn mặt hay tên thật, và người nhận thông báo có thể chọn chỉ nhận chữ để không có hình ảnh nào rời khỏi phòng lab. Cách tiếp cận này có thể áp dụng cho các không gian dùng chung đồ khác như xưởng thực hành, kho dụng cụ hay thư viện thiết bị."));

  // ================================================================ 5.2
  add(h2("5.2  Hạn chế"));
  list([
    ["Dữ liệu đánh giá còn ít: ", "mới có một video có đáp án dài khoảng 3 phút với một người; chưa có bản quay hai camera có đáp án; mới 25 clip được đánh giá nên tỉ lệ đúng 64% có khoảng tin cậy rất rộng (44,5–79,8%). Các ngưỡng nhận người và món qua nhiều camera mới được chỉnh theo quan sát."],
    ["Bàn tay bị che hoàn toàn: ", "khi thân người che kín bàn tay lúc lấy đồ, không mô hình nào thấy, nên lần lấy bị sót; lần đặt vẫn có thể được bắt bằng luật nền kép. Ngược lại, một lần chỉ chạm vào đồ có thể bị coi là lấy."],
    ["Tái nhận dạng người chưa ổn định: ", "trong hai ngày hệ thống tạo 250 mã người, nhiều hơn hẳn số người thật, tức là một người còn bị tách thành nhiều mã; camera đặt thấp chỉ thấy nửa thân người làm ReID kém tin cậy."],
    ["Độ chính xác của đường đi: ", "18,5% điểm vị trí phải ước lượng theo bàn tay khi vật bị che; VitTrack vẫn có thể trượt khi Hands23 không thấy vật trong thời gian dài."],
    ["Giới hạn phần cứng: ", "Hands23 chiếm phần lớn GPU, nên chỉ chạy tối đa hai camera; tốc độ phân tích khoảng 5–12 khung hình/giây mỗi camera, đôi lúc thấp hơn mục tiêu 10 khung hình/giây; bộ nhớ GPU gần đầy."],
    ["Không biết món đồ là gì: ", "hệ thống không có danh mục thiết bị; mỗi lần lấy là một món được đánh số, tên do mô hình đoán thường sai."],
    ["Bảo mật chưa hoàn chỉnh: ", "tài khoản người dùng hiện được kiểm tra ở trình duyệt, máy chủ chưa có đăng nhập nên chỉ phục vụ trên chính máy chạy nó; cổng nhận số đo cảm biến dùng HTTP không mã hoá, chỉ được bảo vệ bằng mã bí mật của từng thiết bị."],
    ["Cảm biến: ", "DHT11 có sai số khá lớn (±2 °C, ±5 %RH) và phần cảm biến được hoàn thiện sau cùng nên chưa có dữ liệu dài ngày để phân tích."],
  ]);

  // ================================================================ 5.3
  add(h2("5.3  Hướng phát triển"));
  list([
    ["Mở rộng dữ liệu đánh giá: ", "quay thêm các cảnh nhiều người, bàn tay bị che, đổi track id và cảnh hai camera, ghi tay đáp án và chấm bằng công cụ sẵn có; đánh giá thêm 100–200 clip kèm lý do của mỗi clip sai. Đây là cơ sở để quyết định giữ hay bỏ từng luật dự phòng."],
    ["Bảo mật và mở rộng ra mạng nội bộ: ", "chuyển đăng nhập và phân quyền về máy chủ, mã hoá kết nối (HTTPS, WSS), sau đó mới mở giao diện ra mạng LAN để nhiều máy cùng xem."],
    ["Tăng hiệu năng: ", "biên dịch Hands23 sang TensorRT hoặc thay bằng mô hình tay – vật nhẹ hơn, chỉ chạy Hands23 khi bàn tay ở gần đồ vật, để chạy được nhiều camera hơn trên cùng phần cứng."],
    ["Cải thiện tái nhận dạng: ", "bố trí camera cao, nhìn xuống để thấy toàn thân; tinh chỉnh mô hình ReID trên dữ liệu của phòng lab khi có sự đồng ý của người được ghi hình; hiệu chỉnh các camera về một sơ đồ phòng chung để dùng thêm vị trí trong phòng làm bằng chứng."],
    ["Nhận biết món đồ: ", "liên kết với danh mục thiết bị của phòng lab, dùng chế độ gợi ý bằng hình ảnh của YOLOE để gắn tên cho các món quan trọng, cho phép tìm “món X đang ở đâu” từ lịch sử hành trình."],
    ["Kết hợp quy trình mượn – trả: ", "khi một món bị mang ra ngoài, gửi tin cho người phụ trách xác nhận đó là mượn hợp lệ hay cần kiểm tra."],
    ["Nâng cấp cảm biến: ", "thay DHT11 bằng cảm biến chính xác hơn như SHT31 hoặc BME280, bổ sung cảm biến cửa thật, dùng MQTT khi số thiết bị tăng lên."],
  ]);

  // ================================================================ 5.4
  add(h2("5.4  Kết luận"));
  add(p("Khoá luận đã xây dựng thành công một hệ thống camera theo dõi hành trình đồ vật trong phòng lab, chạy thời gian thực trên phần cứng phổ thông, trả lời được câu hỏi ai đã lấy món nào, mang đi đâu và đặt ở đâu kèm bằng chứng video, mà không cần gắn thẻ hay khoanh vùng trước. Kết quả thực nghiệm trên video có đáp án và trên dữ liệu vận hành thật cho thấy hướng tiếp cận quan sát chính món đồ trong tay là khả thi và hiệu quả hơn hướng chỉ dựa vào tư thế người. Bên cạnh các kết quả đạt được, đề tài cũng chỉ ra rõ những hạn chế về dữ liệu đánh giá, tái nhận dạng người và bảo mật, làm cơ sở cho các bước phát triển tiếp theo."));
  return c;
}

module.exports = build;

if (require.main === module) {
  const OUT = process.argv[2];
  Packer.toBuffer(makeDoc(build())).then((buf) => {
    fs.mkdirSync(path.dirname(OUT), { recursive: true });
    fs.writeFileSync(OUT, buf);
    console.log("wrote", OUT);
  });
}
