const fs = require("fs");
const path = require("path");
const { Packer, Paragraph } = require("docx");
const { p, bullet, chapter, h2, h3, caption, table, makeDoc } = require("./report_lib");

function build(FIG, CHARTS) {
const c = [];

c.push(chapter(1, "TỔNG QUAN VỀ ĐỀ TÀI"));

// ------------------------------------------------------------------ 1.1
c.push(h2("1.1  Lý do chọn đề tài"));
c.push(p("Phòng thí nghiệm (lab) ở các trường đại học là nơi nhiều sinh viên, học viên và giảng viên cùng sử dụng một kho đồ dùng chung: bo mạch, linh kiện điện tử, cảm biến, camera, thiết bị đo, cáp kết nối và dụng cụ. Khác với kho hàng hay cửa hàng, đồ trong lab không nằm ở một vị trí cố định: chúng được đặt trên bàn, trong tủ, trên kệ, được cầm lên, mang sang bàn khác và đặt lại nhiều lần trong ngày. Trong điều kiện đó, tình trạng đồ bị để sai chỗ, được mượn mà không trả về hoặc thất lạc là điều thường gặp. Mỗi khi thiếu một món, người phụ trách lab phải trả lời cùng một câu hỏi: ai đã lấy món đồ đó, mang đi đâu và hiện nó đang nằm ở đâu."));
c.push(p("Nhiều phòng lab đã được lắp camera giám sát, nhưng các camera này chủ yếu chỉ ghi hình. Để tìm lại một lần lấy đồ, người phụ trách phải tua lại hàng giờ video của một hoặc nhiều camera, một công việc tốn thời gian đến mức trên thực tế ít khi được thực hiện. Các cách quản lý đồ dùng chung đang được sử dụng cũng đều có hạn chế riêng (Bảng 1.1)."));
c.push(caption("Bảng 1.1  Các cách quản lý đồ dùng chung hiện có và hạn chế"));
c.push(table(
  ["Cách tiếp cận", "Ưu điểm", "Hạn chế đối với phòng lab"],
  [
    ["Sổ mượn – trả", "Đơn giản, không tốn chi phí", "Phụ thuộc vào sự tự giác; không ghi nhận những lần chỉ dời đồ sang chỗ khác"],
    ["Thẻ RFID / mã QR", "Biết chính xác món nào đang được mượn", "Phải dán thẻ cho từng món và lắp đầu đọc; đồ nhỏ hoặc đồ mới mua thường không được gắn thẻ"],
    ["Phần mềm phân tích camera thông dụng", "Tận dụng camera sẵn có; phát hiện người, chuyển động", "Chỉ biết có người xuất hiện, không biết món đồ nào được cầm lên và mang đi đâu"],
  ],
  [2300, 2700, 4071],
));
c.push(p(["Trong khi đó, thị giác máy tính đã có những tiến bộ đáng kể trong vài năm gần đây. Các mô hình nhận biết tương tác giữa bàn tay và vật như ", ["Hands23", { italics: true }], " (NeurIPS 2023) [5] có thể cho biết bàn tay nào đang cầm vật và vật nằm ở đâu trong khung hình; các mô hình phát hiện vật thể với từ vựng mở như ", ["YOLOE", { italics: true }], " (ICCV 2025) [9] có thể tìm một vật bất kỳ mà không cần danh sách loại vật cho trước; các mô hình tái nhận dạng người (ReID) như ", ["OSNet-AIN", { italics: true }], " [11], [12] cho phép nhận lại một người khi người đó đi từ camera này sang camera khác. Điều quan trọng là các mô hình này đủ nhẹ để chạy thời gian thực trên một máy tính xách tay có GPU phổ thông. Những tiến bộ này cho phép trả lời trực tiếp câu hỏi “ai đã lấy món nào, mang đi đâu” từ hình ảnh camera mà không cần gắn bất kỳ thiết bị nào lên đồ vật."], { spacing: { before: 240, after: 120, line: 360 } }));
c.push(p(["Hướng đi của đề tài cũng được hình thành từ một kết quả thực nghiệm. Ban đầu, nhóm tiến hành dựng lại mô hình ", ["Shopformer", { italics: true }], " (CVPR 2025 Workshops) [14], một mô hình phát hiện hành vi trộm đồ trong cửa hàng chỉ dựa trên khung xương người, và chạy thử trên camera thật. Kết quả đánh giá cho thấy điểm bất thường của mô hình gần như không phân biệt được đoạn có hành vi lấy trộm với đoạn bình thường (AUC khoảng 0,49 trên tập PoseLift, tính theo cửa sổ 12 khung hình). Nguyên nhân chính là mô hình chỉ quan sát tư thế người mà không nhìn thấy món đồ, nên không biết món nào đã được cầm lên và được mang đi đâu. Bài học rút ra là hệ thống phải quan sát chính món đồ nằm trong tay người, thay vì suy đoán từ dáng người. Từ đó, đề tài chuyển sang một bài toán cụ thể và kiểm chứng được hơn, đồng thời chuyển môi trường ứng dụng từ cửa hàng sang phòng lab, nơi đồ có thể nằm ở bất cứ đâu và không có vùng kệ cố định để khoanh vùng trước."]));
c.push(p(["Xuất phát từ nhu cầu thực tế và khả năng của công nghệ hiện nay, nhóm lựa chọn đề tài ", ["xây dựng hệ thống camera theo dõi hành trình đồ vật trong phòng lab", { bold: true }], ". Hệ thống giúp người phụ trách lab biết được ai đã cầm món đồ nào, mang đi đâu và đặt xuống ở đâu, kèm theo bằng chứng có thể xem lại trong vài giây. Bên cạnh đó, hệ thống tích hợp cảm biến nhiệt độ, độ ẩm để theo dõi điều kiện môi trường của phòng, một yếu tố ảnh hưởng trực tiếp đến tuổi thọ của thiết bị điện tử. Đây là hướng tiếp cận có ý nghĩa thực tiễn, phù hợp với xu hướng ứng dụng trí tuệ nhân tạo vào quản lý cơ sở vật chất, đồng thời tận dụng được hạ tầng camera sẵn có của các phòng lab."]));

// ------------------------------------------------------------------ 1.2
c.push(h2("1.2  Mục tiêu"));
c.push(h3("1.2.1  Mục tiêu tổng quát"));
c.push(p("Xây dựng một hệ thống camera thông minh cho phòng lab, có khả năng tự động trả lời câu hỏi ai đã lấy món đồ nào, mang đi đâu và đặt xuống ở đâu từ hình ảnh của các camera sẵn có, kèm theo bằng chứng là các đoạn video ngắn có thể xem lại trong vài giây. Hệ thống không yêu cầu gắn thẻ lên đồ vật, không yêu cầu khoanh vùng trước, chạy thời gian thực trên phần cứng phổ thông và tôn trọng quyền riêng tư của người sử dụng phòng lab. Thông qua việc kết hợp các mô hình thị giác máy tính hiện đại với một hệ thống giám sát hoàn chỉnh, đề tài hướng đến việc chứng minh khả năng ứng dụng của các mô hình nhận biết tương tác tay – vật vào bài toán quản lý đồ dùng chung trong môi trường thực tế."));
c.push(h3("1.2.2  Mục tiêu cụ thể"));
for (const t of [
  ["Phát hiện lần lấy và lần đặt đồ: ", "nhận biết thời điểm một vật được cầm lên và thời điểm vật được đặt xuống ở bất kỳ vị trí nào trong khung hình, chỉ dựa trên hình ảnh. Độ chính xác được đo bằng cách so sánh với đáp án ghi tay."],
  ["Theo dõi trọn hành trình của món đồ: ", "ghi nhận vị trí lấy, đường đi trong lúc được cầm, vị trí đặt xuống hoặc thời điểm món đồ bị mang ra khỏi khung hình; mỗi hành trình được lưu thành một đoạn video có vẽ sẵn đường đi."],
  ["Theo dõi qua nhiều camera: ", "mỗi người và mỗi món đồ giữ một mã định danh thống nhất khi di chuyển giữa các camera; hành trình đi qua nhiều camera được ghép thành một đoạn video duy nhất."],
  ["Chạy thời gian thực trên phần cứng phổ thông: ", "xử lý đồng thời hai camera trên một máy tính xách tay có GPU NVIDIA RTX 4050; hình hiển thị theo đúng tốc độ camera gửi về (25 khung hình/giây), phần phân tích đạt khoảng 10–15 khung hình/giây."],
  ["Theo dõi môi trường phòng lab: ", "thu nhận nhiệt độ, độ ẩm từ cảm biến DHT11 gắn trên vi điều khiển ESP32 qua Wi-Fi; cảnh báo khi giá trị vượt ngưỡng an toàn cho thiết bị."],
  ["Cảnh báo có chọn lọc: ", "chỉ gửi thông báo qua Telegram cho những sự kiện đáng chú ý (đồ bị mang ra khỏi mọi camera, lấy đồ ngoài giờ, môi trường vượt ngưỡng, sự cố hệ thống), tránh làm phiền người nhận bằng từng lần lấy, đặt đồ thông thường."],
  ["Xây dựng giao diện web quản lý: ", "màn hình giám sát trực tiếp, trang xem lại và đánh giá clip, quản lý camera, cảm biến, thông báo và tài khoản với phân quyền theo vai trò."],
  ["Đánh giá được và cải thiện được: ", "cung cấp công cụ chấm điểm theo đáp án ghi tay, cho phép người xem đánh giá Đúng/Sai trên từng clip, ghi vị trí món đồ ra tệp CSV để phân tích và vẽ biểu đồ."],
]) c.push(bullet([[t[0], { bold: true }], t[1]]));

// ------------------------------------------------------------------ 1.3
c.push(h2("1.3  Đối tượng và phạm vi nghiên cứu"));
c.push(h3("1.3.1  Đối tượng nghiên cứu"));
c.push(p("Đối tượng nghiên cứu của đề tài là hành vi tương tác giữa con người và đồ vật trong môi trường phòng lab, được quan sát qua camera giám sát: thời điểm một người cầm một vật lên, quá trình vật được mang đi và thời điểm vật được đặt xuống hoặc ra khỏi tầm quan sát. Cùng với đó, đề tài nghiên cứu các mô hình và kỹ thuật phục vụ việc nhận biết hành vi này, bao gồm: mô hình ước lượng tư thế người và theo dõi đa đối tượng (YOLOv8-pose, ByteTrack), mô hình nhận biết tương tác tay – vật (Hands23), mô hình phát hiện vật thể từ vựng mở (YOLOE) và theo vết vật thể (VitTrack), mô hình tái nhận dạng người qua nhiều camera (OSNet-AIN), kỹ thuật phát hiện vật bị bỏ lại dựa trên nền kép. Ngoài ra, đề tài còn nghiên cứu kiến trúc của một hệ thống giám sát kiểu đầu ghi hình (NVR) chạy thời gian thực và việc tích hợp thiết bị IoT (ESP32 cùng cảm biến nhiệt độ, độ ẩm) vào hệ thống."));
c.push(h3("1.3.2  Phạm vi nghiên cứu"));
c.push(p([["Về không gian: ", { bold: true }], "đề tài được triển khai và thử nghiệm trong một phòng lab với một đến hai camera IP kết nối qua giao thức RTSP, có vùng quan sát chồng lấn nhau, cùng một thiết bị cảm biến nhiệt độ, độ ẩm."]));
c.push(p([["Về thời gian: ", { bold: true }], "đề tài được thực hiện trong thời gian làm khoá luận tốt nghiệp, bao gồm khảo sát, xây dựng hệ thống, thu thập dữ liệu thực tế và đánh giá kết quả."]));
c.push(p([["Về nội dung: ", { bold: true }], "đề tài tập trung vào việc phát hiện lấy, đặt đồ, theo dõi hành trình của món đồ qua một hoặc nhiều camera, lưu bằng chứng dưới dạng video, theo dõi môi trường và gửi cảnh báo. Đề tài không huấn luyện mô hình mới từ đầu mà sử dụng các mô hình đã được huấn luyện sẵn, tập trung vào việc kết hợp chúng và xây dựng các luật xử lý phù hợp với bài toán. Đề tài không xác định danh tính thật của người (họ tên, mã số sinh viên), không sử dụng nhận diện khuôn mặt, không xây dựng danh mục thiết bị của phòng lab và không thay thế quy trình mượn – trả có ký nhận."]));
c.push(p([["Về đối tượng sử dụng: ", { bold: true }], "hệ thống hướng tới người phụ trách phòng lab, trợ giảng, kỹ thuật viên và những người được phân quyền xem; người sử dụng phòng lab là đối tượng được ghi hình và được bảo vệ quyền riêng tư bằng mã định danh ẩn danh."]));

// ------------------------------------------------------------------ 1.4
c.push(h2("1.4  Tổng quan phương pháp nghiên cứu"));
c.push(p([["Phương pháp nghiên cứu lý thuyết: ", { bold: true }], "thu thập, tổng hợp và phân tích các tài liệu liên quan đến ước lượng tư thế người, theo dõi đa đối tượng, nhận biết tương tác tay – vật, phát hiện vật thể từ vựng mở, theo vết vật thể, tái nhận dạng người và phát hiện vật bị bỏ lại; đồng thời khảo sát các hệ thống tương tự như phần mềm của camera giám sát, hệ thống đầu ghi mã nguồn mở và các giải pháp quản lý tài sản bằng thẻ. Kết quả khảo sát là cơ sở để lựa chọn mô hình và thiết kế hệ thống."]));
c.push(p([["Phương pháp thực nghiệm: ", { bold: true }], "xây dựng hệ thống hoàn chỉnh gồm máy chủ xử lý camera, giao diện web và thiết bị cảm biến; ghi lại video thực tế trong phòng lab và gán đáp án bằng tay cho các lần lấy, đặt đồ; chạy hệ thống ở chế độ ngoại tuyến cho kết quả lặp lại được trên cùng một video, sau đó chấm điểm tự động bằng cách so sánh với đáp án. Mỗi thay đổi của thuật toán đều được kiểm tra lại trên cùng bộ dữ liệu này, cùng với một bộ kiểm thử gồm các tình huống tổng hợp không cần GPU."]));
c.push(p([["Phương pháp so sánh và loại trừ: ", { bold: true }], "so sánh các cấu hình mô hình khác nhau (ví dụ: có và không có các mô hình VideoMAE, SAM 2.1) về độ chính xác và thời gian chạy; lần lượt bỏ từng luật xử lý để đánh giá đóng góp của từng luật; đối chiếu hướng tiếp cận mới với hướng chỉ dựa trên tư thế người (Shopformer)."]));
c.push(p([["Phương pháp đánh giá trên dữ liệu vận hành: ", { bold: true }], "trong quá trình hệ thống chạy thực tế, người xem đánh giá Đúng/Sai trên từng đoạn video; vị trí món đồ ở mỗi khung hình được ghi ra tệp CSV. Từ dữ liệu này, đề tài thống kê và trực quan hoá các đặc điểm như thời gian cầm đồ, vị trí lấy, đặt thường gặp, tỉ lệ đánh giá đúng, nhằm đánh giá hệ thống trong điều kiện sử dụng thật."]));
c.push(p("Việc kết hợp các phương pháp trên giúp đề tài vừa có cơ sở khoa học trong việc lựa chọn mô hình, vừa có số liệu cụ thể để đánh giá và cải thiện hệ thống trong môi trường thực tế."));

// ------------------------------------------------------------------ 1.5
c.push(h2("1.5  Bố cục báo cáo"));
c.push(p("Ngoài phần mở đầu, kết luận, tài liệu tham khảo và phụ lục, báo cáo gồm năm chương:"));
for (const t of [
  ["Chương 1 – Tổng quan về đề tài: ", "lý do chọn đề tài, mục tiêu, đối tượng, phạm vi và phương pháp nghiên cứu."],
  ["Chương 2 – Cơ sở lý thuyết: ", "các mô hình thị giác máy tính, kỹ thuật xử lý và công nghệ được sử dụng trong hệ thống."],
  ["Chương 3 – Phương pháp nghiên cứu và thiết kế hệ thống: ", "kiến trúc tổng thể, luồng xử lý, các thách thức kỹ thuật và giải pháp, đặc tả chức năng và tổ chức dữ liệu."],
  ["Chương 4 – Xây dựng ứng dụng và kết quả thực nghiệm: ", "cấu trúc dự án, giao diện các chức năng, kết quả đánh giá và phân tích dữ liệu thu thập được."],
  ["Chương 5 – Kết luận và hướng phát triển: ", "các kết quả đạt được, hạn chế và hướng phát triển tiếp theo."],
]) c.push(bullet([[t[0], { bold: true }], t[1]]));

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
