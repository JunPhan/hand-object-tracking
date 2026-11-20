// Front matter: covers (no page number), then abstract, thanks, comments, contents, lists (roman numbers)
const { Paragraph, AlignmentType, HeadingLevel, TableOfContents, StyleLevel, TabStopType, LeaderType, PageBreak } = require("docx");
const { p, table, run } = require("./report_lib");

const TITLE = "XÂY DỰNG HỆ THỐNG CAMERA THEO DÕI HÀNH TRÌNH ĐỒ VẬT TRONG PHÒNG LAB";
const TITLE_EN = "A camera system that follows the journeys of shared items in a laboratory";

const center = (text, o = {}, sp = {}) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 120, ...sp },
  children: [run(text, o)] });
const gap = (n) => new Paragraph({ spacing: { before: n * 240 }, children: [] });
const breakPage = () => new Paragraph({ children: [new PageBreak()] });

// a centred section title that shows in the table of contents
const title = (text, first = false) => new Paragraph({ heading: HeadingLevel.HEADING_1, alignment: AlignmentType.CENTER,
  pageBreakBefore: !first, spacing: { before: 0, after: 360 }, children: [run(text, { bold: true, size: 28 })] });

// a line of dots to write on
const dots = () => new Paragraph({ tabStops: [{ type: TabStopType.RIGHT, position: 9071, leader: LeaderType.DOT }],
  spacing: { after: 0, line: 420 }, children: [run("\t")] });

function cover(inner) {
  const c = [
    center("BỘ CÔNG THƯƠNG", { bold: true }, { after: 0 }),
    center("TRƯỜNG ĐẠI HỌC CÔNG NGHIỆP THÀNH PHỐ HỒ CHÍ MINH", { bold: true }, { after: 0 }),
    center("KHOA CÔNG NGHỆ THÔNG TIN", { bold: true }),
    center("────────────", {}, { after: 600 }),
    center("[LOGO TRƯỜNG]", { color: "8A8A8A", italics: true }, { after: 600 }),
  ];
  if (!inner) {
    c.push(center("[HỌ TÊN SINH VIÊN 1]", { bold: true }, { after: 0 }), center("[HỌ TÊN SINH VIÊN 2]", { bold: true }, { after: 600 }));
  }
  c.push(
    center("KHOÁ LUẬN TỐT NGHIỆP", { bold: true, size: 32 }, { after: 360 }),
    center(TITLE, { bold: true, size: 30 }, { after: 240 }),
    center("Chuyên ngành: [TÊN CHUYÊN NGÀNH]", {}, { after: 600 }),
  );
  if (inner) {
    c.push(
      new Paragraph({ indent: { left: 1700 }, spacing: { after: 80 }, children: [run("Giảng viên hướng dẫn:  ", { bold: true }), run("[HỌC HÀM, HỌC VỊ, HỌ TÊN]")] }),
      new Paragraph({ indent: { left: 1700 }, spacing: { after: 80 }, children: [run("Sinh viên thực hiện:", { bold: true })] }),
      new Paragraph({ indent: { left: 2300 }, spacing: { after: 40 }, children: [run("[Họ tên sinh viên 1] – MSSV: [……] – Lớp: [……]")] }),
      new Paragraph({ indent: { left: 2300 }, spacing: { after: 40 }, children: [run("[Họ tên sinh viên 2] – MSSV: [……] – Lớp: [……]")] }),
      new Paragraph({ indent: { left: 1700 }, spacing: { after: 600 }, children: [run("Khoá: ", { bold: true }), run("[……]")] }),
    );
    c.push(gap(6));
  } else {
    c.push(gap(12));
  }
  c.push(center("TP. HỒ CHÍ MINH, THÁNG [..] NĂM 2026", { bold: true }));
  return c;
}

function comments(who) {
  const c = [title(`NHẬN XÉT CỦA ${who}`)];
  for (let i = 0; i < 24; i++) c.push(dots());
  c.push(new Paragraph({ alignment: AlignmentType.RIGHT, spacing: { before: 240, after: 0 }, children: [run("TP. Hồ Chí Minh, ngày …… tháng …… năm 2026", { italics: true })] }));
  c.push(new Paragraph({ alignment: AlignmentType.RIGHT, indent: { right: 900 }, spacing: { after: 0 }, children: [run(who === "GIẢNG VIÊN HƯỚNG DẪN" ? "Giảng viên hướng dẫn" : "Giảng viên phản biện", { bold: true })] }));
  c.push(new Paragraph({ alignment: AlignmentType.RIGHT, indent: { right: 1100 }, children: [run("(Ký và ghi rõ họ tên)", { italics: true })] }));
  return c;
}

function covers() {
  return [...cover(false), breakPage(), ...cover(true)];
}

function front() {
  const c = [];
  // ---------------------------------------------------------------- abstract
  c.push(title("TÓM TẮT KHOÁ LUẬN", true));
  c.push(p("Đồ dùng chung trong các phòng thí nghiệm (lab) thường bị để sai chỗ, mượn không trả hoặc thất lạc, trong khi camera giám sát sẵn có chỉ ghi hình và việc tìm lại một lần lấy đồ đòi hỏi tua lại hàng giờ video. Khoá luận xây dựng một hệ thống camera theo dõi hành trình đồ vật trong phòng lab: tự động trả lời ai đã cầm món đồ nào lên, mang đi đâu và đặt xuống ở đâu, kèm đoạn video bằng chứng, mà không cần gắn thẻ lên đồ hay khoanh vùng trước."));
  c.push(p("Hệ thống kết hợp YOLOv8-pose và ByteTrack để tìm và theo dõi người, mô hình tương tác tay – vật Hands23 để nhận biết vật đang nằm trong tay, YOLOE và VitTrack để giữ khung của món đồ giữa các lần quan sát, phương pháp nền kép để phát hiện vật vừa được đặt xuống khi bàn tay bị che, và mô hình tái nhận dạng OSNet-AIN cùng các bằng chứng hành vi để giữ một mã định danh cho mỗi người, mỗi món đồ qua nhiều camera. Máy chủ chạy trên một máy tính xách tay có GPU RTX 4050, xử lý đồng thời hai camera RTSP, lưu mỗi hành trình thành một clip có vẽ đường đi, gửi thông báo có chọn lọc qua Telegram và phục vụ một giao diện web phân quyền. Một thiết bị ESP32 với cảm biến DHT11 bổ sung việc theo dõi nhiệt độ, độ ẩm của phòng."));
  c.push(p("Trên video có đáp án ghi tay, hệ thống phát hiện đủ 6/6 lần lấy và 6/6 lần đặt, nhanh hơn khoảng 8 lần so với cấu hình ban đầu có VideoMAE và SAM 2.1; hình hiển thị đạt 23,7/25 khung hình/giây. Khi chạy thật trong hai ngày, hệ thống ghi nhận 1622 hành trình, trong đó 81,5% điểm vị trí thấy được chính món đồ. Khoá luận cũng chỉ ra các hạn chế về quy mô dữ liệu đánh giá, độ ổn định của tái nhận dạng người và bảo mật, cùng hướng phát triển tiếp theo."));
  c.push(p([["Từ khoá: ", { bold: true }], ["theo dõi đồ vật, tương tác tay – vật, Hands23, tái nhận dạng người, camera giám sát, phòng thí nghiệm, IoT.", { italics: true }]]));
  c.push(title("ABSTRACT"));
  c.push(p([["Title: ", { bold: true }], [TITLE_EN + ".", { italics: true }]]));
  c.push(p("Shared equipment in university laboratories is often misplaced, borrowed without being returned, or lost, while the existing security cameras only record and finding one pick-up means scrubbing through hours of video. This thesis builds a camera system that follows the journey of every item picked up in a laboratory: it answers who picked up which item, where it was carried and where it was put down, with a video clip as evidence, without tagging the items or drawing zones beforehand."));
  c.push(p("The system combines YOLOv8-pose and ByteTrack to find and track people, the Hands23 hand-object interaction model to see which hand holds an object, YOLOE and VitTrack to keep the item's box between observations, a dual-background method to detect an item put down while the hand is hidden, and the OSNet-AIN re-identification model together with behavioural evidence to keep one identity per person and per item across cameras. The server runs on a laptop with an RTX 4050 GPU, handles two RTSP cameras at once, saves each journey as a clip with its path drawn, sends selective Telegram notifications and serves a role-based web interface. An ESP32 with a DHT11 sensor adds temperature and humidity monitoring."));
  c.push(p("On a hand-annotated laboratory video the system finds 6/6 pick-ups and 6/6 put-downs and runs about eight times faster than the initial set of models with VideoMAE and SAM 2.1; the live view reaches 23.7 of 25 frames per second. Running live for two days it recorded 1,622 journeys, with the item itself seen for 81.5% of the tracked positions. The limitations in evaluation data, person re-identification and security are discussed together with future work."));
  c.push(p([["Keywords: ", { bold: true }], ["item tracking, hand-object interaction, Hands23, person re-identification, video surveillance, laboratory, IoT.", { italics: true }]]));
  // ---------------------------------------------------------------- thanks
  c.push(title("LỜI CẢM ƠN"));
  c.push(p("Lời đầu tiên, nhóm xin gửi lời cảm ơn chân thành đến [học hàm, học vị, họ tên giảng viên hướng dẫn], người đã tận tình hướng dẫn, góp ý và định hướng cho nhóm trong suốt quá trình thực hiện khoá luận, đặc biệt ở giai đoạn đề tài chuyển hướng từ phát hiện hành vi trong cửa hàng sang theo dõi đồ vật trong phòng lab."));
  c.push(p("Nhóm xin cảm ơn quý thầy cô Khoa Công nghệ Thông tin, Trường Đại học Công nghiệp Thành phố Hồ Chí Minh đã truyền đạt những kiến thức nền tảng trong suốt những năm học, và cảm ơn [tên phòng lab] đã tạo điều kiện để nhóm lắp đặt camera, thiết bị cảm biến và chạy thử hệ thống. Nhóm cũng cảm ơn các bạn sinh viên đã đồng ý tham gia các buổi ghi hình phục vụ đánh giá."));
  c.push(p("Mặc dù đã cố gắng hoàn thành khoá luận trong phạm vi và khả năng cho phép, khoá luận chắc chắn không tránh khỏi thiếu sót. Nhóm rất mong nhận được ý kiến đóng góp của quý thầy cô để đề tài được hoàn thiện hơn."));
  c.push(new Paragraph({ alignment: AlignmentType.RIGHT, spacing: { before: 240 }, children: [run("TP. Hồ Chí Minh, ngày …… tháng …… năm 2026", { italics: true })] }));
  c.push(new Paragraph({ alignment: AlignmentType.RIGHT, indent: { right: 900 }, children: [run("Nhóm sinh viên thực hiện", { bold: true })] }));
  // ---------------------------------------------------------------- comments
  c.push(...comments("GIẢNG VIÊN HƯỚNG DẪN"));
  c.push(...comments("GIẢNG VIÊN PHẢN BIỆN"));
  // ---------------------------------------------------------------- contents and lists (Word fills them)
  c.push(title("MỤC LỤC"));
  c.push(new TableOfContents("Mục lục", { hyperlink: true, headingStyleRange: "1-3" }));
  c.push(title("DANH MỤC HÌNH"));
  c.push(new TableOfContents("Danh mục hình", { hyperlink: true, stylesWithLevels: [new StyleLevel("HinhCaption", 1)] }));
  c.push(title("DANH MỤC BẢNG"));
  c.push(new TableOfContents("Danh mục bảng", { hyperlink: true, stylesWithLevels: [new StyleLevel("BangCaption", 1)] }));
  c.push(title("DANH MỤC TỪ VIẾT TẮT"));
  c.push(table(["Từ viết tắt", "Tiếng Anh", "Ý nghĩa"], [
    ["AUC", "Area Under the ROC Curve", "Diện tích dưới đường cong ROC"],
    ["CNN", "Convolutional Neural Network", "Mạng nơ-ron tích chập"],
    ["CSV", "Comma-Separated Values", "Tệp dữ liệu dạng bảng, phân cách bằng dấu phẩy"],
    ["CUDA", "Compute Unified Device Architecture", "Nền tảng tính toán trên GPU của NVIDIA"],
    ["FN, FP, TP", "False Negative, False Positive, True Positive", "Bỏ sót, báo thừa, báo đúng"],
    ["FPS", "Frames Per Second", "Số khung hình mỗi giây"],
    ["GPU", "Graphics Processing Unit", "Bộ xử lý đồ hoạ"],
    ["HTTP", "Hypertext Transfer Protocol", "Giao thức truyền siêu văn bản"],
    ["IoT", "Internet of Things", "Internet vạn vật"],
    ["IoU", "Intersection over Union", "Tỉ lệ giao trên hợp của hai khung"],
    ["JSON", "JavaScript Object Notation", "Định dạng dữ liệu dạng văn bản"],
    ["LAN", "Local Area Network", "Mạng cục bộ"],
    ["MOT", "Multi-Object Tracking", "Theo dõi đa đối tượng"],
    ["NMS", "Non-Maximum Suppression", "Triệt tiêu phi cực đại"],
    ["NVR", "Network Video Recorder", "Đầu ghi hình qua mạng"],
    ["ReID", "Re-Identification", "Tái nhận dạng (người)"],
    ["RPN", "Region Proposal Network", "Mạng đề xuất vùng"],
    ["RTSP", "Real Time Streaming Protocol", "Giao thức truyền luồng thời gian thực"],
    ["SOT", "Single Object Tracking", "Theo vết đơn đối tượng"],
    ["UDP", "User Datagram Protocol", "Giao thức gói tin không kết nối"],
    ["ViT", "Vision Transformer", "Transformer thị giác"],
    ["VRAM", "Video Random Access Memory", "Bộ nhớ của GPU"],
    ["YOLO", "You Only Look Once", "Họ mô hình phát hiện đối tượng một giai đoạn"],
  ], [1700, 3700, 3671]));
  return c;
}

module.exports = { covers, front, TITLE };
