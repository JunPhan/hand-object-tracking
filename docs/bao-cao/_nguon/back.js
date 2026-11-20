// Back matter: references (IEEE style, numbers as cited in the chapters), appendices, work log
const { Paragraph, AlignmentType, HeadingLevel } = require("docx");
const { p, h2, table, run, LINE } = require("./report_lib");

const title = (text) => new Paragraph({ heading: HeadingLevel.HEADING_1, alignment: AlignmentType.CENTER,
  pageBreakBefore: true, spacing: { before: 0, after: 360 }, children: [run(text, { bold: true, size: 28 })] });

// [n] Authors, "Title," Venue, year.  (title in italics for books / software)
const REFS = [
  ["G. Jocher, A. Chaurasia, J. Qiu, ", "Ultralytics YOLOv8", ", 2023. [Online]. Available: https://github.com/ultralytics/ultralytics"],
  ["J. Redmon, S. Divvala, R. Girshick, A. Farhadi, “You Only Look Once: Unified, Real-Time Object Detection,” in ", "Proc. IEEE CVPR", ", 2016, pp. 779–788."],
  ["Y. Zhang et al., “ByteTrack: Multi-Object Tracking by Associating Every Detection Box,” in ", "Proc. ECCV", ", 2022. arXiv:2110.06864."],
  ["T.-Y. Lin et al., “Microsoft COCO: Common Objects in Context,” in ", "Proc. ECCV", ", 2014. arXiv:1405.0312."],
  ["T. Cheng, D. Shan, A. Hassen, R. Higgins, D. Fouhey, “Towards A Richer 2D Understanding of Hands at Scale,” in ", "Advances in Neural Information Processing Systems (NeurIPS)", ", 2023."],
  ["D. Shan, J. Geng, M. Shu, D. F. Fouhey, “Understanding Human Hands in Contact at Internet Scale,” in ", "Proc. IEEE/CVF CVPR", ", 2020."],
  ["S. Ren, K. He, R. Girshick, J. Sun, “Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks,” in ", "Advances in Neural Information Processing Systems (NIPS)", ", 2015."],
  ["Y. Wu, A. Kirillov, F. Massa, W.-Y. Lo, R. Girshick, ", "Detectron2", ", 2019. [Online]. Available: https://github.com/facebookresearch/detectron2"],
  ["A. Wang, L. Liu, H. Chen, Z. Lin, J. Han, G. Ding, “YOLOE: Real-Time Seeing Anything,” in ", "Proc. IEEE/CVF ICCV", ", 2025. arXiv:2503.07465."],
  ["OpenCV Zoo, ", "VitTrack: object tracking model", ", 2023. [Online]. Available: https://github.com/opencv/opencv_zoo/tree/main/models/object_tracking_vittrack"],
  ["K. Zhou, Y. Yang, A. Cavallaro, T. Xiang, “Omni-Scale Feature Learning for Person Re-Identification,” in ", "Proc. IEEE/CVF ICCV", ", 2019. arXiv:1905.00953."],
  ["K. Zhou, Y. Yang, A. Cavallaro, T. Xiang, “Learning Generalisable Omni-Scale Representations for Person Re-Identification,” ", "IEEE Transactions on Pattern Analysis and Machine Intelligence", ", 2021. arXiv:1910.06827."],
  ["F. Porikli, Y. Ivanov, T. Haga, “Robust Abandoned Object Detection Using Dual Foregrounds,” ", "EURASIP Journal on Advances in Signal Processing", ", vol. 2008, Article ID 197875, 2008."],
  ["N. Rashvand, G. Alinezhad Noghre, A. Danesh Pazho, B. Rahimi Ardabili, H. Tabkhi, “Shopformer: Transformer-Based Framework for Detecting Shoplifting via Human Pose,” in ", "Proc. IEEE/CVF CVPR Workshops", ", 2025. arXiv:2504.19970."],
  ["Z. Tong, Y. Song, J. Wang, L. Wang, “VideoMAE: Masked Autoencoders are Data-Efficient Learners for Self-Supervised Video Pre-Training,” in ", "Advances in Neural Information Processing Systems (NeurIPS)", ", 2022. arXiv:2203.12602."],
  ["R. Goyal et al., “The ‘something something’ video database for learning and evaluating visual common sense,” in ", "Proc. IEEE ICCV", ", 2017. arXiv:1706.04261."],
  ["N. Ravi et al., “SAM 2: Segment Anything in Images and Videos,” ", "arXiv preprint", " arXiv:2408.00714, 2024."],
  ["A. Dosovitskiy et al., “An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale,” in ", "Proc. ICLR", ", 2021."],
  ["R. E. Kalman, “A New Approach to Linear Filtering and Prediction Problems,” ", "Journal of Basic Engineering", ", vol. 82, no. 1, pp. 35–45, 1960."],
  ["H. W. Kuhn, “The Hungarian Method for the Assignment Problem,” ", "Naval Research Logistics Quarterly", ", vol. 2, pp. 83–97, 1955."],
  ["E. B. Wilson, “Probable Inference, the Law of Succession, and Statistical Inference,” ", "Journal of the American Statistical Association", ", vol. 22, no. 158, pp. 209–212, 1927."],
  ["I. Fette, A. Melnikov, “The WebSocket Protocol,” ", "RFC 6455", ", IETF, 2011."],
  ["H. Schulzrinne, A. Rao, R. Lanphier, “Real Time Streaming Protocol (RTSP),” ", "RFC 2326", ", IETF, 1998."],
  ["Y. LeCun, L. Bottou, Y. Bengio, P. Haffner, “Gradient-Based Learning Applied to Document Recognition,” ", "Proceedings of the IEEE", ", vol. 86, no. 11, pp. 2278–2324, 1998."],
  ["Telegram, ", "Telegram Bot API", ". [Online]. Available: https://core.telegram.org/bots/api"],
  ["Espressif Systems, ", "ESP32 Series Datasheet", ". [Online]. Available: https://www.espressif.com"],
  ["Aosong Electronics, ", "DHT11 Humidity & Temperature Sensor Datasheet", "."],
];

function references() {
  const c = [title("TÀI LIỆU THAM KHẢO")];
  REFS.forEach((r, i) => c.push(new Paragraph({
    alignment: AlignmentType.LEFT, indent: { left: 567, hanging: 567 }, spacing: { after: 100, line: 300 },
    children: [run(`[${i + 1}]\t`), run(r[0]), run(r[1], { italics: true }), run(r[2])],
    tabStops: [{ type: "left", position: 567 }],
  })));
  return c;
}

function appendices() {
  const c = [title("PHỤ LỤC")];
  c.push(h2("Phụ lục A. Tham số dòng lệnh của máy chủ"));
  c.push(table(["Tham số", "Tác dụng"], [
    ["--max-cameras 2", "Số camera chạy cùng lúc (Hands23 dùng hết GPU trước)"],
    ["--camera-fps 15", "Số khung hình phân tích mỗi giây; cũng là tốc độ của clip"],
    ["--display-fps 25", "Số khung hình hiển thị trên Monitor mỗi giây (tới mức camera gửi)"],
    ["--no-cross-camera", "Mã định danh riêng từng camera: không ReID, không ghép clip"],
    ["--debug-identity", "In mọi quyết định định danh người, món qua camera kèm khoảng cách và lý do"],
    ["--debug-timing", "Mỗi 5 giây in tốc độ và số mili giây của từng bước, cho từng camera"],
    ["--no-log-positions", "Không ghi tệp CSV vị trí món đồ"],
    ["--item-path-keep 3, --item-keep 120", "Số giây đường đi / chấm của món đã xong còn hiện trên hình"],
    ["--reid-model x1_0", "Dùng mô hình ReID lớn hơn (mặc định x0_25)"],
    ["--pose-trt", "Chạy mô hình tư thế bằng TensorRT"],
    ["--sensor-http 0.0.0.0:8766", "Địa chỉ nhận số đo cảm biến qua HTTP (off để tắt)"],
    ["--keep-days 30", "Số ngày giữ clip (trừ clip đã đánh giá Đúng)"],
  ], [3300, 5771]));
  c.push(h2("Phụ lục B. Giao thức gửi số đo của thiết bị cảm biến"));
  c.push(p("Tìm máy chủ: thiết bị phát gói UDP quảng bá có nội dung LAB-SENSORS? tới cổng 8766 trong mạng Wi-Fi; máy chủ trả lời LAB-SENSORS <địa chỉ> <cổng>, trong đó địa chỉ được chọn theo tuyến về thiết bị nên vẫn đúng khi máy chủ có nhiều card mạng. Gửi số đo: POST http://<địa chỉ>:<cổng>/sensors/<mã cảm biến>, tiêu đề X-Sensor-Token chứa mã bí mật của cảm biến, nội dung JSON không quá 4 KB như sau:"));
  c.push(new Paragraph({ alignment: AlignmentType.LEFT, indent: { left: 567 }, spacing: { after: 120, line: LINE },
    children: [run('{"value": 28.7, "unit": "°C", "battery": 100, "ts": 1795113977311}', { font: "Consolas", size: 22 })] }));
  c.push(table(["Mã trả về", "Ý nghĩa"], [
    ["204", "Đã nhận số đo"],
    ["400", "Nội dung không phải số đo hợp lệ cho cảm biến này (lý do trong phần thân)"],
    ["401", "Sai mã bí mật"],
    ["404", "Không có cảm biến với mã này"],
  ], [2000, 7071]));
  c.push(h2("Phụ lục C. Các công cụ đánh giá"));
  c.push(table(["Công cụ", "Việc"], [
    ["record_camera.py", "Ghi hình thô của một hay nhiều camera cùng lúc, chung một đồng hồ"],
    ["run_video.py", "Chạy ngoại tuyến trên một video, cho cùng kết quả mỗi lần; xuất video có vẽ và danh sách sự kiện"],
    ["run_cameras.py", "Chạy ngoại tuyến nhiều bản ghi qua đúng mã của máy chủ (định danh qua camera, ghép clip)"],
    ["score.py", "So sự kiện với đáp án ghi tay: precision, recall lấy / đặt theo camera; mỗi món, mỗi người có bị tách hay gộp mã"],
    ["selftest.py", "25 tình huống tổng hợp, không cần GPU"],
    ["report_charts.py", "Vẽ các biểu đồ của Chương 4 từ CSV vị trí và đánh giá clip, kèm tệp số liệu"],
    ["export_trt.py", "Biên dịch mô hình tư thế sang TensorRT và đo tốc độ"],
  ], [2600, 6471]));
  return c;
}

function worklog() {
  const c = [title("NHẬT KÝ THỰC HIỆN KHOÁ LUẬN")];
  c.push(p("Các mốc từ cuối tháng 10/2026 được lấy từ lịch sử kho mã nguồn; các tuần trước đó nhóm điền theo thực tế.", { spacing: { after: 160, line: LINE } }));
  c.push(table(["Tuần", "Thời gian", "Nội dung thực hiện", "Kết quả", "Xác nhận GVHD"], [
    ["1", "[……]", "[Nhận đề tài, khảo sát tài liệu]", "[……]", ""],
    ["2–8", "[……]", "[Điền theo thực tế]", "[……]", ""],
    ["…", "27/10 – 02/11", "Dựng lại Shopformer; máy chủ và giao diện giám sát; lưu clip sau mỗi cảnh báo", "Hệ thống phát hiện hành vi theo tư thế chạy được trên camera", ""],
    ["…", "03/11 – 09/11", "Chạy thử video demo; đánh giá Shopformer trên PoseLift", "AUC khoảng 0,49: tư thế người không đủ để biết món đồ", ""],
    ["…", "10/11 – 16/11", "Chuyển hướng sang theo món đồ được lấy; tái cấu trúc mã nguồn thành back-end / front-end", "Theo dõi món đồ thay cho cảnh báo", ""],
    ["…", "17/11", "Hands23 + VideoMAE; bỏ khoanh vùng; giới hạn 2 camera; tách gói nvr, pose, tracking, tools", "Phát hiện lấy, đặt ở bất kỳ đâu trong khung hình", ""],
    ["…", "19/11", "Định danh qua nhiều camera, bộ mô hình gọn, CSV vị trí, công cụ đánh giá; Telegram; sửa giám sát bị đơ; luật chống báo nhầm “mang ra ngoài”; lưới camera kéo thả; hiển thị 25 khung/giây", "6/6 lấy, 6/6 đặt; nhanh hơn khoảng 8 lần", ""],
    ["…", "20/11", "ESP32 đo nhiệt độ, độ ẩm; cảnh báo môi trường; nhật ký sự kiện chi tiết; số món trong ngày; README; biểu đồ báo cáo", "Hệ thống hoàn chỉnh; dữ liệu 1622 hành trình", ""],
    ["…", "[……]", "Viết báo cáo khoá luận", "[……]", ""],
  ], [700, 1500, 3400, 2271, 1200]));
  return c;
}

module.exports = { references, appendices, worklog };
