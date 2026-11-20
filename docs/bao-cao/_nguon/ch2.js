const fs = require("fs");
const path = require("path");
const { Packer, Table, Paragraph } = require("docx");
const { p, bullet, chapter, h2, h3, caption, table, figure, equation, makeDoc } = require("./report_lib");

function build(FIG, CHARTS) {
const c = [];
// a table is followed by a small gap so the next paragraph does not touch it
const add = (...xs) => xs.flat().forEach((x) => {
  c.push(x);
  if (x instanceof Table) c.push(new Paragraph({ spacing: { before: 0, after: 120, line: 240 }, children: [] }));
});
const sub = (t) => [t, { subScript: true }];
const B = (t) => [t, { bold: true }];
const I = (t) => [t, { italics: true }];
const R = (t) => [t, { italics: false }]; // plain text inside a formula

add(chapter(2, "CƠ SỞ LÝ THUYẾT"));
add(p("Chương này trình bày các kiến thức nền tảng được sử dụng để xây dựng hệ thống, sắp xếp theo thứ tự xử lý của một khung hình: phát hiện người và khớp xương, theo dõi người trong một camera, nhận biết bàn tay đang cầm vật, tìm và bám theo khung của món đồ, nhận lại người qua nhiều camera và phát hiện vật vừa được đặt xuống. Tiếp theo là các mô hình đã được thử nghiệm nhưng không giữ lại, các công nghệ dùng để xây dựng hệ thống và các độ đo dùng để đánh giá."));

// ================================================================== 2.1
add(h2("2.1  Học sâu trong thị giác máy tính"));
add(h3("2.1.1  Mạng nơ-ron tích chập"));
add(p("Mạng nơ-ron tích chập (Convolutional Neural Network, CNN) [24] là kiến trúc học sâu phổ biến nhất cho dữ liệu ảnh. Mỗi lớp tích chập trượt một tập bộ lọc nhỏ (thường 3×3) trên ảnh hoặc trên bản đồ đặc trưng của lớp trước, tạo ra các bản đồ đặc trưng mới. Các lớp đầu học những đặc trưng đơn giản như cạnh, góc, màu sắc; các lớp sâu hơn kết hợp chúng thành những đặc trưng phức tạp như bàn tay, khuôn mặt hay hình dạng đồ vật. Nhờ chia sẻ trọng số giữa các vị trí, CNN cần ít tham số hơn nhiều so với mạng kết nối đầy đủ và bất biến với phép dịch chuyển."));
add(p(["Phần trích xuất đặc trưng của một mạng (gọi là ", I("backbone"), ") thường được huấn luyện trước trên tập dữ liệu lớn rồi dùng lại cho nhiều bài toán khác nhau, kỹ thuật này gọi là học chuyển giao (transfer learning). Toàn bộ các mô hình trong đề tài đều là mô hình đã huấn luyện sẵn; đề tài không huấn luyện lại mà tập trung vào việc lựa chọn, kết hợp và xây dựng các luật xử lý trên kết quả của chúng."]));
add(h3("2.1.2  Transformer thị giác"));
add(p(["Transformer thị giác (Vision Transformer, ViT) [18] chia ảnh thành các mảnh nhỏ (", I("patch"), "), biến mỗi mảnh thành một vector và đưa chuỗi vector này qua các lớp tự chú ý (", I("self-attention"), "). Cơ chế tự chú ý cho phép mỗi vị trí trong ảnh liên hệ trực tiếp với mọi vị trí khác, nên mô hình nắm được quan hệ trên toàn ảnh thay vì chỉ trong vùng lân cận như tích chập. Trong đề tài, kiến trúc này xuất hiện ở bộ theo vết VitTrack (mục 2.6) và mô hình video VideoMAE đã thử nghiệm (mục 2.9)."]));
add(h3("2.1.3  Bài toán phát hiện đối tượng"));
add(p("Phát hiện đối tượng (object detection) là bài toán tìm mọi đối tượng trong ảnh, mỗi đối tượng được mô tả bằng một khung chữ nhật bao quanh, một nhãn lớp và một điểm tin cậy. Các mô hình phát hiện hiện đại chia thành hai họ chính (Bảng 2.1). Sau bước dự đoán, các khung chồng lấn mạnh lên nhau được lọc bằng thuật toán triệt tiêu phi cực đại (Non-Maximum Suppression, NMS), chỉ giữ lại khung có điểm cao nhất."));
add(caption("Bảng 2.1  So sánh hai họ mô hình phát hiện đối tượng"));
add(table(
  ["Tiêu chí", "Hai giai đoạn (họ R-CNN)", "Một giai đoạn (họ YOLO)"],
  [
    ["Cách làm", "Đề xuất các vùng có thể chứa đối tượng, sau đó phân loại và tinh chỉnh từng vùng", "Dự đoán khung và lớp trực tiếp trên lưới đặc trưng trong một lần chạy"],
    ["Tốc độ", "Chậm hơn", "Nhanh, phù hợp thời gian thực"],
    ["Ưu điểm", "Dễ gắn thêm các nhánh dự đoán cho từng vùng (mặt nạ, thuộc tính)", "Nhẹ, dễ triển khai trên GPU phổ thông"],
    ["Dùng trong đề tài", "Hands23 (bàn tay và vật trong tay)", "YOLOv8-pose (người), YOLOE (món đồ)"],
  ],
  [2000, 3535, 3536],
));
add(p(["Phần lớn mô hình phát hiện được huấn luyện với một ", B("tập lớp đóng"), ", ví dụ 80 lớp của tập COCO. Những đồ vật đặc thù của phòng lab như bo mạch, đồng hồ vạn năng hay mô-đun cảm biến không có trong danh sách đó. Vì vậy đề tài dựa vào hai hướng không cần danh sách lớp: nhận biết ", I("vật đang nằm trong tay"), " bất kể là vật gì (Hands23, mục 2.4) và phát hiện vật thể với ", I("từ vựng mở"), " (YOLOE, mục 2.5)."]));

// ================================================================== 2.2
add(h2("2.2  Ước lượng tư thế người với YOLOv8-pose"));
add(p(["Họ mô hình YOLO (You Only Look Once) do Redmon và cộng sự đề xuất năm 2016 [2] coi phát hiện đối tượng là một bài toán hồi quy duy nhất: ảnh đi qua mạng một lần và cho ra toàn bộ khung cùng nhãn. Phiên bản YOLOv8 (Ultralytics, 2023) [1] gồm ba phần: ", I("backbone"), " kiểu CSPDarknet với các khối C2f để trích đặc trưng; phần ", I("neck"), " kiểu PAN-FPN trộn đặc trưng ở nhiều độ phân giải để phát hiện được cả đối tượng to và nhỏ; và phần ", I("head"), " không dùng khung neo (anchor-free), tách riêng nhánh phân loại và nhánh hồi quy khung."]));
add(p("Biến thể YOLOv8-pose bổ sung vào head một nhánh dự đoán 17 khớp xương cho mỗi người theo chuẩn của tập COCO [4] (Hình 2.1); mỗi khớp gồm toạ độ (x, y) và độ tin cậy. Khác với cách tiếp cận hai bước (phát hiện người trước rồi chạy mô hình khớp xương cho từng người), YOLOv8-pose tìm người và khớp xương của tất cả mọi người trong cùng một lần chạy, nên thời gian xử lý gần như không tăng theo số người trong khung hình. Phiên bản nhỏ nhất YOLOv8n-pose chỉ có khoảng 3,3 triệu tham số."));
add(figure(path.join(FIG, "h2_1_coco_keypoints.png"), "Hình 2.1  17 khớp xương theo chuẩn COCO mà YOLOv8-pose dự đoán", 520));
add(p("Trong hệ thống, YOLOv8n-pose đảm nhận ba việc: tìm người trong mỗi khung hình; cung cấp vị trí cổ tay để xác định bàn tay mà Hands23 phát hiện thuộc về người nào; và cung cấp chiều dài thân người (từ vai đến hông) làm đơn vị đo khoảng cách, nhờ đó các ngưỡng như “gần bàn tay” hay “cỡ một món đồ” không phụ thuộc vào việc người đứng gần hay xa camera. Khung hình của mọi camera được ghép thành một lô (batch) và đưa qua mô hình cùng lúc để tận dụng GPU."));

// ================================================================== 2.3
add(h2("2.3  Theo dõi đa đối tượng với ByteTrack"));
add(p(["Mô hình phát hiện chỉ cho biết có những người nào trong từng khung hình riêng lẻ. Bài toán theo dõi đa đối tượng (Multi-Object Tracking, MOT) gán cho mỗi người một mã định danh (", I("track id"), ") và giữ nguyên mã đó qua các khung hình liên tiếp. Hướng tiếp cận phổ biến là ", I("tracking-by-detection"), ": ở mỗi khung hình, ghép các khung vừa phát hiện với các track đã có. Việc ghép dựa trên ba thành phần sau."]));
add(p([B("Bộ lọc Kalman"), " [19] dự đoán vị trí của mỗi track ở khung hình hiện tại theo giả thiết vận tốc không đổi. Trạng thái của track gồm toạ độ tâm, tỉ lệ khung, chiều cao và vận tốc của chúng. Sau khi ghép được với một khung phát hiện, trạng thái được cập nhật bằng cách trung hoà giữa giá trị dự đoán và giá trị đo được theo độ bất định của mỗi bên."]));
add(p([B("Độ đo IoU"), " (Intersection over Union) đo mức chồng lấn giữa khung dự đoán A và khung phát hiện B:"]));
add(equation(["IoU(A, B) = |A ∩ B| / |A ∪ B|"], "2.1"));
add(p([B("Thuật toán Hungarian"), " [20] tìm cách ghép một-một giữa các track và các khung sao cho tổng chi phí (1 − IoU) nhỏ nhất; các cặp có IoU quá thấp bị loại."]));
add(p(["Điểm mới của ByteTrack (Zhang và cộng sự, ECCV 2022) [3] là ", B("không bỏ các khung có điểm tin cậy thấp"), ". Các phương pháp trước thường loại những khung này vì cho rằng chúng là nhiễu, nhưng một người bị che khuất một phần (ví dụ ngồi sau ghế hoặc sau bàn) cũng thường chỉ được phát hiện với điểm thấp. ByteTrack ghép hai lần (Hình 2.2): lần đầu ghép mọi track với các khung điểm cao; lần thứ hai ghép các track còn lại với các khung điểm thấp. Khung điểm thấp không ghép được với track nào thì bị bỏ, nên nhiễu nền không sinh ra track mới. Track không ghép được được giữ ở trạng thái “mất dấu” trong một số khung hình (mặc định 30) để có thể nối lại khi người đó xuất hiện trở lại."]));
add(figure(path.join(FIG, "h2_2_bytetrack.png"), "Hình 2.2  Hai lần ghép của ByteTrack", 540));
add(p("ByteTrack chỉ dựa vào vị trí và chuyển động, không dựa vào ngoại hình, nên rất nhanh. Đổi lại, khi một người bị che lâu hoặc đi ra rồi vào lại khung hình, người đó sẽ nhận một track id mới; và track id của camera này không có ý nghĩa gì với camera khác. Hai hạn chế này được giải quyết bằng các luật nối lại track (Chương 3) và bằng mô hình tái nhận dạng người (mục 2.7)."));

// ================================================================== 2.4
add(h2("2.4  Nhận biết tương tác tay – vật với Hands23"));
add(h3("2.4.1  Bài toán nhận biết tương tác tay – vật"));
add(p(["Bài toán nhận biết tương tác tay – vật (hand-object interaction detection) không chỉ tìm bàn tay trong ảnh mà còn trả lời: bàn tay đang chạm vào cái gì, đang cầm hay chỉ chạm, và vật đó nằm ở đâu. Hướng nghiên cứu này được đẩy mạnh từ bộ dữ liệu 100DOH (Shan và cộng sự, CVPR 2020) [6] với hàng trăm nghìn khung hình từ video trên Internet. ", I("Hands23"), " (Cheng, Shan và cộng sự, NeurIPS 2023) [5] là bước phát triển tiếp theo của cùng nhóm nghiên cứu, với tập dữ liệu đa dạng hơn (gồm cả góc nhìn thứ nhất và góc nhìn của người quan sát) và nhiều thông tin hơn cho mỗi bàn tay (Bảng 2.2)."]));
add(caption("Bảng 2.2  Thông tin Hands23 dự đoán cho mỗi bàn tay"));
add(table(
  ["Đầu ra", "Ý nghĩa", "Cách hệ thống sử dụng"],
  [
    ["Khung bàn tay, tay trái/phải", "Vị trí của bàn tay trong ảnh", "Gán bàn tay cho người qua cổ tay gần nhất"],
    ["Trạng thái tiếp xúc", "Không chạm, tự chạm, chạm người khác, chạm vật di động được, chạm vật cố định", "Chỉ quan tâm vật di động được"],
    ["Loại tiếp xúc, kiểu nắm", "Đang cầm hay chỉ chạm; kiểu cầm nắm", "Chỉ coi là “lấy” khi vật được cầm"],
    ["Khung vật thứ nhất", "Vật bàn tay đang tiếp xúc", "Chỗ lấy, đường đi khi đang cầm"],
    ["Khung vật thứ hai", "Vật mà vật thứ nhất tác động lên (ví dụ dao và quả táo)", "Không sử dụng"],
    ["Mặt nạ phân đoạn", "Vùng điểm ảnh của tay và vật", "Không sử dụng"],
  ],
  [2300, 3500, 3271],
));
add(h3("2.4.2  Kiến trúc Faster R-CNN và thư viện Detectron2"));
add(p(["Hands23 được xây dựng trên kiến trúc phát hiện hai giai đoạn họ R-CNN, cài đặt bằng thư viện ", I("Detectron2"), " [8] của Meta AI. Trong Faster R-CNN (Ren và cộng sự, 2015) [7], ảnh đi qua backbone (ResNet kết hợp mạng kim tự tháp đặc trưng FPN); mạng đề xuất vùng (Region Proposal Network, RPN) đưa ra các vùng có khả năng chứa đối tượng; mỗi vùng được cắt từ bản đồ đặc trưng bằng RoIAlign rồi đi qua các nhánh phân loại và tinh chỉnh khung. Hands23 tận dụng ưu điểm của kiến trúc hai giai đoạn: trên đặc trưng của mỗi vùng bàn tay, mô hình gắn thêm các nhánh dự đoán thuộc tính (tay trái/phải, trạng thái tiếp xúc, kiểu nắm) và nhánh liên kết bàn tay với vật."]));
add(h3("2.4.3  Lý do lựa chọn và giới hạn"));
add(p(["Hands23 là thành phần then chốt của hệ thống vì nó trả lời trực tiếp câu hỏi “vật nào đang ở trong tay ai” mà ", B("không cần biết vật đó là gì"), ", đúng với yêu cầu “đồ ở bất cứ đâu, loại gì cũng được” của phòng lab. Lần lấy được xác định khi mô hình bắt đầu thấy bàn tay cầm một vật; lần đặt được xác định khi mô hình thấy chính bàn tay đó đã trống."]));
add(p("Mô hình có hai giới hạn quan trọng. Thứ nhất, đây là mô hình ảnh tĩnh: kết quả trên từng khung hình có thể nhấp nháy (khung này thấy cầm, khung sau không), nên cần làm mượt theo thời gian trước khi kết luận (trình bày ở Chương 3). Thứ hai, mô hình khá nặng, mất khoảng 150 ms cho một khung hình trên GPU RTX 4050, nên chỉ chạy khoảng 4 lần mỗi giây cho mỗi camera, trên một luồng riêng để không làm chậm vòng xử lý chính. Giữa các lần chạy, vị trí của món đồ được bổ sung bằng bộ theo vết VitTrack (mục 2.6)."));

// ================================================================== 2.5
add(h2("2.5  Phát hiện vật thể từ vựng mở với YOLOE"));
add(p(["Phát hiện vật thể với từ vựng mở (open-vocabulary detection) cho phép tìm những loại vật không có trong tập huấn luyện. Ý tưởng chung là đưa đặc trưng của từng vùng ảnh và mô tả của các lớp (dạng văn bản hoặc hình mẫu) vào cùng một không gian vector, rồi so sánh độ tương đồng giữa chúng, thay vì dùng một lớp phân loại cố định."]));
add(p(["YOLOE (Wang và cộng sự, ICCV 2025) [9] đưa khả năng này vào kiến trúc YOLO mà vẫn giữ tốc độ thời gian thực. Mô hình hỗ trợ ba chế độ: ", I("gợi ý bằng văn bản"), " (nhập tên lớp cần tìm), ", I("gợi ý bằng hình ảnh"), " (khoanh một vật mẫu) và ", I("không cần gợi ý"), " (prompt-free). Ở chế độ không cần gợi ý, mô hình tự tìm mọi vật trong ảnh và gán nhãn từ một bộ từ vựng lớn có sẵn. Mỗi vật được trả về cùng một mặt nạ phân đoạn, nhờ đó khung bao quanh khít với hình dạng thật của vật."]));
add(p("Hệ thống sử dụng YOLOE-11s ở chế độ không cần gợi ý, chạy trên vùng ảnh quanh bàn tay được cắt từ khung hình gốc độ phân giải cao, khi Hands23 chưa cho được khung của vật (ví dụ vật bị che một phần). Trong số các khung tìm được, hệ thống chọn khung gần đầu bàn tay nhất và có kích thước hợp lý so với thân người. Nhãn mà YOLOE gán thường không chính xác với đồ vật trong lab, nên hệ thống chỉ dùng khung và mặt nạ, không hiển thị nhãn."));

// ================================================================== 2.6
add(h2("2.6  Theo vết đơn đối tượng với VitTrack"));
add(p(["Theo vết đơn đối tượng (Single Object Tracking, SOT) nhận vào khung của một vật ở khung hình đầu tiên, sau đó tìm lại vật đó ở mọi khung hình tiếp theo mà không cần biết vật thuộc lớp nào. Các bộ theo vết hiện đại so sánh một ", I("ảnh mẫu"), " cắt từ khung ban đầu với một ", I("vùng tìm kiếm"), " quanh vị trí cũ, rồi trả về khung mới kèm điểm tin cậy."]));
add(p("VitTrack là bộ theo vết dựa trên Transformer thị giác được tối ưu cho thiết bị yếu, phát hành trong bộ mô hình OpenCV Zoo (2023) [10] và tích hợp sẵn vào OpenCV. Tệp mô hình ONNX chỉ khoảng 0,7 MB, chạy khoảng 5 ms mỗi khung hình trên CPU, nên có thể chạy ở mọi khung hình được phân tích mà không chiếm GPU."));
add(p(["Nhược điểm chung của các bộ theo vết là ", B("trôi"), " (drift): khi vật bị che hoặc thay đổi hình dạng nhanh, bộ theo vết có thể bám nhầm sang bàn, kệ hay laptop ở phía sau. Hệ thống khắc phục bằng cách kết hợp một mô hình chính xác nhưng chậm với một bộ theo vết nhẹ nhưng nhanh: mỗi lần Hands23 thấy vật trong tay, VitTrack được khởi động lại trên đúng khung đó; giữa hai lần, VitTrack cung cấp khung cho từng khung hình; khung có điểm tin cậy thấp hoặc rời quá xa bàn tay thì bị bỏ."]));

// ================================================================== 2.7
add(h2("2.7  Tái nhận dạng người với OSNet-AIN"));
add(h3("2.7.1  Bài toán tái nhận dạng người"));
add(p(["Tái nhận dạng người (Person Re-Identification, ReID) là bài toán nhận ra cùng một người khi người đó xuất hiện ở các camera khác nhau hoặc vào các thời điểm khác nhau. Mô hình ReID biến ảnh cắt của một người thành một vector đặc trưng (", I("embedding"), ") sao cho ảnh của cùng một người cho các vector gần nhau, còn ảnh của hai người khác nhau cho các vector xa nhau. Mô hình được huấn luyện trên các tập dữ liệu chụp từ nhiều camera như Market-1501, DukeMTMC-reID, CUHK03 hay MSMT17, với hàm mất mát phân loại theo danh tính kết hợp hàm mất mát bộ ba (triplet loss). Khoảng cách giữa hai vector a và b thường được đo bằng khoảng cách cosine:"]));
add(equation(["d(a, b) = 1 − (a · b) / (|a| · |b|)"], "2.2"));
add(p("Giá trị d bằng 0 khi hai vector cùng hướng và tăng dần khi chúng khác nhau. Hai ảnh được coi là cùng một người khi khoảng cách nhỏ hơn một ngưỡng. Ở đây, ReID chỉ dùng ngoại hình chung (quần áo, dáng người) để phân biệt người này với người khác trong phạm vi hệ thống. Nó không xác định danh tính thật của người và không sử dụng khuôn mặt."));
add(h3("2.7.2  Kiến trúc OSNet và biến thể AIN"));
add(p(["OSNet (Omni-Scale Network, Zhou và cộng sự, ICCV 2019) [11] được thiết kế riêng cho ReID. Để nhận ra một người, mô hình cần đặc trưng ở nhiều tỉ lệ cùng lúc: tỉ lệ nhỏ như logo trên áo hay đôi giày, tỉ lệ lớn như màu áo và dáng người. Mỗi khối của OSNet có nhiều nhánh song song gồm 1 đến 4 lớp tích chập 3×3 chồng lên nhau, tương ứng với các vùng nhìn từ nhỏ đến lớn. Đầu ra của các nhánh được trộn bằng một ", I("cổng tổng hợp thống nhất"), " (unified aggregation gate), là một mạng nhỏ học trọng số cho từng kênh, tuỳ theo ảnh đầu vào. Các lớp tích chập được tách thành tích chập theo chiều sâu và tích chập 1×1, nên mô hình rất nhẹ: bản đầy đủ chỉ khoảng 2,2 triệu tham số."]));
add(p(["Biến thể ", B("OSNet-AIN"), " (Zhou và cộng sự, TPAMI 2021) [12] chèn thêm các lớp chuẩn hoá theo từng ảnh (instance normalization) vào những vị trí được chọn bằng tìm kiếm kiến trúc. Instance normalization loại bỏ một phần ảnh hưởng của độ sáng, màu sắc và đặc điểm riêng của từng camera, giúp mô hình hoạt động tốt trên những camera chưa từng gặp khi huấn luyện mà không cần huấn luyện lại. Đây là lý do chính để chọn OSNet-AIN, vì đề tài không có dữ liệu ReID gán nhãn của phòng lab."]));
add(p("Hệ thống dùng bản thu nhỏ x0.25 (số kênh bằng một phần tư bản đầy đủ, tệp trọng số khoảng 1 MB), vì GPU đã phải dành phần lớn năng lực cho Hands23. Ảnh người được đưa về kích thước 256×128 điểm ảnh và biến thành vector 512 chiều. Trên video lab, khoảng cách giữa các lần nhìn của cùng một người nằm trong khoảng 0,01–0,12, còn giữa hai người khác nhau là 0,20–0,54, đủ để phân biệt khi camera thấy được phần lớn cơ thể người."));

// ================================================================== 2.8
add(h2("2.8  Phát hiện vật bị bỏ lại dựa trên nền kép"));
add(p(["Trừ nền (background subtraction) là kỹ thuật cổ điển để tìm vùng thay đổi trong video từ camera cố định. Ảnh nền B được cập nhật dần theo khung hình mới I", sub("t"), " bằng trung bình trượt với hệ số học α, và một điểm ảnh thuộc tiền cảnh khi nó khác nền quá một ngưỡng τ:"]));
add(equation(["B", ["t", { italics: true, subScript: true }], " = (1 − α) · B", ["t−1", { italics: true, subScript: true }], " + α · I", ["t", { italics: true, subScript: true }]], "2.3"));
add(equation(["F", ["t", { italics: true, subScript: true }], "(x, y) = 1  nếu  |I", ["t", { italics: true, subScript: true }], "(x, y) − B", ["t", { italics: true, subScript: true }], "(x, y)| > τ,  ngược lại bằng 0"], "2.4"));
add(p(["Hệ số α càng lớn thì nền càng nhanh “nhận” những gì mới xuất hiện. Porikli và cộng sự (2008) [13] đề xuất duy trì đồng thời ", B("hai ảnh nền"), ": nền ngắn hạn với α lớn và nền dài hạn với α nhỏ. Một vật vừa được đặt xuống và nằm yên sẽ nhanh chóng trở thành một phần của nền ngắn hạn, nhưng vẫn khác nền dài hạn trong một khoảng thời gian. So sánh hai mặt nạ tiền cảnh F", sub("L"), " (so với nền dài hạn) và F", sub("S"), " (so với nền ngắn hạn) cho bốn trường hợp (Bảng 2.3)."]));
add(caption("Bảng 2.3  Bốn trường hợp của phương pháp nền kép"));
add(table(
  ["Khác nền dài hạn", "Khác nền ngắn hạn", "Giải thích"],
  [
    ["1", "1", "Vật đang chuyển động (người, bàn tay, vật đang được mang đi)"],
    ["1", "0", "Tiền cảnh tĩnh: vật mới xuất hiện và nằm yên, ví dụ món đồ vừa được đặt xuống"],
    ["0", "1", "Nền vừa lộ ra: một vật nằm lâu vừa được lấy đi"],
    ["0", "0", "Nền của khung cảnh"],
  ],
  [1500, 1500, 6071],
));
add(figure(path.join(FIG, "h2_3_nen_kep.png"), "Hình 2.3  Diễn biến của hai mặt nạ tiền cảnh khi một món đồ được đặt xuống", 560));
add(p("Phương pháp này không dùng học máy, chạy nhanh trên CPU và không cần biết vật là gì. Trong hệ thống, nó là nguồn phát hiện lần đặt dự phòng: khi bàn tay bị thân người che nên Hands23 không thấy bàn tay trống, khung của món đồ nằm yên cùng với tỉ lệ điểm ảnh “tiền cảnh tĩnh” trong khung đủ cao cho biết món đồ đã được đặt xuống. Để tránh coi người đứng yên là vật, ảnh nền chỉ được cập nhật ở những vùng không có người."));

// ================================================================== 2.9
add(h2("2.9  Các mô hình đã thử nghiệm và hướng tiếp cận liên quan"));
add(h3("2.9.1  Phát hiện hành vi bất thường dựa trên tư thế người"));
add(p(["Một hướng nghiên cứu phổ biến về giám sát an ninh là phát hiện hành vi bất thường chỉ từ chuỗi khung xương người, không dùng ảnh màu, nhờ đó vừa nhẹ vừa ít lộ thông tin cá nhân. ", I("Shopformer"), " (Rashvand và cộng sự, CVPR 2025 Workshops) [14] theo hướng này: mô hình mã hoá chuỗi tư thế thành các token, dùng Transformer để học hành vi bình thường, và coi những chuỗi tái tạo kém là bất thường (hành vi lấy trộm), đánh giá trên tập dữ liệu PoseLift."]));
add(p(["Hiệu quả của mô hình phát hiện bất thường thường được đo bằng ", B("AUC"), " (Area Under the ROC Curve), diện tích dưới đường cong biểu diễn tỉ lệ phát hiện đúng theo tỉ lệ báo nhầm khi thay đổi ngưỡng. AUC bằng 1 nghĩa là phân biệt hoàn hảo, còn AUC bằng 0,5 tương đương đoán ngẫu nhiên. Khi dựng lại Shopformer, đề tài chỉ đạt AUC khoảng 0,49 ở mức cửa sổ 12 khung hình. Kết quả này cho thấy giới hạn của hướng chỉ dùng tư thế: khung xương không chứa thông tin về món đồ, nên không phân biệt được người đang cầm đồ với người chỉ đang cử động tay."]));
add(h3("2.9.2  Nhận dạng hành động trong video với VideoMAE"));
add(p(["VideoMAE (Tong và cộng sự, NeurIPS 2022) [15] là mô hình Transformer cho video, được huấn luyện trước theo kiểu tự giám sát: che ngẫu nhiên tới 90–95% số mảnh không – thời gian theo dạng “ống” xuyên suốt các khung hình, rồi học khôi phục lại phần bị che. Sau đó mô hình được tinh chỉnh trên tập Something-Something v2 [16] gồm 174 lớp hành động thao tác với đồ vật, như “nhấc một vật lên” hay “đặt một vật lên bề mặt”. Trong giai đoạn đầu, đề tài dùng VideoMAE xem đoạn video 2 giây quanh từng bàn tay để báo lúc lấy và lúc đặt. Tuy nhiên, trên video lab có đáp án, Hands23 một mình đã phát hiện đủ mọi lần lấy và đặt, còn VideoMAE lại là nguồn chính của các lần lấy đoán nhầm (người đang gõ bàn phím) và làm thời gian xử lý tăng gấp nhiều lần. Vì vậy mô hình này đã được gỡ khỏi hệ thống."]));
add(h3("2.9.3  Phân đoạn đối tượng với SAM 2"));
add(p(["SAM 2 (Segment Anything Model 2, Ravi và cộng sự, 2024) [17] là mô hình phân đoạn theo gợi ý cho cả ảnh và video: nhận một điểm hoặc một khung làm gợi ý và trả về mặt nạ của vật, có bộ nhớ để theo vật qua các khung hình. Đề tài từng dùng bản SAM 2.1 tiny để làm khít khung của món đồ (khoảng 150 ms mỗi lần). Khi mặt nạ của chính YOLOE đã đủ tốt trên video lab, SAM 2 được gỡ bỏ để giảm tải cho GPU."]));
add(p("Bảng 2.4 tổng hợp các mô hình học sâu được sử dụng và đã thử nghiệm trong đề tài."));
add(caption("Bảng 2.4  Tổng hợp các mô hình trong đề tài"));
add(table(
  ["Mô hình", "Công bố", "Nhiệm vụ", "Vai trò trong hệ thống", "Trạng thái"],
  [
    ["YOLOv8n-pose", "Ultralytics 2023", "Phát hiện người, 17 khớp xương", "Tìm người, cổ tay, thước đo thân người", "Đang dùng"],
    ["ByteTrack", "ECCV 2022", "Theo dõi đa đối tượng", "Track id người trong một camera", "Đang dùng"],
    ["Hands23", "NeurIPS 2023", "Tương tác tay – vật", "Phát hiện lấy, đặt; khung vật trong tay", "Đang dùng"],
    ["YOLOE-11s (prompt-free)", "ICCV 2025", "Phát hiện vật thể từ vựng mở", "Khung vật khi Hands23 không thấy", "Đang dùng"],
    ["VitTrack", "OpenCV Zoo 2023", "Theo vết đơn đối tượng", "Khung vật ở từng khung hình", "Đang dùng"],
    ["OSNet-AIN x0.25", "ICCV 2019, TPAMI 2021", "Tái nhận dạng người", "Một id người cho mọi camera", "Đang dùng"],
    ["Nền kép", "EURASIP 2008", "Phát hiện vật bị bỏ lại", "Phát hiện lần đặt dự phòng", "Đang dùng"],
    ["Shopformer", "CVPRW 2025", "Bất thường từ tư thế", "Hướng tiếp cận ban đầu", "Không dùng"],
    ["VideoMAE (SSv2)", "NeurIPS 2022", "Nhận dạng hành động", "Phát hiện lấy, đặt", "Đã gỡ"],
    ["SAM 2.1 tiny", "2024", "Phân đoạn theo gợi ý", "Làm khít khung vật", "Đã gỡ"],
  ],
  [1900, 1500, 1800, 2571, 1300],
));

// ================================================================== 2.10
add(h2("2.10  Công nghệ xây dựng hệ thống"));
add(h3("2.10.1  Camera IP và giao thức RTSP"));
add(p(["Camera IP truyền hình ảnh qua mạng theo giao thức RTSP (Real Time Streaming Protocol) [23]. RTSP dùng để điều khiển phiên truyền, còn dữ liệu hình ảnh được gửi qua RTP dưới dạng nén H.264 hoặc H.265. Phần lớn camera giám sát cung cấp hai luồng: ", I("luồng chính"), " độ phân giải cao để lưu trữ và ", I("luồng phụ"), " độ phân giải thấp để xem trực tiếp. Máy chủ giải nén luồng bằng thư viện FFmpeg thông qua OpenCV, và ghi các đoạn video bằng chứng ra tệp MP4 nén H.264 bằng thư viện PyAV."]));
add(h3("2.10.2  Máy chủ xử lý"));
add(p(["Máy chủ được viết bằng Python 3.12, ngôn ngữ có hệ sinh thái học máy phong phú nhất hiện nay. Các mô hình chạy trên GPU NVIDIA qua PyTorch và CUDA ở độ chính xác nửa (fp16) để tăng tốc và tiết kiệm bộ nhớ; mô hình tư thế có thể được biên dịch sang TensorRT để chạy nhanh hơn nữa. Phần giao tiếp mạng dùng mô hình lập trình bất đồng bộ ", I("asyncio"), ", cho phép một tiến trình phục vụ nhiều trình duyệt, nhiều camera và nhiều thiết bị cảm biến cùng lúc. Các mô hình nặng (Hands23, ReID) chạy trên các luồng riêng để vòng đọc camera không bị chặn."]));
add(h3("2.10.3  Giao tiếp thời gian thực bằng WebSocket"));
add(p("WebSocket (RFC 6455) [22] mở một kết nối TCP hai chiều, tồn tại lâu dài giữa trình duyệt và máy chủ. Khác với HTTP thông thường, nơi trình duyệt phải hỏi liên tục để nhận dữ liệu mới, với WebSocket máy chủ chủ động đẩy dữ liệu ngay khi có. Hệ thống dùng WebSocket để gửi đến trình duyệt ảnh JPEG của từng khung hình cùng thông tin dạng JSON về người, món đồ và đường đi, đồng thời nhận lệnh từ giao diện như thêm camera hay đánh giá clip."));
add(h3("2.10.4  Giao diện web"));
add(p(["Giao diện được xây dựng dưới dạng ứng dụng một trang (Single Page Application) với ", B("React 19"), ", thư viện giao diện dựa trên thành phần (component) của Meta; ", B("TypeScript"), " bổ sung kiểu dữ liệu tĩnh cho JavaScript, giúp phát hiện lỗi sớm khi biên dịch; ", B("Vite"), " là công cụ phát triển và đóng gói nhanh; ", B("Tailwind CSS"), " cho phép định kiểu trực tiếp bằng các lớp tiện ích, giữ giao diện nhất quán."]));
add(h3("2.10.5  Thiết bị IoT: ESP32 và cảm biến DHT11"));
add(p(["ESP32 (Espressif) [26] là vi điều khiển giá rẻ có hai nhân xử lý tới 240 MHz, tích hợp sẵn Wi-Fi 802.11 b/g/n và Bluetooth, được dùng rộng rãi trong các ứng dụng IoT. DHT11 [27] là cảm biến nhiệt độ, độ ẩm kỹ thuật số giao tiếp qua một dây tín hiệu, có thông số như Bảng 2.5. Thiết bị gửi số đo lên máy chủ qua HTTP kèm một mã bí mật (token) riêng cho từng cảm biến. Để không phải nạp lại chương trình mỗi khi chuyển mạng, thiết bị phát một gói tin UDP quảng bá (broadcast) trong mạng Wi-Fi để tự tìm địa chỉ máy chủ."]));
add(caption("Bảng 2.5  Thông số chính của cảm biến DHT11"));
add(table(
  ["Thông số", "Giá trị"],
  [
    ["Dải đo nhiệt độ", "0 – 50 °C, sai số ± 2 °C"],
    ["Dải đo độ ẩm", "20 – 90 % RH, sai số ± 5 % RH"],
    ["Tần suất đo tối đa", "1 lần mỗi giây"],
    ["Điện áp hoạt động", "3,3 – 5 V"],
    ["Giao tiếp", "Kỹ thuật số, một dây tín hiệu"],
  ],
  [3500, 5571],
));
add(h3("2.10.6  Telegram Bot API"));
add(p("Telegram cung cấp giao diện lập trình cho bot qua HTTPS [25]. Máy chủ gọi các phương thức sendMessage, sendPhoto và sendVideo để gửi tin nhắn, ảnh và đoạn video bằng chứng. Tin nhắn có thể kèm các nút bấm (inline keyboard), nhờ đó người nhận đánh giá Đúng/Sai cho một clip ngay trong Telegram. Máy chủ nhận các thao tác này bằng cách hỏi dài (long polling) qua phương thức getUpdates, nên không cần địa chỉ công khai hay mở cổng mạng từ bên ngoài, phù hợp với một máy chủ đặt trong mạng nội bộ của phòng lab."));

// ================================================================== 2.11
add(h2("2.11  Các độ đo đánh giá"));
add(p(["Để chấm kết quả phát hiện lấy và đặt, mỗi sự kiện hệ thống báo được so với đáp án ghi tay: một sự kiện được tính là đúng (TP) nếu cùng loại, cùng camera và lệch thời gian không quá một khoảng cho phép so với một mốc trong đáp án; sự kiện báo thừa là FP, mốc trong đáp án bị bỏ sót là FN. Từ đó tính độ chính xác (precision), độ phủ (recall) và F1:"]));
add(equation(["Precision = TP / (TP + FP)"], "2.5"));
add(equation(["Recall = TP / (TP + FN)"], "2.6"));
add(equation(["F1 = 2 · Precision · Recall / (Precision + Recall)"], "2.7"));
add(p(["Với các đánh giá Đúng/Sai do người xem thực hiện trên clip, tỉ lệ đúng p̂ = k/n được tính kèm ", B("khoảng tin cậy Wilson"), " [21] 95% (z = 1,96). Khoảng Wilson cho kết quả hợp lý hơn khoảng tin cậy thông thường khi số mẫu n nhỏ hoặc tỉ lệ gần 0 hay 1:"]));
add(equation(["(p̂ + z²/2n ± z·√(p̂(1 − p̂)/n + z²/4n²)) / (1 + z²/n)"], "2.8"));
add(p(["Các đại lượng có phân bố lệch như thời gian cầm đồ (đa số vài giây nhưng có lần kéo dài nhiều phút) được mô tả bằng ", B("trung vị"), " và các ", B("phân vị"), " (ví dụ phân vị 90%) thay vì trung bình, vì trung bình bị kéo lệch mạnh bởi một vài giá trị rất lớn. Khoảng cách giữa chỗ lấy và chỗ đặt được tính theo khoảng cách Euclid trên toạ độ đã chuẩn hoá về khoảng 0–1 theo chiều rộng và chiều cao ảnh, để so sánh được giữa các camera có độ phân giải khác nhau:"]));
add(equation(["d = √((x", ["đặt", { italics: true, subScript: true }], " − x", ["lấy", { italics: true, subScript: true }], ")² + (y", ["đặt", { italics: true, subScript: true }], " − y", ["lấy", { italics: true, subScript: true }], ")²)"], "2.9"));

// ================================================================== 2.12
add(h2("2.12  Tiểu kết chương"));
add(p("Chương 2 đã trình bày cơ sở lý thuyết của các thành phần trong hệ thống. YOLOv8-pose và ByteTrack cho biết có những ai trong khung hình và họ di chuyển ra sao. Hands23 cho biết ai đang cầm vật gì, không cần danh sách loại vật. YOLOE và VitTrack giữ được khung của món đồ giữa các lần Hands23 quan sát. OSNet-AIN nối danh tính người qua nhiều camera. Phương pháp nền kép bắt được lần đặt khi bàn tay bị che. Bên cạnh đó, các mô hình đã thử nghiệm (Shopformer, VideoMAE, SAM 2) cùng các số đo của chúng giải thích vì sao hệ thống chọn bộ mô hình hiện tại. Chương 3 sẽ trình bày cách các thành phần này được kết hợp thành một hệ thống hoàn chỉnh, cùng các luật xử lý và thiết kế chức năng."));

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
