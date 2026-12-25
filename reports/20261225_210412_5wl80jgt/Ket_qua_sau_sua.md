# Kết quả kiểm thử sau khi sửa hệ thống sầu riêng 360°

**Kết luận** — Cả thư mục chương trình và bản sao độc lập đều đạt 31/31 ca kiểm thử chức năng. Hệ thống có thể dùng để trình diễn quy trình nhận dạng và giải thích quyết định. Chưa đủ dữ liệu để xác nhận độ chính xác phân hạng trên trái thật hoặc sử dụng hạng đầu ra để điều khiển dây chuyền.

[Báo cáo Word](Bao_cao_AI_360.docx) · [Bản PDF](Bao_cao_AI_360.pdf) · [Nhật ký tại chỗ](tests.log) · [Nhật ký bản sao độc lập](tests_standalone.log) · [Hướng dẫn sử dụng](../../README.md)

## 1. Dữ liệu và môi trường

Đã đối chiếu từng byte của ba tệp trọng số với bản sao lưu và kiểm tra [mã SHA-256](weights.sha256). Cả ba tệp giữ nguyên. Không huấn luyện lại. Năm phiên có sẵn trong runs và hai bản Word gốc không thay đổi. Ảnh minh họa cũ được lưu trong bản sao dự phòng. Thư mục tests/fixtures chứa năm ảnh đầu vào độc lập và ảnh CAD để kiểm thử.

Máy chạy macOS với Python 3.9.6, PyTorch 2.8.0, Ultralytics 8.4.244, OpenCV 4.11.0 và thiết bị MPS. Hai lượt sử dụng cùng môi trường Python. Bản sao được tạo riêng, không mang theo runs hoặc reports và không phụ thuộc vào ảnh CAD ngoài dự án. Chưa thử môi trường mới cài, CUDA, Jetson hay Windows.

| Hạng mục | Bằng chứng |
|---|---|
| Thư mục đã sửa | 31/31 đạt trong 14,672 giây, gồm 7 kịch bản ban đầu và 24 ca bổ sung. Không bỏ qua ca nào. |
| Bản sao riêng | 31/31 đạt trong 13,152 giây. Công cụ xuất báo cáo chạy được ở cả hai vị trí. Đây là thời gian chạy kiểm thử, không phải tốc độ xử lý một trái. |
| Mã nguồn | Biên dịch 17 tệp Python, kiểm tra cú pháp JavaScript và 40 ID duy nhất trong HTML. Không thiếu ID mà JavaScript truy cập trực tiếp. |
| Trình duyệt | Thử ảnh có trái, ảnh CAD, video lặp và bộ ba ảnh chưa xác nhận. Kết quả cũ được ẩn khi đổi tệp. Trường số mốc từ chối 37 và chấp nhận 18. |
| [Năm ảnh và CAD](samples.json) | Phát hiện hộp trái trên 4/5 ảnh mẫu. Mẫu PNGTree không có hộp trái. Cả năm ảnh đơn đều chưa chốt hạng. Ảnh CAD không có hộp trái và không báo 0% lỗi. |
| [Video đứng yên](video_lap/annotated.mp4) · [JSON](video_lap/report.json) | Tạo 18 khung từ một ảnh, cố tình bật xác nhận đủ vòng. Đọc lại đủ 18 khung H.264. Hệ thống ghi nhận 18 mốc có trái, 1 góc phân biệt, tối đa 1 hộc thấy ở một góc. Tổng hộc và tỷ lệ lỗi toàn trái để trống. Trước sửa, video lặp của mẫu này từng được tính 6 hộc và xếp đặc biệt. |
| Ảnh nhiễu trên [CPU](self_test_cpu.json) và [MPS](self_test_mps.json) | Mô hình trái nhận nhầm cả 18 khung nhiễu trên mỗi thiết bị. Phần kiểm tra đầu vào đánh dấu 18 khung nghi nhiễu, không chốt hạng. Kiểm thử riêng với đầu vào đã xác nhận cũng chặn xếp hạng. Đây là giới hạn còn tồn tại của mô hình. |

## 2. Những lỗi đã xử lý

- **Đếm hộc và hợp nhất.** Ảnh đơn và thư mục một ảnh xử lý thống nhất. Ảnh lặp, thiếu góc, thiếu xác nhận, thiếu kết quả hoặc chưa xác định được trái không được suy diễn thành một hạng đủ điều kiện. Khi một nhánh thiếu dự đoán, chương trình báo lỗi thay vì tự điền hộp rỗng.
- **Khuyết tật.** Mô hình trái và lỗi chạy mọi khung. Cảnh báo ngoài dải đo và giữa các mốc giữ số khung, nhãn, độ tin cậy và tọa độ. Tách các hộp rời nhau trong một ảnh. Kiểm tra khả năng đo trên từng vết. Tách dữ liệu thiếu khỏi 0% đã quan sát. Ca thối ở rìa, lỗi nằm giữa hai mốc, ba màu hộp và các ngưỡng hạng được kiểm tra bằng hộp mô phỏng.
- **Video.** Hai chế độ dùng chung mốc nét không trùng và không lưu toàn bộ video đã giải mã trong RAM. Mặc định mô hình hộc cũng chạy mọi khung. Khi giảm tần suất, không sao chép hộp cũ. JSON ghi mốc, codec đọc lại, thời gian suy luận, thời gian có quyết định và thời gian kết xuất.
- **Giao diện và API.** Kiểm tra thứ tự ảnh, giới hạn số, khóa lựa chọn khi chạy, xóa kết quả cũ và hiển thị rõ trạng thái chưa đánh giá. Thanh tỷ lệ vùng hộp lỗi dùng thang 0–100%. Kiểm thử API gồm tải tệp, phân tích, từ chối đầu vào sai và đọc từng phần video qua HTTP 206.
- **Tệp và báo cáo.** Đọc trọng số theo cấu hình, xác minh mã băm và nhãn. Tắt tự dọn mặc định, chỉ dọn phiên đã hoàn tất nếu bật. Tách phụ thuộc Word và tạo thư mục báo cáo riêng cho từng lần chạy. Bản Word 11 trang đã được kết xuất bằng LibreOffice và kiểm tra bố cục.

## 3. Giới hạn cần nêu khi báo cáo

Khi nguồn xác nhận một vòng quay đều, phần mềm vẫn kiểm tra số mốc có trái, độ khác nhau, khoảng trống góc và dấu hiệu nhiễu. Đây là các điều kiện thử nghiệm do nhóm đặt. Chúng chưa chứng minh trái đã quay trọn vòng hoặc các ảnh đều thuộc cùng một trái. Đổi ánh sáng hoặc rung camera có thể ảnh hưởng đến quyết định. Chạy ba mô hình ở mọi khung có thể tăng thời gian xử lý video dài.

Chưa có bộ video 360° thật kèm số đo, số hộc thực, vùng lỗi đã gán nhãn và hạng do người đánh giá độc lập xác nhận. Chưa có mẫu thật thể hiện đồng thời cả ba loại hộp. Các phép thử hiện tại chưa xác định sai số mm, tỷ lệ đếm đúng, F1 từng loại lỗi, độ chính xác phân hạng hay năng suất thực tế. Hạng là quy tắc ngoại quan nội bộ, chưa đủ căn cứ chứng nhận theo TCVN.
