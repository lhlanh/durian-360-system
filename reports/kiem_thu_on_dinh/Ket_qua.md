# Kiểm thử bộ đếm hộc và khuyết tật trên hai video

Cả hai video được tải qua API giao diện với cùng tên fruit.mp4, chỉ truyền mã phiên khi phân tích. Dữ liệu đầu vào đã được đối chiếu từng byte với hai tệp trong thư mục runs ban đầu. Mỗi clip gồm 108 khung hình, 30 FPS, 3,6 giây. Chương trình chạy cả ba mô hình YOLO thật, xuất H.264 và đọc lại đủ 108 khung mỗi tệp. Mã SHA-256 của cả ba trọng số trùng với bản sao trước khi chỉnh sửa.

| Chỉ tiêu | Clip A, tên gốc 4 hộc | Clip B, tên gốc 6 hộc |
|---|---|---|
| Tổng ước tính bằng thuật toán cũ khi giả định đủ vòng | 3 | 7 |
| Tổng ước tính mới | 4 | 6 |
| Khung qua vạch theo giao diện, bắt đầu từ 1 | 1, 25, 51, 73 | 4, 19, 30, 53, 82, 103 |
| Tối đa hộp hộc ở một khung, chỉ để đối chiếu | 4 | 3 |
| Cỡ tương đối trên ảnh | L | XL |
| Khuyết tật theo quy tắc thử nghiệm | Bốn ID rệp sáp đạt ngưỡng và 7 ID nghi ngờ | Một ID nghi nấm mốc qua 4 khung, cao nhất 31,1%, chưa đạt ngưỡng |
| Hạng toàn trái | Cần kiểm tra lại | Cần kiểm tra lại |

Giao diện tách tổng hộc ước tính khỏi quyết định xếp hạng. Một số quỹ đạo gần tâm chưa đi qua đủ hai vạch. Cả hai clip còn hộp khuyết tật chưa đủ căn cứ nên chưa chốt tỷ lệ vùng lỗi. ID chưa được tính có thể là đoạn theo dõi đứt, phát hiện nhầm hoặc vật thể thiếu quan sát. Số ID nghi ngờ không tương đương số hộc hay số vết thực tế. Bốn ID rệp sáp cũng cần người kiểm tra xác minh.

## Kiểm tra mức dao động của hộp

So sánh tọa độ gốc và tọa độ sau bộ lọc Kalman trên cùng các ID được tính. Với mỗi bộ ba khung liên tiếp có quan sát hợp lệ của cùng ID, tính |x₃ − 2x₂ + x₁| và lấy trung bình. Chỉ số thấp hơn cho thấy độ dịch chuyển giữa hai bước liên tiếp ít thay đổi hơn. Phép đo này cũng chịu ảnh hưởng của chuyển động thực. Chưa có dữ liệu biên hộc chuẩn để đánh giá độ ôm sát của hộp.

| Dữ liệu | Số bộ ba | Tâm ngang gốc → sau lọc | Bề rộng gốc → sau lọc |
|---|---:|---:|---:|
| A | 82 | 18,69 → 6,52 px | 29,35 → 7,83 px |
| B | 74 | 27,82 → 9,37 px | 50,69 → 14,99 px |

## Quy tắc và giới hạn

- Optical Flow Lucas–Kanade đo chuyển động trên phần lõi hộp để kiểm tra ghép ID. Bộ lọc Kalman điều chỉnh hộp hiển thị. Chấm xanh là tâm quan sát gốc dùng xét qua vạch. Hộp dự báo không tự sinh thêm lượt đếm.
- Bộ đếm tách giới hạn mất dấu 24° khỏi giới hạn đi qua hai vạch 40°. Các lượt chậm cần bằng chứng liên tục. Chương trình đối chiếu ID xen kẽ và giới hạn ghép hai đầu vòng. Trên clip A, H01 qua vạch ngay khung đầu nhờ đối chiếu với đoạn cuối vòng. Trên clip B, bước nhảy hộp từ khung 70 sang 71 không tạo lượt đếm.
- Thối hoặc mốc cần một lần phát hiện đáng tin cậy từ 0,75 hoặc ít nhất hai góc nhất quán cách nhau từ 8° có điểm từ 0,50 mỗi góc. Gãy gai và rệp sáp dùng ngưỡng lặp 0,40. Với xác nhận lặp trên video, ít nhất 75% quan sát đạt ngưỡng phải thuộc cùng vùng góc ±11° và chuyển động phải phù hợp chiều quay. Các ngưỡng này đang thử nghiệm.
- Hai clip đã được dùng để tìm lỗi và điều chỉnh thuật toán. Tên tệp do người dùng cung cấp là mốc đối chiếu. Chưa có nhãn độc lập từng hộc, từng vết hoặc video từ máy thật để ước tính độ chính xác chung. Kết quả chưa chứng minh hệ thống xử lý kịp một chu kỳ 3,6 giây.

## Tệp đối chiếu

- Clip A có [video](clip_A/annotated.mp4), [ảnh nhiều góc](clip_A/debug_strip.jpg), [JSON](clip_A/report.json) và [phiên cục bộ](http://127.0.0.1:8789/?video=test_1798217186110794000).
- Clip B có [video](clip_B/annotated.mp4), [ảnh nhiều góc](clip_B/debug_strip.jpg), [JSON](clip_B/report.json) và [phiên cục bộ](http://127.0.0.1:8789/?video=test_1798217208472732000).
- [57 bài kiểm thử đều đạt](tests.log), gồm 10 bài bổ sung. [Nhật ký chạy hai clip qua API](server.log).
- [Hướng dẫn](../../README.md) và [cấu hình](../../config.yaml).
