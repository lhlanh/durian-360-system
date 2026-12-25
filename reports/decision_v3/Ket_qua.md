# Kiểm tra quyết định phân loại video

Cả ba tệp gốc được gửi qua API với cùng tên fruit.mp4. Mỗi video kết quả đọc lại đủ 108 khung. [Nhật ký](server.log) và [73 kiểm thử phần mềm](tests.log) ghi nhận kết quả. Các tệp trọng số giữ nguyên.

| Trái | Quyết định | Quy tắc | Thời gian quyết định | Tổng thời gian |
|---|---|---|---:|---:|
| [4 hộc](clip_4/report.json) | Hạng I | PARTIAL_AREA | 9,17 s | 12,04 s |
| [5 hộc](clip_5/report.json) | Đặc biệt | STANDARD | 9,46 s | 14,57 s |
| [6 hộc](clip_6/report.json) | Đặc biệt | STANDARD | 10,43 s | 15,61 s |

Trong cả ba phiên, trạng thái là ok, quyết định cuối nằm ở grade. Cảnh báo giữ riêng trong review_alerts. Ở trái 4 hộc, bốn ID rệp sáp đạt ngưỡng. Hợp hộp chiếm 19,81% vùng đo, diện tích lỗi thực chưa biết. Hệ thống chọn hạng I theo quy tắc dự phòng và giữ total_defect_pct ở null. Video 5 hộc có dấu hiệu nghi rệp sáp. Video 6 hộc có dấu hiệu nghi nấm mốc. Hai dấu hiệu này chưa đạt ngưỡng xác nhận.

[Video 4 hộc](clip_4/annotated.mp4), [video 5 hộc](clip_5/annotated.mp4) và [video 6 hộc](clip_6/annotated.mp4).

Thời gian của một lượt chạy trên Apple MPS, có tác vụ khác chạy đồng thời trong lúc xử lý clip 6. Ba video đã dùng để điều chỉnh thuật toán, chưa có bộ kiểm thử độc lập hoặc nhãn hạng của chuyên gia. Quyết định tự động chưa được kiểm chứng trên dây chuyền.
