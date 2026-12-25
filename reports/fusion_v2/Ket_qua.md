# Kết quả kiểm thử tích hợp ba mô hình

Ba video được gửi lần lượt qua giao diện lập trình của ứng dụng với cùng tên `fruit.mp4`. Nội dung từng tệp đã được so sánh với bản gốc. Ba mô hình chạy trên Apple MPS, mỗi video có 108 khung ở 30 FPS, thời lượng 3,6 giây. Cả ba tệp kết quả đều đọc lại đủ 108 khung. Phép quy đổi góc giả định trái quay đều 100°/giây. Chưa có thiết bị thực để xác nhận chuyển động.

| Nhãn video | Tổng hộc cũ → mới | Cỡ tương đối | Hạng sơ bộ | Khung qua vạch (từ 1) | Thời gian đến quyết định / cả xuất video |
|---|---|---|---|---|---|
| [4 hộc](clip_4/annotated.mp4) | 4 → 4 | L | Tối đa I | 1, 25, 52, 73 | 9,11 / 12,00 giây |
| [5 hộc](clip_5/annotated.mp4) | 6 → 5 | XL | Đặc biệt | 10, 35, 51, 81, 100 | 9,76 / 14,91 giây |
| [6 hộc](clip_6/annotated.mp4) | 6 → 6 | XL | Đặc biệt | 4, 19, 30, 53, 82, 103 | 9,02 / 13,04 giây |

Thời gian ghi nhận trong một lượt chạy. Máy chưa xử lý xong trong chu kỳ cơ khí 3,6 giây. Cỡ được tính từ tỷ lệ hộp trái trong ảnh. Model 1 xác định vùng đo và điều kiện đủ góc. Chưa có hiệu chuẩn kích thước nên cỡ không trực tiếp cộng hoặc trừ hạng. Model 2 cung cấp số hộc ước tính. Model 3 cung cấp các ID lỗi và vùng lỗi ước tính.

## Đọc kết quả

- **[4 hộc](clip_4/report.json)**. Model 1 thấy trái ở 15/18 mốc. Có 4 ID rệp sáp đạt ngưỡng theo dõi, 7 ID còn nghi ngờ. Hợp các hộp đạt ngưỡng chiếm 19,81% vùng ảnh đo. Không có mảng màu thỏa bộ lọc trong phần đo của 4 ID, nên tỷ lệ lỗi để trống. Quy tắc loại hạng Đặc biệt khi có ID rệp sáp đạt ngưỡng. Chưa đủ dữ liệu khẳng định đạt I. Cần kiểm tra cả nhận dạng rệp sáp lẫn điều kiện ánh sáng.
- **[5 hộc](clip_5/report.json)**. Hai quỹ đạo qua vạch ở 166,67° và 176,67° có chung khung 49. Hộp yếu có điểm 27,31%. Khi kiểm tra độ chồng lấp và tính liên tục, chương trình giữ một lượt. Có 7 ID nghi rệp sáp, điểm cao nhất 37,2% ở khung 13. Không ID lỗi nào đạt ngưỡng.
- **[6 hộc](clip_6/report.json)**. Nghi nấm mốc D01 ở các khung 41, 43, 45 và 55. Điểm cao nhất 31,1% tại khung 55. Chỉ một ID nghi ngờ. Cần đối chiếu trước khi chốt hạng.
- Cả ba video còn ID hộc gần tâm chưa đủ bằng chứng qua vạch. Chương trình không cộng các ID đó. Hạng sơ bộ trên giao diện lấy từ `preliminary_grade`. Quyết định kiểm soát `grade` vẫn là `CAN_KIEM_TRA_LAI` trên cả ba video do còn cảnh báo. Điểm YOLO chưa được hiệu chuẩn thành xác suất đúng.

Quy tắc ngoại quan nội bộ xét lần lượt Đặc biệt, I, II với ít nhất 4, 3, 2 hộc và tối đa 1%, 3%, 5% vùng lỗi. Mốc hoặc thối đạt ngưỡng xác nhận dẫn tới loại. Hạng sơ bộ chỉ xét vết đạt ngưỡng. Vết chưa chắc chắn được lưu riêng. Bộ lọc màu là phép thử hỗ trợ cho rệp sáp, có thể nhầm phản sáng hoặc bỏ sót khi ánh sáng yếu.

## So sánh cấu hình

Mỗi cấu hình dùng 18 khung chọn trước của từng clip, tổng 54 khung. Mỗi ô ghi số khung có ít nhất một hộp hộc / số khung có ít nhất một hộp lỗi sau lọc vùng trái ở ngưỡng 0,25. Thử cắt vùng trái chỉ áp dụng ở khung có hộp trái thật.

| Cỡ suy luận của Model 2 và 3 | Nguyên ảnh | Cắt vùng trái |
|---|---|---|
| 640 | 54 / 17 | 54 / 16 |
| 800 | 54 / 12 | 54 / 15 |
| 960 | 54 / 15 | 54 / 11 |
| 1280 | 47 / 9 | 53 / 5 |

Giữ mặc định 640 nguyên ảnh. Số khung có hộp chỉ phản ánh tần suất phát hiện. Chưa có nhãn theo khung để kết luận cấu hình nào chính xác nhất. Dữ liệu chi tiết có trong [bảng 24 lượt thử](experiments.csv) và [log gốc](experiments.jsonl). Các ngưỡng 0,20 tới 0,75 được thống kê từ cùng dự đoán của mỗi cấu hình.

## Phạm vi kiểm chứng

[68 kiểm thử tự động](tests.log) đều đạt. [Nhật ký ứng dụng](server.log) ghi ba lượt chạy đầy đủ. [Mã kiểm tra đầu vào](inputs.sha256) và [mã kiểm tra trọng số](../tracking_360/weights.sha256) dùng để đối chiếu tệp.

Ba clip đã được dùng để điều chỉnh thuật toán. Tổng hộc khớp nhãn do người dùng cung cấp trên cả ba clip. Chưa có tập độc lập, nhãn vùng lỗi hoặc hạng chuẩn của chuyên gia để tính độ chính xác tổng quát, xác nhận diện tích lỗi hay chứng nhận hạng thương phẩm.
