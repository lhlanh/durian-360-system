# Kiểm thử bộ đếm hộc và khuyết tật trên video một vòng

**Kết luận.** Cả 47 bài kiểm thử tự động đều đạt. Bộ đếm khớp dữ liệu giả lập gồm 5 hộc và 2 vết. Chưa có video quay từ hệ thống cơ khí thực tế để đo sai số đếm hoặc độ chính xác phân hạng.

## Phạm vi thay đổi

Ba tệp trọng số YOLO giữ nguyên. Mã SHA-256 của từng tệp trùng với bản trước khi sửa. Chương trình theo dõi sau khi suy luận và đối chiếu đầu với cuối video trước khi kết xuất. Kết quả hiển thị trên video đã xử lý toàn vòng.

- Mỗi video dành cho một trái quay đều 360° trong 3,6 giây. Góc danh định bằng thời gian từ khung đầu nhân 100°/giây. Ở 30 FPS, khung thứ 108 bắt đầu ở khoảng 356,67°. Hết khung này là hết chu kỳ.
- Bộ theo dõi ghép từng hộp với tối đa một ID dựa trên chuyển động, góc ước lượng trên vỏ, cao độ, nhãn và mức chồng lấp. Hai ID cùng xuất hiện trong một khung được giữ riêng. Hai đoạn rời có thể được nối qua biên 360° nếu vị trí phù hợp.
- Hộc cần ít nhất 3 quan sát hợp lệ và đi qua cả hai vạch theo chiều quay. Mỗi ID chỉ được đếm một lần. Các vạch cách tâm một khoảng bằng 6% bán kính ngang của hộp trái.
- Vết cùng nhãn được xác nhận qua ít nhất hai góc cách nhau từ 8°. Riêng thối hoặc mốc, một lần phát hiện có độ tin cậy từ 0,75 cũng đủ cảnh báo. Không yêu cầu vết đi qua vạch vì vết sát rìa có thể bị che khuất. Số vết và tỷ lệ vùng hộp lỗi là hai đại lượng riêng.
- Các ngưỡng ghép ID trong [cấu hình](../../config.yaml) là giá trị thử nghiệm. Chúng cần được hiệu chỉnh bằng dữ liệu thực.

## Kết quả đã đối chiếu

| Dữ liệu | Cách chạy | Kết quả |
|---|---|---|
| [Mô phỏng](mo_phong/annotated.mp4) · [JSON](mo_phong/report.json) | 108 khung, 30 FPS. Cấp hộp giả lập có đáp án biết trước cho bộ theo dõi | Đúng 5 hộc, 2 vết. H01 và D01 đều xuất hiện ở khung 1 và 108, mỗi ID chỉ tính một lần |
| [Video trên mạng](clip_mang/annotated.mp4) · [JSON](clip_mang/report.json) | Ba mô hình thật, 64 khung, 24 FPS, khoảng 2,67 giây. Thử cả khi bật xác nhận đủ vòng | Chỉ theo dõi cục bộ. Không nối hai đầu. Tổng hộc và vết chưa xác định. Kết quả là Cần kiểm tra lại |
| [Lặp ảnh tĩnh](kiem_tra_anh_dung.json) | Ba mô hình thật, lặp ảnh 000_hinh-dang.jpg 108 lần ở 30 FPS, bật xác nhận | Đúng thời lượng, chỉ có 1 góc phân biệt trên 18 mốc. Hệ thống không chốt hạng |
| Giao diện cục bộ | Mở mẫu mô phỏng và bấm H03 | Bảng hiển thị đủ 7 ID. Video tua đến khung 46, khoảng 1,51 giây |

Các hộc H01 đến H05 lần lượt qua vạch tại khung 3, 24, 46, 67 và 89 trên giao diện. Chỉ số khung trong JSON bắt đầu từ 0. Hạng do bộ luật trả ra trên mẫu mô phỏng chỉ dùng để kiểm tra luồng xử lý.

[Xem nhật ký 47 bài kiểm thử](tests.log). Bộ kiểm thử bao gồm quay hai chiều, thay đổi FPS, mất quan sát, hộp rung quanh vạch, hai hộc gần nhau, hai vết cùng góc khác cao độ, ảnh đơn, video, API và xuất tệp. Ca cũ dùng clip 3 giây được giữ để kiểm tra cảnh báo khi thiếu vòng. Ca tương ứng 3,6 giây kiểm tra quyết định loại do khuyết tật nặng.

## Khi có máy thật

Quay từng trái đúng một chu kỳ, giữ ổn định trục và camera. Chọn **Mọi khung hình**. Chỉ bật xác nhận đủ vòng khi đã kiểm tra nguồn quay. Với video trên mạng, để trống ô này. Trong bảng ID, bấm từng mã để xem khung qua vạch hoặc khung có độ tin cậy cao nhất.

Cần đối chiếu với số hộc và từng vết do người kiểm tra đánh dấu trên cùng trái. Ghi riêng các trường hợp đếm trùng, gộp nhầm, bỏ sót và yêu cầu kiểm tra lại. Nếu quả trượt, trục lệch, hộp bị mất lâu hoặc một vết đổi nhãn giữa các khung, số đếm vẫn có thể sai. Thời lượng và khác biệt giữa các khung không chứng minh được góc quay thật. Hiện chưa có encoder và chưa đo được các tỷ lệ sai số này.

## Chạy lại từ thư mục dự án

```sh
python3 -B -m unittest discover -s tests -v
python3 -B tests/rotation_fixture.py reports/tracking_360/mo_phong
```

Mẫu mô phỏng có nhãn riêng trong giao diện. Tệp người dùng tải lên đi qua ba mô hình đã huấn luyện. [Hướng dẫn sử dụng](../../README.md)
