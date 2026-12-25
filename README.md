# Nhận dạng và phân hạng ngoại quan sầu riêng 360°

Ứng dụng chạy cục bộ. Mỗi lần phân tích dành cho **một trái**. Ba mô hình YOLO đã huấn luyện trên ảnh tĩnh được nạp một lần khi mở máy chủ. Mô hình kích thước vẽ hộp xanh lá, mô hình hộc vẽ hộp xanh ngọc, mô hình khuyết tật vẽ hộp đỏ. Hệ thống lọc các hộp hộc và lỗi theo vùng trái, sau đó hợp nhất kết quả bằng quy tắc trong config.yaml.

## Tài liệu và video mẫu

- [Báo cáo Word về phương án tích hợp ba mô hình](docs/Phuong_an_tich_hop_ba_mo_hinh_AI_sau_rieng_360.docx)
- [Kết quả thử nghiệm phiên bản hiện tại](reports/decision_v3/Ket_qua.md) và [nhật ký 73 phép kiểm thử](reports/decision_v3/tests.log)
- [Ba tệp trọng số đã huấn luyện](weights/) và [cấu hình phân hạng](config.yaml)

| Video đầu vào | Số hộc nhận dạng | Quyết định của hệ thống | Kết quả |
|---|---:|---|---|
| [Mẫu 4 hộc](samples/durian-4.mp4) | 4 | Hạng I | [Video](reports/decision_v3/clip_4/annotated.mp4) và [JSON](reports/decision_v3/clip_4/report.json) |
| [Mẫu 5 hộc](samples/durian-5.mp4) | 5 | Đặc biệt | [Video](reports/decision_v3/clip_5/annotated.mp4) và [JSON](reports/decision_v3/clip_5/report.json) |
| [Mẫu 6 hộc](samples/durian-6.mp4) | 6 | Đặc biệt | [Video](reports/decision_v3/clip_6/annotated.mp4) và [JSON](reports/decision_v3/clip_6/report.json) |

Ba video đã được dùng khi điều chỉnh thuật toán. Kết quả chỉ minh họa hoạt động của hệ thống. Các phiên thử nghiệm cũ trong [archive/runs](archive/runs/) và báo cáo trước phiên bản `decision_v3` có thể dùng quy tắc khác. Tệp DOCX ở thư mục gốc là mẫu cho công cụ tạo báo cáo. Bản Word đã cập nhật nằm trong `docs/`.

## 1. Mở giao diện

Tải dự án bằng tài khoản có quyền truy cập. Các lệnh sau dành cho macOS hoặc Linux. Bản thử nghiệm của nhóm chạy trên macOS với Python 3.9.6.

```sh
git clone https://github.com/lhlanh/durian-360-system.git
cd durian-360-system
python3 -m venv .venv
source .venv/bin/activate
```

Nếu đã tải mã nguồn, mở Terminal trong thư mục chứa README này. Ba trọng số đi kèm dự án. Lệnh `download_weights.py` bên dưới kiểm tra tính toàn vẹn của chúng.

```sh
python3 -m pip install -r requirements.txt
python3 download_weights.py
python3 app.py
```

Máy chủ mở trình duyệt ở http://127.0.0.1:8788 nếu cổng còn trống. Nếu cổng bận, dùng địa chỉ chương trình in ra. Dừng máy chủ bằng Ctrl+C.

1. Chọn một ảnh, một video hoặc bộ ảnh của **cùng một trái**. Với bộ ảnh, đặt tên theo góc quay như 1.jpg, 2.jpg, …, 10.jpg và kiểm tra thứ tự hiển thị trước khi chạy.
2. Chương trình mặc định một video hoặc một bộ ảnh tương ứng một vòng của cùng một trái. Ảnh đa góc cần cách đều và không lặp lại góc đầu ở cuối. Phần mềm chưa đo trực tiếp góc quay.
3. Các thông số đã đặt sẵn. Cả ba mô hình chạy trên mọi khung hình, 18 mốc đo cỡ và diện tích, tắt chế độ cận cảnh. Khi chưa hiệu chuẩn, kích thước hiển thị theo pixel.
4. Bấm **Chạy Nhận Dạng 3 Model**. Xem kết luận, lý do, thẻ từng mô hình và ảnh hoặc video có chú thích. Tệp kết quả ở `runs/<mã phiên>/output/`. Mặc định không tự xóa dữ liệu. Chỉ dọn những phiên đã hoàn tất và đã được lưu nếu cần.

### Theo dõi video cơ khí

Một video phải ghi đúng một trái quay đều **360° trong 3,6 giây ở 100°/giây**, không có đoạn chờ hoặc tăng tốc. Ở 30 FPS cần 108 khung. Mốc 0 là đầu chu kỳ, khung cuối ở 356,67°. Không cần quay thêm một khung trùng góc 0. Camera, khoảng cách và trục quay cần ổn định.

- Mỗi ID cần ít nhất ba quan sát hợp lệ và tâm hộp gốc qua hai vạch đúng chiều. Hai phía phải có quan sát đạt độ tin cậy từ 0,40. Khi quan sát đủ liên tục, thời gian đi qua vạch có thể đến 40° dù giới hạn mất dấu là 24°. Hệ thống xem lại các ID xen kẽ ở cùng vị trí và thời điểm qua vạch. Khi mất dấu gần vạch, giới hạn nối là 16°. Hai ID cùng xuất hiện chỉ có thể gộp nếu trùng đúng một khung, có một hộp dưới 0,35 và một hộp từ 0,40, IoU ít nhất 0,42, hai lượt qua vạch cách nhau tối đa 15°, vị trí và chuyển động phù hợp. Nhật ký gộp nằm trong `tracking.reconciled`.
- Nếu sai thời lượng, chương trình theo dõi cục bộ và giữ trống tổng toàn trái. Độ dài video không chứng minh trái đã quay đủ hoặc không trượt. Với video đủ điều kiện, tổng hộc ước tính tách biệt với quyết định phân hạng. Chương trình không lấy số hộp lớn nhất trong một khung thay cho tổng.
- Hai vạch vàng ở hai bên trục quay, cách trục 6% bán kính ngang. Mặc định trục dùng trung vị và lọc Gaussian theo thời gian trên tâm hộp trái. Có thể đặt `tracking.axis_x_px` sau khi đo trục cố định theo pixel. Hộp đo cỡ gốc được giữ nguyên. Optical Flow Lucas–Kanade đo chuyển động vùng lõi hộp theo hai chiều, loại các cặp điểm không nhất quán. Khi tâm hộp dịch lệch quá 24% bán kính so với chuyển động đo được, ngắt ghép ID ở bước đó. Bộ lọc Kalman ổn định vị trí và kích thước hộp hiển thị. Chấm xanh là tâm hộp gốc. Hệ thống giữ cả hộp gốc (box), hộp đã lọc (display_box) và chuyển động (flow_px) trong JSON. Hộp nét đứt chưa được cộng vào kết quả.
- Mỗi vết cùng nhãn cần tối thiểu 2 góc cách nhau 8° có độ tin cậy từ 0,50 với thối, mốc, rệp sáp hoặc 0,40 với gãy gai. Trên video, ít nhất 75% quan sát đạt ngưỡng phải khớp góc vỏ trong 11° và hướng chuyển động tổng thể phải phù hợp. Một lần nhận dạng thối, mốc ở vùng hợp lệ từ 0,75 vẫn được xem là cảnh báo mạnh. Dấu hiệu yếu được lưu riêng, chưa dùng để loại trái. Nút trong phần cảnh báo tua tới khung có điểm nghi vấn cao nhất của từng lớp.
- Bấm một ID trong bảng để tua đến khung qua vạch hoặc khung có độ tin cậy cao nhất. “Đã nối ID” cho biết cùng ID xuất hiện ở hai đầu vòng. Giao diện dùng khung bắt đầu từ 1. JSON dùng chỉ số từ 0 ở `tracking.tracks[].observations[].frame` và `crossing_frame`. Khi chưa đủ điều kiện, `tracking.confirmed_locules` và `confirmed_defects` là null. ID ở trạng thái preview chỉ để đối chiếu.
- Hệ thống dùng thời gian trình chiếu tương đối, khi không có mốc thì dùng chỉ số khung chia FPS. Góc danh định bằng thời gian nhân 100°/giây. Cho phép sai số 0,55 khung để làm tròn số khung, ví dụ 86 khung ở 24 FPS. Nếu góc bị sai do mâm trượt, trục lệch, camera rung hoặc tốc độ thay đổi, cần đối chiếu bằng video thực và thiết bị đo độc lập. Chưa tích hợp encoder.
- Tham số nằm trong `tracking` của config.yaml. Hướng tự động ước lượng theo chuyển động hộp hộc và đối chiếu ảnh khi thiếu tín hiệu. Biết chiều chuyển động trên ảnh thì đặt `locule.rotation_sign` là 1 khi vỏ trôi sang phải, -1 khi trôi sang trái. Bài toán gán một-một dùng SciPy. Giới hạn nối qua đoạn mất hộp 24°, ghép lại theo vị trí trên vỏ trong 11°. Đây là ngưỡng thử nghiệm. Không sử dụng ngưỡng gom cụm ảnh rời cho bộ đếm video.
- Đường dẫn tệp qua `run`, `run_with_media`, CLI và web sử dụng bộ đếm này. Bộ ảnh rời và API mức thấp `run_on_views` nhận các góc đã chọn trước, không có dòng thời gian đầy đủ để theo dõi liên tục. Ảnh đơn vẫn dùng hạng theo mặt nhìn thấy.

## 2. Đọc kết quả

### Ảnh đơn

Chọn ảnh và bấm chạy, không cần xác nhận quay đủ vòng. Hệ thống ghi hạng sơ bộ của **mặt nhìn thấy** vào `preliminary_grade` và lời giải thích vào `preliminary_reasons`. Mô hình kích thước xác định vùng trái dùng để lọc hộc và tính tỷ lệ hộp lỗi trên vùng elip trong ảnh. Cỡ ảnh được hiển thị riêng vì thay đổi khoảng cách chụp có thể làm đổi cỡ.

| Kết quả theo góc chụp | Điều kiện mặc định sau khi kiểm tra dữ liệu |
|---|---|
| Hạng I | Từ 2 hộc nhìn thấy và vùng hộp lỗi không quá 3% |
| Hạng II | Chưa đạt I, có ít nhất 1 hộc nhìn thấy và vùng hộp lỗi không quá 5% |
| Không đạt ở góc này | Có thối hoặc mốc đạt ngưỡng cảnh báo mạnh, hoặc tỷ lệ đo được vượt 5% |
| Cần kiểm tra lại | Không thấy trái, ảnh nhiễu, nghi thối hoặc mốc chưa xác nhận, thiếu phép đo hoặc không thấy hộc để xếp hạng |

Cảnh báo mạnh được ưu tiên khi đã thấy trái và ảnh đủ rõ. Không xét hạng đặc biệt từ ảnh đơn. Đây là quy tắc thử nghiệm trong `fusion.single_image_grades` của config.yaml, chưa được kiểm chứng bằng nhãn chuyên gia. Hạng toàn trái `grade` vẫn là `CAN_KIEM_TRA_LAI`, tổng hộc và thể tích để trống. Dữ liệu cũ cần chạy lại để có kết quả sơ bộ.

### Đánh giá toàn trái

Với video chạy qua `run`, `run_with_media`, CLI hoặc web, đọc **một quyết định** từ `grade`. Mã `decision_rule` giải thích cách chọn. `review_alerts` lưu cảnh báo, không ghi đè quyết định. Video mới có `preliminary_grade=null` và `grade_ceiling=false`. Phiên cũ giữ nguyên dữ liệu gốc. Chạy lại video nếu cần xuất theo quy tắc mới.

| Điều kiện xét theo thứ tự | Quyết định hoặc cách tính |
|---|---|
| Không có trái, sai chu kỳ hoặc thiếu góc | `TACH_RIENG` |
| Xác nhận nấm mốc hoặc thối hỏng trên video hợp lệ | `LOAI` |
| Không có lượt hộc hợp lệ hoặc dữ liệu đo không nhất quán | `TACH_RIENG` |
| ID lỗi nhẹ đã xác nhận nhưng thiếu diện tích | `PARTIAL_AREA` xét các hạng có `allow_partial_area: true`, lần lượt I, II, rồi Loại. Phần diện tích đã đo vẫn có thể hạ hạng. Nếu không đo được phần nào thì xét số hộc và nhãn lỗi, giữ trống tỷ lệ toàn trái. |
| Đủ số liệu | `STANDARD` lần lượt xét Đặc biệt, I, II, rồi Loại. |

Bốn mã phân hạng là `HANG_DAC_BIET`, `HANG_I`, `HANG_II`, `LOAI`. `TACH_RIENG` là lệnh xử lý đầu vào không đủ điều kiện, tách biệt với loại vì chất lượng. Quy tắc dự phòng là lựa chọn vận hành nội bộ, có thể cho hạng cao hơn thực tế nếu vết chưa đo chiếm tỷ lệ lớn. Chưa kết nối bộ điều khiển vật lý. Xem [kết quả thử nghiệm](reports/decision_v3/Ket_qua.md).

- Khi không xác định được trái, trạng thái là `no_fruit_detected`. Không diễn giải dữ liệu bị thiếu thành 0% lỗi.
- Ba điều kiện kiểm tra góc mặc định gồm ít nhất 3 mốc có trái, tối thiểu 75% số mốc có trái và 75% số mốc phân biệt, khoảng trống góc tối đa 125°. Mức khác biệt tối thiểu là 5 đơn vị xám trung bình trên vùng giữa trái sau chuẩn hóa. Nếu có vùng ảnh chuẩn hóa lặp y hệt hoặc nghi nhiễu trắng, hệ thống tách riêng video. Kiểm tra nhiễu áp dụng cho vùng từ 48 × 48 pixel, độ lệch chuẩn xám từ 15 và độ lớn tương quan ngang, dọc giữa các pixel kề nhau đều dưới 0,10. Các ngưỡng này là giả định thử nghiệm. Ánh sáng, rung lắc, thay đổi tỷ lệ hoặc tốc độ quay có thể làm sai kết quả.
- Khi đã đủ góc, nếu cùng vết thối hoặc mốc được xác nhận ở hai góc có điểm từ 0,50 mỗi góc, cách nhau tối thiểu 8° theo ước lượng hoặc có một lần phát hiện từ 0,75, hệ thống trả `LOAI`. Dấu hiệu chưa đủ căn cứ được lưu riêng trong cảnh báo.
- Khi đo đủ, hệ thống dùng tổng hộc và tỷ lệ vùng lỗi ước tính. Duyệt lần lượt Đặc biệt, I, II theo tối thiểu 4, 3, 2 hộc và tối đa 1%, 3%, 5%. Hạng đặc biệt không cho phép rệp sáp. Nếu đủ thông tin nhưng không đạt các ngưỡng thì trả `LOAI`.
- Hạng trên là **quy tắc ngoại quan nội bộ**. Trên video, `box_union_pct` là diện tích hợp các hộp đạt ngưỡng trên dải đo, chỉ để đối chiếu. `supported_pct` dùng phần nằm trong vùng nhất quán theo góc và chiều cao, thêm điều kiện mảng sáng ít bão hòa cho rệp sáp. Khi thiếu bằng chứng ảnh của ID đã xác nhận, `total_defect_pct` để trống. Không có ID đạt ngưỡng chỉ có nghĩa là chưa ghi nhận vết đủ căn cứ. Chưa có số đo diện tích vỏ hỏng thực, độ đầy của hộc hay xác nhận hạng theo TCVN. Cỡ S/M/L/XL là đầu ra riêng, phụ thuộc thể tích ước tính hoặc tỷ lệ hộp trái trên ảnh. Chỉ so sánh cỡ theo ảnh khi giữ nguyên điều kiện chụp.

### Thử các cấu hình video

`python3 compare_inference.py video1.mp4 video2.mp4` thử bốn cỡ ảnh của Model 2 và 3, bật/tắt cắt vùng trái ở cùng 18 mốc và thống kê số hộp theo từng lớp ở 7 ngưỡng. Trong `config.yaml`, mục `video_inference` điều khiển chế độ cắt từng nhánh và ngưỡng sau suy luận. Muốn thử ngưỡng thấp hơn `models.*.conf` cần hạ cả ngưỡng đầu vào của nhánh đó. Khi không có hộp trái thật để cắt, hệ thống dùng nguyên ảnh. Xem [kết quả đối chiếu trên ba clip](reports/fusion_v2/Ket_qua.md).

## 3. Chạy không cần giao diện

```sh
python3 pipeline.py tests/fixtures/images/000_hinh-dang.jpg --output-vis anh.jpg --output-json anh.json
python3 pipeline.py samples/durian-4.mp4 --views 18 --output-video annotated.mp4 --output-vis strip.jpg --output-json result.json
python3 pipeline.py thu_muc_anh --output-json ket_qua.json
```

Thay tên video hoặc thư mục bằng dữ liệu thực. Cấu hình mặc định đã bật `fusion.full_turn_confirmed`. Khi cần thử dữ liệu chưa rõ chu kỳ có thể truyền `full_turn_confirmed=False` qua Python. Các tùy chọn dòng lệnh phục vụ kiểm thử kỹ thuật và không hiện trên giao diện.

- Video dùng 3–36 mốc, mặc định 18. Hệ thống chọn khung nét nhất trong cửa sổ ±1 bằng phương sai Laplacian, giữ chỉ số tăng và không trùng. Hai chế độ phân tích và xuất video dùng chung các mốc. Bộ ảnh dùng toàn bộ ảnh theo thứ tự tên có xét phần số.
- Mặc định cả ba mô hình chạy ở mọi khung. Tùy chọn `--video-stride auto` hoặc số từ 1 đến 36 chỉ giảm số khung chạy mô hình hộc ngoài các mốc. Khung bị bỏ qua ghi M2=N/A. Không dùng lại hộp cũ. Mô hình trái và lỗi luôn chạy trên mọi khung. Video dài có thể xử lý chậm.
- Trong JSON, `coverage` ghi điều kiện đủ góc, `sample_indices` lưu mốc đã chọn. `defects.evidence` lưu số khung, nhãn, tọa độ và độ tin cậy. Chỉ số trong JSON bắt đầu từ 0, giao diện bắt đầu từ 1. `video_codec` ghi codec đọc lại sau xuất MP4, ưu tiên H.264 và có thể dùng mp4v nếu máy thiếu bộ mã hóa.
- Trong `latency_ms`, `inference_ms` là tổng thời gian gọi ba mô hình, `decision_ms` tính từ lúc bắt đầu xử lý đến khi có quyết định, `render_video_ms` ghi thời gian tạo và kiểm tra video nếu có, `total_ms` tính cả xuất kết quả hình ảnh. Các khoảng thời gian có thể bao hàm nhau.

## 4. Trọng số, kiểm thử và báo cáo

Đường dẫn tương đối trong `models.*.weights` tính từ thư mục chứa YAML. Chương trình kiểm tra SHA-256, tác vụ detect và thứ tự nhãn. Nếu tệp thiếu hoặc sai, chương trình dừng. `python3 download_weights.py --install-missing` chỉ khôi phục tệp gốc bị thiếu có mã băm phù hợp. Không tự ghi đè tệp đã có.

```sh
python3 pipeline.py --self-test
python3 -m unittest discover -s tests -v
python3 tests/rotation_fixture.py reports/tracking_360/mo_phong
python3 -m pip install -r requirements-report.txt
python3 generate_report_docx.py
```

Lệnh tự kiểm tra chạy ba mô hình trên ảnh nhiễu. Các hộp trái và hộc ở lần chạy này là nhận nhầm, được giữ lại để chẩn đoán. Bộ kiểm thử dùng ảnh mẫu, ảnh CAD, video thử nghiệm và hộp mô phỏng. Để chỉ xuất ảnh minh chứng và JSON, chạy `python3 build_report_figures.py`. Công cụ Word dùng mẫu DOCX có sẵn trong thư mục này, chạy kiểm thử rồi lưu bản mới cùng tests.log và samples.json trong thư mục riêng dưới `reports/`. Các bảng mô tả kiến trúc và ngưỡng trong mẫu dành cho bộ trọng số và cấu hình mặc định đi kèm. Nếu đổi mô hình hoặc luật, cần đối chiếu lại nội dung mẫu.

Chưa có bộ video thật quay đủ vòng kèm nhãn độc lập từng trái để đánh giá độ chính xác hoặc năng suất dây chuyền. Các ảnh trong tests/fixtures/images là những mẫu độc lập, không phải các góc quay của cùng trái.
