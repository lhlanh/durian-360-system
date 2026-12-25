"""Tạo phiên bản riêng từ mẫu Word đi kèm. Không lưu ngược vào mẫu hoặc tài liệu ở thư mục cha."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from docx import Document
from docx.shared import Cm
from docx.oxml.ns import qn

from build_report_figures import ROOT, TEMPLATE, build_report_figures


def build_report_docx(output_root=None):
    folder = build_report_figures(output_root)
    samples = json.loads((folder / "samples.json").read_text(encoding="utf-8"))
    records = {Path(row["input_path"]).name: row for row in samples}
    images = [r for r in samples if Path(r["input_path"]).parent.name == "images"]
    visible = [r for r in images if r["size"]]
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    with (folder / "tests.log").open("w",encoding="utf-8") as stream:
        result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    if not result.wasSuccessful() or result.skipped or result.testsRun < 31:
        raise RuntimeError(f"Bộ kiểm thử chưa đạt đầy đủ. Kiểm tra {folder / 'tests.log'}")
    doc = Document(TEMPLATE)
    ps = doc.paragraphs
    if len(ps) != 89 or len(doc.tables) != 8 or not ps[67].text.startswith("Hình 4."):
        raise ValueError("Mẫu Word đã đổi bố cục. Giữ nguyên mẫu và kiểm tra lại vị trí các mục.")

    def write(i, text):
        par = ps[i]
        par.runs[0].text = text
        for r in par.runs[1:]:
            r.clear()

    def picture(i, names, height):
        par = ps[i]
        for link in par._p.xpath(".//a:blip"):
            doc.part.drop_rel(link.get(qn("r:embed")))
        for r in par.runs:
            r.clear()
        for j, name in enumerate(names):
            if j:
                par.add_run("   ")
            par.add_run().add_picture(str(folder / Path(name).stem / "annotated.jpg"),height=Cm(height))

    doc.tables[0].cell(0,0).paragraphs[0].runs[-1].text = (
        "Nhóm tích hợp ba mô hình YOLO huấn luyện trên ảnh tĩnh để ước lượng kích thước, "
        "đếm hộc và phát hiện lỗi trên vỏ. Hệ thống tách hạng sơ bộ theo góc chụp "
        "khỏi hạng toàn trái. Nhóm chưa có video quay trọn vòng "
        "kèm nhãn đối chứng để đo độ chính xác trên từng trái.")
    ps[8].runs[-1].text = ("Nhóm chọn các mốc rõ nét để tổng hợp hộc và diện tích vùng lỗi. "
                           "Mô hình phát hiện trái và mô hình phát hiện lỗi chạy trên mọi khung "
                           "để giữ cảnh báo xuất hiện giữa các mốc.")
    doc.tables[5].cell(2,1).paragraphs[0].runs[0].text = "Kiểm tra SHA-256 và chỉ khôi phục trọng số gốc còn thiếu khi có yêu cầu."
    doc.tables[5].cell(4,1).paragraphs[0].runs[0].text = "Đọc ảnh, sắp thứ tự bộ ảnh và chọn mốc chung cho hai chế độ video."
    write(26, "Nhóm giả định một trái quay đều 360° trong 3,6 giây với tốc độ 100°/giây. "
          "Đây là thông số thiết kế, chưa có cơ cấu thực để đo độ trượt và độ ổn định.")
    write(28, "Với thời gian t tính từ đầu clip, góc danh định là θ = 100°/s × t. Khi thiếu mốc thời gian, "
          "nhóm dùng chỉ số khung chia tốc độ khung hình. Clip lệch chu kỳ chỉ được xem thử.")
    write(29, "Hai chế độ phân tích và xuất video đều chọn khung nét nhất trong cửa sổ ±1 khung "
          "theo phương sai Laplacian. Các mốc không trùng nhau. Nhóm kiểm tra khuyết tật ở mọi khung hình.")
    write(36, "Khi chỉ có một góc hoặc chưa xác nhận đủ vòng, nhóm không tính thể tích. "
          "Cỡ tương đối được xác định theo tỷ lệ diện tích hộp trên ảnh.")
    write(37, "3.4. Theo dõi ID và đếm hộc qua hai vạch")
    write(38, "Nhóm đặt u = (cₓ − x₀)/R, với cₓ là hoành độ tâm hộc, x₀ là hoành độ tâm trái "
          "và R là nửa bề rộng hộp trái. Dấu s biểu diễn chiều chuyển động ngang của vỏ. "
          "Vị trí trên vỏ được ước tính theo (2).")
    write(40, "Nhóm ghép hộp theo góc trên vỏ và chuyển động Lucas–Kanade. Bộ lọc Kalman ổn định hộp hiển thị. Mỗi ID hộc cần ít nhất ba "
          "quan sát và đi qua hai vạch x₀ ± 0,06R đúng chiều. Nhóm đối chiếu ID ở đầu và cuối "
          "vòng để tránh đếm lại cùng hộc. Ngưỡng ghép lại đang thử nghiệm là 11°.")
    write(44, "Nhóm gom các vết cùng loại theo góc và cao độ chuẩn hóa. Các hộp rời nhau trong "
          "cùng ảnh được giữ riêng. Phát hiện ở rìa và giữa các mốc vẫn được lưu để xét cảnh báo, "
          "kể cả khi không đo được tỷ lệ diện tích.")
    ps[49].runs[-1].text = ("Hệ thống kiểm tra số góc hợp lệ, độ khác biệt giữa các vùng trái, "
                           "khoảng trống góc và thời lượng video. Mỗi video mặc định ghi một vòng quay.")
    ps[50].runs[-1].text = ("Khi đủ dữ liệu, hệ thống loại nếu cùng một vết thối hoặc mốc "
                           "được xác nhận ở ít nhất hai góc nhất quán có điểm từ 0,50 mỗi góc hoặc một lần từ 0,75. "
                           "Dấu hiệu chưa xác nhận được chuyển sang kiểm tra lại.")
    ps[51].runs[-1].text = ("Sau khi qua hai bước trên, hệ thống duyệt các điều kiện ở Bảng 3 "
                           "từ hạng đặc biệt xuống hạng II. Kết quả chỉ là đánh giá ngoại quan sơ bộ.")
    write(52, "Nhóm yêu cầu ít nhất 3 mốc có trái, tối thiểu 75% số mốc có trái và 75% số mốc khác nhau. "
          "Khoảng trống góc tối đa là 125°. Vùng ảnh lặp y hệt hoặc có dấu hiệu nhiễu trắng cần được kiểm tra lại. Các ngưỡng này chưa được kiểm chứng trên video thực.")
    write(54, "Hình 3. Trình tự xét hạng với đầu vào đã qua kiểm tra độ bao phủ và đủ bằng chứng.")
    doc.tables[5].cell(7,0).paragraphs[0].runs[0].text = "rotation_tracker.py và fusion.py"
    doc.tables[5].cell(7,1).paragraphs[0].runs[0].text = "Theo dõi ID, đếm qua vạch, đối chiếu hai đầu vòng và xét hạng."
    write(65, "Hệ thống dùng màu xanh lá cho hộp trái, xanh ngọc cho hộc và đỏ cho lỗi. "
          "Ảnh đơn có thể nhận hạng sơ bộ dựa trên vùng trái, số hộc và tỷ lệ vùng hộp lỗi nhìn thấy.")
    first = '000_hinh-dang.jpg'
    picture(66, [first], 7.2)
    label = {"HANG_I": "Hạng I", "HANG_II": "Hạng II", "LOAI": "Không đạt"}
    observed = label.get(records[first]["preliminary_grade"], "Cần kiểm tra lại")
    write(67, f"Hình 4. Kết quả sơ bộ theo góc chụp của mẫu {first} – {observed}.")
    graded = sum(r["preliminary_grade"] is not None for r in images)
    write(70, f"Trong {len(images)} ảnh tĩnh, nhóm ghi nhận {len(visible)} ảnh có hộp trái "
          f"và {graded} ảnh có kết quả xếp hạng theo góc chụp. Hạng này chỉ áp dụng cho phần "
          "nhìn thấy trên ảnh. Nhóm lưu chi tiết trong samples.json.")
    write(71, "Các ảnh chưa có số đo và nhãn đối chứng. Nhóm chưa thể xác định độ chính xác "
          "phân hạng từ những kết quả trên.")
    picture(72, ["000_sau-rieng-sau-ri-com-vang-hat-lep-1.png", "000_pngtree-durian-mon-thong-is-king-of-fruits-durian-png-image_1794849.jpg"], 5.6)
    write(73, "Hình 5. Hai ảnh đầu ra minh họa phạm vi xử lý một trái trong một lần phân tích.")
    write(75, f"Nhóm đã chạy {result.testsRun} phép kiểm thử, tất cả đều đạt. Bảng 6 trình bày "
          "bảy kịch bản ban đầu. Nhật ký tests.log ghi đầy đủ các phép thử, kể cả các trường "
          "hợp dùng hộp mô phỏng để kiểm tra quy tắc hợp nhất.")
    write(79, "Nhóm ghi riêng thời gian đến khi có quyết định và thời gian kết xuất. "
          "Thời gian của các phép kiểm thử chức năng không đại diện cho chu kỳ xử lý một trái trên dây chuyền.")
    ps[85].runs[-1].text = ("Nhóm sẽ kiểm chứng các ngưỡng phát hiện góc lặp và thiếu góc "
                           "trên các video có vị trí quay được đo độc lập.")
    write(88, "[2] Nhóm thực hiện đồ án. Mã nguồn durian_360_system, cấu hình, ba bộ trọng số, "
          "ảnh trong tests/fixtures và kết quả trong samples.json, tests.log.")
    out = folder / "Bao_cao_AI_360.docx"
    with out.open("xb") as stream:
        doc.save(stream)
    return out


if __name__ == "__main__":
    print(build_report_docx())
