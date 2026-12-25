"""Sinh ảnh minh chứng từ mô hình thật. Mỗi lần chạy có thư mục riêng."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp

from pipeline import Durian360Pipeline

ROOT = Path(__file__).resolve().parent
FIXTURES = ROOT / "tests" / "fixtures"
TEMPLATE = ROOT / "Bao_cao_Tich_hop_He_thong_3_Mo_hinh_AI_Sau_rieng_360.docx"


def build_report_figures(output_root=None):
    root = Path(output_root or ROOT / "reports")
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(prefix=datetime.now().strftime("%Y%m%d_%H%M%S_"), dir=root))
    pipeline = Durian360Pipeline()
    sources = sorted((FIXTURES / "images").glob("*")) + [FIXTURES / "cad.jpg"]
    records = []
    for path in sources:
        output = folder / path.stem
        result = pipeline.run_with_media(path, output_dir=output)
        record = result.report.to_dict()
        record["input_path"] = str(path.relative_to(ROOT))
        (output / "report.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        records.append(record)
    (folder / "samples.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return folder


if __name__ == "__main__":
    print(build_report_figures())
