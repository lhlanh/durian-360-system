"""Bộ kiểm thử tích hợp cho hệ thống 3 mô hình AI phân loại sầu riêng 360°."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from contracts import FrameView, FruitROI, RawBox  # noqa: E402
from download_weights import ensure_weights  # noqa: E402
from fusion import fuse_results  # noqa: E402
from pipeline import Durian360Pipeline  # noqa: E402


def _make_synthetic_views(num_views: int = 18) -> list[FrameView]:
    views = []
    roi = FruitROI(
        x1=120.0,
        y1=60.0,
        x2=520.0,
        y2=420.0,
        padded_x1=96.0,
        padded_y1=38.4,
        padded_x2=544.0,
        padded_y2=441.6,
        conf=0.98,
        source="detected",
    )
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    for i in range(num_views):
        views.append(
            FrameView(
                view_idx=i,
                source_frame_idx=i * 2,
                angle_deg=round(360.0 * i / num_views, 2),
                image=blank,
                sharpness=100.0,
                fruit_roi=roi,
            )
        )
    return views


class TestDurian360Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        ensure_weights(PKG_ROOT / "weights")
        cls.pipeline = Durian360Pipeline(config_path=PKG_ROOT / "config.yaml", warmup=True)

    def test_01_weights_and_model_metadata(self) -> None:
        self.assertEqual(self.pipeline.size_adapter.model.task, "detect")
        self.assertEqual(self.pipeline.locule_adapter.model.task, "detect")
        self.assertEqual(self.pipeline.defect_adapter.model.task, "detect")

        self.assertEqual(self.pipeline.size_adapter.expected_labels, ["durian"])
        self.assertEqual(self.pipeline.locule_adapter.expected_labels, ["hoc-sr"])
        self.assertEqual(
            self.pipeline.defect_adapter.expected_labels,
            ["gay gai", "nam moc", "rep sap", "thoi hong"],
        )

    def test_02_locule_360_wraparound_clustering(self) -> None:
        """5 hộc vật lý (kể cả hộc nằm tại biên 2° / 358°) qua 18 góc quay phải gom đúng về 5 cụm."""
        views = _make_synthetic_views(num_views=18)
        true_lobes_deg = [2.0, 74.0, 146.0, 218.0, 290.0]
        rotation_sign = 1  # phi = theta - sign * asin(u) => u = sin(sign * (theta - phi))

        raw_per_view: list[list[RawBox]] = []
        for v in views:
            roi = v.fruit_roi
            assert roi is not None
            boxes: list[RawBox] = []
            for phi in true_lobes_deg:
                diff = ((v.angle_deg - phi + 180.0) % 360.0) - 180.0
                if abs(diff) <= 32.0:  # nằm trong center_band=0.55 (sin 33.4° ≈ 0.55)
                    u = math.sin(math.radians(rotation_sign * diff))
                    cx = roi.x_center + u * roi.radius_px
                    boxes.append(RawBox(cx - 25, 160, cx + 25, 320, 0.90, 0, "hoc-sr"))
            # Thêm 1 box nhiễu nằm ngoài ROI trái -> phải bị loại bỏ
            boxes.append(RawBox(5.0, 5.0, 45.0, 45.0, 0.85, 0, "hoc-sr"))
            raw_per_view.append(boxes)

        locule_rep, filtered = self.pipeline.locule_adapter.aggregate(
            views, raw_per_view, is_single_image=False
        )
        self.assertEqual(locule_rep.mode, "360_angular_clustering")
        self.assertEqual(locule_rep.locule_count, 5)
        self.assertEqual(len(locule_rep.clusters), 5)
        # Xác nhận box nhiễu ngoài ROI đã bị lọc sạch
        for view_boxes in filtered:
            for b in view_boxes:
                self.assertGreater(b.cx, 90.0)

    def test_03_defect_central_strip_no_double_counting(self) -> None:
        """1 vết 'nam moc' xuất hiện ở 3 frame liên tiếp phải gộp thành 1 thực thể; box chồng nhau không cộng đúp."""
        views = _make_synthetic_views(num_views=18)
        raw_per_view: list[list[RawBox]] = [[] for _ in views]

        # 1 vết 'nam moc' thật tại góc phi=100°, cao độ giữa trái (y=240), thấy ở view góc 80°, 100°, 120°
        phi_defect = 100.0
        for idx in (4, 5, 6):  # angle_deg = 80, 100, 120
            v = views[idx]
            roi = v.fruit_roi
            assert roi is not None
            diff = v.angle_deg - phi_defect
            u = math.sin(math.radians(diff))
            cx = roi.x_center + u * roi.radius_px
            raw_per_view[idx].append(RawBox(cx - 20, 220, cx + 20, 260, 0.82, 1, "nam moc"))

        # 2 box 'gay gai' chồng hoàn toàn lên nhau tại cùng 1 vị trí ở view 0°
        raw_per_view[0].append(RawBox(300, 200, 340, 240, 0.70, 0, "gay gai"))
        raw_per_view[0].append(RawBox(300, 200, 340, 240, 0.65, 0, "gay gai"))

        defect_rep, _ = self.pipeline.defect_adapter.aggregate(
            views, raw_per_view, rotation_sign=1, is_single_image=False
        )
        self.assertGreater(defect_rep.total_defect_pct, 0.0)
        self.assertLessEqual(defect_rep.total_defect_pct, 100.0)
        self.assertTrue(defect_rep.has_severe_defect)
        self.assertIn("nam moc", defect_rep.severe_labels_triggered)

        by_cls = {c.label: c for c in defect_rep.by_class}
        self.assertEqual(by_cls["nam moc"].unique_instances, 1)
        self.assertEqual(by_cls["nam moc"].views_seen, 3)
        self.assertEqual(by_cls["gay gai"].unique_instances, 1)

        # Kiểm tra tầng fusion: có lỗi nặng 'nam moc' -> phải xếp LOAI
        size_rep, _ = self.pipeline.size_adapter.aggregate(
            views,
            [[RawBox(120, 60, 520, 420, 0.95, 0, "durian")] for _ in views],
            mm_per_px=0.5,
        )
        locule_rep, _ = self.pipeline.locule_adapter.aggregate(
            views, [[] for _ in views], is_single_image=False
        )
        status, grade, _ = fuse_results(
            self.pipeline.cfg["fusion"], "video_360", size_rep, locule_rep, defect_rep,
            coverage={"eligible": True},  # Giả định đầu vào đã qua bước kiểm tra đủ vòng.
        )
        self.assertEqual(status, "ok")
        self.assertEqual(grade, "LOAI")

    def test_04_roi_gating_blocks_background_noise(self) -> None:
        """Ảnh CAD băng tải (không có sầu riêng) phải bị chặn false positive nhờ Anchor ROI từ Model 1."""
        cad_img = PKG_ROOT / "tests" / "fixtures" / "cad.jpg"
        self.assertTrue(cad_img.is_file(), "Thiếu ảnh kiểm thử CAD đi kèm")
        report = self.pipeline.run(cad_img)
        self.assertEqual(report.input_mode, "single_image")
        self.assertEqual(report.status, "no_fruit_detected")
        self.assertEqual(report.grade, "CAN_KIEM_TRA_LAI")
        self.assertIsNotNone(report.locules)
        self.assertEqual(report.locules.visible_max_in_single_view, 0)

    def test_05_end_to_end_video_cli_and_vis(self) -> None:
        """Tạo video 36 khung hình tạm, chạy CLI pipeline.py và kiểm tra JSON + ảnh Debug Strip."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            video_path = tmp / "synthetic_360.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(video_path), fourcc, 12.0, (640, 480))
            if not writer.isOpened():
                video_path = tmp / "synthetic_360.avi"
                writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 12.0, (640, 480))
            self.assertTrue(writer.isOpened(), "Không mở được cv2.VideoWriter để tạo video test.")

            for i in range(36):
                frame = np.full((480, 640, 3), 30, dtype=np.uint8)
                cv2.ellipse(frame, (320, 240), (140, 170), 0, 0, 360, (40, 120, 60), -1)
                cv2.putText(frame, f"f={i}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
                writer.write(frame)
            writer.release()

            out_json = tmp / "report.json"
            out_vis = tmp / "debug_strip.jpg"
            cmd = [
                sys.executable,
                str(PKG_ROOT / "pipeline.py"),
                str(video_path),
                "--views",
                "12",
                "--output-json",
                str(out_json),
                "--output-vis",
                str(out_vis),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"CLI lỗi:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}")
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_vis.is_file())
            self.assertGreater(out_vis.stat().st_size, 1000)

            data = json.loads(out_json.read_text(encoding="utf-8"))
            for key in ("input_mode", "status", "grade", "device", "latency_ms", "locules", "defects"):
                self.assertIn(key, data)
            self.assertEqual(data["input_mode"], "video_360")

    def test_06_annotated_video_rendering_3_colors(self) -> None:
        """Xuất video H.264 vẽ đồng thời 3 màu bounding box của cả 3 model và xác minh đọc lại đủ 24 khung."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            video_path = tmp / "input_24.mp4"
            writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"avc1"), 12.0, (641, 479))
            if not writer.isOpened():
                writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (640, 480))
            self.assertTrue(writer.isOpened())

            # Cố ý dùng kích thước chẵn/lẻ kiểm tra bước ép kích thước chẵn của H.264
            w_in, h_in = (641, 479) if writer.getBackendName() else (640, 480)
            for i in range(24):
                frame = np.full((h_in, w_in, 3), 35, dtype=np.uint8)
                cv2.ellipse(frame, (w_in // 2, h_in // 2), (130, 160), 0, 0, 360, (50, 130, 60), -1)
                writer.write(frame)
            writer.release()

            out_dir = tmp / "out"
            res = self.pipeline.run_with_media(input_path=video_path, output_dir=out_dir, num_views=8)
            self.assertEqual(res.media_type, "video")
            self.assertIsNotNone(res.annotated_media_path)
            self.assertTrue(res.annotated_media_path.is_file())
            self.assertGreater(res.annotated_media_path.stat().st_size, 2000)
            self.assertIsNotNone(res.debug_strip_path)
            self.assertTrue(res.debug_strip_path.is_file())

            cap = cv2.VideoCapture(str(res.annotated_media_path))
            self.assertTrue(cap.isOpened())
            out_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            out_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            frame_cnt = 0
            while cap.grab():
                frame_cnt += 1
            cap.release()
            self.assertEqual(out_w % 2, 0)
            self.assertEqual(out_h % 2, 0)
            self.assertEqual(frame_cnt, 24)

    def test_07_web_server_upload_analyze_and_range_stream(self) -> None:
        """Kiểm thử máy chủ Web UI: /api/health, /api/upload, /api/analyze và HTTP 206 Range cho video."""
        import threading
        import urllib.request
        from app import create_server

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            runs_dir = tmp / "runs"
            server = create_server(host="127.0.0.1", port=0, pipeline=self.pipeline, runs_dir=runs_dir)
            port = server.server_address[1]
            th = threading.Thread(target=server.serve_forever, daemon=True)
            th.start()

            try:
                base = f"http://127.0.0.1:{port}"
                # 1) /api/health
                with urllib.request.urlopen(f"{base}/api/health", timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    health = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(health["status"], "ok")

                # 2) Tạo video tạm 12 khung và upload qua /api/upload
                vid_path = tmp / "clip_12.mp4"
                writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (320, 240))
                for i in range(12):
                    frame = np.full((240, 320, 3), 25 + i * 5, dtype=np.uint8)
                    writer.write(frame)
                writer.release()

                job_id = "test_job_001"
                up_req = urllib.request.Request(
                    f"{base}/api/upload?job_id={job_id}&filename=clip_12.mp4",
                    data=vid_path.read_bytes(),
                    headers={"Content-Type": "application/octet-stream"},
                    method="POST",
                )
                with urllib.request.urlopen(up_req, timeout=10) as resp:
                    self.assertEqual(resp.status, 200)
                    up_data = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(up_data["ok"])

                # 3) Gọi /api/analyze
                an_req = urllib.request.Request(
                    f"{base}/api/analyze",
                    data=json.dumps({"job_id": job_id, "views": 6, "video_stride": 2}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(an_req, timeout=30) as resp:
                    self.assertEqual(resp.status, 200)
                    an_data = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(an_data["ok"])
                    self.assertEqual(an_data["media_type"], "video")
                    self.assertTrue(an_data["media_url"].endswith(".mp4"))

                # 4) Kiểm tra HTTP 206 Partial Content (bắt buộc để Safari/Chrome phát <video>)
                range_req = urllib.request.Request(
                    f"{base}{an_data['media_url']}",
                    headers={"Range": "bytes=0-255"},
                    method="GET",
                )
                with urllib.request.urlopen(range_req, timeout=10) as resp:
                    self.assertEqual(resp.status, 206)
                    self.assertIn("bytes 0-255/", resp.headers.get("Content-Range", ""))
                    chunk = resp.read()
                    self.assertEqual(len(chunk), 256)
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
