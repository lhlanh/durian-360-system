"""Lớp cha dùng chung cho cả 3 mô hình YOLO (nạp 1 lần, kiểm tra nhãn, warm-up, chạy batch)."""
from __future__ import annotations

import threading
from pathlib import Path
from typing import List, Sequence

import numpy as np
import torch
from ultralytics import YOLO

from contracts import FrameView, RawBox


def resolve_device(requested: str = "auto") -> str:
    """Tự động chọn thiết bị suy luận tốt nhất: CUDA -> Apple Silicon MPS -> CPU."""
    if requested and requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda:0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class BaseYOLOAdapter:
    """Bọc 1 checkpoint Ultralytics YOLO (task='detect') theo chuẩn Adapter Pattern."""

    def __init__(
        self,
        name: str,
        weights_path: Path,
        expected_labels: Sequence[str],
        imgsz: int = 640,
        conf: float = 0.25,
        device: str = "auto",
    ) -> None:
        self.name = name
        self.weights_path = Path(weights_path)
        self.expected_labels = list(expected_labels)
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.device = resolve_device(device)
        self._lock = threading.Lock()

        if not self.weights_path.is_file():
            raise FileNotFoundError(f"[{self.name}] Không tìm thấy file trọng số: {self.weights_path}")

        self.model = YOLO(str(self.weights_path))
        if self.model.task != "detect":
            raise ValueError(
                f"[{self.name}] File {self.weights_path.name} có task='{self.model.task}', "
                f"kỳ vọng task='detect'."
            )

        actual_labels = [self.model.names[i] for i in range(len(self.model.names))]
        if actual_labels != self.expected_labels:
            raise ValueError(
                f"[{self.name}] Nhãn trong {self.weights_path.name} là {actual_labels}, "
                f"không khớp với kỳ vọng {self.expected_labels} (có thể bị tráo file .pt!)."
            )

    def warmup(self) -> None:
        """Chạy 1 khung ảnh rỗng lúc khởi động để cấp phát bộ nhớ GPU/MPS trước."""
        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        with self._lock:
            self.model.predict(
                [dummy],
                imgsz=self.imgsz,
                conf=self.conf,
                device=self.device,
                verbose=False,
            )

    def predict_views(self, views: Sequence[FrameView], batch_size: int = 8) -> List[List[RawBox]]:
        """Chạy suy luận theo mini-batch trên danh sách các FrameView."""
        if not views:
            return []

        images = [v.image for v in views]
        all_boxes: List[List[RawBox]] = []

        with self._lock:
            for start in range(0, len(images), max(1, int(batch_size))):
                chunk = images[start : start + batch_size]
                results = self.model.predict(
                    chunk,
                    imgsz=self.imgsz,
                    conf=self.conf,
                    device=self.device,
                    verbose=False,
                )
                for res in results:
                    frame_boxes: List[RawBox] = []
                    if res.boxes is not None and len(res.boxes) > 0:
                        xyxy = res.boxes.xyxy.detach().cpu().numpy()
                        confs = res.boxes.conf.detach().cpu().numpy()
                        clss = res.boxes.cls.detach().cpu().numpy()
                        for coords, score, cls_idx in zip(xyxy, confs, clss):
                            cid = int(cls_idx)
                            frame_boxes.append(
                                RawBox(
                                    x1=float(coords[0]),
                                    y1=float(coords[1]),
                                    x2=float(coords[2]),
                                    y2=float(coords[3]),
                                    conf=float(score),
                                    cls_id=cid,
                                    label=self.expected_labels[cid],
                                )
                            )
                    all_boxes.append(frame_boxes)

        return all_boxes
