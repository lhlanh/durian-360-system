"""Model 1 Adapter: YOLOv8s ('durian') -> Tách Anchor ROI trái & ước lượng kích thước 360°."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from contracts import FrameView, FruitROI, RawBox, SizeReport
from .base_yolo import BaseYOLOAdapter


class SizeModelAdapter(BaseYOLOAdapter):
    """Phát hiện toàn trái sầu riêng ở từng góc, cung cấp FruitROI chung và tổng hợp kích thước."""

    def __init__(
        self,
        weights_path,
        model_cfg: Dict[str, Any],
        size_cfg: Dict[str, Any],
        device: str = "auto",
    ) -> None:
        super().__init__(
            name="SizeModel_YOLOv8s",
            weights_path=weights_path,
            expected_labels=model_cfg["expected_labels"],
            imgsz=model_cfg.get("imgsz", 640),
            conf=model_cfg.get("conf", 0.35),
            device=device,
        )
        self.size_cfg = size_cfg

    @staticmethod
    def _make_roi(
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        img_w: int,
        img_h: int,
        conf: float,
        pad_ratio: float,
        source: str,
    ) -> FruitROI:
        bw = max(x2 - x1, 1.0)
        bh = max(y2 - y1, 1.0)
        pad_x = bw * pad_ratio
        pad_y = bh * pad_ratio
        return FruitROI(
            x1=max(0.0, float(x1)),
            y1=max(0.0, float(y1)),
            x2=min(float(img_w), float(x2)),
            y2=min(float(img_h), float(y2)),
            padded_x1=max(0.0, float(x1 - pad_x)),
            padded_y1=max(0.0, float(y1 - pad_y)),
            padded_x2=min(float(img_w), float(x2 + pad_x)),
            padded_y2=min(float(img_h), float(y2 + pad_y)),
            conf=float(conf),
            source=source,
        )

    def _pick_primary_box(self, boxes: Sequence[RawBox], img_w: int, img_h: int) -> Optional[RawBox]:
        min_ratio = float(self.size_cfg.get("min_box_area_ratio", 0.01))
        frame_area = max(float(img_w * img_h), 1.0)
        candidates = [b for b in boxes if (b.area / frame_area) >= min_ratio]
        if not candidates:
            return None
        return max(candidates, key=lambda b: b.conf * math.sqrt(b.area / frame_area))

    def _classify_tier(
        self,
        volume_cm3: Optional[float],
        median_area_ratio: float,
    ) -> str:
        if volume_cm3 is not None:
            tiers = self.size_cfg.get("volume_tiers_cm3", {"XL": 4500.0, "L": 3200.0, "M": 2000.0})
            val = volume_cm3
        else:
            tiers = self.size_cfg.get("pixel_area_ratio_tiers", {"XL": 0.55, "L": 0.40, "M": 0.25})
            val = median_area_ratio

        for tier_name in ("XL", "L", "M"):
            if val >= float(tiers.get(tier_name, float("inf"))):
                return tier_name
        return "S"

    def aggregate(
        self,
        views: Sequence[FrameView],
        raw_boxes_per_view: Sequence[Sequence[RawBox]],
        mm_per_px: Optional[float] = None,
        allow_closeup: bool = False,
    ) -> Tuple[Optional[SizeReport], List[str]]:
        """Gán FruitROI cho từng FrameView và tổng hợp kích thước 360°."""
        warnings: List[str] = []
        pad_ratio = float(self.size_cfg.get("roi_pad_ratio", 0.06))
        fallback_full = bool(allow_closeup or self.size_cfg.get("fallback_full_frame_roi", False))
        scale = mm_per_px if mm_per_px is not None else self.size_cfg.get("mm_per_px")
        if scale is not None:
            scale = float(scale)
            if not math.isfinite(scale) or scale <= 0:
                raise ValueError(f"Hệ số mm_per_px phải dương hữu hạn, nhận được: {scale}")

        detected_coords: List[Tuple[float, float, float, float]] = []
        detected_confs: List[float] = []
        detected_area_ratios: List[float] = []

        for view, boxes in zip(views, raw_boxes_per_view):
            h_img, w_img = view.image.shape[:2]
            best = self._pick_primary_box(boxes, w_img, h_img)
            if best is not None:
                view.fruit_roi = self._make_roi(
                    best.x1, best.y1, best.x2, best.y2, w_img, h_img, best.conf, pad_ratio, "detected"
                )
                detected_coords.append((view.fruit_roi.x1, view.fruit_roi.y1, view.fruit_roi.x2, view.fruit_roi.y2))
                detected_confs.append(best.conf)
                detected_area_ratios.append(
                    (view.fruit_roi.width_px * view.fruit_roi.height_px) / max(float(w_img * h_img), 1.0)
                )
            else:
                view.fruit_roi = None

        n_detected = len(detected_coords)
        n_total = len(views)

        if n_detected == 0:
            if fallback_full:
                warnings.append(
                    "Không phát hiện khung trái 'durian', đang dùng toàn khung hình làm ROI (chế độ cận cảnh)."
                )
                for view in views:
                    h_img, w_img = view.image.shape[:2]
                    view.fruit_roi = self._make_roi(
                        0.0, 0.0, float(w_img), float(h_img), w_img, h_img, 0.0, 0.0, "full_frame_fallback"
                    )
            else:
                warnings.append("Model kích thước (YOLOv8s) không phát hiện thấy trái 'durian' trên khung nào.")
            return None, warnings

        # Nội suy ROI trung vị cho các khung bị trượt nhẹ (vì mâm xoay & camera cố định)
        if n_detected < n_total:
            arr = np.array(detected_coords, dtype=np.float64)
            med_x1, med_y1, med_x2, med_y2 = np.median(arr, axis=0).tolist()
            for view in views:
                if view.fruit_roi is None:
                    h_img, w_img = view.image.shape[:2]
                    view.fruit_roi = self._make_roi(
                        med_x1, med_y1, med_x2, med_y2, w_img, h_img, 0.0, pad_ratio, "interpolated"
                    )
            warnings.append(
                f"Phát hiện trái ở {n_detected}/{n_total} góc; đã tự động nội suy ROI trung vị cho các góc còn lại."
            )

        heights_px = [y2 - y1 for (_, y1, _, y2) in detected_coords]
        widths_px = [x2 - x1 for (x1, _, x2, _) in detected_coords]

        height_px = float(np.median(heights_px))
        if len(widths_px) == 1:
            d_max_px = float(widths_px[0])
            d_min_px = float(widths_px[0])
        else:
            d_max_px = float(np.percentile(widths_px, 95))
            d_min_px = float(np.percentile(widths_px, 5))

        height_mm = d_max_mm = d_min_mm = volume_cm3 = None
        if scale is not None:
            height_mm = round(height_px * scale, 2)
            d_max_mm = round(d_max_px * scale, 2)
            d_min_mm = round(d_min_px * scale, 2)
            if n_detected > 1:
                volume_cm3 = round((math.pi / 6.0) * height_mm * d_max_mm * d_min_mm / 1000.0, 1)
            else:
                warnings.append("Một góc chỉ đo bề rộng và chiều cao. Cỡ tính theo tỷ lệ ảnh.")
        else:
            warnings.append(
                "Chưa cung cấp hệ số hiệu chuẩn mm_per_px: kích thước đang xuất theo pixel & nhóm cỡ tương đối."
            )

        size_tier = self._classify_tier(volume_cm3, float(np.median(detected_area_ratios)))

        report = SizeReport(
            valid_views=n_detected,
            total_views=n_total,
            height_px=round(height_px, 2),
            d_max_px=round(d_max_px, 2),
            d_min_px=round(d_min_px, 2),
            calibrated=scale is not None,
            mm_per_px=scale,
            height_mm=height_mm,
            d_max_mm=d_max_mm,
            d_min_mm=d_min_mm,
            volume_cm3=volume_cm3,
            size_tier=size_tier,
            mean_confidence=round(float(np.mean(detected_confs)), 3),
        )
        return report, warnings

    def run(
        self,
        views: Sequence[FrameView],
        batch_size: int = 8,
        mm_per_px: Optional[float] = None,
        allow_closeup: bool = False,
    ) -> Tuple[Optional[SizeReport], List[List[RawBox]], List[str]]:
        raw = self.predict_views(views, batch_size=batch_size)
        report, warnings = self.aggregate(views, raw, mm_per_px=mm_per_px, allow_closeup=allow_closeup)
        return report, raw, warnings
