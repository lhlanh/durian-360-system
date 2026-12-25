"""Model 2 Adapter: YOLO11n ('hoc-sr') -> Lọc ROI + Chiếu góc trụ 360° + Gom cụm tròn."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np

from contracts import FrameView, LoculeCluster, LoculeReport, RawBox
from .base_yolo import BaseYOLOAdapter


def circular_mean_deg(angles_deg: Sequence[float]) -> float:
    """Tính góc trung bình trên đường tròn [0°, 360°) không bị lỗi qua biên 0°/360°."""
    rads = np.radians(angles_deg)
    mean_rad = math.atan2(float(np.mean(np.sin(rads))), float(np.mean(np.cos(rads))))
    return round(math.degrees(mean_rad) % 360.0, 1)


def circular_distance_deg(a: float, b: float) -> float:
    diff = abs((a - b) % 360.0)
    return min(diff, 360.0 - diff)


def cluster_circular_bounded(
    observations: Sequence[Tuple[float, float]],
    merge_deg: float = 28.0,
    max_span_deg: float = 45.0,
) -> List[List[Tuple[float, float]]]:
    """
    Gom cụm góc tròn có giới hạn bề rộng cụm (chống nối chuỗi chaining).
    Mỗi phần tử trong observations là (angle_deg, confidence).
    """
    if not observations:
        return []

    sorted_obs = sorted(((a % 360.0, c) for a, c in observations), key=lambda x: x[0])
    clusters: List[List[Tuple[float, float]]] = [[sorted_obs[0]]]

    for angle, conf in sorted_obs[1:]:
        cur = clusters[-1]
        gap = angle - cur[-1][0]
        span = angle - cur[0][0]
        if gap <= merge_deg and span <= max_span_deg:
            cur.append((angle, conf))
        else:
            clusters.append([(angle, conf)])

    # Kiểm tra nối biên 360° -> 0° giữa cụm cuối và cụm đầu
    if len(clusters) > 1:
        first_start = clusters[0][0][0]
        first_end = clusters[0][-1][0]
        last_start = clusters[-1][0][0]
        last_end = clusters[-1][-1][0]
        wrap_gap = (first_start + 360.0) - last_end
        wrap_span = (first_end + 360.0) - last_start
        if wrap_gap <= merge_deg and wrap_span <= max_span_deg:
            clusters[0] = clusters[-1] + clusters[0]
            clusters.pop()

    return clusters


class LoculeModelAdapter(BaseYOLOAdapter):
    """Phát hiện từng hộc ('hoc-sr') trên ảnh tĩnh và tổng hợp số hộc 360° không đếm lặp."""

    def __init__(
        self,
        weights_path,
        model_cfg: Dict[str, Any],
        locule_cfg: Dict[str, Any],
        device: str = "auto",
    ) -> None:
        super().__init__(
            name="LoculeModel_YOLO11n",
            weights_path=weights_path,
            expected_labels=model_cfg["expected_labels"],
            imgsz=model_cfg.get("imgsz", 640),
            conf=model_cfg.get("conf", 0.25),
            device=device,
        )
        self.locule_cfg = locule_cfg

    @staticmethod
    def _estimate_rotation_sign_optical(views: Sequence[FrameView]) -> int:
        """
        Đo chiều trôi ngang của bề mặt vỏ sầu riêng giữa các frame liên tiếp bằng phaseCorrelate.
        Trả về +1 (vỏ trôi sang phải khi angle_deg tăng), -1 (trôi sang trái), hoặc 0 (không đủ tín hiệu).
        """
        crops: List[np.ndarray] = []
        for v in views:
            if v.fruit_roi is None:
                continue
            roi = v.fruit_roi
            # Lấy vùng 50% lõi giữa trái (ít nền nhất)
            cx, cy = roi.x_center, roi.y_center
            hw, hh = max(roi.width_px * 0.25, 8.0), max(roi.height_px * 0.25, 8.0)
            h_img, w_img = v.image.shape[:2]
            x1, x2 = int(max(0, cx - hw)), int(min(w_img, cx + hw))
            y1, y2 = int(max(0, cy - hh)), int(min(h_img, cy + hh))
            if x2 - x1 < 16 or y2 - y1 < 16:
                continue
            patch = cv2.cvtColor(v.image[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
            patch = cv2.resize(patch, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
            crops.append(patch)

        if len(crops) < 2:
            return 0

        dxs: List[float] = []
        window = cv2.createHanningWindow((128, 128), cv2.CV_32F)
        for prev_img, curr_img in zip(crops[:-1], crops[1:]):
            (dx, _), response = cv2.phaseCorrelate(prev_img, curr_img, window)
            if response > 0.1 and abs(dx) > 0.5:
                dxs.append(float(dx))

        if not dxs:
            return 0
        med_dx = float(np.median(dxs))
        if abs(med_dx) <= 0.5:
            return 0
        # Nếu bề mặt dịch sang phải (dx > 0) khi theta tăng -> cx tăng theo theta -> sign = +1
        return 1 if med_dx > 0 else -1

    def _project_observations(
        self,
        views: Sequence[FrameView],
        filtered_per_view: Sequence[Sequence[RawBox]],
        rotation_sign: int,
    ) -> List[Tuple[float, float]]:
        center_band = float(self.locule_cfg.get("center_band", 0.55))
        obs: List[Tuple[float, float]] = []
        for view, boxes in zip(views, filtered_per_view):
            roi = view.fruit_roi
            if roi is None:
                continue
            for box in boxes:
                u = (box.cx - roi.x_center) / roi.radius_px
                if abs(u) <= center_band:
                    offset_deg = math.degrees(math.asin(max(-1.0, min(1.0, u))))
                    phi = (view.angle_deg - rotation_sign * offset_deg) % 360.0
                    obs.append((phi, box.conf))
        return obs

    def _resolve_rotation_sign(
        self,
        views: Sequence[FrameView],
        filtered_per_view: Sequence[Sequence[RawBox]],
    ) -> int:
        cfg_sign = self.locule_cfg.get("rotation_sign", "auto")
        if cfg_sign in (1, -1, "+1", "-1", "cw", "ccw"):
            if cfg_sign in (-1, "-1", "ccw"):
                return -1
            return 1

        opt_sign = self._estimate_rotation_sign_optical(views)
        if opt_sign != 0:
            return opt_sign

        # Fallback: thử cả +1 và -1, chọn dấu làm các góc chiếu gom chặt hơn (phương sai nội cụm nhỏ hơn)
        merge_deg = float(self.locule_cfg.get("merge_deg", 28.0))
        max_span = float(self.locule_cfg.get("max_cluster_span_deg", 45.0))
        scores: Dict[int, float] = {}
        for cand in (1, -1):
            obs = self._project_observations(views, filtered_per_view, cand)
            clusters = cluster_circular_bounded(obs, merge_deg=merge_deg, max_span_deg=max_span)
            multi = [c for c in clusters if len(c) >= 2]
            if not multi:
                scores[cand] = float("inf")
            else:
                spreads = []
                for c in multi:
                    mean_a = circular_mean_deg([a for a, _ in c])
                    spreads.append(float(np.mean([circular_distance_deg(a, mean_a) for a, _ in c])))
                scores[cand] = float(np.mean(spreads))
        return -1 if scores[-1] < scores[1] else 1

    def aggregate(
        self,
        views: Sequence[FrameView],
        raw_boxes_per_view: Sequence[Sequence[RawBox]],
        is_single_image: bool = False,
    ) -> Tuple[LoculeReport, List[List[RawBox]]]:
        """Lọc hộc nằm trong FruitROI và gom cụm 360° (hoặc đếm hiển thị nếu là 1 ảnh tĩnh)."""
        filtered_per_view: List[List[RawBox]] = []
        for view, boxes in zip(views, raw_boxes_per_view):
            if view.fruit_roi is None:
                filtered_per_view.append([])
            else:
                filtered_per_view.append([b for b in boxes if view.fruit_roi.contains(b.cx, b.cy)])

        visible_max = max((len(b) for b in filtered_per_view), default=0)

        if is_single_image:
            all_confs = [b.conf for boxes in filtered_per_view for b in boxes]
            report = LoculeReport(
                mode="single_image_visible",
                locule_count=None,
                visible_max_in_single_view=visible_max,
                rotation_sign_used=0,
                clusters=[],
                mean_confidence=round(float(np.mean(all_confs)), 3) if all_confs else 0.0,
            )
            return report, filtered_per_view

        rotation_sign = self._resolve_rotation_sign(views, filtered_per_view)
        obs = self._project_observations(views, filtered_per_view, rotation_sign)

        merge_deg = float(self.locule_cfg.get("merge_deg", 28.0))
        max_span = float(self.locule_cfg.get("max_cluster_span_deg", 45.0))
        raw_clusters = cluster_circular_bounded(obs, merge_deg=merge_deg, max_span_deg=max_span)

        min_obs_cfg = int(self.locule_cfg.get("min_observations", 1))
        max_cluster_obs = max((len(c) for c in raw_clusters), default=0)
        effective_min_obs = min_obs_cfg if (len(views) >= 12 and max_cluster_obs >= min_obs_cfg) else 1

        clusters: List[LoculeCluster] = []
        all_used_confs: List[float] = []
        for idx, group in enumerate((c for c in raw_clusters if len(c) >= effective_min_obs), start=1):
            angles = [a for a, _ in group]
            confs = [c for _, c in group]
            all_used_confs.extend(confs)
            clusters.append(
                LoculeCluster(
                    cluster_id=idx,
                    angle_deg=circular_mean_deg(angles),
                    observations=len(group),
                    mean_confidence=round(float(np.mean(confs)), 3),
                )
            )

        report = LoculeReport(
            mode="360_angular_clustering",
            locule_count=len(clusters),
            visible_max_in_single_view=visible_max,
            rotation_sign_used=rotation_sign,
            clusters=clusters,
            mean_confidence=round(float(np.mean(all_used_confs)), 3) if all_used_confs else 0.0,
        )
        return report, filtered_per_view

    def run(
        self,
        views: Sequence[FrameView],
        batch_size: int = 8,
        is_single_image: bool = False,
    ) -> Tuple[LoculeReport, List[List[RawBox]]]:
        raw = self.predict_views(views, batch_size=batch_size)
        return self.aggregate(views, raw, is_single_image=is_single_image)
