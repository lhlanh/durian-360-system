"""Model 3 Adapter: YOLO26n (4 lớp khuyết tật) -> Lọc ROI + Dải trung tâm 360° + Gom cụm vết lỗi."""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np

from contracts import (
    DefectClassSummary,
    DefectInstance,
    DefectReport,
    FrameView,
    RawBox,
)
from rotation_tracker import defect_instances
from defect_area import surface_extent, support_mask
from .base_yolo import BaseYOLOAdapter
from .locule_adapter import circular_distance_deg, circular_mean_deg


class DefectModelAdapter(BaseYOLOAdapter):
    """Nhận dạng khuyết điểm bề mặt và khử trùng lặp qua 360° (dải trung tâm + gom theo góc và cao độ)."""

    def __init__(
        self,
        weights_path,
        model_cfg: Dict[str, Any],
        defect_cfg: Dict[str, Any],
        device: str = "auto",
    ) -> None:
        super().__init__(
            name="DefectModel_YOLO26n",
            weights_path=weights_path,
            expected_labels=model_cfg["expected_labels"],
            imgsz=model_cfg.get("imgsz", 640),
            conf=model_cfg.get("conf", 0.25),
            device=device,
        )
        self.defect_cfg = defect_cfg

    @staticmethod
    def _strip_bounds_for_view(view: FrameView, num_views: int, is_single_image: bool) -> Tuple[int, int, int, int]:
        roi = view.fruit_roi
        h_img, w_img = view.image.shape[:2]
        assert roi is not None
        half_strip_sin = 1.0 if (is_single_image or num_views <= 1) else math.sin(math.pi / float(num_views))
        sx1 = int(round(max(0.0, roi.x_center - roi.radius_px * half_strip_sin)))
        sx2 = int(round(min(float(w_img), roi.x_center + roi.radius_px * half_strip_sin)))
        sy1 = int(round(max(0.0, roi.y1)))
        sy2 = int(round(min(float(h_img), roi.y2)))
        if sx2 <= sx1:
            sx2 = min(w_img, sx1 + 1)
        if sy2 <= sy1:
            sy2 = min(h_img, sy1 + 1)
        return sx1, sy1, sx2, sy2

    @staticmethod
    def _elliptical_peel_mask(view: FrameView, sx1: int, sy1: int, sx2: int, sy2: int) -> np.ndarray:
        """Tạo mask elip nội tiếp ROI trong dải trung tâm [sy1:sy2, sx1:sx2] để ước lượng đúng diện tích vỏ."""
        roi = view.fruit_roi
        assert roi is not None
        ys = np.arange(sy1, sy2, dtype=np.float32)[:, None]
        xs = np.arange(sx1, sx2, dtype=np.float32)[None, :]
        rx = max(roi.radius_px, 1.0)
        ry = max(roi.height_px * 0.5, 1.0)
        norm = ((xs - roi.x_center) / rx) ** 2 + ((ys - roi.y_center) / ry) ** 2
        return norm <= 1.0

    def _cluster_instances(
        self,
        views: Sequence[FrameView],
        filtered_per_view: Sequence[Sequence[RawBox]],
        rotation_sign: int,
        is_single_image: bool,
        measured_boxes,
    ) -> List[DefectInstance]:
        merge_deg = float(self.defect_cfg.get("instance_merge_deg", 25.0))
        merge_v = float(self.defect_cfg.get("instance_merge_v", 0.18))

        # Mỗi cụm tạm: dict(label, angles, vs, view_indices, max_conf)
        clusters: List[Dict[str, Any]] = []

        for view, boxes in zip(views, filtered_per_view):
            roi = view.fruit_roi
            if roi is None:
                continue
            for box in boxes:
                u = (box.cx - roi.x_center) / roi.radius_px
                offset_deg = math.degrees(math.asin(max(-1.0, min(1.0, u))))
                phi = 0.0 if is_single_image else (view.angle_deg - rotation_sign * offset_deg) % 360.0
                v_norm = float(np.clip((box.cy - roi.y1) / roi.height_px, 0.0, 1.0))

                best_cluster = None
                best_dist = float("inf")
                for c in clusters:
                    if c["label"] != box.label:
                        continue
                    # Same-frame candidates must overlap, even if projected heights match.
                    previous = c["boxes"].get(view.source_frame_idx)
                    if previous is not None:
                        ix = max(0, min(box.x2,previous.x2) - max(box.x1,previous.x1))
                        iy = max(0, min(box.y2,previous.y2) - max(box.y1,previous.y1))
                        overlap = ix * iy / max(1, box.area + previous.area - ix * iy)
                        if overlap < 0.5:
                            continue
                    mean_phi = circular_mean_deg(c["angles"])
                    mean_v = float(np.mean(c["vs"]))
                    d_phi = circular_distance_deg(phi, mean_phi)
                    d_v = abs(v_norm - mean_v)
                    if d_phi <= merge_deg and d_v <= merge_v:
                        dist = (d_phi / max(merge_deg, 1.0)) + (d_v / max(merge_v, 1e-3))
                        if dist < best_dist:
                            best_dist = dist
                            best_cluster = c

                measured = (view.source_frame_idx, id(box)) in measured_boxes
                if best_cluster is not None:
                    best_cluster["measured"] |= measured
                    best_cluster["angles"].append(phi)
                    best_cluster["vs"].append(v_norm)
                    best_cluster["boxes"][view.source_frame_idx] = box
                    best_cluster["view_indices"].add(view.source_frame_idx)
                    best_cluster["angles_seen"].append((view.angle_deg,box.conf))
                    best_cluster["max_conf"] = max(best_cluster["max_conf"], box.conf)
                else:
                    clusters.append(
                        {
                            "label": box.label,
                            "angles": [phi],
                            "measured": measured,
                            "vs": [v_norm],
                            "view_indices": {view.source_frame_idx},
                            "boxes": {view.source_frame_idx: box},
                            "angles_seen": [(view.angle_deg,box.conf)],
                            "max_conf": box.conf,
                        }
                    )

        instances: List[DefectInstance] = []
        for idx, c in enumerate(clusters, start=1):
            # Nearby frames from the same camera angle are not independent confirmations.
            supporting_angles = []
            for a, confidence in sorted(c["angles_seen"]):
                if (not is_single_image and c["label"] in self.defect_cfg["severe_classes"]
                        and confidence < self.defect_cfg["min_conf_repeated_severe"]):
                    continue
                if all(circular_distance_deg(a, b) >= self.defect_cfg.get("min_angle_sep_deg", 8)
                       for b in supporting_angles):
                    supporting_angles.append(a)
            instances.append(
                DefectInstance(
                    instance_id=idx,
                    measured=c["measured"],
                    label=c["label"],
                    angle_deg=circular_mean_deg(c["angles"]),
                    v_norm=round(float(np.mean(c["vs"])), 3),
                    views_seen=min(len(supporting_angles), len(c["view_indices"])),
                    max_confidence=float(c["max_conf"]),
                )
            )
        return instances

    def aggregate(
        self,
        views: Sequence[FrameView],
        raw_boxes_per_view: Sequence[Sequence[RawBox]],
        rotation_sign: int = 1,
        is_single_image: bool = False,
        extra_observations=(),
        tracking=None,
    ) -> Tuple[DefectReport, List[List[RawBox]]]:
        """
        1) Lọc khuyết tật trong FruitROI.
        2) Tích hợp diện tích % bằng mặt nạ pixel hợp (union mask) trên các dải trung tâm không chồng lấn.
        3) Gom cụm vết lỗi vật lý trên hệ tọa độ trụ (phi, v_norm).
        """
        filtered_per_view: List[List[RawBox]] = []
        for view, boxes in zip(views, raw_boxes_per_view):
            if view.fruit_roi is None:
                filtered_per_view.append([])
            else:
                filtered_per_view.append([b for b in boxes if view.fruit_roi.contains(b.cx, b.cy)])

        n_views = len(views)
        measured_boxes = set()
        total_peel_px = 0
        total_union_defect_px = 0
        total_box_px = 0
        confirmed = {}
        if tracking:
            for t in tracking["tracks"]:
                if t["status"] == "confirmed" and t["id"].startswith("D"):
                    t["surface_extent"] = surface_extent(t,self.defect_cfg)
                    t["supported_pixels"] = 0
                    confirmed[t["id"]] = t
        class_defect_px: Dict[str, int] = defaultdict(int)
        class_views_seen: Dict[str, Set[int]] = defaultdict(set)
        class_max_conf: Dict[str, float] = defaultdict(float)

        for view, boxes in zip(views, filtered_per_view):
            if view.fruit_roi is None:
                continue
            sx1, sy1, sx2, sy2 = self._strip_bounds_for_view(view, n_views, is_single_image)
            strip_h, strip_w = sy2 - sy1, sx2 - sx1
            if strip_h <= 0 or strip_w <= 0:
                continue

            peel_mask = self._elliptical_peel_mask(view, sx1, sy1, sx2, sy2)
            total_peel_px += int(peel_mask.sum())

            union_mask = np.zeros((strip_h, strip_w), dtype=bool)
            box_mask = np.zeros_like(union_mask)
            per_cls_masks: Dict[str, np.ndarray] = {}

            for box in boxes:
                class_max_conf[box.label] = max(class_max_conf[box.label], box.conf)

                if tracking and box.track_status != "confirmed":
                    continue
                bx1 = int(round(max(box.x1, sx1))) - sx1
                bx2 = int(round(min(box.x2, sx2))) - sx1
                by1 = int(round(max(box.y1, sy1))) - sy1
                by2 = int(round(min(box.y2, sy2))) - sy1
                if bx2 <= bx1 or by2 <= by1:
                    continue

                sub = np.s_[by1:by2,bx1:bx2]
                box_mask[sub] = True
                matched = peel_mask[sub].copy()
                if tracking:
                    t = confirmed[box.track_id]
                    bounds = (bx1+sx1,by1+sy1,bx2+sx1,by2+sy1)
                    matched &= support_mask(view,t,tracking,bounds,self.defect_cfg)
                    t["supported_pixels"] += int(matched.sum())
                if matched.any():
                    measured_boxes.add((view.source_frame_idx,id(box)))
                if box.label not in per_cls_masks:
                    per_cls_masks[box.label] = np.zeros_like(union_mask)
                per_cls_masks[box.label][sub] |= matched
                union_mask[sub] |= matched

            total_box_px += int((box_mask & peel_mask).sum())
            total_union_defect_px += int((union_mask & peel_mask).sum())
            for cls_name, cmask in per_cls_masks.items():
                class_defect_px[cls_name] += int((cmask & peel_mask).sum())

        denom = max(total_peel_px, 1)
        total_defect_pct = round(100.0 * total_union_defect_px / denom, 2)

        # The central strips estimate area only. All genuine inference frames supply alerts.
        observations = sorted(list(zip(views, filtered_per_view)) + list(extra_observations),
                              key=lambda pair: pair[0].source_frame_idx)
        evidence = []
        for view, boxes in observations:
            for box in boxes:
                class_views_seen[box.label].add(view.source_frame_idx)
                class_max_conf[box.label] = max(class_max_conf[box.label], box.conf)
                evidence.append(dict(frame=view.source_frame_idx, label=box.label, track_id=box.track_id,
                                     confidence=round(box.conf, 4), angle_deg=view.angle_deg,
                                     box=[round(n, 2) for n in (box.x1, box.y1, box.x2, box.y2)]))
        instances = defect_instances(tracking, observations, measured_boxes) if tracking is not None else self._cluster_instances(
            [v for v, _ in observations], [b for _, b in observations],
            rotation_sign=rotation_sign, is_single_image=is_single_image, measured_boxes=measured_boxes
        )
        instances_by_cls: Dict[str, int] = defaultdict(int)
        for inst in instances:
            if inst.confirmed:
                instances_by_cls[inst.label] += 1

        all_seen_labels = sorted(set(class_views_seen.keys()) | set(instances_by_cls.keys()))
        by_class: List[DefectClassSummary] = []
        for label in all_seen_labels:
            by_class.append(
                DefectClassSummary(
                    label=label,
                    unique_instances=instances_by_cls.get(label, 0),
                    views_seen=len(class_views_seen.get(label, set())),
                    area_pct=round(100.0 * class_defect_px.get(label, 0) / denom, 2),
                    max_confidence=round(float(class_max_conf.get(label, 0.0)), 3),
                )
            )

        severe_classes = set(self.defect_cfg.get("severe_classes", ["thoi hong", "nam moc"]))
        min_views_severe = int(self.defect_cfg.get("min_views_for_severe", 2))
        min_conf_single = float(self.defect_cfg.get("min_conf_single_view_severe", 0.75))

        triggered: Set[str] = set()
        for inst in instances:
            if inst.label not in severe_classes:
                continue
            if (not is_single_image and inst.confirmed and inst.views_seen >= min_views_severe) or (
                inst.max_confidence >= min_conf_single and
                (not tracking or not tracking["eligible"] or inst.confirmed)
            ):
                triggered.add(inst.label)

        report = DefectReport(
            total_defect_pct=total_defect_pct if total_peel_px else None,
            box_union_pct=round(100*total_box_px/denom,2) if total_peel_px else None,
            supported_pct=total_defect_pct if total_peel_px else None,
            area_method="angular_consensus_hsv" if tracking else "boxes",
            evidence=evidence,
            unmeasured_labels=sorted({inst.label for inst in instances if not inst.measured and inst.confirmed}),
            has_severe_defect=bool(triggered),
            severe_labels_triggered=sorted(triggered),
            by_class=by_class,
            instances=instances,
        )
        return report, filtered_per_view

    def run(
        self,
        views: Sequence[FrameView],
        batch_size: int = 8,
        rotation_sign: int = 1,
        is_single_image: bool = False,
    ) -> Tuple[DefectReport, List[List[RawBox]]]:
        raw = self.predict_views(views, batch_size=batch_size)
        return self.aggregate(views, raw, rotation_sign=rotation_sign, is_single_image=is_single_image)
