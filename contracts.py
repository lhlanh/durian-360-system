"""Hợp đồng dữ liệu (Data Contracts) chuẩn hóa Input/Output giữa 3 mô hình và bộ điều phối."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class RawBox:
    """Một bounding box thô từ detector YOLO (task='detect')."""
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    cls_id: int
    label: str
    track_id: Optional[str] = None
    display_box: Optional[tuple] = None
    track_status: Optional[str] = None

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height


@dataclass
class FruitROI:
    """Vùng trái sầu riêng (Anchor ROI) trên 1 khung hình do Model 1 (YOLOv8s) cung cấp."""
    x1: float
    y1: float
    x2: float
    y2: float
    padded_x1: float
    padded_y1: float
    padded_x2: float
    padded_y2: float
    conf: float
    source: str  # "detected" | "interpolated" | "full_frame_fallback"

    @property
    def x_center(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def y_center(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    @property
    def radius_px(self) -> float:
        return max(0.5 * (self.x2 - self.x1), 1.0)

    @property
    def width_px(self) -> float:
        return max(self.x2 - self.x1, 1.0)

    @property
    def height_px(self) -> float:
        return max(self.y2 - self.y1, 1.0)

    def contains(self, cx: float, cy: float) -> bool:
        return self.padded_x1 <= cx <= self.padded_x2 and self.padded_y1 <= cy <= self.padded_y2


@dataclass
class FrameView:
    """Một khung hình đã được trích xuất và gắn góc quay 360°."""
    view_idx: int
    source_frame_idx: int
    angle_deg: float
    image: np.ndarray  # BGR (H, W, 3)
    sharpness: float
    fruit_roi: Optional[FruitROI] = None


@dataclass
class SizeReport:
    valid_views: int
    total_views: int
    height_px: float
    d_max_px: float
    d_min_px: float
    calibrated: bool
    mm_per_px: Optional[float]
    height_mm: Optional[float]
    d_max_mm: Optional[float]
    d_min_mm: Optional[float]
    volume_cm3: Optional[float]
    size_tier: str
    mean_confidence: float


@dataclass
class LoculeCluster:
    cluster_id: int
    angle_deg: float
    observations: int
    mean_confidence: float


@dataclass
class LoculeReport:
    mode: str  # "360_angular_clustering" | "single_image_visible"
    locule_count: Optional[int]
    visible_max_in_single_view: int
    rotation_sign_used: int
    clusters: List[LoculeCluster]
    mean_confidence: float


@dataclass
class DefectInstance:
    instance_id: int
    label: str
    angle_deg: float
    v_norm: float
    views_seen: int
    max_confidence: float
    measured: bool = False
    confirmed: bool = True


@dataclass
class DefectClassSummary:
    label: str
    unique_instances: int
    views_seen: int
    area_pct: Optional[float]
    max_confidence: float


@dataclass
class DefectReport:
    total_defect_pct: Optional[float]
    has_severe_defect: bool
    severe_labels_triggered: List[str]
    by_class: List[DefectClassSummary]
    instances: List[DefectInstance]
    evidence: List[Dict[str, Any]] = field(default_factory=list)
    unmeasured_labels: List[str] = field(default_factory=list)
    box_union_pct: Optional[float] = None
    supported_pct: Optional[float] = None
    area_method: str = "boxes"


@dataclass
class FinalDurianReport:
    input_path: str
    input_mode: str  # "video_360" | "image_folder_360" | "single_image"
    status: str      # "ok" | "no_fruit_detected" | "low_confidence"
    grade: str
    size_tier: str
    reasons: List[str]
    warnings: List[str]
    device: str
    latency_ms: Dict[str, float]
    size: Optional[SizeReport]
    locules: Optional[LoculeReport]
    defects: Optional[DefectReport]

    tracking: Optional[Dict[str, Any]] = None
    coverage: Dict[str, Any] = field(default_factory=dict)
    sample_indices: List[int] = field(default_factory=list)
    video_codec: Optional[str] = None
    frame_count: int = 0
    preliminary_grade: Optional[str] = None
    review_alerts: List[str] = field(default_factory=list)
    grade_ceiling: bool = False  # Tương thích báo cáo cũ. Video mới luôn có quyết định duy nhất.
    preliminary_reasons: List[str] = field(default_factory=list)

    decision_rule: Optional[str] = None

    @property
    def display_grade(self) -> str:
        return (self.preliminary_grade or self.grade) if self.input_mode == "single_image" else self.grade

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
