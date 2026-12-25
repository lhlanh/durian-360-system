"""
BỘ ĐIỀU PHỐI TÍCH HỢP 3 MÔ HÌNH AI PHÂN LOẠI SẦU RIÊNG 360° (ORCHESTRATOR & CLI).

Luồng xử lý thuần AI:
  Video 360° (hoặc thư mục ảnh đa góc / 1 ảnh tĩnh)
    -> Trích xuất khung hình + nhận dạng đồng thời 3 model YOLO
    -> Model 1: YOLOv8s ('durian')   -> Kích thước 360° + Anchor ROI (Màu xanh lá)
    -> Model 2: YOLO11n ('hoc-sr')   -> Lọc ROI + Tracking ID + Đếm hộc qua vạch (Màu xanh dương/Cyan)
    -> Model 3: YOLO26n (4 lớp lỗi)  -> Lọc ROI + Dải trung tâm 360° + Theo dõi vết lỗi (Màu đỏ)
    -> Tầng hợp nhất quyết định (fusion.py) -> FinalDurianReport (JSON) + Video/Ảnh 3 màu + Debug Strip
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml

PKG_ROOT = Path(__file__).resolve().parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from adapters import DefectModelAdapter, LoculeModelAdapter, SizeModelAdapter  # noqa: E402
from contracts import FinalDurianReport, FrameView, FruitROI, RawBox  # noqa: E402
from download_weights import ensure_weights  # noqa: E402
from fusion import fuse_results, grade_single_image, grade_video
from inference_options import predict_regions
from coverage_check import assess_views
from motion import PeelMotion
from rotation_tracker import rotation_clock, filter_boxes, infer_direction, track_video
from video_sampler import validate_options, video_plan  # noqa: E402
from video_sampler import IMAGE_EXTS, VIDEO_EXTS, compute_sharpness, load_input_views  # noqa: E402
from visualizer import (  # noqa: E402
    annotate_frame_3models, inspect_export,
    open_browser_video_writer,
    save_annotated_image,
    save_debug_strip,
)


@dataclass
class MediaOutputs:
    """Kết quả đầy đủ khi chạy nhận dạng kèm xuất video/ảnh có vẽ bounding box 3 màu."""
    report: FinalDurianReport
    media_type: str  # "video" | "image"
    annotated_media_path: Optional[Path]
    debug_strip_path: Optional[Path]


class Durian360Pipeline:
    """Hệ thống tích hợp 3 mô hình YOLO ảnh tĩnh thành 1 pipeline nhận dạng 360° thống nhất."""

    def __init__(self, config_path: Path | str | None = None, warmup: bool = True) -> None:
        cfg_file = Path(config_path) if config_path is not None else (PKG_ROOT / "config.yaml")
        self.cfg: Dict[str, Any] = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))

        resolved_weights = ensure_weights(models=self.cfg["models"], config_dir=cfg_file.resolve().parent)
        self.weight_paths = {p.resolve() for p in resolved_weights.values()}
        if self.cfg["sampling"].get("anti_blur_window", 1) < 0:
            raise ValueError("Cửa sổ lọc nhòe phải không âm.")

        device = str(self.cfg.get("device", "auto"))
        self.batch_size = int(self.cfg.get("batch_size", 8))

        if self.batch_size < 1:
            raise ValueError("batch_size phải dương")
        m_cfg = self.cfg["models"]
        self.size_adapter = SizeModelAdapter(
            weights_path=resolved_weights["size"],
            model_cfg=m_cfg["size"],
            size_cfg=self.cfg["size"],
            device=device,
        )
        self.locule_adapter = LoculeModelAdapter(
            weights_path=resolved_weights["locule"],
            model_cfg=m_cfg["locule"],
            locule_cfg=self.cfg["locule"],
            device=device,
        )
        self.defect_adapter = DefectModelAdapter(
            weights_path=resolved_weights["defect"],
            model_cfg=m_cfg["defect"],
            defect_cfg=self.cfg["defect"],
            device=device,
        )
        opts = self.cfg.get("video_inference", {})
        thresholds = opts.get("thresholds", {})
        for adapter in (self.locule_adapter,self.defect_adapter):
            for label in adapter.expected_labels:
                value = thresholds.get(label,adapter.conf)
                if not adapter.conf <= value <= 1:
                    raise ValueError(f"Ngưỡng {label} phải nằm giữa ngưỡng model và 1.")
        self.device = self.size_adapter.device

        if warmup:
            self.size_adapter.warmup()
            self.locule_adapter.warmup()
            self.defect_adapter.warmup()

    def _validate_outputs(self, source, *targets):
        paths = [Path(p).resolve() for p in targets if p]
        if len(set(paths)) != len(paths):
            raise ValueError("Mỗi đầu ra cần một đường dẫn riêng.")
        if any(p in self.weight_paths or (source and p == Path(source).resolve()) for p in paths):
            raise ValueError("Đầu ra không được ghi lên tệp đầu vào hay trọng số.")

    def _run_on_views_detailed(
        self,
        views: Sequence[FrameView],
        input_path: str,
        input_mode: str,
        initial_warnings: Optional[List[str]] = None,
        mm_per_px: Optional[float] = None,
        allow_closeup: bool = False,
        vis_output: Path | str | None = None,
        full_turn_confirmed: Optional[bool] = None,
        extra_observations=(),
        video_data=None,
        precomputed_raw: Optional[Tuple[List[List[RawBox]], List[List[RawBox]], List[List[RawBox]]]] = None,
        precomputed_ms: Optional[Tuple[float, float, float]] = None,
    ) -> Tuple[FinalDurianReport, List[List[RawBox]], List[List[RawBox]]]:
        t_start = time.perf_counter()
        warnings = list(initial_warnings or [])
        if not views:
            raise ValueError("Không có khung hình hợp lệ.")
        is_single = input_mode == "single_image"
        confirmed = self.cfg["fusion"].get("full_turn_confirmed", False) if full_turn_confirmed is None else full_turn_confirmed
        if type(confirmed) is not bool:
            raise ValueError("Xác nhận vòng quay phải là true/false.")
        # Đo cùng một công đoạn predict_views cho cả ảnh và video.
        timings = list(precomputed_ms or (0., 0., 0.))
        if precomputed_raw is None:
            branches = []
            for i, adapter in enumerate((self.size_adapter, self.locule_adapter, self.defect_adapter)):
                start = time.perf_counter()
                branches.append(adapter.predict_views(views, batch_size=self.batch_size))
                timings[i] = (time.perf_counter() - start) * 1000
        else:
            branches = precomputed_raw
        if len(branches) != 3 or any(
            branch is None or len(branch) != len(views) or any(boxes is None for boxes in branch)
            for branch in branches
        ):
            raise ValueError("Thiếu kết quả suy luận trên các mốc.")
        t_size_ms, t_locule_ms, t_defect_ms = timings
        size_rep, size_warnings = self.size_adapter.aggregate(
            views, branches[0], mm_per_px=mm_per_px, allow_closeup=allow_closeup
        )
        warnings.extend(size_warnings)
        coverage = assess_views(views, self.cfg["fusion"], input_mode, confirmed)
        tracking = None
        if video_data is not None:
            clock, rois, loc_by_frame, defect_by_frame, flow = video_data
            coverage["reasons"].extend(clock["reasons"])
            coverage["eligible"] = not coverage["reasons"]
            for view in views:
                rois[view.source_frame_idx] = view.fruit_roi
            for mapping in (loc_by_frame, defect_by_frame):
                for i in mapping:
                    mapping[i] = filter_boxes(rois[i], mapping[i])
        if size_rep and not coverage["eligible"] and size_rep.volume_cm3 is not None:
            size_rep.volume_cm3 = None
            ratios = [v.fruit_roi.width_px * v.fruit_roi.height_px / (v.image.shape[0]*v.image.shape[1])
                      for v in views if v.fruit_roi and v.fruit_roi.source=="detected"]
            size_rep.size_tier = self.size_adapter._classify_tier(None, float(np.median(ratios)))
            warnings.append("Chưa đủ dữ liệu tính thể tích. Cỡ tương đối theo tỷ lệ ảnh.")

        if video_data is not None:
            filtered_locules = [loc_by_frame[v.source_frame_idx] for v in views]
            def fallback_sign():
                return self.locule_adapter._resolve_rotation_sign(views, filtered_locules)
            if self.cfg["locule"]["rotation_sign"] == "auto":
                rot_sign, source = infer_direction(loc_by_frame, rois, clock["angles"], fallback_sign)
            else:
                rot_sign, source = fallback_sign(), "config"
            locule_rep, tracking = track_video(
                clock, rois, loc_by_frame, defect_by_frame, rot_sign, source,
                self.cfg["tracking"], self.cfg["defect"], coverage["eligible"], flow=flow)
            keyset = {v.source_frame_idx for v in views}
            raw_d = [defect_by_frame[v.source_frame_idx] for v in views]
            extra_observations = [
                (FrameView(i, i, clock["angles"][i], np.empty((0,0,3), np.uint8), 0., rois[i]), boxes)
                for i, boxes in defect_by_frame.items() if boxes and i not in keyset
            ]
        else:
            locule_rep, filtered_locules = self.locule_adapter.aggregate(
                views, branches[1], is_single_image=is_single
            )
            rot_sign = locule_rep.rotation_sign_used or 1
            raw_d = branches[2]
        defect_rep, filtered_defects = self.defect_adapter.aggregate(
            views, raw_d, rotation_sign=rot_sign, is_single_image=is_single,
            extra_observations=extra_observations, tracking=tracking
        )

        if not coverage["eligible"]:
            locule_rep.locule_count = None
            locule_rep.clusters = []
            locule_rep.mode = "single_image_visible" if is_single else "partial_views"
            if not is_single or coverage["noisy_frames"]:
                defect_rep.total_defect_pct = None
        if not coverage["eligible"] and not is_single:
            defect_rep.supported_pct = None
            defect_rep.box_union_pct = None
        if tracking:
            tracking["inference"] = dict(self.cfg.get("video_inference", {}),
                imgsz={k:v["imgsz"] for k,v in self.cfg["models"].items()})
        if defect_rep.unmeasured_labels:
            if not tracking:
                warnings.append("Có hộp lỗi ngoài dải đo. Không thể suy ra diện tích đầy đủ.")
            defect_rep.total_defect_pct = None
        if not size_rep:
            defect_rep.total_defect_pct = None
        if defect_rep.total_defect_pct is None:
            for item in defect_rep.by_class:
                item.area_pct = None
        # 4) Tầng hợp nhất quyết định (Decision-Level Late Fusion)
        preliminary_grade, preliminary_reasons, alerts, decision_rule = None, [], [], None
        if tracking is not None:
            grade, reasons, alerts, decision_rule = grade_video(
                self.cfg["fusion"], size_rep, locule_rep, defect_rep, coverage, tracking)
            status = "ok"
            if grade == "TACH_RIENG":
                status = "low_confidence" if size_rep and size_rep.valid_views else "no_fruit_detected"
        else:
            status, grade, reasons = fuse_results(
                self.cfg["fusion"], input_mode, size_rep, locule_rep, defect_rep, coverage=coverage)
        if is_single:
            preliminary_grade, preliminary_reasons = grade_single_image(
                self.cfg["fusion"], size_rep, locule_rep, defect_rep, coverage
            )
        agg_ms = (time.perf_counter() - t_start) * 1000.0
        total_ms = agg_ms + (sum(timings) if precomputed_ms is not None else 0)

        report = FinalDurianReport(
            input_path=str(input_path),
            input_mode=input_mode,
            status=status,
            grade=grade,
            preliminary_grade=preliminary_grade, review_alerts=alerts, decision_rule=decision_rule,
            preliminary_reasons=preliminary_reasons,
            size_tier=size_rep.size_tier if size_rep is not None else "N/A",
            reasons=reasons,
            warnings=warnings,
            device=self.device,
            latency_ms={
                "size_ms": round(t_size_ms, 1),
                "locule_ms": round(t_locule_ms, 1),
                "defect_ms": round(t_defect_ms, 1),
                "inference_ms": round(t_size_ms+t_locule_ms+t_defect_ms, 1),
                "decision_ms": round(total_ms, 1),
                "total_ms": round(total_ms, 1),
            },
            size=size_rep,
            locules=locule_rep,
            defects=defect_rep,
            tracking=tracking, coverage=coverage, sample_indices=[v.source_frame_idx for v in views],
            frame_count=len(views),
        )

        if vis_output is not None:
            save_debug_strip(
                views=views,
                locule_boxes_per_view=filtered_locules,
                defect_boxes_per_view=filtered_defects,
                report=report,
                out_path=Path(vis_output),
            )

        return report, filtered_locules, filtered_defects

    def run_on_views(
        self,
        views: Sequence[FrameView],
        input_path: str,
        input_mode: str,
        initial_warnings: Optional[List[str]] = None,
        mm_per_px: Optional[float] = None,
        allow_closeup: bool = False,
        vis_output: Path | str | None = None,
        full_turn_confirmed: Optional[bool] = None,
    ) -> FinalDurianReport:
        report, _, _ = self._run_on_views_detailed(
            views=views,
            input_path=input_path,
            input_mode=input_mode,
            initial_warnings=initial_warnings, full_turn_confirmed=full_turn_confirmed,
            mm_per_px=mm_per_px,
            allow_closeup=allow_closeup,
            vis_output=vis_output,
        )
        return report

    def run(
        self,
        input_path: Path | str,
        num_views: Optional[int] = None,
        mm_per_px: Optional[float] = None,
        allow_closeup: bool = False,
        vis_output: Path | str | None = None,
        full_turn_confirmed: Optional[bool] = None,
    ) -> FinalDurianReport:
        return self.run_with_media(
            input_path, num_views=num_views, mm_per_px=mm_per_px, allow_closeup=allow_closeup,
            vis_output=vis_output, full_turn_confirmed=full_turn_confirmed
        ).report

    def _build_overlay_rois(
        self,
        raw_size_by_idx: Dict[int, List[RawBox]],
        img_w: int,
        img_h: int,
        allow_closeup: bool,
    ) -> Dict[int, Optional[FruitROI]]:
        """Tạo FruitROI cho từng frame video để lọc nhiễu nền đồng nhất khi vẽ video."""
        pad_ratio = float(self.size_adapter.size_cfg.get("roi_pad_ratio", 0.06))
        fallback_full = bool(allow_closeup or self.size_adapter.size_cfg.get("fallback_full_frame_roi", False))
        rois: Dict[int, Optional[FruitROI]] = {}
        detected_coords: List[Tuple[float, float, float, float]] = []

        for idx, boxes in raw_size_by_idx.items():
            best = self.size_adapter._pick_primary_box(boxes, img_w, img_h)
            if best is not None:
                roi = self.size_adapter._make_roi(
                    best.x1, best.y1, best.x2, best.y2, img_w, img_h, best.conf, pad_ratio, "detected"
                )
                rois[idx] = roi
                detected_coords.append((roi.x1, roi.y1, roi.x2, roi.y2))
            else:
                rois[idx] = None

        if detected_coords:
            med = np.median(np.array(detected_coords, dtype=np.float64), axis=0).tolist()
            for idx, r in list(rois.items()):
                if r is None:
                    rois[idx] = self.size_adapter._make_roi(
                        med[0], med[1], med[2], med[3], img_w, img_h, 0.0, pad_ratio, "interpolated"
                    )
        elif fallback_full:
            for idx in rois:
                rois[idx] = self.size_adapter._make_roi(
                    0.0, 0.0, float(img_w), float(img_h), img_w, img_h, 0.0, 0.0, "full_frame_fallback"
                )
        return rois

    def run_with_media(
        self,
        input_path: Path | str,
        output_dir: Optional[Path | str] = None,
        video_output: Optional[Path | str] = None,
        image_output: Optional[Path | str] = None,
        vis_output: Optional[Path | str] = None,
        num_views: Optional[int] = None,
        mm_per_px: Optional[float] = None,
        allow_closeup: bool = False,
        video_stride: int | str = 1,
        full_turn_confirmed: Optional[bool] = None,
    ) -> MediaOutputs:
        """
        Chạy cả 3 model và xuất đồng thời:
        - Video đầu vào -> Video H.264 (.mp4) vẽ cả 3 model 3 màu + Debug Strip (.jpg)
        - Thư mục ảnh   -> Video H.264 (.mp4) xoay qua các góc + Debug Strip (.jpg)
        - 1 ảnh tĩnh    -> Ảnh kết quả độ phân giải cao (.jpg) vẽ cả 3 model 3 màu
        """
        path = Path(input_path)
        if not path.exists():
            raise FileNotFoundError(f"Không tìm thấy đường dẫn đầu vào: {path}")

        out_root = Path(output_dir) if output_dir is not None else None
        if out_root is not None:
            out_root.mkdir(parents=True, exist_ok=True)

        sampling_cfg = self.cfg.get("sampling", {})
        n_views = num_views if num_views is not None else sampling_cfg.get("num_views", 18)
        eff_scale = mm_per_px if mm_per_px is not None else self.cfg["size"].get("mm_per_px")
        if isinstance(video_stride, str) and video_stride.isdecimal():
            video_stride = int(video_stride)
        validate_options(n_views, eff_scale, video_stride)
        self._validate_outputs(path, vis_output, image_output, video_output)
        if path.is_file() and path.suffix.lower() in VIDEO_EXTS:
            t_all = time.perf_counter()
            timing = {}
            scores, keyframe_indices, fps, warnings = video_plan(
                path, n_views, sampling_cfg.get("anti_blur_window", 1), timing=timing)
            clock = rotation_clock(timing, self.cfg["tracking"])
            fps = clock["fps"]
            angles = clock["angles"]
            total_frames = len(scores)
            sample_ms = (time.perf_counter()-t_all)*1000
            stride = (1 if total_frames <= 150 else max(2, round(total_frames/180))) if video_stride=="auto" else video_stride
            keyframe_set = set(keyframe_indices)
            locule_set = keyframe_set | set(range(0, total_frames, stride))
            if stride > 1:
                warnings.append("Chỉ vẽ hộc trên khung đã suy luận. Mô hình trái và lỗi chạy trên mọi khung.")
            # Pass 1: Đọc luồng & chạy batch suy luận cả 3 model (mỗi frame cần suy luận chỉ chạy đúng 1 lần)
            raw_size_by_idx: Dict[int, List[RawBox]] = {}
            raw_locule_by_idx: Dict[int, List[RawBox]] = {}
            raw_defect_by_idx: Dict[int, List[RawBox]] = {}
            keyframe_images: Dict[int, np.ndarray] = {}

            opts = self.cfg.get("video_inference", {})
            thresholds = opts.get("thresholds")
            motion = PeelMotion()
            t_size_acc = t_locule_acc = t_defect_acc = 0.0
            actual_w = actual_h = 0
            actual_total = 0

            def _flush_batch(batch_views: List[FrameView]) -> None:
                nonlocal t_size_acc, t_locule_acc, t_defect_acc
                if not batch_views:
                    return
                t0 = time.perf_counter()
                s_res = self.size_adapter.predict_views(batch_views, batch_size=self.batch_size)
                if s_res is None or len(s_res) != len(batch_views) or any(bs is None for bs in s_res):
                    raise ValueError("Thiếu dự đoán khung trái.")
                regions = {}
                if opts.get("crop_locule") or opts.get("crop_defect"):
                    for v,bs in zip(batch_views,s_res):
                        h,w = v.image.shape[:2]
                        b = self.size_adapter._pick_primary_box(bs,w,h)
                        if b:
                            regions[v.source_frame_idx] = self.size_adapter._make_roi(
                                b.x1,b.y1,b.x2,b.y2,w,h,b.conf,self.cfg["size"]["roi_pad_ratio"],"detected")
                t_size_acc += (time.perf_counter() - t0) * 1000.0

                t0 = time.perf_counter()
                l_views = [v for v in batch_views if v.source_frame_idx in locule_set]
                l_res = predict_regions(self.locule_adapter,l_views,regions,self.batch_size,
                                        opts.get("crop_locule",False), thresholds)
                t_locule_acc += (time.perf_counter() - t0) * 1000.0

                t0 = time.perf_counter()
                d_res = predict_regions(self.defect_adapter,batch_views,regions,self.batch_size,
                                        opts.get("crop_defect",False), thresholds)
                t_defect_acc += (time.perf_counter() - t0) * 1000.0

                if any(result is None or len(result) != len(batch) or any(boxes is None for boxes in result)
                       for result, batch in ((s_res, batch_views), (l_res, l_views), (d_res, batch_views))):
                    raise ValueError("Thiếu dự đoán trên một hoặc nhiều khung hình.")
                for v, lb in zip(l_views, l_res):
                    raw_locule_by_idx[v.source_frame_idx] = lb
                for v, sb, db in zip(batch_views, s_res, d_res):
                    raw_size_by_idx[v.source_frame_idx] = sb
                    raw_defect_by_idx[v.source_frame_idx] = db
                    if clock["timing_ok"]:
                        motion.add(v.source_frame_idx, v.image,
                                   raw_locule_by_idx.get(v.source_frame_idx, []) + db)

            cap = cv2.VideoCapture(str(path))
            batch_buf: List[FrameView] = []
            try:
                for idx in range(total_frames):
                    ok, frame = cap.read()
                    if not ok:
                        raise ValueError(f"Thiếu khung {idx} khi suy luận.")
                    actual_h, actual_w = frame.shape[:2]
                    if idx in keyframe_set:
                        keyframe_images[idx] = frame
                    batch_buf.append(FrameView(idx, idx, angles[idx], frame, scores[idx]))
                    if len(batch_buf) >= self.batch_size:
                        _flush_batch(batch_buf)
                        batch_buf.clear()
                _flush_batch(batch_buf)
                actual_total = total_frames
            finally:
                cap.release()

            # Tổng hợp 360° trên N keyframes bằng kết quả thô đã tính (không suy luận lại)
            valid_kf_indices = [k for k in keyframe_indices if k in keyframe_images]
            kf_views: List[FrameView] = []
            kf_raw_s: List[List[RawBox]] = []
            kf_raw_l: List[List[RawBox]] = []
            kf_raw_d: List[List[RawBox]] = []
            for v_i, f_idx in enumerate(valid_kf_indices):
                img = keyframe_images[f_idx]
                kf_views.append(
                    FrameView(
                        view_idx=v_i,
                        source_frame_idx=f_idx,
                        angle_deg=angles[f_idx],
                        image=img,
                        sharpness=round(scores[f_idx], 2),
                    )
                )
                kf_raw_s.append(raw_size_by_idx.get(f_idx, []))
                kf_raw_l.append(raw_locule_by_idx.get(f_idx, []))
                kf_raw_d.append(raw_defect_by_idx.get(f_idx, []))

            strip_path = Path(vis_output) if vis_output is not None else (
                (out_root / "debug_strip.jpg") if out_root is not None else None
            )
            # Use the same ROI for overlay and alerts. Non-key frames only add evidence,
            # never additional denominators or fictitious copies of previous detections.
            overlay_rois = self._build_overlay_rois(raw_size_by_idx, actual_w, actual_h, allow_closeup)
            report, key_l, key_d = self._run_on_views_detailed(
                views=kf_views,
                input_path=str(path),
                input_mode="video_360",
                initial_warnings=warnings,
                mm_per_px=mm_per_px,
                allow_closeup=allow_closeup,
                vis_output=None, full_turn_confirmed=full_turn_confirmed,
                video_data=(clock, overlay_rois, raw_locule_by_idx, raw_defect_by_idx, motion.motion),
                precomputed_raw=(kf_raw_s, kf_raw_l, kf_raw_d),
                precomputed_ms=(t_size_acc, t_locule_acc, t_defect_acc),
            )

            report.frame_count = actual_total
            report.latency_ms.update(sampling_ms=round(sample_ms,1), decision_ms=round((time.perf_counter()-t_all)*1000,1))
            for view in kf_views:
                overlay_rois[view.source_frame_idx] = view.fruit_roi
            # Pass 2: Xuất Video H.264 vẽ đồng thời 3 màu bounding box của cả 3 model
            target_video = Path(video_output) if video_output is not None else (
                (out_root / "annotated.mp4") if out_root is not None else None
            )
            if target_video is not None and actual_total > 0:
                t_render = time.perf_counter()


                cap2 = cv2.VideoCapture(str(path))
                writer: Optional[cv2.VideoWriter] = None
                try:
                    f_idx = 0
                    while True:
                        ok, frame = cap2.read()
                        if not ok or frame is None:
                            break
                        ref_idx = f_idx
                        roi = overlay_rois.get(ref_idx)
                        l_boxes = [
                            b for b in raw_locule_by_idx.get(ref_idx, [])
                            if roi is not None and roi.contains(b.cx, b.cy)
                        ]
                        d_boxes = [
                            b for b in raw_defect_by_idx.get(ref_idx, [])
                            if roi is not None and roi.contains(b.cx, b.cy)
                        ]
                        angle = angles[f_idx]
                        annotated = annotate_frame_3models(
                            frame_bgr=frame,
                            fruit_roi=roi,
                            locule_boxes=l_boxes,
                            locule_inferred=ref_idx in raw_locule_by_idx,
                            defect_boxes=d_boxes,
                            frame_idx=f_idx,
                            total_frames=actual_total,
                            angle_deg=angle,
                            report=report,
                            mm_per_px=eff_scale,
                        )
                        if writer is None:
                            writer, report.video_codec = open_browser_video_writer(
                                target_video, fps=fps, width=annotated.shape[1], height=annotated.shape[0]
                            )
                        writer.write(annotated)
                        f_idx += 1
                finally:
                    cap2.release()
                    if writer is not None:
                        writer.release()

                if f_idx != actual_total or not target_video.is_file() or target_video.stat().st_size == 0:
                    raise IOError("Video xuất thiếu khung hình.")
                report.video_codec = inspect_export(target_video, actual_total)
                report.latency_ms["render_video_ms"] = round((time.perf_counter() - t_render) * 1000.0, 1)

            if strip_path:
                save_debug_strip(kf_views, key_l, key_d, report, strip_path)
            report.latency_ms["total_ms"] = round((time.perf_counter() - t_all) * 1000.0, 1)
            return MediaOutputs(
                report=report,
                media_type="video",
                annotated_media_path=target_video,
                debug_strip_path=strip_path,
            )

        # ---------------- NHÁNH B & C: THƯ MỤC ẢNH ĐA GÓC HOẶC 1 ẢNH TĨNH ----------------
        t_all = time.perf_counter()
        input_mode, views, sample_warnings = load_input_views(
            path,
            num_views=n_views,
            anti_blur_window=int(sampling_cfg.get("anti_blur_window", 1)),
        )
        strip_path = Path(vis_output) if vis_output is not None else (
            (out_root / "debug_strip.jpg") if out_root is not None else None
        )
        elapsed_sampling = (time.perf_counter()-t_all)*1000
        report, filtered_locules, filtered_defects = self._run_on_views_detailed(
            views=views,
            input_path=str(path),
            input_mode=input_mode,
            initial_warnings=sample_warnings,
            mm_per_px=mm_per_px,
            allow_closeup=allow_closeup,
            vis_output=None, full_turn_confirmed=full_turn_confirmed,
        )
        report.latency_ms.update(sampling_ms=round(elapsed_sampling,1), decision_ms=round((time.perf_counter()-t_all)*1000,1))
        if strip_path:
            save_debug_strip(views, filtered_locules, filtered_defects, report, strip_path)

        if input_mode == "image_folder_360":
            target_video = Path(video_output) if video_output is not None else (
                (out_root / "annotated.mp4") if out_root is not None else None
            )
            if target_video is not None and views:
                t_render = time.perf_counter()
                writer = None
                target_w = target_h = 0
                try:
                    for i, v in enumerate(views):
                        annotated = annotate_frame_3models(
                            frame_bgr=v.image,
                            fruit_roi=v.fruit_roi,
                            locule_boxes=filtered_locules[i],
                            defect_boxes=filtered_defects[i],
                            frame_idx=i,
                            total_frames=len(views),
                            angle_deg=v.angle_deg,
                            report=report,
                            mm_per_px=eff_scale,
                        )
                        if writer is None:
                            target_h, target_w = annotated.shape[:2]
                            writer, report.video_codec = open_browser_video_writer(target_video, fps=12.0, width=target_w, height=target_h)
                        elif annotated.shape[1] != target_w or annotated.shape[0] != target_h:
                            annotated = cv2.resize(annotated, (target_w, target_h), interpolation=cv2.INTER_AREA)
                        # Giữ mỗi góc 6 khung (0.5s ở 12 FPS) để trình phát video tua mượt
                        for _ in range(6):
                            writer.write(annotated)
                finally:
                    if writer is not None:
                        writer.release()
                report.video_codec = inspect_export(target_video, len(views)*6)
                report.latency_ms["render_video_ms"] = round((time.perf_counter()-t_render)*1000,1)

            report.latency_ms["total_ms"] = round((time.perf_counter() - t_all) * 1000.0, 1)
            return MediaOutputs(
                report=report,
                media_type="video",
                annotated_media_path=target_video,
                debug_strip_path=strip_path,
            )

        # Single static image
        if image_output is None and out_root is None and video_output is None:
            report.latency_ms["total_ms"] = round((time.perf_counter()-t_all)*1000,1)
            return MediaOutputs(report, "image", None, strip_path)
        annotated_img = annotate_frame_3models(
            frame_bgr=views[0].image,
            fruit_roi=views[0].fruit_roi,
            locule_boxes=filtered_locules[0],
            defect_boxes=filtered_defects[0],
            frame_idx=0,
            total_frames=1,
            angle_deg=0.0,
            report=report,
            mm_per_px=eff_scale,
        )
        target_image = Path(image_output) if image_output is not None else (
            (out_root / "annotated.jpg") if out_root is not None else None
        )
        if target_image is not None:
            save_annotated_image(annotated_img, target_image)

        # Nếu người dùng vẫn yêu cầu rõ --output-video trên ảnh tĩnh -> xuất clip 2 giây (10 FPS)
        if video_output is not None:
            t_render = time.perf_counter()
            v_out = Path(video_output)
            writer, report.video_codec = open_browser_video_writer(
                v_out, fps=10.0, width=annotated_img.shape[1], height=annotated_img.shape[0]
            )
            try:
                for _ in range(20):
                    writer.write(annotated_img)
            finally:
                writer.release()
            report.video_codec = inspect_export(v_out,20)
            report.latency_ms["render_video_ms"] = round((time.perf_counter()-t_render)*1000,1)

        report.latency_ms["total_ms"] = round((time.perf_counter() - t_all) * 1000.0, 1)
        return MediaOutputs(
            report=report,
            media_type="image",
            annotated_media_path=target_image,
            debug_strip_path=strip_path,
        )


def _run_self_test(pipeline: Durian360Pipeline, num_views: int = 18) -> FinalDurianReport:
    """Chạy tự kiểm tra nạp & suy luận batch cả 3 model thật trên 18 khung hình giả lập."""
    rng = np.random.default_rng(42)
    views: List[FrameView] = []
    for i in range(num_views):
        img = rng.integers(0, 255, size=(480, 640, 3), dtype=np.uint8)
        views.append(
            FrameView(
                view_idx=i,
                source_frame_idx=i * 2,
                angle_deg=round(360.0 * i / num_views, 2),
                image=img,
                sharpness=100.0,
            )
        )
    return pipeline.run_on_views(
        views=views,
        input_path=f"<self-test:{num_views}-synthetic-frames>",
        full_turn_confirmed=False,
        initial_warnings=["Ảnh nhiễu để thử suy luận. Hộp trái và hộc trên dữ liệu này là nhận nhầm."],
        input_mode="video_360",
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Hệ thống tích hợp 3 mô hình AI (Kích thước + Đếm hộc + Khuyết điểm) cho video 360° sầu riêng."
    )
    parser.add_argument(
        "input_path",
        nargs="?",
        help="Đường dẫn tới video 360° (.mp4/.avi), thư mục ảnh đa góc, hoặc 1 ảnh tĩnh (.jpg/.png).",
    )
    parser.add_argument("--config", default=str(PKG_ROOT / "config.yaml"), help="File cấu hình YAML.")
    parser.add_argument("--views", type=int, default=None, help="Số góc trích xuất từ video 360° (mặc định 18).")
    parser.add_argument(
        "--mm-per-px",
        type=float,
        default=None,
        help="Hệ số hiệu chuẩn camera (mm/pixel) để quy đổi kích thước thực & thể tích cm³.",
    )
    parser.add_argument(
        "--allow-closeup",
        action="store_true",
        help="Cho phép dùng toàn khung hình làm ROI nếu ảnh chụp quá cận không thấy đủ biên trái.",
    )
    parser.add_argument("--output-json", default=None, help="Đường dẫn lưu báo cáo JSON.")
    parser.add_argument("--output-vis", default=None, help="Đường dẫn lưu ảnh trực quan hóa (Debug Strip .jpg).")
    parser.add_argument(
        "--output-video",
        default=None,
        help="Đường dẫn xuất MP4 (ưu tiên H.264) hiển thị trực tiếp bounding box 3 màu của cả 3 model.",
    )
    parser.add_argument(
        "--video-stride",
        default="1",
        help="Bước nhảy của mô hình hộc ngoài các mốc ('auto', '1', '2'...). Mặc định 1.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Tự kiểm tra nạp cả 3 file trọng số thật và chạy suy luận batch trên 18 khung hình giả lập.",
    )

    parser.add_argument("--full-turn", action="store_true", default=None,
                        help="Nguồn xác nhận đúng một vòng quay đều, cùng một trái.")
    args = parser.parse_args()
    if not args.self_test and not args.input_path:
        parser.error("Cần truyền đường dẫn video/ảnh/thư mục hoặc dùng cờ --self-test.")

    pipeline = Durian360Pipeline(config_path=args.config)
    try:
        pipeline._validate_outputs(args.input_path, args.output_video, args.output_vis, args.output_json)
        validate_options(args.views if args.views is not None else pipeline.cfg["sampling"]["num_views"],
                         args.mm_per_px, "auto" if args.video_stride == "auto" else int(args.video_stride))
    except ValueError as exc:
        parser.error(str(exc))
    if args.self_test:
        n_views = args.views if args.views is not None else int(pipeline.cfg["sampling"]["num_views"])
        report = _run_self_test(pipeline, num_views=n_views)
    else:
        stride_val: int | str = "auto" if str(args.video_stride).lower() == "auto" else int(args.video_stride)
        media_res = pipeline.run_with_media(
            input_path=args.input_path,
            video_output=args.output_video,
            vis_output=args.output_vis,
            num_views=args.views,
            mm_per_px=args.mm_per_px,
            allow_closeup=args.allow_closeup, full_turn_confirmed=args.full_turn,
            video_stride=stride_val,
        )
        report = media_res.report
        if args.output_video:
            print(f"[OK] Đã xuất video nhận dạng 3 model tại: {args.output_video}", file=sys.stderr)

    payload = json.dumps(report.to_dict(), ensure_ascii=False, indent=2, allow_nan=False)
    if args.output_json:
        out_json = Path(args.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(payload, encoding="utf-8")
        print(f"[OK] Đã lưu báo cáo JSON tại: {out_json}", file=sys.stderr)
    if args.output_vis:
        print(f"[OK] Đã lưu ảnh trực quan hóa tại: {args.output_vis}", file=sys.stderr)

    print(payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
