"""Trực quan hóa 3 mô hình bằng 3 màu bounding box riêng biệt trên video H.264, ảnh tĩnh & Debug Strip."""
from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

from contracts import FinalDurianReport, FrameView, FruitROI, RawBox

# Mỗi model sử dụng ĐÚNG 1 màu bounding box nổi bật để phân biệt ngay lập tức (BGR)
COLOR_M1_SIZE = (80, 205, 50)      # Xanh lá (Emerald Green)  - Model 1: Kích thước (YOLOv8s)
COLOR_M2_LOCULE = (255, 200, 0)    # Xanh dương sáng (Cyan)   - Model 2: Đếm hộc (YOLO11n)
COLOR_M3_DEFECT = (55, 55, 245)    # Đỏ nổi bật (Vivid Red)   - Model 3: Khuyết điểm (YOLO26n)
COLOR_STRIP_GUIDE = (0, 235, 255)  # Vàng nét đứt cho dải trung tâm 360° trên Debug Strip


def _draw_dashed_vline(img: np.ndarray, x: int, y1: int, y2: int, color, thickness: int = 1, dash: int = 8) -> None:
    for y in range(y1, y2, dash * 2):
        cv2.line(img, (x, y), (x, min(y2, y + dash)), color, thickness, cv2.LINE_AA)


def _draw_dashed_rect(img: np.ndarray, x1: int, y1: int, x2: int, y2: int, color, thickness: int = 1, dash: int = 10) -> None:
    for x in range(x1, x2, dash * 2):
        cv2.line(img, (x, y1), (min(x2, x + dash), y1), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x, y2), (min(x2, x + dash), y2), color, thickness, cv2.LINE_AA)
    for y in range(y1, y2, dash * 2):
        cv2.line(img, (x1, y), (x1, min(y2, y + dash)), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y), (x2, min(y2, y + dash)), color, thickness, cv2.LINE_AA)


def _draw_corner_brackets(img: np.ndarray, x1: int, y1: int, x2: int, y2: int, color, length: int = 18, thickness: int = 4) -> None:
    l = max(6, min(length, (x2 - x1) // 4, (y2 - y1) // 4))
    cv2.line(img, (x1, y1), (x1 + l, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y1), (x1, y1 + l), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2 - l, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2, y1 + l), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1 + l, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1, y2 - l), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2 - l, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2, y2 - l), color, thickness, cv2.LINE_AA)


def _draw_pill_label(
    img: np.ndarray,
    text: str,
    x: int,
    y: int,
    bg_color: Tuple[int, int, int],
    text_color: Tuple[int, int, int] = (255, 255, 255),
    font_scale: float = 0.5,
    thickness: int = 1,
    anchor: str = "top",
) -> None:
    """Vẽ nhãn chữ ASCII có nền đặc nằm gọn trong biên ảnh."""
    h_img, w_img = img.shape[:2]
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    pad_x, pad_y = 6, 4
    box_w = tw + pad_x * 2
    box_h = th + baseline + pad_y * 2

    px1 = max(0, min(x, w_img - box_w))
    if anchor == "bottom":
        py1 = min(h_img - box_h, max(0, y))
    else:
        py1 = max(0, y - box_h)
        if py1 + box_h > h_img:
            py1 = max(0, h_img - box_h)

    px2 = min(w_img, px1 + box_w)
    py2 = min(h_img, py1 + box_h)
    cv2.rectangle(img, (px1, py1), (px2, py2), bg_color, -1)
    cv2.putText(
        img,
        text,
        (px1 + pad_x, py2 - baseline - pad_y + 1),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


def _ensure_even_frame(img: np.ndarray) -> np.ndarray:
    """Đảm bảo chiều rộng và chiều cao luôn là số chẵn (yêu cầu bắt buộc của H.264 avc1)."""
    h, w = img.shape[:2]
    pad_b = h % 2
    pad_r = w % 2
    if pad_b or pad_r:
        img = cv2.copyMakeBorder(img, 0, pad_b, 0, pad_r, cv2.BORDER_CONSTANT, value=(24, 24, 24))
    return np.ascontiguousarray(img, dtype=np.uint8)


def annotate_frame_3models(
    frame_bgr: np.ndarray,
    fruit_roi: Optional[FruitROI],
    locule_boxes: Sequence[RawBox],
    defect_boxes: Sequence[RawBox],
    frame_idx: int,
    total_frames: int,
    angle_deg: float,
    report: Optional[FinalDurianReport] = None,
    mm_per_px: Optional[float] = None,
    max_width: int = 1280,
    locule_inferred: bool = True,
) -> np.ndarray:
    """
    Vẽ đồng thời kết quả của cả 3 model lên 1 khung hình với 3 màu phân biệt rõ ràng
    + thanh chú thích (HUD) ở phía trên khung hình (không che khuất trái sầu riêng).
    """
    h_orig, w_orig = frame_bgr.shape[:2]
    scale = 1.0
    min_width = 900
    if w_orig > max_width:
        scale = max_width / float(w_orig)
        new_w = int(round(w_orig * scale))
        new_h = int(round(h_orig * scale))
        img = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    elif w_orig < min_width and w_orig > 0:
        scale = min_width / float(w_orig)
        new_w = int(round(w_orig * scale))
        new_h = int(round(h_orig * scale))
        img = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    else:
        img = frame_bgr.copy()

    # Đảm bảo bề rộng chẵn trước khi gắn thanh tiêu đề
    if img.shape[1] % 2 != 0:
        img = cv2.copyMakeBorder(img, 0, 0, 0, 1, cv2.BORDER_CONSTANT, value=(24, 24, 24))
    h_img, w_img = img.shape[:2]

    font_scale = 0.52 if w_img >= 640 else 0.44

    # 1) Model 1 — Kích thước (Xanh lá)
    size_active = 0
    if fruit_roi is not None and fruit_roi.source != "full_frame_fallback":
        x1 = int(round(fruit_roi.x1 * scale))
        y1 = int(round(fruit_roi.y1 * scale))
        x2 = int(round(fruit_roi.x2 * scale))
        y2 = int(round(fruit_roi.y2 * scale))
        if fruit_roi.source == "detected":
            size_active = 1
            cv2.rectangle(img, (x1, y1), (x2, y2), COLOR_M1_SIZE, 3, cv2.LINE_AA)
            _draw_corner_brackets(img, x1, y1, x2, y2, COLOR_M1_SIZE, length=20, thickness=5)
            if mm_per_px is not None:
                dim_txt = f"{fruit_roi.width_px * mm_per_px:.0f}x{fruit_roi.height_px * mm_per_px:.0f}mm"
            else:
                dim_txt = f"{fruit_roi.width_px:.0f}x{fruit_roi.height_px:.0f}px"
            _draw_pill_label(
                img,
                f"[M1-Size] durian {dim_txt} ({fruit_roi.conf:.2f})",
                x1,
                y1,
                COLOR_M1_SIZE,
                text_color=(15, 25, 15),
                font_scale=font_scale,
                thickness=1,
                anchor="top",
            )
        else:
            _draw_dashed_rect(img, x1, y1, x2, y2, COLOR_M1_SIZE, thickness=1, dash=10)
            _draw_pill_label(
                img,
                "[M1-Size] ROI (interp)",
                x1,
                y1,
                (45, 120, 45),
                text_color=(240, 255, 240),
                font_scale=max(0.42, font_scale - 0.06),
                thickness=1,
                anchor="top",
            )

    if report and report.tracking and fruit_roi and fruit_roi.source == "detected":
        axes = report.tracking.get("axis_px",[])
        center = axes[frame_idx] if frame_idx < len(axes) else None
        for side in (-1, 1):
            gate = (center if center is not None else fruit_roi.x_center) + side*fruit_roi.radius_px*report.tracking["band_radius"]
            _draw_dashed_vline(img, round(gate*scale), round(fruit_roi.y1*scale),
                               round(fruit_roi.y2*scale), COLOR_STRIP_GUIDE, thickness=2)
    # 2) Model 2 — Đếm hộc (Xanh dương sáng / Cyan)
    for box in locule_boxes:
        bounds = box.display_box or (box.x1, box.y1, box.x2, box.y2)
        x1, y1, x2, y2 = (round(z*scale) for z in bounds)
        cx = int(round(box.cx * scale))
        cy = int(round(box.cy * scale))
        if box.track_status == "tentative":
            _draw_dashed_rect(img, x1, y1, x2, y2, COLOR_M2_LOCULE, 1, 10)
        else:
            cv2.rectangle(img, (x1, y1), (x2, y2), COLOR_M2_LOCULE, 2, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), 4, COLOR_M2_LOCULE, -1, cv2.LINE_AA)
        _draw_pill_label(
            img,
            f"[{box.track_id or 'M2-Hoc'}] {box.conf:.2f}",
            x1,
            y1,
            COLOR_M2_LOCULE,
            text_color=(15, 20, 25),
            font_scale=max(0.44, font_scale - 0.04),
            thickness=1,
            anchor="top",
        )

    # 3) Model 3 — Khuyết điểm bề mặt (Đỏ nổi bật — nhãn đặt đáy hộp để tránh đè nhãn hộc)
    for box in defect_boxes:
        x1 = int(round(box.x1 * scale))
        y1 = int(round(box.y1 * scale))
        x2 = int(round(box.x2 * scale))
        y2 = int(round(box.y2 * scale))
        if box.track_status == "tentative":
            _draw_dashed_rect(img, x1, y1, x2, y2, COLOR_M3_DEFECT, 1, 10)
        else:
            cv2.rectangle(img, (x1, y1), (x2, y2), COLOR_M3_DEFECT, 2, cv2.LINE_AA)
        _draw_pill_label(
            img,
            f"[{box.track_id or 'M3-Loi'}] {box.label} {box.conf:.2f}",
            x1,
            y2,
            COLOR_M3_DEFECT,
            text_color=(255, 255, 255),
            font_scale=max(0.44, font_scale - 0.04),
            thickness=1,
            anchor="bottom",
        )

    # 4) Thanh HUD chú thích màu & tóm tắt kết quả đặt phía trên khung hình (chiều cao chẵn 64px)
    header_h = 64
    header = np.full((header_h, w_img, 3), 24, dtype=np.uint8)
    cv2.line(header, (0, header_h - 1), (w_img, header_h - 1), (70, 75, 85), 1)

    legend_items = [
        (COLOR_M1_SIZE, "M1: Kich thuoc (YOLOv8s)"),
        (COLOR_M2_LOCULE, "M2: Dem hoc (YOLO11n)"),
        (COLOR_M3_DEFECT, "M3: Khuyet diem (YOLO26n)"),
    ]
    cur_x = 12
    leg_scale = 0.48 if w_img >= 640 else 0.38
    for color, label in legend_items:
        cv2.rectangle(header, (cur_x, 10), (cur_x + 14, 24), color, -1)
        cv2.putText(
            header,
            label,
            (cur_x + 20, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            leg_scale,
            (240, 244, 248),
            1,
            cv2.LINE_AA,
        )
        (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, leg_scale, 1)
        cur_x += tw + 36
        if cur_x > w_img - 80:
            break

    status_parts = [
        f"Frame {frame_idx + 1}/{max(total_frames, 1)} (~{angle_deg:.0f} deg)",
        f"Boxes: M1={size_active} M2={len(locule_boxes) if locule_inferred else 'N/A'} M3={len(defect_boxes)}",
    ]
    if report is not None:
        loc_txt = (
            f"{report.locules.locule_count}"
            if (report.locules and report.locules.locule_count is not None)
            else f"vis:{report.locules.visible_max_in_single_view}"
            if report.input_mode == "single_image" and report.locules and report.size
            else "N/A"
        )
        def_txt = f"{report.defects.total_defect_pct:.2f}%" if report.defects and report.defects.total_defect_pct is not None else "N/A"
        if report.tracking:
            if report.tracking["eligible"] and not report.tracking["confirmed_defects"]:
                def_txt = "0 ID dat nguong"
            scope = "Ket qua"
            count = sum(t["status"]=="confirmed" and t["id"].startswith("H")
                        and t["crossing_frame"] <= frame_idx for t in report.tracking["tracks"])
            if report.tracking["eligible"]:
                status_parts.append(f"Qua vach: {count}")
        else:
            scope = "So bo 1 goc" if report.input_mode == "single_image" else "So bo"
        if report.review_alerts:
            status_parts.append("CANH BAO")
        status_parts.append(f"{scope}: {report.display_grade} | Size {report.size_tier} | Hoc {loc_txt} | Loi {def_txt}")

        if report.defects and report.defects.has_severe_defect:
            status_parts.append("CANH BAO: " + ",".join(report.defects.severe_labels_triggered))
    line2 = "  |  ".join(status_parts)
    sub_scale = min(0.44, (w_img-30) / cv2.getTextSize(line2, cv2.FONT_HERSHEY_SIMPLEX, 1., 1)[0][0])
    cv2.putText(
        header,
        line2,
        (12, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        sub_scale,
        (80, 180, 255) if report and report.display_grade in ("LOAI", "TACH_RIENG", "CAN_KIEM_TRA_LAI") else (160, 235, 190),
        1,
        cv2.LINE_AA,
    )

    canvas = np.vstack([header, img])
    return _ensure_even_frame(canvas)


def open_browser_video_writer(
    out_path: Path,
    fps: float,
    width: int,
    height: int,
) -> Tuple[cv2.VideoWriter, str]:
    """
    Mở cv2.VideoWriter ưu tiên codec H.264 ('avc1') phát mượt trên Safari/Chrome HTML5 <video>.
    Tự động dự phòng sang 'mp4v' nếu hệ thống không hỗ trợ 'avc1'.
    """
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    even_w = width + (width % 2)
    even_h = height + (height % 2)
    safe_fps = float(max(1.0, min(60.0, fps if math.isfinite(fps) and fps > 0 else 24.0)))

    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*codec), safe_fps, (even_w, even_h))
        if writer.isOpened():
            return writer, codec
        writer.release()

    raise RuntimeError(f"Không thể khởi tạo cv2.VideoWriter cho file: {out}")


def save_annotated_image(canvas_bgr: np.ndarray, out_path: Path, quality: int = 92) -> Path:
    """Lưu ảnh đã vẽ kết quả an toàn với đường dẫn tiếng Việt."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".jpg", canvas_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError(f"Không thể mã hóa ảnh kết quả: {out}")
    out.write_bytes(encoded.tobytes())
    return out


def save_debug_strip(
    views: Sequence[FrameView],
    locule_boxes_per_view: Sequence[Sequence[RawBox]],
    defect_boxes_per_view: Sequence[Sequence[RawBox]],
    report: FinalDurianReport,
    out_path: Path,
    max_panels: int = 6,
    panel_width: int = 320,
) -> Path:
    """
    Ghép tối đa `max_panels` góc tiêu biểu thành 1 ảnh ngang kèm thanh tiêu đề kết quả tổng hợp.
    Sử dụng đồng nhất 3 màu: Xanh lá (M1 Size), Xanh dương/Cyan (M2 Locule), Đỏ (M3 Defect).
    """
    if not views:
        raise ValueError("Không có khung hình nào để vẽ ảnh trực quan.")

    n_views = len(views)
    is_single = report.input_mode == "single_image"
    half_strip_sin = 1.0 if (is_single or n_views <= 1) else math.sin(math.pi / float(n_views))

    if n_views <= max_panels:
        pick_indices = list(range(n_views))
    else:
        pick_indices = [int(round(i * (n_views - 1) / (max_panels - 1))) for i in range(max_panels)]

    panels: List[np.ndarray] = []
    target_h = 0
    for idx in pick_indices:
        view = views[idx]
        img = view.image.copy()
        h_img, w_img = img.shape[:2]

        # 1) Model 1 (Xanh lá) & dải trung tâm không chồng lấn (vàng nét đứt)
        if view.fruit_roi is not None and view.fruit_roi.source != "full_frame_fallback":
            roi = view.fruit_roi
            cv2.rectangle(
                img,
                (int(roi.x1), int(roi.y1)),
                (int(roi.x2), int(roi.y2)),
                COLOR_M1_SIZE,
                2,
                cv2.LINE_AA,
            )
            sx1 = int(round(max(0.0, roi.x_center - roi.radius_px * half_strip_sin)))
            sx2 = int(round(min(float(w_img - 1), roi.x_center + roi.radius_px * half_strip_sin)))
            _draw_dashed_vline(img, sx1, int(roi.y1), int(roi.y2), COLOR_STRIP_GUIDE, thickness=2)
            _draw_dashed_vline(img, sx2, int(roi.y1), int(roi.y2), COLOR_STRIP_GUIDE, thickness=2)

        # 2) Model 2 — Đếm hộc (Cyan)
        for box in locule_boxes_per_view[idx]:
            x1,y1,x2,y2 = map(round, box.display_box or (box.x1,box.y1,box.x2,box.y2))
            cv2.rectangle(img, (x1,y1), (x2,y2), COLOR_M2_LOCULE, 2, cv2.LINE_AA)
            _draw_pill_label(
                img,
                f"{box.track_id or 'M2-Hoc'} {box.conf:.2f}",
                x1,
                y1,
                COLOR_M2_LOCULE,
                text_color=(15, 20, 25),
                font_scale=0.45,
                anchor="top",
            )

        # 3) Model 3 — Khuyết điểm (Đỏ đồng nhất)
        for box in defect_boxes_per_view[idx]:
            cv2.rectangle(img, (int(box.x1), int(box.y1)), (int(box.x2), int(box.y2)), COLOR_M3_DEFECT, 2, cv2.LINE_AA)
            _draw_pill_label(
                img,
                f"{box.track_id or 'M3'}: {box.label} {box.conf:.2f}",
                int(box.x1),
                int(box.y2),
                COLOR_M3_DEFECT,
                text_color=(255, 255, 255),
                font_scale=0.45,
                anchor="bottom",
            )

        scale = panel_width / max(float(w_img), 1.0)
        resized_h = max(120, int(round(h_img * scale)))
        panel = cv2.resize(img, (panel_width, resized_h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(panel, (0, 0), (165, 26), (20, 20, 20), -1)
        cv2.putText(
            panel,
            f"View #{view.view_idx} ({view.angle_deg:.0f} deg)",
            (6, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        panels.append(panel)
        target_h = max(target_h, resized_h)

    padded = []
    for p in panels:
        if p.shape[0] < target_h:
            pad = np.zeros((target_h - p.shape[0], p.shape[1], 3), dtype=np.uint8)
            p = np.vstack([p, pad])
        padded.append(p)

    strip = np.hstack(padded)
    if strip.shape[1] < 900:
        # Leave the banner legible on one or two panels.
        strip = cv2.resize(strip, (900, round(900*strip.shape[0]/strip.shape[1])))
    banner_h = 64
    banner = np.full((banner_h, strip.shape[1], 3), 24, dtype=np.uint8)

    loc_txt = (
        f"{report.locules.locule_count} (360)"
        if (report.locules and report.locules.locule_count is not None)
        else f"vis={report.locules.visible_max_in_single_view}"
        if report.input_mode == "single_image" and report.locules and report.size
        else "N/A"
    )
    def_txt = f"{report.defects.total_defect_pct:.2f}%" if report.defects and report.defects.total_defect_pct is not None else "N/A"
    if report.tracking and report.tracking["eligible"] and not report.tracking["confirmed_defects"]:
        def_txt = "0 ID dat nguong"
    tot_ms = report.latency_ms.get("inference_ms", 0.0)

    scope = "SO BO 1 GOC" if report.input_mode == "single_image" else "SO BO"
    if report.tracking is not None:
        scope = "KET QUA"
    if report.review_alerts:
        scope += " / CANH BAO"
    line1 = (
        f"{scope}: {report.display_grade}  |  SIZE: {report.size_tier}  |  "
        f"LOCULES: {loc_txt}  |  DEFECT: {def_txt}"
    )
    line2 = (
        f"Mode: {report.input_mode}  |  Device: {report.device}  |  AI: {tot_ms:.0f} ms  |  "
        f"Legend: Green=M1 Size, Cyan=M2 Locule, Red=M3 Defect, Yellow=360 Strip"
    )
    if report.defects and report.defects.has_severe_defect:
        line2 = "CANH BAO: " + ", ".join(report.defects.severe_labels_triggered) + f" | AI: {tot_ms:.0f} ms"
    color = (80, 180, 255) if report.display_grade in ("LOAI", "TACH_RIENG", "CAN_KIEM_TRA_LAI") else (80, 255, 130)
    cv2.putText(banner, line1, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    cv2.putText(banner, line2, (12, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (215, 215, 215), 1, cv2.LINE_AA)

    canvas = np.vstack([banner, strip])
    return save_annotated_image(canvas, out_path)


def inspect_export(path: Path, expected_frames: int) -> str:
    """Report the decoder's FOURCC, not the encoder tag requested from OpenCV."""
    stream = cv2.VideoCapture(str(path))
    try:
        if not stream.isOpened() or not stream.grab():
            raise IOError("Không đọc lại được video đầu ra.")
        frames = int(stream.get(cv2.CAP_PROP_FRAME_COUNT))
        if frames <= 0:
            frames = 1
            while stream.grab():
                frames += 1
        if frames != expected_frames:
            raise IOError(f"Video đầu ra có {frames}/{expected_frames} khung.")
        code = int(stream.get(cv2.CAP_PROP_FOURCC))
        return code.to_bytes(4,"little").decode("ascii","replace").strip("\x00") if code>0 else "unknown"
    finally:
        stream.release()
