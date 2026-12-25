"""Trích xuất khung hình 360° từ video, thư mục ảnh đa góc, hoặc 1 ảnh tĩnh."""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import re
import math
import cv2
import numpy as np

from contracts import FrameView

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm"}


def read_image_unicode(path: Path) -> np.ndarray:
    """Đọc ảnh an toàn với đường dẫn chứa ký tự tiếng Việt trên macOS/Windows."""
    buf = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Không thể giải mã ảnh: {path}")
    return image


def compute_sharpness(image: np.ndarray) -> float:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def validate_options(views, mm_per_px=None, stride="auto"):
    if type(views) is not int or not 3 <= views <= 36:
        raise ValueError("Số góc phải là số nguyên từ 3 đến 36.")
    if mm_per_px is not None and (type(mm_per_px) not in (int, float) or
                                  not math.isfinite(mm_per_px) or mm_per_px <= 0):
        raise ValueError("Hệ số mm/pixel phải là số hữu hạn lớn hơn 0.")
    if stride != "auto" and (type(stride) is not int or not 1 <= stride <= 36):
        raise ValueError("Bước nhảy phải là auto hoặc số nguyên từ 1 đến 36.")


def video_plan(path, num_views, window, *, timing=None):
    """Read one frame at a time. Store scores instead of decoded video."""
    validate_options(num_views)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Không mở được video {path}")
    scores = []
    pts = []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if timing is not None:
                pts.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
            # A small preview is sufficient for ranking sharpness.
            if max(frame.shape[:2]) > 720:
                ratio = 720/max(frame.shape[:2])
                frame = cv2.resize(frame, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
            scores.append(compute_sharpness(frame))
    finally:
        cap.release()
    total = len(scores)
    if total < 3:
        raise ValueError("Video cần ít nhất 3 khung đọc được.")
    if timing is not None:
        timing.update(fps=fps, pts=pts)
    n = min(total, num_views)
    warnings = [] if n == num_views else [f"Chỉ có {total} khung, dùng tất cả các khung."]
    indices = []
    for i in range(n):
        target = round(i*total/n)
        lower = max(indices[-1]+1 if indices else 0, target-window)
        upper = min(total-n+i, target+window)
        indices.append(max(range(lower,upper+1), key=lambda k:(scores[k],-abs(k-target))))
    return scores, indices, (fps if math.isfinite(fps) and fps>0 else 24.), warnings


def _sample_video_360(video_path, num_views, anti_blur_window):
    import yaml
    from rotation_tracker import rotation_clock
    timing = {}
    scores, indices, _, warnings = video_plan(video_path, num_views, anti_blur_window, timing=timing)
    config = yaml.safe_load(Path(__file__).with_name("config.yaml").read_text(encoding="utf-8"))
    clock = rotation_clock(timing, config["tracking"])
    warnings.extend(clock["reasons"])
    selected = set(indices)
    cap = cv2.VideoCapture(str(video_path))
    views = []
    try:
        for i in range(len(scores)):
            ok, frame = cap.read()
            if not ok:
                raise ValueError("Video thay đổi hoặc không giải mã được.")
            if i in selected:
                views.append(FrameView(len(views), i, clock["angles"][i], frame, scores[i]))
    finally:
        cap.release()
    return views, warnings


def natural_key(path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", Path(path).name)]


def _load_image_folder_360(folder: Path) -> Tuple[List[FrameView], List[str]]:
    img_paths = sorted(
        (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS), key=natural_key
    )
    if not img_paths:
        raise ValueError(f"Không tìm thấy ảnh nào trong thư mục: {folder}")
    warnings: List[str] = []
    if len(img_paths) == 2:
        warnings.append(f"Thư mục chỉ có {len(img_paths)} ảnh, độ chính xác gộp 360° có thể hạn chế.")

    views: List[FrameView] = []
    total = len(img_paths)
    for i, img_path in enumerate(img_paths):
        img = read_image_unicode(img_path)
        views.append(
            FrameView(
                view_idx=i,
                source_frame_idx=i,
                angle_deg=round(360.0 * i / total, 2),
                image=img,
                sharpness=round(compute_sharpness(img), 2),
            )
        )
    return views, warnings


def load_input_views(
    input_path: Path,
    num_views: int = 18,
    anti_blur_window: int = 1,
) -> Tuple[str, List[FrameView], List[str]]:
    """
    Tự động nhận diện đầu vào:
    - Video (.mp4/.avi/...) -> ("video_360", N views, warnings)
    - Thư mục chứa ảnh      -> ("image_folder_360", M views, warnings)
    - 1 ảnh tĩnh (.jpg/...) -> ("single_image", [1 view], warnings)
    """
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy đường dẫn đầu vào: {path}")

    if path.is_dir():
        views, warnings = _load_image_folder_360(path)
        return ("single_image" if len(views)==1 else "image_folder_360"), views, warnings

    suffix = path.suffix.lower()
    if suffix in IMAGE_EXTS:
        img = read_image_unicode(path)
        view = FrameView(
            view_idx=0,
            source_frame_idx=0,
            angle_deg=0.0,
            image=img,
            sharpness=round(compute_sharpness(img), 2),
        )
        return "single_image", [view], []

    if suffix in VIDEO_EXTS:
        views, warnings = _sample_video_360(path, num_views=num_views, anti_blur_window=anti_blur_window)
        return "video_360", views, warnings

    raise ValueError(f"Định dạng không được hỗ trợ: {path.suffix} ({path})")
