"""Kiểm tra chất lượng tập góc. Không suy ra một vòng quay chỉ từ số khung."""
import math

import cv2
import numpy as np


def view_requirements(cfg, valid, total):
    return (total >= valid >= max(3, int(cfg.get("min_valid_views", 3)))
            and valid >= total * float(cfg.get("min_valid_fraction", 0.75)))


def assess_views(views, cfg, mode, confirmed):
    valid = [v for v in views if v.fruit_roi and v.fruit_roi.source == "detected"]
    distinct = []
    noisy_frames = []
    duplicate_frames = []
    angles = []
    for v in valid:
        r = v.fruit_roi
        # Compare the normalized interior, not the background, timestamp or camera offset.
        x, y = r.x_center, r.y_center
        dx, dy = r.width_px * .33, r.height_px * .33
        crop = v.image[max(0, int(y-dy)):int(y+dy), max(0, int(x-dx)):int(x+dx)]
        if not crop.size:
            continue
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        # Nhiễu trắng có độ biến thiên cao nhưng rất ít tương quan giữa các pixel kề nhau.
        # Kiểm tra trước khi thu nhỏ, vì phép nội suy có thể tạo tương quan giả.
        if min(gray.shape) >= 48:
            pixels = gray.astype(np.float32)
            pixels -= pixels.mean()
            variance = float(np.mean(pixels**2))
            if variance >= 15**2:
                horizontal = np.mean(pixels[:, 1:] * pixels[:, :-1]) / variance
                vertical = np.mean(pixels[1:, :] * pixels[:-1, :]) / variance
                if max(abs(horizontal), abs(vertical)) < cfg.get("min_neighbor_correlation", 0.10):
                    noisy_frames.append(v.source_frame_idx)
                    continue
        patch = cv2.resize(gray, (48, 48),
                           interpolation=cv2.INTER_AREA).astype(np.float32)
        patch -= patch.mean()
        if any(np.array_equal(patch, other) for other in distinct):
            duplicate_frames.append(v.source_frame_idx)
            continue
        if all(np.mean(np.abs(patch - other)) >= cfg.get("min_patch_difference", 5.)
               for other in distinct):
            distinct.append(patch)
            angles.append(v.angle_deg % 360)
    angles.sort()
    gap = max((b-a for a,b in zip(angles, angles[1:]+[angles[0]+360])), default=360) if angles else 360
    reasons = []
    if noisy_frames:
        reasons.append("Vùng trái có dấu hiệu nhiễu ngẫu nhiên. Cần kiểm tra hình ảnh đầu vào.")
    if duplicate_frames:
        reasons.append("Có mốc lặp lại cùng vùng ảnh trái. Kiểm tra thứ tự và chu kỳ quay.")
    if mode == "single_image":
        reasons.append("Ảnh đơn chỉ cho biết số hộc nhìn thấy ở một góc.")
    else:
        if not view_requirements(cfg, len(valid), len(views)):
            reasons.append("Thiếu góc có hộp trái được xác nhận.")
        if len(distinct) < max(3, math.ceil(len(views)*cfg.get("min_distinct_fraction", .75))):
            reasons.append("Quá ít góc khác nhau. Kiểm tra ảnh trùng hoặc video đứng yên.")
        if len({v.source_frame_idx for v in views}) != len(views) or gap > cfg.get("max_gap_deg", 125):
            reasons.append("Các mốc quan sát trùng hoặc có khoảng trống góc quá lớn.")
        if not confirmed:
            reasons.append("Chưa xác nhận đầu vào ghi đúng một vòng quay đều của cùng một trái.")
    return dict(eligible=not reasons, confirmed=bool(confirmed and mode != "single_image"),
                valid_views=len(valid), total_views=len(views), distinct_views=len(distinct),
                noisy_frames=noisy_frames, duplicate_frames=duplicate_frames,
                max_gap_deg=round(gap, 2), reasons=reasons)
