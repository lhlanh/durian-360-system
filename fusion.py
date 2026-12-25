"""Phân hạng ngoại quan theo luật thử nghiệm nội bộ."""
from __future__ import annotations

import math
from coverage_check import view_requirements


def _select_grade(cfg, count, area_pct, labels, *, incomplete=False):
    """Xét theo thứ tự cấu hình. Phần đã đo chỉ có thể hạ hạng dự phòng."""
    for tier in cfg["grades"]:
        if incomplete and not tier.get("allow_partial_area", False):
            continue
        if (count >= tier["min_locules"]
                and (area_pct is None or area_pct <= tier["max_defect_pct"])
                and not labels.intersection(tier["disallowed_defects"])):
            return tier["name"]
    return cfg.get("fallback_grade", "LOAI")


def fuse_results(fusion_cfg, input_mode, size_rep, locule_rep, defect_rep, *, coverage=None):
    def review(*reasons):
        return "low_confidence", "CAN_KIEM_TRA_LAI", list(reasons)

    if size_rep is None or not size_rep.valid_views:
        return "no_fruit_detected", "CAN_KIEM_TRA_LAI", ["Chưa xác định được trái. Cần kiểm tra lại ảnh."]
    if locule_rep is None or defect_rep is None:
        return review("Thiếu kết quả từ mô hình hộc hoặc khuyết tật.")
    issues = []
    if input_mode not in ("video_360", "image_folder_360"):
        issues.append("Chưa đủ góc để xếp hạng toàn trái.")
    elif not view_requirements(fusion_cfg, size_rep.valid_views, size_rep.total_views):
        issues.append("Không đủ góc phát hiện trái hợp lệ.")
    if coverage is None:
        issues.append("Chưa có kết quả kiểm tra độ bao phủ.")
    elif not coverage.get("eligible"):
        issues.extend(coverage.get("reasons") or ["Chưa xác nhận đủ vòng quay."])
    if defect_rep.has_severe_defect:
        reason = "Cảnh báo lỗi nghiêm trọng: " + ", ".join(defect_rep.severe_labels_triggered)
        if issues:
            return review(reason, *dict.fromkeys(issues))
        return "ok", fusion_cfg.get("fallback_grade","LOAI"), [reason]
    if issues:
        return review(*dict.fromkeys(issues))
    count, pct = locule_rep.locule_count, defect_rep.total_defect_pct
    if count is None or count <= 0:
        return review("Chưa đếm được hộc trên toàn trái.")
    if pct is None or not math.isfinite(pct) or not 0 <= pct <= 100:
        return review("Chưa xác định được tỷ lệ vùng lỗi.")
    if defect_rep.unmeasured_labels:
        return review("Có phát hiện ngoài vùng đo, cần kiểm tra: " + ", ".join(defect_rep.unmeasured_labels))
    labels = {c.label for c in defect_rep.by_class if c.views_seen or c.unique_instances}
    if labels & {"nam moc", "thoi hong"}:
        return review("Có dấu hiệu thối hoặc mốc chưa đủ bằng chứng để kết luận.")
    detail = f"{count} hộc ước tính, vùng lỗi ước tính {pct:.2f}%."
    grade = _select_grade(fusion_cfg, count, pct, labels)
    text = ("Không đạt ngưỡng nội bộ. " if grade == fusion_cfg.get("fallback_grade","LOAI")
            else "Phân hạng ngoại quan theo quy tắc nội bộ. ")
    return "ok", grade, [text + detail]


def grade_single_image(cfg, size, locules, defects, coverage):
    """Hạng trên mặt nhìn thấy. Không ghi đè quyết định toàn trái."""
    if not size or size.valid_views != 1 or size.total_views != 1:
        return None, ["Chưa xác định được trái. Hãy chụp rõ một trái trong khung hình."]
    if not coverage or coverage.get("noisy_frames") or coverage.get("distinct_views") != 1:
        return None, ["Vùng trái thiếu chi tiết hoặc bị nhiễu. Hãy thử ảnh rõ hơn."]
    if locules is None or defects is None:
        return None, ["Thiếu đầu ra của mô hình hộc hoặc khuyết tật."]
    if defects.has_severe_defect:
        return "LOAI", ["Phát hiện thối hỏng hoặc nấm mốc vượt ngưỡng cảnh báo ở góc này."]
    labels = {c.label for c in defects.by_class if c.views_seen or c.unique_instances}
    if labels & {"nam moc", "thoi hong"}:
        return None, ["Nghi có thối hỏng hoặc nấm mốc. Hãy chụp lại vùng nghi ngờ."]
    pct = defects.total_defect_pct
    if defects.unmeasured_labels or pct is None or not math.isfinite(pct) or not 0 <= pct <= 100:
        return None, ["Chưa đo đủ vùng lỗi. Hãy chụp rõ cả phần rìa trái."]
    count = locules.visible_max_in_single_view
    tiers = cfg["single_image_grades"]
    limit = max(t["max_defect_pct"] for t in tiers)
    if pct > limit:
        return "LOAI", [f"Vùng hộp lỗi chiếm {pct:.2f}% vùng trái quan sát, vượt mức {limit:g}%."]
    if not count or count < 0:
        return None, ["Chưa thấy hộc ở góc này. Hãy thử góc chụp khác."]
    for tier in tiers:
        minimum = tier["min_visible_locules"]
        maximum = tier["max_defect_pct"]
        if count >= minimum and pct <= maximum:
            return tier["name"], [
                f"Thấy {count} hộc trên vùng trái, vùng hộp lỗi chiếm {pct:.2f}%.",
                f"Ngưỡng thử nghiệm của hạng này là ít nhất {minimum} hộc nhìn thấy và tối đa {maximum:g}% vùng hộp lỗi.",
            ]
    return None, ["Chưa đủ bằng chứng để xếp hạng từ góc này."]


def grade_video(cfg, size, locules, defects, coverage, tracking):
    """Một quyết định cho video có dòng thời gian, kèm lý do, cảnh báo và mã quy tắc."""
    alerts = []
    names = {"nam moc": "nấm mốc", "thoi hong": "thối hỏng",
             "rep sap": "rệp sáp", "gay gai": "gãy gai"}

    def divert(reason):
        return "TACH_RIENG", [reason], alerts, "INVALID_INPUT"

    if not size or not size.valid_views:
        return divert("Chưa xác định được trái trong video.")
    if not locules or not defects:
        return divert("Thiếu đầu ra của mô hình hộc hoặc khuyết tật.")
    if not (coverage and coverage.get("eligible") and tracking and tracking.get("eligible")
            and view_requirements(cfg, size.valid_views, size.total_views)):
        issues = (coverage or {}).get("reasons") or ["Video chưa đáp ứng điều kiện đo toàn vòng."]
        if defects.has_severe_defect:
            alerts.append("Có dấu hiệu lỗi nặng trong video không đủ điều kiện phân hạng.")
        return divert(" ".join(dict.fromkeys(issues)))

    if any(issue.startswith("H") for issue in tracking["issues"]):
        alerts.append("Một số ID hộc thiếu quan sát hoặc chưa qua đủ hai vạch nên không được cộng.")
    for label, name in names.items():
        peaks = [t["peak_confidence"] for t in tracking["tracks"]
                 if t["status"] == "tentative" and t["label"] == label]
        if peaks:
            alerts.append(f"Nghi {name} ở {len(peaks)} ID, điểm cao nhất {max(peaks):.1%}. Không tính vào hạng.")

    if defects.has_severe_defect:
        severe = ", ".join(names.get(x, x) for x in defects.severe_labels_triggered)
        return cfg.get("fallback_grade", "LOAI"), [f"Lỗi nặng đạt ngưỡng xác nhận ({severe})."], alerts, "SEVERE_DEFECT"
    count = locules.locule_count
    if not count or count < 0:
        return divert("Không có lượt qua vạch đủ điều kiện để xác định số hộc.")

    labels = {c.label for c in defects.by_class if c.unique_instances > 0}
    missing = set(defects.unmeasured_labels)
    if not missing.issubset(labels) or labels.intersection({"nam moc", "thoi hong"}):
        return divert("Dữ liệu xác nhận khuyết tật không nhất quán.")
    incomplete = bool(missing)
    area = defects.supported_pct if incomplete else defects.total_defect_pct
    if area is None and not incomplete:
        return divert("Thiếu dữ liệu vùng đo.")
    if area is not None and (not math.isfinite(area) or not 0 <= area <= 100):
        return divert("Tỷ lệ vùng đo không hợp lệ.")

    details = [f"Cỡ {size.size_tier} · {count} hộc · {tracking['confirmed_defects']} ID lỗi đạt ngưỡng."]
    if incomplete:
        alerts.append("Chưa đo đủ diện tích một số vết đã xác nhận. Tỷ lệ lỗi toàn trái được để trống.")
        details.append("Áp dụng quy tắc dự phòng cho lỗi nhẹ. Xét từ hạng I theo số hộc và phần lỗi đã đo.")
        if area:
            details.append(f"Phần lỗi đã đo chiếm {area:.2f}% vùng quan sát.")
    elif labels:
        details.append(f"Vùng lỗi ước tính chiếm {area:.2f}% trên các dải đo.")
    else:
        details.append("Không có ID lỗi đạt ngưỡng xác nhận.")
    if "rep sap" in labels:
        details.append("Rệp sáp đạt ngưỡng theo dõi nên không xét hạng Đặc biệt.")
    grade = _select_grade(cfg, count, area, labels, incomplete=incomplete)
    if grade == cfg.get("fallback_grade", "LOAI"):
        details.append("Số hộc hoặc diện tích lỗi không đạt điều kiện của hạng II.")
    return grade, details, alerts, "PARTIAL_AREA" if incomplete else "STANDARD"
