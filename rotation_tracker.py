"""Theo dõi hộp YOLO trên một vòng, dùng thời gian và hệ tọa độ gắn với vỏ."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from statistics import median

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.ndimage import median_filter, gaussian_filter1d

from motion import stabilize
from contracts import RawBox, LoculeCluster, LoculeReport, DefectInstance


def rotation_clock(raw, cfg):
    """Góc không cuộn để phân biệt đoạn kết clip và một lượt quay mới."""
    speed, period = cfg["speed_deg_s"], cfg["turn_seconds"]
    if not (0 < speed and 0 < period and math.isclose(speed * period, 360, abs_tol=1e-6)):
        raise ValueError("Tốc độ góc nhân thời gian một vòng phải bằng 360°.")
    if not 0 < cfg["band_radius"] < 1 or not 0 <= cfg["tolerance_frames"] <= 1:
        raise ValueError("Dải đếm hoặc dung sai khung không hợp lệ.")
    pts, fps = raw["pts"], raw["fps"]
    n = len(pts)
    has_fps = math.isfinite(fps) and fps > 0
    has_pts = (all(math.isfinite(x) for x in pts)
               and all(a < b for a, b in zip(pts, pts[1:])))
    if not has_fps:
        fps = 1 / median(np.diff(pts)) if has_pts else 24.
    seconds = [x-pts[0] for x in pts] if has_pts else [i/fps for i in range(n)]
    dt = float(median(np.diff(seconds)))
    duration = seconds[-1]+dt
    reasons = []
    if not has_pts and (not has_fps or len(set(pts)) > 1):
        reasons.append("Mốc thời gian của video không hợp lệ. Góc chỉ để tham khảo.")
    if max(np.diff(seconds)) * speed > cfg["max_gap_deg"]:
        reasons.append("Khoảng cách thời gian giữa hai khung quá lớn để theo dõi liên tục.")
    if abs(duration-period) > cfg["tolerance_frames"] / fps + 1e-6:
        reasons.append(f"Video dài {duration:.3f} s, cần {period:g} s cho một vòng ở {speed:g}°/s.")
    return dict(fps=float(fps), time_source="pts" if has_pts else "fps",
                duration_s=round(duration, 5), turn_seconds=period, speed_deg_s=speed,
                sweep_deg=round(duration*speed, 3), timing_ok=not reasons, reasons=reasons,
                angles=[round(t*speed, 6) for t in seconds])


def delta(a, b):
    """Khoảng cách có dấu trên đường tròn."""
    return (a - b + 180) % 360 - 180


def iou(a, b):
    w = max(0, min(a.x2, b.x2)-max(a.x1, b.x1))
    h = max(0, min(a.y2, b.y2)-max(a.y1, b.y1))
    return w*h / max(1., a.area+b.area-w*h)


def filter_boxes(roi, boxes):
    if roi is None:
        return []
    kept = []
    for box in sorted(boxes, key=lambda b: -b.conf):
        if roi.contains(box.cx, box.cy) and not any(
                b.label == box.label and iou(b, box) >= .80 for b in kept):
            kept.append(replace(box, track_id=None))
    return kept


def tracking_axis(rois, clock, cfg):
    """Trục cho phép chiếu và vạch đếm. Hộp YOLO gốc vẫn dùng để đo cỡ và lọc nền."""
    present = sorted(i for i,r in rois.items() if r is not None and r.source == "detected")
    if len(present) < 3 or not clock["timing_ok"]:
        return rois, {}
    px = cfg.get("axis_x_px")
    ids = sorted(i for i,r in rois.items() if r is not None)
    values = [rois[i].x_center for i in present]
    if px is not None:
        if not np.isfinite(px) or not all(rois[i].x1 < px < rois[i].x2 for i in present):
            raise ValueError("Trục đã hiệu chuẩn nằm ngoài hộp trái.")
        smooth = np.full(len(ids),float(px))
    else:
        actual = np.interp(ids, present, values)
        sigma = max(.5,min(12.,cfg['axis_sigma_deg']*clock['fps']/clock['speed_deg_s']))
        smooth = gaussian_filter1d(median_filter(actual,2*round(sigma)+1,mode="nearest"),
                                  sigma, mode="nearest")
    axes = dict(zip(ids,map(float,smooth)))
    adjusted = dict(rois)
    for i,x in axes.items():
        r = rois[i]
        adjusted[i] = replace(r, x1=x-r.radius_px, x2=x+r.radius_px)
    return adjusted, axes


def normalized(box, roi):
    return (box.cx - roi.x_center) / roi.radius_px


def infer_direction(locules, rois, angles, fallback):
    # Chiều dịch chuyển ngang trong ảnh, độc lập với quy ước CW của động cơ.
    shifts = []
    prev = None
    for i in sorted(locules):
        r = rois[i]
        if r is None or r.source != "detected":
            continue
        centers = [normalized(b, r) for b in locules[i] if abs(normalized(b, r)) < .82]
        if not centers:
            continue
        if prev is not None:
            last, xs = prev
            step = angles[i]-angles[last]
            if 0 < step <= 14:
                a, b = linear_sum_assignment(np.abs(np.subtract.outer(xs, centers)))
                for ia, ib in zip(a, b):
                    drift = (centers[ib]-xs[ia])/math.radians(step)
                    if .12 < abs(drift) < 2.0:
                        shifts.append(drift)
        prev = i, centers
    if len(shifts) >= 4 and abs(sum(np.sign(shifts))) >= len(shifts)*.3:
        return (1 if median(shifts) > 0 else -1), "motion"
    return fallback(), "keyframes"


@dataclass
class Hit:
    frame: int
    theta: float
    box: RawBox
    u: float      # trục ngang chuẩn hóa, tăng theo chiều chuyển động
    v: float
    phi: float    # vị trí trên vỏ, tròn 0..360
    reliable: bool
    radius: float = 1.
    flow: tuple | None = None
    filtered: tuple | None = None


def surface_angle(hits):
    # Trung vị gần tâm ít chịu ảnh hưởng của sai số hình chiếu ở rìa.
    central = [h for h in hits if abs(h.u) <= .65] or hits
    ref = central[0].phi
    return (ref + median(delta(h.phi, ref) for h in central)) % 360


def matches(costs):
    if costs.size:
        rows, cols = linear_sum_assignment(costs)
        for i, j in zip(rows, cols):
            if costs[i, j] < 1e4:
                yield int(i), int(j)


def residual(a, b):
    """Sai số dịch chuyển giữa hai lần phát hiện, theo bán kính của trái."""
    if a.flow is None or b.frame != a.frame+1:
        return None
    return math.hypot(b.box.cx-a.box.cx-a.flow[0],
                      b.box.cy-a.box.cy-a.flow[1]) / a.radius


def discontinuity(a, b, cfg):
    step = (b.theta-a.theta) % 360
    err = residual(a, b)
    if err is not None and err > cfg["max_residual_radius"]:
        return True
    # Tâm chiếu trên trái không thể đi xa hơn độ dài cung, cộng dung sai YOLO.
    return abs(b.u-a.u) > math.radians(step) + cfg["max_residual_radius"]


def associate(by_frame, rois, angles, sign, cfg, defect, *, preview=False, flow=None):
    """Ghép một-một theo góc, cao độ và vị trí dự báo. ID chỉ sống trong clip này."""
    tracks = []
    active = []
    for i, boxes in sorted(by_frame.items()):
        r = rois[i]
        if not boxes or r is None:
            continue
        theta = angles[i]
        hits = []
        for box in boxes:
            u = sign * normalized(box, r)
            phi = (theta - math.degrees(math.asin(max(-1., min(1., u))))) % 360
            hits.append(Hit(i, theta, box, u, (box.cy-r.y1)/r.height_px, phi,
                            r.source == "detected" and abs(u) <= 1, r.radius_px,
                            flow.get((i,box.label,box.x1,box.y1,box.x2,box.y2)) if flow else None))
        active = [t for t in active if theta-t[-1].theta <= cfg["max_gap_deg"]]
        costs = np.full((len(active), len(hits)), 1e5)
        vmax = cfg["max_height_diff"] if defect else .35
        for k, t in enumerate(active):
            last = t[-1]
            # Khi clip không đúng chu kỳ, chỉ theo dõi bằng vị trí gần nhất
            # và độ giao hộp. Không ép vật thể phải quay theo góc danh định.
            if preview:
                for j, h in enumerate(hits):
                    gap = theta - last.theta
                    dx, dv = abs(h.u-last.u), abs(h.v-last.v)
                    if (h.box.label == last.box.label and dv <= vmax and
                            dx <= min(.45, .16+math.radians(gap)*1.4)):
                        costs[k, j] = dx*4 + dv/vmax + 1 - iou(last.box, h.box) + gap*.025
                continue
            phi = surface_angle(t[-10:])
            offset = delta(theta, phi)
            if abs(offset) > 105:
                continue
            predicted = math.sin(math.radians(offset))
            for j, h in enumerate(hits):
                if h.box.label != last.box.label:
                    continue
                if discontinuity(last, h, cfg):
                    continue
                motion_cost = residual(last,h) or 0.
                da = abs(delta(h.phi, phi))
                dv = abs(h.v - median(x.v for x in t[-5:]))
                dx = abs(predicted-h.u)
                limit = cfg["match_deg"] * (1.6 if abs(h.u) > .8 else 1.)
                if da <= limit and dv <= vmax and dx <= .32:
                    costs[k, j] = (da/limit + dv/vmax + dx*3 + 3*motion_cost + .055*(theta-last.theta) +
                                   .25*(1-iou(last.box, h.box)))
        used = set()
        for k, j in matches(costs):
            active[k].append(hits[j])
            used.add(j)
        for j, h in enumerate(hits):
            if j not in used:
                t = [h]
                tracks.append(t)
                active.append(t)
    return tracks


def join_segments(tracks, cfg, defect, wrap):
    """Nối lại đoạn mất dấu và đầu/cuối vòng. Không gộp hai ID cùng xuất hiện."""
    tracks = list(tracks)
    joins = set()
    # Chỉ ghép các đoạn rời nhau, có vị trí trên vỏ phù hợp và thứ tự chuyển động đúng.
    for seam in ([False, True] if wrap else [False]):
        if len(tracks) < 2:
            break
        info = [(surface_angle(t), median(h.v for h in t)) for t in tracks]
        edges = []
        for j, b in enumerate(tracks):
            if seam and b[0].theta > 95:
                continue
            for i in range(len(tracks)-1 if seam else j-1, -1, -1):
                a = tracks[i]
                if not seam and b[0].theta - a[0].theta > 200:
                    break
                if i == j or a[0].box.label != b[0].box.label:
                    continue
                gap = b[0].theta + (360 if seam else 0) - a[-1].theta
                if not 0 < gap <= 75 or b[0].u < a[-1].u - .14:
                    continue
                if discontinuity(a[-1], b[0], cfg):
                    continue
                da = abs(delta(info[i][0], info[j][0]))
                dv = abs(info[i][1]-info[j][1])
                if da <= cfg["reid_deg"] and dv <= (cfg["max_height_diff"]*.7 if defect else .24):
                    edges.append((da + 40*dv + .15*gap, i, j))
        for _, i, j in sorted(edges):
            a, b = tracks[i], tracks[j]
            if not a or not b or id(a) in joins or id(b) in joins:
                continue
            if b[0].theta + (360 if seam else 0) <= a[-1].theta:
                continue
            if discontinuity(a[-1], b[0], cfg):
                continue
            if abs(delta(surface_angle(a), surface_angle(b))) > cfg["reid_deg"]:
                continue
            if set(h.frame for h in a).intersection(h.frame for h in b):
                continue
            if seam:
                # Duyệt theo vòng từ cuối video về đầu.
                joins.add(id(a))
            a.extend(b)
            tracks[j] = []
        tracks = sorted((t for t in tracks if t), key=lambda t: t[0].frame)
    return [(t, id(t) in joins) for t in tracks]


def crossing(hits, cfg, *, defect=False):
    """Kiểm tra bằng quan sát thật. Hộp dự báo không tự tạo lượt qua vạch."""
    band = cfg["band_radius"]
    gate = previous = None
    support = 0
    for h in hits:
        if not h.reliable:
            continue
        gap_limit = cfg["max_gap_deg"] if defect else min(cfg["max_gap_deg"],cfg["gate_gap_deg"])
        if previous and ((h.theta-previous.theta) % 360 > gap_limit+1e-6
                         or discontinuity(previous,h,cfg)):
            gate = None
        previous = h
        if not defect and h.box.conf < cfg["min_crossing_conf"]:
            continue
        if h.u <= -band:
            gate, support = h, 1
        elif gate is not None:
            support += 1
            travel = (h.theta-gate.theta) % 360
            if travel > cfg["max_crossing_deg"]:
                gate = None
            elif h.u >= band and travel > 0:
                # Một lần vượt chậm chỉ hợp lệ khi có bằng chứng xuyên suốt.
                if travel <= cfg["max_gap_deg"] or support >= 1+math.ceil(travel/8):
                    return h.frame
                gate = None
    return None


def weak_split(a,b,theta,t,cfg):
    """Kiểm tra hộp yếu trùng lúc chuyển ID, bảo vệ hai hộc có bằng chứng độc lập."""
    left, right = ({h.frame:h for h in hits} for hits in (a,b))
    common = left.keys() & right.keys()
    if len(common) != 1:
        return None
    k = next(iter(common))
    weak, strong = sorted([left[k],right[k]], key=lambda h:h.box.conf)
    if (weak.box.conf >= cfg["weak_overlap_conf"] or strong.box.conf < cfg["min_crossing_conf"]
            or iou(weak.box,strong.box) < cfg["overlap_iou"]):
        return None
    # So sánh vị trí trên vỏ ngay quanh vạch, tránh sai số chiếu ở hai mép.
    span = cfg["duplicate_event_deg"]
    if max(abs(delta(weak.theta,x)) for x in (theta,t)) > 2*span:
        return None
    near = [[h for h in group if h.reliable and h.box.conf >= cfg["min_crossing_conf"]
             and abs(delta(h.theta,x)) <= span] for group,x in ((a,theta),(b,t))]
    if min(map(len,near)) < 2:
        return None
    x,y = near
    if (abs(delta(surface_angle(x),surface_angle(y))) > span*1.25 or
        abs(median(h.v for h in x)-median(h.v for h in y)) > .1):
        return None
    return weak


def reconcile_crossings(groups, cfg, log=None):
    """Ghép những ID đứt xen kẽ nếu cùng lần qua vạch và cùng vị trí trên vỏ."""
    groups = list(groups)
    candidates = []
    for i, (hits, _) in enumerate(groups):
        valid = [h for h in hits if h.reliable]
        if len(valid) < cfg["min_locule_hits"]:
            continue
        event = crossing(hits, cfg)
        if event is not None:
            theta = next(h.theta for h in hits if h.frame == event)
            candidates.append((i, surface_angle(valid), theta))
    for index, (i, phi, theta) in enumerate(candidates):
        if not groups[i]:
            continue
        for j, other, t in candidates[index+1:]:
            if not groups[j] or abs(delta(theta,t)) > cfg["duplicate_event_deg"]:
                continue
            a, seam_a = groups[i]
            b, seam_b = groups[j]
            shared = {h.frame for h in a}.intersection(h.frame for h in b)
            weak = weak_split(a,b,theta,t,cfg) if shared else None
            if shared and weak is None:
                continue
            if not shared and max(abs(delta(phi,other)),abs(delta(theta,t))) > cfg["reid_deg"]:
                continue
            merged = sorted((h for h in a+b if h is not weak), key=lambda h: delta(h.theta,phi))
            if any(discontinuity(x,y,cfg) for x,y in zip(merged,merged[1:])):
                continue
            if crossing(merged,cfg) is not None:
                if weak is not None:
                    weak.box.track_status = "suppressed"
                if log is not None:
                    log.append(dict(events_deg=[theta,t], overlap_frame=weak.frame if weak else None,
                                    discarded_conf=round(weak.box.conf,4) if weak else None))
                groups[i] = (merged, seam_a or seam_b)
                groups[j] = None
                break
    return [g for g in groups if g]


def independent_views(hits, separation):
    accepted = []
    for h in hits:
        if h.reliable and all(abs(delta(h.theta, a)) >= separation for a in accepted):
            accepted.append(h.theta)
    return len(accepted)


def defect_support(hits, cfg, defect_cfg):
    """Kiểm tra vết lặp có cùng vị trí trên vỏ và di chuyển đúng chiều."""
    if not hits:
        return 0, False
    phi = surface_angle(hits)
    inliers = [h for h in hits if abs(delta(h.phi,phi)) <= cfg["reid_deg"]]
    separation = defect_cfg["min_angle_sep_deg"]
    n = independent_views(inliers, separation)
    if n < 2 or len(inliers) < len(hits)*defect_cfg["min_consistent_fraction"]:
        return n, False
    # Các điểm đã sắp theo thứ tự quay, gồm cả nối cuối vòng tới đầu vòng.
    drift = [b.u-a.u for i,a in enumerate(inliers) for b in inliers[i+1:]
             if separation <= (b.theta-a.theta)%360 < 180]
    return n, bool(drift and median(drift) > 0)


def track_video(clock, rois, locules, defects, sign, direction_source, cfg, defect_cfg, eligible, *, flow=None):
    """Theo dõi các hộp đã lọc theo vùng trái, lưu cả các quan sát chưa đủ căn cứ."""
    eligible = bool(eligible and clock["timing_ok"])
    angles = clock["angles"]
    rois, axes = tracking_axis(rois, clock, cfg)
    meta = dict(clock, direction=sign, direction_source=direction_source,
                band_radius=cfg["band_radius"], eligible=eligible, tracks=[], reconciled=[],
                axis_px=[round(axes[i],3) if i in axes else None for i in range(len(angles))],
                axis_method=("fixed" if cfg.get("axis_x_px") is not None else "smoothed") if axes else "raw")
    clusters, confs, issues = [], [], []
    for defect, boxes in [(False, locules), (True, defects)]:
        provisional = associate(boxes, rois, angles, sign, cfg, defect, preview=not clock["timing_ok"], flow=flow)
        groups = (join_segments(provisional, cfg, defect, eligible)
                  if clock["timing_ok"] else [(t, False) for t in provisional])
        groups.sort(key=lambda pair: min(h.frame for h in pair[0]))
        if not defect and eligible:
            groups = reconcile_crossings(groups, cfg, meta["reconciled"])
            def event_order(group):
                hits = group[0]
                event = crossing(hits, cfg)
                if event is not None and sum(h.reliable for h in hits) >= cfg["min_locule_hits"]:
                    return (0, event)
                return (1, min(h.frame for h in hits))
            groups.sort(key=event_order)
        for n, (hits, seam) in enumerate(groups, 1):
            track_id = ("D" if defect else "H") + f"{n:02d}"
            label = hits[0].box.label
            for h in hits:
                h.box.track_id = track_id
            good = [h for h in hits if h.reliable]
            phi = round(surface_angle(good or hits), 2) % 360
            cross = crossing(hits, cfg, defect=defect)
            if not defect:
                stabilize(hits)
            peak = max(h.box.conf for h in hits)
            independent = independent_views(hits, defect_cfg["min_angle_sep_deg"])
            if defect:
                severe = label in defect_cfg["severe_classes"]
                threshold = defect_cfg.get("repeat_by_label",{}).get(label,defect_cfg["min_conf_repeated_severe" if severe else "min_conf_repeated"])
                strong = severe and any(h.box.conf >= defect_cfg["min_conf_single_view_severe"] for h in good)
                credible = [h for h in good if h.box.conf >= threshold]
                independent, stable = defect_support(credible, cfg, defect_cfg)
                required = defect_cfg["min_views_for_severe"] if severe else 2
                passed = strong or (stable and len(credible) >= cfg["min_defect_hits"] and independent >= required)
                if not passed:
                    issues.append(f"{track_id} chưa đủ quan sát nhất quán để xác nhận vết lỗi.")
            else:
                passed = len(good) >= cfg["min_locule_hits"] and cross is not None
                if not passed and any(abs(h.u) <= .25 and h.box.conf >= cfg["min_crossing_conf"] for h in good):
                    issues.append(f"{track_id} chưa đi qua đủ hai vạch hoặc thiếu quan sát.")
                if passed and eligible:
                    scores = [h.box.conf for h in good]
                    confs.extend(scores)
                    clusters.append(LoculeCluster(n, phi, len(good), round(float(np.mean(scores)), 3)))
            status = "preview" if not eligible else ("confirmed" if passed else "tentative")
            meta["tracks"].append(dict(
                id=track_id, label=label, status=status, angle_deg=phi,
                v_norm=round(median(h.v for h in hits), 4), hits=len(hits),
                independent_views=independent, peak_confidence=float(peak),
                stable_defect_motion=stable if defect else None,
                flow_hits=sum(h.flow is not None for h in hits),
                crossing_frame=cross, joined_seam=seam,
                observations=[dict(frame=h.frame, u=round(h.u, 4), v=round(h.v, 4),
                                   phi=round(h.phi, 2), confidence=round(h.box.conf, 4),
                                   reliable=h.reliable, radius_px=round(h.radius,3),
                                   height_px=round(rois[h.frame].height_px,3),
                                   flow_px=[round(z,2) for z in h.flow] if h.flow else None,
                                   display_box=[round(z,2) for z in h.filtered] if h.filtered else None,
                                   box=[round(z, 2) for z in
                                   (h.box.x1,h.box.y1,h.box.x2,h.box.y2)])
                              for h in sorted(hits, key=lambda x:x.frame)]
            ))
            # Không thay tọa độ gốc bằng hộp đã làm mượt khi đo và lọc ROI.
            for h in hits:
                h.box.track_status = status
                h.box.display_box = h.filtered
    for i,boxes in locules.items():
        locules[i][:] = [b for b in boxes if b.track_status != "suppressed"]
    meta["motion_method"] = "Lucas-Kanade + Kalman" if flow else "Kalman"
    meta["association"] = "angular" if clock["timing_ok"] else "local_preview"
    meta["issues"] = issues if eligible else []
    meta["confirmed_locules"] = len(clusters) if eligible else None
    meta["confirmed_defects"] = sum(t["id"].startswith("D") and t["status"] == "confirmed"
                                    for t in meta["tracks"]) if eligible else None
    report = LoculeReport("tracking_line_crossing", meta["confirmed_locules"],
                          max(map(len, locules.values()), default=0), sign, clusters,
                          round(float(np.mean(confs)), 3) if confs else 0.)
    return report, meta


def defect_instances(meta, observations, measured_boxes):
    """Gắn phép đo diện tích trên từng dải với ID vật lý của vết."""
    measured = {b.track_id for view, boxes in observations for b in boxes
                if (view.source_frame_idx, id(b)) in measured_boxes}
    result = []
    for t in meta["tracks"]:
        if not t["id"].startswith("D"):
            continue
        t["measured"] = t["id"] in measured
        result.append(DefectInstance(int(t["id"][1:]), t["label"], t["angle_deg"],
                                     t["v_norm"], t["independent_views"], t["peak_confidence"],
                                     t["measured"], t["status"] == "confirmed"))
    return result
