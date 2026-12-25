"""Ước lượng vùng ảnh có bằng chứng. Đây không phải phép đo diện tích vỏ thật."""
import math

import cv2
import numpy as np


def surface_extent(track, cfg):
    """Trung vị các biên trên vỏ sau khi quy về góc tương đối với tâm ID."""
    anchor = track["angle_deg"]
    spans = []
    threshold = cfg.get("repeat_by_label",{}).get(track["label"],cfg["min_conf_repeated"])
    for o in track["observations"]:
        if not o["reliable"] or o["confidence"] < threshold:
            continue
        diff = (o["phi"]-anchor+180)%360-180
        if abs(diff)>cfg["area"]["position_tolerance_deg"]:
            continue
        x1,y1,x2,y2 = o["box"]
        u = o["u"]
        du = (x2-x1)/(2*o["radius_px"])
        dv = (y2-y1)/(2*o["height_px"])
        def angle(z):
            return math.degrees(math.asin(max(-1.,min(1.,z))))
        spans.append([diff+angle(u)-angle(u+du), diff+angle(u)-angle(u-du),
                      o["v"]-dv, o["v"]+dv])
    return np.median(spans,axis=0).tolist() if spans else None


def light_patches(bgr, cfg):
    """Bằng chứng màu phụ cho rệp sáp. Nền trắng và vùng phản quang có thể gây nhiễu."""
    hsv = cv2.cvtColor(bgr,cv2.COLOR_BGR2HSV)
    mask = ((hsv[:,:,1] <= cfg['max_saturation']) & (hsv[:,:,2]>=cfg['min_brightness']))
    opened = cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(opened)
    keep = stats[:,cv2.CC_STAT_AREA] >= cfg['min_component_px']
    keep[0] = False
    return keep[labels]


def support_mask(view, track, tracking, bounds, cfg):
    """Chỉ đo phần giao của hộp, vùng đồng thuận qua góc nhìn và dải đang đo."""
    x1,y1,x2,y2 = bounds
    span = track.get("surface_extent")
    if span is None:
        return np.zeros((y2-y1,x2-x1),bool)
    roi = view.fruit_roi
    axis = tracking['axis_px'][view.source_frame_idx]
    x0 = roi.x_center if axis is None else axis
    u = tracking['direction']*(np.arange(x1,x2)+.5-x0)/roi.radius_px
    phi = view.angle_deg-np.degrees(np.arcsin(np.clip(u,-1,1)))
    offsets = (phi-track['angle_deg']+180)%360-180
    v = (np.arange(y1,y2)+.5-roi.y1)/roi.height_px
    mask = np.outer((v>=span[2]) & (v<=span[3]),(offsets>=span[0]) & (offsets<=span[1]))
    if track['label']=='rep sap':
        mask &= light_patches(view.image[y1:y2,x1:x2],cfg['area'])
    return mask
