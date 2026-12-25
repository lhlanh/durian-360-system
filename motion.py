"""Optical flow cục bộ và bộ lọc Kalman cho hộp quan sát được."""
from __future__ import annotations

import cv2
import numpy as np


class PeelMotion:
    """Giữ một ảnh xám nhỏ. Đo từ khung trước đến khung hiện tại, không nội suy hộp."""

    def __init__(self):
        self.prev = None
        self.motion = {}

    def add(self, i, frame, boxes):
        h, w = frame.shape[:2]
        scale = min(1., 512 / max(h, w))
        gray = cv2.cvtColor(cv2.resize(frame, None, fx=scale, fy=scale,
                                        interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        if self.prev is not None:
            j, last, targets = self.prev
            if j+1 == i and targets and last.shape == gray.shape:
                self._measure(j, last, gray, targets, scale)
        self.prev = i, gray, boxes

    def _measure(self, frame, last, gray, boxes, scale):
        points, slices = [], []
        count = 0
        for b in boxes:
            # Chỉ dùng lõi hộp để giảm ảnh hưởng của hộc lân cận và nền.
            x, y = round(b.cx*scale), round(b.cy*scale)
            dx = max(5, round(.22*b.width*scale))
            dy = max(5, round(.25*b.height*scale))
            left, top = max(0,x-dx), max(0,y-dy)
            patch = last[top:y+dy, left:x+dx]
            if min(patch.shape) < 5:
                continue
            corners = cv2.goodFeaturesToTrack(patch, 45, .02, 4)
            if corners is None or len(corners) < 5:
                continue
            corners += np.float32([left, top])
            points.append(corners)
            slices.append((b, slice(count, count+len(corners))))
            count += len(corners)
        if not points:
            return
        src = np.concatenate(points)
        kw = dict(winSize=(21,21), maxLevel=3)
        dst, fwd, _ = cv2.calcOpticalFlowPyrLK(last, gray, src, None, **kw)
        back, rev, _ = cv2.calcOpticalFlowPyrLK(gray, last, dst, None, **kw)
        valid = ((np.linalg.norm(src-back, axis=2) <= 1) & (fwd > 0) & (rev > 0))
        for b, sl in slices:
            d = (dst[sl]-src[sl])[valid[sl]]
            if len(d) < max(5, .4*(sl.stop-sl.start)):
                continue
            shift = np.median(d, axis=0)
            if np.median(np.linalg.norm(d-shift,axis=1)) <= 3:
                self.motion[frame, b.label, b.x1, b.y1, b.x2, b.y2] = tuple(map(float, shift/scale))


def stabilize(hits):
    """Kalman diagonal (cx,cy,w,h), điều khiển bằng chuyển động, nhiễu theo độ tin cậy."""
    state = None
    last = None
    for h in hits:
        b = h.box
        z = np.array([b.cx, b.cy, b.width, b.height])
        scale = np.maximum([b.width, b.height, b.width, b.height], 1.)
        noise = (scale * np.array([.075,.035,.16,.07]) / max(.3,b.conf))**2
        if last is None or h.frame != last.frame+1:
            state, variance = z, noise
        else:
            flow = last.flow
            if flow is not None:
                state[:2] += flow
            # Tăng bất định khi không đo được chuyển động bề mặt.
            uncertainty = [.06 if flow else .18, .025, .085, .04]
            variance += (scale*uncertainty)**2
            gain = variance / (variance + noise)
            state += gain*(z-state)
            variance *= 1-gain
            # Giới hạn sai lệch sau khi bị che hoặc sát mép trái.
            bound = scale*np.array([.14,.09,.22,.14])
            state = np.clip(state, z-bound, z+bound)
        cx,cy,w,hh = map(float,state)
        h.filtered = (max(0.,cx-w/2), max(0.,cy-hh/2), cx+w/2, cy+hh/2)
        last = h
