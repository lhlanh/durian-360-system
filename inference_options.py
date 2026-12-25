"""Suy luận video theo vùng trái tùy chọn, luôn trả hộp về ảnh gốc."""
from dataclasses import replace
import math
import numpy as np


def predict_regions(adapter, views, regions, batch_size, use_crop=False, thresholds=None):
    if not views:
        return []
    if not use_crop and not thresholds:
        return adapter.predict_views(views, batch_size=batch_size)
    inputs, origins = [], []
    for view in views:
        roi = regions.get(view.source_frame_idx)
        image = view.image
        x = y = 0
        if use_crop and roi is not None and roi.source == 'detected':
            left, top = max(0,int(roi.padded_x1)), max(0,int(roi.padded_y1))
            right, bottom = math.ceil(roi.padded_x2), math.ceil(roi.padded_y2)
            if min(right-left, bottom-top) >= 32:
                image = np.ascontiguousarray(image[top:bottom,left:right])
                x,y = left,top
        inputs.append(replace(view,image=image))
        origins.append((x,y))
    outputs = adapter.predict_views(inputs,batch_size=batch_size)
    if len(outputs) != len(inputs) or any(boxes is None for boxes in outputs):
        raise ValueError("Thiếu dự đoán vùng trái.")
    return [[replace(b,x1=b.x1+x,y1=b.y1+y,x2=b.x2+x,y2=b.y2+y)
             for b in boxes if b.conf >= (thresholds or {}).get(b.label,0)]
            for (x,y),boxes in zip(origins,outputs)]
