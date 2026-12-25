"""Mô phỏng hình học để thử bộ đếm, không sử dụng thay cho đánh giá YOLO."""
import json
import math
import sys
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from contracts import RawBox

FRUIT = RawBox(120, 42, 520, 438, .96, 0, "durian")
LOCULES = (0., 72., 144., 216., 288.)
DEFECTS = ((2., .38), (142., .57))  # hai vết gãy gai, một vết đi qua biên đầu/cuối


def projected(theta, sign, phi, v=None):
    rel = (theta-phi+180) % 360-180
    if abs(rel) > 56:
        return None
    x = 320 + sign*200*math.sin(math.radians(rel))
    if v is None:
        width = 68*math.cos(math.radians(rel))
        return RawBox(x-width, 102, x+width, 378, .89, 0, "hoc-sr")
    y = 42 + v*396
    return RawBox(x-9, y-10, x+9, y+10, .8, 0, "gay gai")


def boxes(theta, sign, branch):
    if branch == 0:
        return [FRUIT]
    pool = ([projected(theta, sign, a) for a in LOCULES] if branch == 1
            else [projected(theta, sign, a, v) for a,v in DEFECTS])
    return [b for b in pool if b is not None]


def clip(path, sign=1, fps=30):
    """Vỏ giả lập có hoa văn di chuyển theo sin, vạch chia và hai dấu đỏ."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (640,480))
    if not writer.isOpened():
        raise IOError(path)
    y, x = np.mgrid[0:480, 0:640].astype(np.float32)
    u, v = (x-320)/200, (y-240)/198
    radius = u*u+v*v
    inside = radius <= 1
    offsets = sign*np.degrees(np.arcsin(np.clip(u,-1,1)))
    tex = np.random.default_rng(31).integers(0,100,(52,120),dtype=np.uint8)
    try:
        for i in range(round(3.6*fps)):
            theta = i*100/fps
            phi = (theta-offsets) % 360
            value = tex[(y/10).astype(int), (phi/3).astype(int)%120].astype(float)
            value = value + 70 - 35*radius + 30*np.cos(np.radians(phi*5))
            frame = np.zeros((480,640,3),np.uint8)
            frame[:]=(43,33,20)
            frame[inside] = np.clip(value[inside,None]*[.4,1,.83],0,255)
            frame[inside & (np.abs((phi % 72)-36) < .7)] = (52, 90, 59)
            for a, h in DEFECTS:
                spot = inside & (((phi-a+180)%360-180)**2/6+((y-42-396*h)/9)**2 < 1)
                frame[spot] = (50,42,205)
            cv2.putText(frame, "MO PHONG  |  5 HOC  +  2 VET  |  KHONG PHAI DU LIEU YOLO",
                        (36,466),cv2.FONT_HERSHEY_SIMPLEX,.51,(235,245,250),1,cv2.LINE_AA)
            writer.write(frame)
    finally:
        writer.release()


def run_fixture(pipe, folder, *, sign=1, fps=30, use_video=True, views=18, stride=1, confirmed=True):
    folder.mkdir(exist_ok=True, parents=True)
    source = folder / "simulated.avi"
    clip(source, sign, fps)
    def predicted(branch):
        def predict(vs, batch_size):
            return [boxes(view.source_frame_idx * 100/fps, sign, branch) for view in vs]
        return predict
    with patch.object(pipe.size_adapter, "predict_views", predicted(0)), \
         patch.object(pipe.locule_adapter, "predict_views", predicted(1)), \
         patch.object(pipe.defect_adapter, "predict_views", predicted(2)):
        return pipe.run_with_media(source, output_dir=folder if use_video else None,
                                   num_views=views, video_stride=stride,
                                   full_turn_confirmed=confirmed).report


if __name__ == "__main__":
    from pipeline import Durian360Pipeline
    folder = Path(sys.argv[1])
    report = run_fixture(Durian360Pipeline(warmup=False), folder)
    data = report.to_dict()
    data["input_path"] = "simulated.avi"
    data["simulation"] = dict(model_predictions="synthetic_boxes", true_locules=5, true_defects=2)
    (folder/"report.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(report.grade, report.reasons, report.locules.locule_count, report.tracking["confirmed_defects"])
