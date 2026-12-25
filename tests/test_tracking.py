"""Kiểm tra cơ khí giả định, tách dữ liệu chuẩn tổng hợp khỏi suy luận YOLO."""
import json
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import yaml

from rotation_fixture import ROOT, FRUIT, projected, boxes, run_fixture
from contracts import FruitROI
from rotation_tracker import rotation_clock, track_video, filter_boxes, infer_direction
from pipeline import Durian360Pipeline

CFG = yaml.safe_load((ROOT/"config.yaml").read_text())
T = CFG["tracking"]
ROI = FruitROI(120,42,520,438,96,20,544,460,.96,"detected")


def clock(n=108, fps=30):
    return rotation_clock(dict(pts=[i/fps for i in range(n)], fps=fps), T)


def fixed(x, label="hoc-sr", y=230):
    return replace(FRUIT, label=label, x1=x-10, x2=x+10, y1=y-20, y2=y+20, conf=.55)


def run_tracks(l, d, sign=1, eligible=True, timing=None):
    rois = {i:ROI for i in set(l)|set(d)}
    return track_video(timing or clock(), rois, l, d, sign, "test", T, CFG["defect"], eligible)


class TestTracking(unittest.TestCase):
    def test_clock_and_frame_rounding(self):
        for fps in (24, 25, 29.97, 30, 50, 60):
            with self.subTest(fps=fps):
                c = clock(round(3.6*fps), fps)
                self.assertTrue(c["timing_ok"])
                self.assertAlmostEqual(c["angles"][3], 300/fps, places=5)
        self.assertAlmostEqual(clock()["angles"][-1], 356.666667)
        self.assertFalse(clock(64,24)["timing_ok"])
        self.assertFalse(clock(216,30)["timing_ok"])
        self.assertEqual(clock(64,24)["angles"][-1], 262.5)

    def test_pts_priority_fallback_and_invalid_config(self):
        raw = dict(fps=30, pts=[2+i/30 for i in range(108)])
        raw["pts"][6] += .01
        self.assertEqual(rotation_clock(raw,T)["angles"][6],21)
        raw["pts"][6] = 0.
        self.assertFalse(rotation_clock(raw,T)["timing_ok"])
        raw["pts"] = [0.]*108
        self.assertTrue(rotation_clock(raw,T)["timing_ok"])
        raw["fps"] = 0.
        self.assertFalse(rotation_clock(raw,T)["timing_ok"])
        with self.assertRaises(ValueError):
            rotation_clock(raw, dict(T, speed_deg_s=101))

    def test_direction_and_reidentification_both_ways(self):
        for sign in (-1, 1):
            for fps in (24, 25, 30, 60):
                with self.subTest(sign=sign, fps=fps):
                    c = clock(round(3.6*fps), fps)
                    l = {i:boxes(a,sign,1) for i,a in enumerate(c["angles"])}
                    d = {i:boxes(a,sign,2) for i,a in enumerate(c["angles"])}
                    estimated, _ = infer_direction(l, {i:ROI for i in l}, c["angles"], lambda:0)
                    self.assertEqual(estimated, sign)
                    lr,m = run_tracks(l,d,sign,timing=c)
                    self.assertEqual(lr.locule_count,5)
                    self.assertEqual(m["confirmed_defects"],2)
                    self.assertEqual(len(m["tracks"]),7)
                    self.assertEqual(sum(t["joined_seam"] for t in m["tracks"]),2)
                    self.assertEqual(l[0][0].track_id,l[len(l)-1][0].track_id)
                    self.assertEqual(d[0][0].track_id,d[len(d)-1][0].track_id)

    def test_dropped_frames_and_noisy_boxes(self):
        rng = np.random.default_rng(12)
        l = {}
        for i,a in enumerate(clock()["angles"]):
            l[i] = []
            for b in boxes(a,1,1):
                if i in (0,1,21,22,23,44,66) or i%17 == 0:
                    continue
                dx = float(rng.normal(0,2))
                l[i].append(replace(b,x1=b.x1+dx,x2=b.x2+dx))
        lr,m = run_tracks(l,{})
        self.assertEqual(lr.locule_count,5)
        self.assertEqual(len(m["tracks"]),5)

    def test_confirmed_only_once_on_gate_jitter(self):
        l = {i:[fixed(x)] for i,x in enumerate([290,312,318,325,334,311,333,349])}
        lr,m = run_tracks(l,{})
        self.assertEqual(lr.locule_count,1)
        self.assertEqual(len(m["tracks"]),1)
        self.assertEqual(m["tracks"][0]["crossing_frame"],4)

    def test_wrong_duration_preserves_stationary_ids_only_for_preview(self):
        c = clock(64, 24)
        l = {i:[fixed(250+i*.6), fixed(397+i*.6)] for i in range(20)}
        lr,m = run_tracks(l,{},timing=c,eligible=True)
        self.assertFalse(m["eligible"])
        self.assertEqual(len(m["tracks"]),2)
        self.assertEqual(l[1][0].track_id, l[13][0].track_id)
        self.assertIsNone(lr.locule_count)
        self.assertFalse(any(t["joined_seam"] for t in m["tracks"]))

    def test_wrong_direction_and_static_not_counted(self):
        for xs in ([300,308,314,318,319], [341,332,324,310,300], [320]*20, [310,330]*4):
            lr,m = run_tracks({i:[fixed(x)] for i,x in enumerate(xs)}, {})
            self.assertEqual(lr.locule_count,0)

    def test_tentative_and_unconfirmed(self):
        lr,m = run_tracks({1:[fixed(295)],2:[fixed(342)]},{4:[fixed(320,"gay gai")]})
        self.assertEqual(lr.locule_count,0)
        self.assertEqual(m["confirmed_defects"],0)
        self.assertTrue(m["issues"])
        lr,m = run_tracks({i:boxes(a,1,1) for i,a in enumerate(clock()["angles"])},
                          {},eligible=False)
        self.assertIsNone(lr.locule_count)
        self.assertTrue(all(t["status"]=="preview" for t in m["tracks"]))

    def test_same_angle_two_heights_and_two_labels(self):
        d = {}
        for i in range(10,24):
            b = projected(i*100/30,1,54,.36, )
            d[i] = filter_boxes(ROI,[b,b,replace(b,y1=b.y1+90,y2=b.y2+90),
                                     replace(b,label="rep sap")])
        _,m=run_tracks({},d)
        self.assertEqual(m["confirmed_defects"],3)
        self.assertEqual(len(m["tracks"]),3)
        for t in m["tracks"]:
            self.assertEqual(t["hits"],14)

    def test_nearby_locules_visible_together(self):
        l = {}
        for i,a in enumerate(clock()["angles"]):
            l[i] = [b for p in (70,90) if (b:=projected(a,1,p))]
            if i%2:
                l[i].reverse()
        lr,m=run_tracks(l,{})
        self.assertEqual(lr.locule_count,2)
        self.assertEqual(len(m["tracks"]),2)

    def test_lost_before_crossing_no_invented_pass(self):
        l = {i:[projected(i*100/30,1,90)] for i in (18,19,20,34,35,36)}
        lr,m=run_tracks(l,{})
        self.assertEqual(lr.locule_count,0)
        self.assertEqual(len(m["tracks"]),1)

    def test_multi_fps_pipeline_render_tracking(self):
        pipe=Durian360Pipeline(warmup=False)
        with tempfile.TemporaryDirectory() as tmp:
            for sign, fps, stride, n in [(1,30,1,18),(-1,24,2,12),(1,25,3,24)]:
                with self.subTest(sign=sign, fps=fps):
                    folder=Path(tmp)
                    r=run_fixture(pipe,folder,sign=sign,fps=fps,stride=stride,views=n,
                                  use_video=(fps==30))
                    self.assertEqual(r.locules.locule_count,5)
                    self.assertEqual(r.tracking["confirmed_defects"],2)
                    self.assertEqual(r.defects.by_class[0].unique_instances,2)
                    self.assertEqual(len(r.defects.instances),2)
                    self.assertEqual(r.locules.rotation_sign_used,sign)
                    self.assertEqual({e["track_id"] for e in r.defects.evidence},{"D01","D02"})
                    self.assertEqual(r.grade,"HANG_DAC_BIET")
                    self.assertEqual(r.grade,r.display_grade)
                    self.assertEqual(r.to_dict()["grade"],r.grade)
                    self.assertFalse(r.grade_ceiling)
                    self.assertIsNone(r.preliminary_grade)
                    json.dumps(r.to_dict(),allow_nan=False)
                    if fps==30:
                        cap=cv2.VideoCapture(str(folder/"annotated.mp4"))
                        self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),108)
                        self.assertTrue(cap.read()[0])
                        cap.release()
            r=run_fixture(pipe,folder,use_video=False,confirmed=False)
            self.assertIsNone(r.locules.locule_count)
            self.assertIsNone(r.tracking["confirmed_defects"])
            self.assertEqual(r.grade,"TACH_RIENG")
            self.assertEqual(r.decision_rule,"INVALID_INPUT")


if __name__ == "__main__":
    unittest.main()
