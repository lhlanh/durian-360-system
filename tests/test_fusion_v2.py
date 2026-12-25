"""Kiểm thử quy tắc trên dữ liệu tổng hợp, không dùng nhãn từ tên video."""
import math
import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from contracts import DefectClassSummary, DefectReport, FrameView
from defect_area import light_patches, support_mask, surface_extent
from fusion import grade_video
from inference_options import predict_regions
from rotation_tracker import Hit, reconcile_crossings, tracking_axis
from test_tracking import CFG, ROI, T, fixed, clock


class GradeTests(unittest.TestCase):
    def setUp(self):
        self.size = SimpleNamespace(size_tier="L", valid_views=17, total_views=18)
        self.locules = SimpleNamespace(locule_count=5)
        self.cover = {"eligible": True}
        self.tracking = dict(eligible=True, issues=[], tracks=[], confirmed_defects=0)
        self.d = DefectReport(0., False, [], [], [], supported_pct=0.)

    def grade(self):
        return grade_video(CFG["fusion"], self.size, self.locules, self.d, self.cover, self.tracking)

    def test_pending_mold_only_triggers_review(self):
        self.tracking["tracks"].append(dict(status="tentative", label="nam moc", peak_confidence=.311))
        self.d.by_class.append(DefectClassSummary("nam moc", 0, 4, 0., .311))
        grade, _, alerts, rule = self.grade()
        self.assertEqual(grade, "HANG_DAC_BIET")
        self.assertIn("31.1%", alerts[0])
        self.assertEqual(rule, "STANDARD")
        self.assertEqual(len(self.d.by_class), 1)

    def test_confirmed_mold_priority_for_rejection(self):
        self.d.has_severe_defect = True
        self.d.severe_labels_triggered = ["nam moc"]
        self.d.supported_pct = None
        self.assertEqual(self.grade()[0], "LOAI")

    def test_divert_instead_of_grading_invalid_video(self):
        self.cover["eligible"] = False
        self.assertEqual(self.grade()[0], "TACH_RIENG")
        self.cover["eligible"] = True
        self.locules.locule_count = 0
        self.assertEqual(self.grade()[0], "TACH_RIENG")
        self.locules.locule_count = 4
        self.d.total_defect_pct = None
        self.assertEqual(self.grade()[0], "TACH_RIENG")
        self.d.total_defect_pct = 0.
        self.size.valid_views = 0
        self.assertEqual(self.grade()[0], "TACH_RIENG")

    def test_unmeasured_insect_is_final_grade_I(self):
        self.d.unmeasured_labels = ["rep sap"]
        self.d.by_class.append(DefectClassSummary("rep sap", 1, 6, None, .72))
        self.d.total_defect_pct = None
        self.tracking["confirmed_defects"] = 1
        grade, _, alerts, rule = self.grade()
        self.assertEqual(grade,"HANG_I")
        self.assertTrue(alerts)
        self.assertEqual(rule, "PARTIAL_AREA")
        self.assertIsNone(self.d.total_defect_pct)

    def partial(self, label="gay gai"):
        self.d.unmeasured_labels = [label]
        self.d.by_class = [DefectClassSummary(label, 1, 6, None, .75)]
        self.d.total_defect_pct = None
        self.tracking["confirmed_defects"] = 1

    def test_partial_area_does_not_create_zero_or_promote_to_special(self):
        self.partial()
        self.d.supported_pct = None
        self.assertEqual(self.grade()[0], "HANG_I")
        self.assertIsNone(self.d.total_defect_pct)
        self.assertIsNone(self.d.supported_pct)

    def test_partial_area_obeys_measured_portion(self):
        self.partial("rep sap")
        for area,expected in [(0, "HANG_I"), (3, "HANG_I"), (3.01, "HANG_II"),
                              (5, "HANG_II"), (5.01, "LOAI"), (float("nan"), "TACH_RIENG")]:
            with self.subTest(area=area):
                self.d.supported_pct = area
                self.assertEqual(self.grade()[0], expected)

    def test_partial_area_respects_number_of_locules(self):
        self.partial()
        for count,expected in [(1,"LOAI"),(2,"HANG_II"),(3,"HANG_I"),(6,"HANG_I")]:
            self.locules.locule_count = count
            self.assertEqual(self.grade()[0],expected)

    def test_severe_overrides_missing_area_and_pending_alert(self):
        self.partial()
        self.tracking["tracks"] = [dict(status="tentative",label="rep sap",peak_confidence=.39)]
        self.d.has_severe_defect = True
        self.d.severe_labels_triggered = ["thoi hong"]
        grade,_,alerts,rule = self.grade()
        self.assertEqual((grade,rule),("LOAI","SEVERE_DEFECT"))
        self.assertTrue(alerts)

    def test_all_tentative_tracks_are_advisory(self):
        self.tracking["issues"] = ["H09"]
        self.tracking["tracks"] = [dict(status="tentative", label=name, peak_confidence=.30)
                                  for name in ("rep sap", "gay gai", "thoi hong", "nam moc")]
        self.d.by_class = [DefectClassSummary(t["label"],0,4,None,.3) for t in self.tracking["tracks"]]
        grade,_,alerts,rule = self.grade()
        self.assertEqual((grade,rule,len(alerts)),("HANG_DAC_BIET","STANDARD",5))

    def test_area_boundaries(self):
        self.d.by_class.append(DefectClassSummary("gay gai",1,6,1.,.7))
        self.tracking["confirmed_defects"] = 1
        for pct, tier in [(1., "HANG_DAC_BIET"), (3., "HANG_I"), (5., "HANG_II"), (5.01, "LOAI")]:
            self.d.total_defect_pct = pct
            self.assertEqual(self.grade()[0], tier)


class GeometryTests(unittest.TestCase):
    def test_axis_resists_outlier_and_preserves_box(self):
        rois = dict.fromkeys(range(11), ROI)
        rois[5] = replace(ROI, x1=200, x2=600)
        rois[6] = replace(ROI, x1=20, x2=420, source="interpolated")
        _, axes = tracking_axis(rois,clock(),T)
        self.assertAlmostEqual(axes[5],320.)
        self.assertEqual(rois[5].x_center,400.)
        adjusted, _ = tracking_axis(rois,clock(),dict(T,axis_x_px=300))
        self.assertEqual(adjusted[5].x_center,300.)
        with self.assertRaises(ValueError):
            tracking_axis(rois,clock(),dict(T,axis_x_px=-1))

    def overlap(self, score, width=180):
        def hit(i,u,conf=.60):
            x = ROI.x_center + u*200
            b = replace(fixed(x),x1=x-width/2,x2=x+width/2,conf=conf)
            theta = i*10/3
            return Hit(i,theta,b,u,.5,theta-math.degrees(math.asin(u)),True,200)
        a = [hit(i,u) for i,u in enumerate([-.18,-.10,.01,.10])]
        b = [hit(3,-.11,score),hit(4,-.09),hit(5,.01),hit(6,.09)]
        log = []
        groups = reconcile_crossings([(a,False),(b,False)],T,log)
        return groups, log

    def test_weak_duplicate_same_path(self):
        groups,log = self.overlap(.27)
        self.assertEqual(len(groups),1)
        self.assertEqual(log[0]["overlap_frame"],3)
        self.assertEqual(len(groups[0][0]),7)

    def test_keep_strong_pair_and_non_overlapping_boxes(self):
        self.assertEqual(len(self.overlap(.62)[0]),2)
        self.assertEqual(len(self.overlap(.27,30)[0]),2)

    def test_crop_offsets_and_class_filter(self):
        view = FrameView(0,7,0,np.zeros((480,640,3),np.uint8),0,ROI)
        def predict(views,batch_size):
            self.assertEqual(views[0].image.shape[:2],(440,448))
            return [[fixed(100),fixed(105,"rep sap")]]
        result = predict_regions(SimpleNamespace(predict_views=predict),[view],{7:ROI},1,True,
                                 {"rep sap":.6,"hoc-sr":.4})
        self.assertEqual(len(result[0]),1)
        self.assertEqual(result[0][0].cx,196)
        self.assertEqual(result[0][0].cy,250)

    def test_color_evidence_and_tiny_noise(self):
        img = np.zeros((80,80,3),np.uint8)
        img[5:7,5:7] = 255
        img[10:20,10:20] = 255
        img[25:35,25:35] = [0,0,255]
        self.assertEqual(light_patches(img,CFG["defect"]["area"]).sum(),100)

    def test_consensus_across_zero_and_color_intersection(self):
        view = FrameView(0,0,0,np.zeros((480,640,3),np.uint8),0,ROI)
        track = dict(label="rep sap",angle_deg=359,observations=[
            dict(reliable=True,confidence=.8,phi=a,box=[300,210,340,270],u=0,v=.5,
                 radius_px=200,height_px=396) for a in (358,0,50)])
        track["surface_extent"] = surface_extent(track, CFG["defect"])
        args = (view,track,dict(axis_px=[320],direction=-1),(290,200,350,280),CFG["defect"])
        self.assertEqual(support_mask(*args).sum(),0)
        view.image[230:240,315:325] = 255
        self.assertEqual(support_mask(*args).sum(),100)
