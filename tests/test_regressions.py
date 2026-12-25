"""Regression cases. Fixture photos exercise actual YOLO. Injected boxes isolate post-processing."""
from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
import threading
import unittest
import urllib.request
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app import create_server, _prune_old_runs
from contracts import DefectReport, LoculeReport, RawBox
from download_weights import ensure_weights, sha256_file
from fusion import fuse_results, grade_single_image
from pipeline import Durian360Pipeline
from test_pipeline import _make_synthetic_views
from video_sampler import load_input_views, validate_options
from visualizer import COLOR_M1_SIZE, COLOR_M2_LOCULE, COLOR_M3_DEFECT, annotate_frame_3models

PHOTO = ROOT / "tests/fixtures/images/000_hinh-dang.jpg"
CHECK = "CAN_KIEM_TRA_LAI"
FRUIT = RawBox(120,60,520,420,.95,0,"durian")
ROT = RawBox(310,235,340,265,.99,3,"thoi hong")


def make_video(path, frames, fps=12):
    h,w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"MJPG"),fps,(w,h))
    if not writer.isOpened():
        raise IOError("Không tạo được video thử MJPG.")
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()
    return path


class RegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipe = Durian360Pipeline()

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)
        self.views = _make_synthetic_views(18)
        self.size,_ = self.pipe.size_adapter.aggregate(self.views, [[FRUIT]]*18)
        self.locs = LoculeReport("360_angular_clustering",4,2,1,[],.9)
        self.clean = DefectReport(0,False,[],[],[])

    def grade(self, size, locs, defects, eligible=True):
        return fuse_results(self.pipe.cfg["fusion"],"video_360",size,locs,defects,
                            coverage={"eligible":eligible})[1]

    def test_real_photo_and_single_file_folder(self):
        folder = self.tmp/"input"
        folder.mkdir()
        shutil.copy(PHOTO,folder)
        for path in (PHOTO,folder):
            r = self.pipe.run(path,mm_per_px=.55,full_turn_confirmed=True)
            self.assertEqual((r.input_mode,r.grade),("single_image",CHECK))
            self.assertIsNone(r.locules.locule_count)
            self.assertGreater(r.locules.visible_max_in_single_view,0)
            self.assertIsNone(r.size.volume_cm3)
            self.assertEqual(r.preliminary_grade, "HANG_II")
            self.assertEqual(r.display_grade, "HANG_II")
            self.assertEqual(r.to_dict()["preliminary_grade"], "HANG_II")

    def test_repeated_photos_do_not_create_new_locules(self):
        for i in range(1,7):
            shutil.copy(PHOTO,self.tmp/f"{i}.jpg")
            if i in (2,6):
                r=self.pipe.run(self.tmp,full_turn_confirmed=True)
                self.assertEqual(r.grade,CHECK)
                self.assertIsNone(r.locules.locule_count)
                self.assertEqual(r.coverage["distinct_views"],1)

    def test_frozen_video_with_real_models(self):
        path=make_video(self.tmp/"still.avi",[cv2.imread(str(PHOTO))]*18)
        output=self.pipe.run_with_media(path,self.tmp/"out",full_turn_confirmed=True)
        r=output.report
        self.assertEqual(r.grade,"TACH_RIENG")
        self.assertEqual(r.decision_rule,"INVALID_INPUT")
        self.assertIsNone(r.locules.locule_count)
        self.assertIsNone(r.preliminary_grade)
        self.assertEqual(len(set(r.sample_indices)),18)
        self.assertIsNone(r.defects.total_defect_pct)
        self.assertTrue(r.video_codec)
        self.assertGreaterEqual(r.latency_ms["total_ms"],r.latency_ms["decision_ms"])
        self.assertGreater(r.latency_ms["render_video_ms"],0)
        cap = cv2.VideoCapture(str(output.annotated_media_path))
        self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),18)
        self.assertEqual(int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4,"little").decode("ascii"),r.video_codec)
        cap.release()

    def test_three_frames_unique_indices(self):
        z=np.zeros((120,160,3),np.uint8)
        noise=np.random.default_rng(12).integers(0,255,z.shape,dtype=np.uint8)
        file=make_video(self.tmp/"short.avi",[z,noise,z])
        _,views,_=load_input_views(file,num_views=18)
        self.assertEqual([v.source_frame_idx for v in views],[0,1,2])

    def test_numeric_order(self):
        for no in (10,1,2):
            cv2.imwrite(str(self.tmp/f"view{no}.png"),np.full((120,160,3),no,np.uint8))
        _,views,_=load_input_views(self.tmp)
        self.assertEqual([int(v.image[0,0,0]) for v in views],[1,2,10])

    def test_missing_report_and_low_coverage(self):
        for args in [(self.size,None,self.clean),(self.size,self.locs,None),
                     (self.size,self.locs,replace(self.clean,total_defect_pct=None)),
                     (replace(self.size,valid_views=1),self.locs,self.clean)]:
            self.assertEqual(self.grade(*args),CHECK)
        self.assertEqual(self.grade(self.size,self.locs,self.clean,False),CHECK)

    def test_no_fruit_is_not_zero_defect(self):
        r=self.pipe.run(ROOT/"tests/fixtures/cad.jpg")
        self.assertEqual(r.status,"no_fruit_detected")
        self.assertIsNone(r.preliminary_grade)
        self.assertIsNone(r.defects.total_defect_pct)
        self.assertIsNone(r.locules.locule_count)

    def test_missing_coverage_preserves_severe_warning(self):
        severe = replace(self.clean, has_severe_defect=True, severe_labels_triggered=["thoi hong"])
        _, grade, reasons = fuse_results(self.pipe.cfg["fusion"], "video_360",
                                        self.size, self.locs, severe)
        self.assertEqual(grade, CHECK)
        self.assertIn("thoi hong", " ".join(reasons))

    def test_one_of_two_defects_outside_strip(self):
        a = replace(ROT, cls_id=0, label="gay gai")
        b = replace(a, x1=481, x2=501)
        defects, _ = self.pipe.defect_adapter.aggregate(self.views, [[a,b]] + [[]]*17, 1)
        self.assertEqual(len(defects.instances), 2)
        self.assertEqual(defects.unmeasured_labels, ["gay gai"])
        self.assertEqual(self.grade(self.size, self.locs, defects), CHECK)

    def test_missing_branch_cannot_mean_no_detection(self):
        with patch.object(self.pipe.defect_adapter, "predict_views", return_value=[]):
            with self.assertRaisesRegex(ValueError, "Thiếu kết quả"):
                self.pipe.run(PHOTO)

    def test_output_paths_are_separate(self):
        for dest in [PHOTO, *self.pipe.weight_paths]:
            with self.assertRaises(ValueError):
                self.pipe._validate_outputs(PHOTO, dest)
        with self.assertRaises(ValueError):
            self.pipe._validate_outputs(PHOTO, self.tmp/"x", self.tmp/"x")

    def photo_grade(self, visible, defects, noisy=False):
        size = replace(self.size, valid_views=1, total_views=1)
        locules = replace(self.locs, locule_count=None, visible_max_in_single_view=visible)
        return grade_single_image(
            self.pipe.cfg["fusion"], size, locules, defects,
            {"distinct_views": 1, "noisy_frames": [0] if noisy else []}
        )[0]

    def test_photo_uses_visible_count_and_local_area(self):
        for count, pct, expected in [(0, 0, None), (1, 0, "HANG_II"), (2, 3, "HANG_I"),
                                    (3, 3.01, "HANG_II"), (1, 5, "HANG_II"),
                                    (4, 0, "HANG_I"), (4, 5.01, "LOAI")]:
            with self.subTest(count=count, pct=pct):
                self.assertEqual(self.photo_grade(count, replace(self.clean, total_defect_pct=pct)), expected)

    def test_photo_rejects_noise_and_incomplete_measurements(self):
        self.assertIsNone(self.photo_grade(2, self.clean, noisy=True))
        self.assertIsNone(self.photo_grade(2, None))
        self.assertIsNone(self.photo_grade(2, replace(self.clean, unmeasured_labels=["gay gai"])))
        for pct in (None, float("nan"), 101):
            self.assertIsNone(self.photo_grade(2, replace(self.clean, total_defect_pct=pct)))

    def test_photo_handles_suspected_and_severe_rot(self):
        for confidence, expected in ((0.5, None), (0.75, "LOAI")):
            defects, _ = self.pipe.defect_adapter.aggregate(
                self.views[:1], [[replace(ROT, conf=confidence)]], 1, True
            )
            self.assertEqual(self.photo_grade(3, defects), expected)

    def test_photo_uses_fruit_region_for_other_models(self):
        view = self.views[0]
        view.image = cv2.imread(str(PHOTO))
        loc = RawBox(240, 170, 260, 200, .95, 0, "hoc-sr")
        outside = replace(loc, x1=10, x2=65)
        result, _, _ = self.pipe._run_on_views_detailed(
            [view], "test", "single_image",
            precomputed_raw=([[FRUIT]], [[loc, outside]], [[replace(ROT, x1=10, x2=40)]]))
        self.assertEqual(result.preliminary_grade, "HANG_II")
        self.assertEqual(result.locules.visible_max_in_single_view, 1)
        self.assertFalse(result.defects.has_severe_defect)
        self.assertEqual(result.grade, CHECK)

    def test_tier_boundaries(self):
        for pct,grade in [(1,"HANG_DAC_BIET"),(1.01,"HANG_I"),(3,"HANG_I"),
                          (3.01,"HANG_II"),(5,"HANG_II"),(5.01,"LOAI")]:
            self.assertEqual(self.grade(self.size,self.locs,replace(self.clean,total_defect_pct=pct)),grade)

    def test_high_confidence_rot_retained_at_edge(self):
        for center in [320,490,491,500]:
            raw=[[replace(ROT,x1=center-8,x2=center+8)]]+[[] for _ in range(17)]
            dr,_=self.pipe.defect_adapter.aggregate(self.views,raw,1)
            self.assertTrue(dr.has_severe_defect)
            self.assertEqual(self.grade(self.size,self.locs,dr),"LOAI")
            self.assertEqual(dr.evidence[0]["frame"],0)

    def test_disjoint_vs_duplicate_boxes_on_one_photo(self):
        a=RawBox(220,230,240,250,.92,0,"gay gai")
        b=replace(a,x1=410,x2=430)
        def measure(boxes):
            return self.pipe.defect_adapter.aggregate(self.views[:1],[boxes],1,True)[0]
        original,duplicate,pair=measure([a]),measure([a,a]),measure([a,b])
        self.assertEqual(len(duplicate.instances),1)
        self.assertEqual(len(pair.instances),2)
        self.assertEqual(original.total_defect_pct,duplicate.total_defect_pct)
        self.assertAlmostEqual(pair.total_defect_pct,original.total_defect_pct*2,delta=.011)

    def test_close_frames_are_not_two_independent_views(self):
        views = [replace(self.views[0],source_frame_idx=i,view_idx=i,angle_deg=i) for i in (0,1)]
        dr,_=self.pipe.defect_adapter.aggregate(views,[[replace(ROT,conf=.5)]]*2,1)
        self.assertFalse(dr.has_severe_defect)
        self.assertEqual(self.grade(self.size,self.locs,dr),CHECK)

    def test_three_colors_outside_header(self):
        v=self.views[0]
        loc=RawBox(200,120,240,240,.9,0,"hoc-sr")
        img=annotate_frame_3models(v.image,v.fruit_roi,[loc],[ROT],0,1,0)
        for color in (COLOR_M1_SIZE,COLOR_M2_LOCULE,COLOR_M3_DEFECT):
            self.assertGreater(int(np.all(img[64:]==color,axis=2).sum()),50)

    def test_white_noise_cannot_be_graded_even_if_confirmed(self):
        rng = np.random.default_rng(42)
        for view in self.views:
            view.image = rng.integers(0, 255, view.image.shape, dtype=np.uint8)
        result, _, _ = self.pipe._run_on_views_detailed(
            self.views, "random", "video_360", full_turn_confirmed=True,
            precomputed_raw=([[FRUIT]] * 18, [[]] * 18, [[]] * 18))
        self.assertEqual(result.grade, CHECK)
        self.assertFalse(result.coverage["eligible"])
        self.assertEqual(len(result.coverage["noisy_frames"]), 18)
        self.assertEqual(result.coverage["distinct_views"], 0)

    def test_duplicate_in_otherwise_distinct_set(self):
        rng = np.random.default_rng(9)
        for view in self.views:
            view.image = cv2.resize(rng.integers(0, 255, (60, 80, 3), dtype=np.uint8), (640, 480))
        self.views[-1].image = self.views[0].image.copy()
        result, _, _ = self.pipe._run_on_views_detailed(
            self.views, "duplicate", "video_360", full_turn_confirmed=True,
            precomputed_raw=([[FRUIT]] * 18, [[]] * 18, [[]] * 18))
        self.assertEqual(result.grade, CHECK)
        self.assertFalse(result.coverage["eligible"])
        self.assertEqual(result.coverage["duplicate_frames"], [self.views[-1].source_frame_idx])
        self.assertEqual(result.coverage["distinct_views"], 17)

    def test_coverage_and_realistic_projected_boxes(self):
        views=self.views
        for i,v in enumerate(views):
            v.image=cv2.resize(np.random.default_rng(i).integers(0,255,(60,80,3),dtype=np.uint8),(640,480))
        locs=[]
        for v in views:
            hits=[]
            for angle in range(0,360,72):
                diff=(v.angle_deg-angle+180)%360-180
                if abs(diff)<=30:
                    x=320+200*math.sin(math.radians(diff))
                    hits.append(RawBox(x-15,150,x+15,300,.9,0,"hoc-sr"))
            locs.append(hits)
        with patch.dict(self.pipe.locule_adapter.locule_cfg,rotation_sign=1):
            for confirmed in [False,True]:
                r,_,_=self.pipe._run_on_views_detailed(views,"synthetic","video_360",
                        full_turn_confirmed=confirmed,precomputed_raw=([[FRUIT]]*18,locs,[[]]*18))
                self.assertEqual(r.grade,"HANG_DAC_BIET" if confirmed else CHECK)
                self.assertEqual(r.locules.locule_count,5 if confirmed else None)

    def test_between_two_keyframes_and_stride(self):
        frames=[cv2.resize(np.random.default_rng(i).integers(0,255,(60,80,3),dtype=np.uint8),(640,480)) for i in range(36)]
        # 36 khung / 10 fps đáp ứng giả thiết cơ khí. Giữ cả ca gốc 12 fps để kiểm tra lệch chu kỳ.
        vid=make_video(self.tmp/"test.avi",frames,fps=10)
        short=make_video(self.tmp/"short.avi",frames,fps=12)
        def predict(box):
            return lambda vs,batch_size: [[box] for v in vs]
        def defects(vs,batch_size):
            return [[ROT] if v.source_frame_idx==1 else [] for v in vs]
        with patch.dict(self.pipe.cfg["sampling"],anti_blur_window=0), \
             patch.object(self.pipe.size_adapter,"predict_views",predict(FRUIT)), \
             patch.object(self.pipe.locule_adapter,"predict_views",predict(RawBox(310,210,330,265,.9,0,"hoc-sr"))), \
             patch.object(self.pipe.defect_adapter,"predict_views",defects):
            r=self.pipe.run_with_media(vid,self.tmp/"out",video_stride=3,full_turn_confirmed=True).report
            r2=self.pipe.run(vid,full_turn_confirmed=True)
            wrong=self.pipe.run(short,full_turn_confirmed=True)
        self.assertFalse(wrong.tracking["timing_ok"])
        self.assertEqual(wrong.grade, "TACH_RIENG")
        self.assertTrue(wrong.defects.has_severe_defect)
        self.assertEqual([e["frame"] for e in wrong.defects.evidence], [1])
        self.assertEqual(r.sample_indices,r2.sample_indices)
        self.assertNotIn(1,r.sample_indices)
        for result in [r,r2]:
            self.assertEqual(result.grade,"LOAI")
            self.assertTrue(result.defects.has_severe_defect)
            self.assertEqual([row["frame"] for row in result.defects.evidence],[1])
            self.assertIsNone(result.defects.total_defect_pct)
        cap=cv2.VideoCapture(str(self.tmp/"out/annotated.mp4"))
        cap.read()
        ok,frame=cap.read()
        cap.release()
        self.assertTrue(ok)
        self.assertGreater(int(((frame[350:480,420:490,2]>165)&(frame[350:480,420:490,0]<100)).sum()),100)

    def test_weight_config_does_not_overwrite_files(self):
        user_file=self.tmp/"custom.pt"
        user_file.write_bytes(b"custom-weight-placeholder")
        settings={"size":{"weights":"custom.pt","sha256":"0"*64}}
        with self.assertRaises(RuntimeError):
            ensure_weights(models=settings,config_dir=self.tmp)
        self.assertEqual(user_file.read_bytes(),b"custom-weight-placeholder")
        settings["size"]["weights"]="missing.pt"
        with self.assertRaises(FileNotFoundError):
            ensure_weights(models=settings,config_dir=self.tmp)
        settings["size"].update(weights="custom.pt",sha256=sha256_file(user_file))
        settings.update(locule={},defect={})
        self.assertEqual(ensure_weights(models=settings,config_dir=self.tmp)["size"],user_file)

    def test_cleanup_preserves_unmarked_and_active_runs(self):
        for i in range(13):
            d=self.tmp/str(i)
            d.mkdir()
            if i>1:(d/".completed").touch()
        _prune_old_runs(self.tmp)
        self.assertEqual(len(list(self.tmp.iterdir())),13)
        _prune_old_runs(self.tmp,keep=2)
        self.assertEqual(len(list(self.tmp.iterdir())),4)
        self.assertTrue((self.tmp/"0").exists() and (self.tmp/"1").exists())

    def test_invalid_options_rejected(self):
        for values in [(0,None),(37,None),(3.14,None),(True,None),(18,-1),(18,float("inf")),(18,None,0)]:
            with self.assertRaises(ValueError):
                validate_options(*values)

    def test_server_validation_and_unconfirmed_input(self):
        server=create_server(port=0,pipeline=self.pipe,runs_dir=self.tmp)
        threading.Thread(target=server.serve_forever,daemon=True).start()
        base=f"http://127.0.0.1:{server.server_port}/api"
        try:
            with urllib.request.urlopen(base+"/upload?job_id=demo&filename=fruit.jpg",PHOTO.read_bytes()) as r:
                self.assertEqual(r.status,200)
            for bad in [{"views":2},{"views":38},{"mm_per_px":"nan"},{"video_stride":0},{"full_turn_confirmed":"false"}]:
                with self.assertRaises(HTTPError) as err:
                    urllib.request.urlopen(base+"/analyze",json.dumps(dict(job_id="demo",**bad)).encode())
                self.assertEqual(err.exception.code,400)
            with urllib.request.urlopen(base+"/analyze",b'{"job_id":"demo"}') as resp:
                data=json.load(resp)
            self.assertEqual(data["report"]["grade"],CHECK)
            self.assertEqual(data["report"]["preliminary_grade"],"HANG_II")
            with urllib.request.urlopen(base[:-4]+data["json_url"]) as resp:
                self.assertEqual(json.load(resp),data["report"])
        finally:
            server.shutdown()
            server.server_close()


if __name__=="__main__":
    unittest.main()
