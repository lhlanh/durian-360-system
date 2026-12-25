"""Kiểm tra cơ chế đếm và đánh giá độc lập với hai video phát triển."""
import unittest
from dataclasses import replace

import cv2
import numpy as np
from test_tracking import T, CFG, ROOT, ROI, clock, fixed, run_tracks
from rotation_tracker import track_video, Hit, reconcile_crossings
from motion import PeelMotion


class StabilizationTests(unittest.TestCase):
    def test_station_ui_and_defaults(self):
        home=(ROOT/'web/index.html').read_text()
        script=(ROOT/'web/app.js').read_text()
        for removed in ['trackingDemo','turnInput','mmPerPxInput','viewsInput','strideInput','closeupInput']:
            self.assertNotIn(removed,home+script)
        self.assertIn('Tổng hộc ước tính',home)
        self.assertTrue(CFG['fusion']['full_turn_confirmed'])
        self.assertNotIn('full_turn_confirmed',script)

    def test_continuous_slow_crossing(self):
        obs={i:[fixed(x)] for i,x in enumerate([290,311,315,312,314,316,319,325,335])}
        lr,meta=run_tracks(obs,{})
        self.assertEqual(lr.locule_count,1)
        self.assertEqual(meta['tracks'][0]['crossing_frame'],8)
        # Không công nhận cùng khoảng thời gian nếu bị mất đoạn ở giữa.
        lr,_=run_tracks({k:obs[k] for k in (0,1,8)},{})
        self.assertEqual(lr.locule_count,0)

    def test_big_jump_does_not_create_crossing(self):
        obs={i:[fixed(x)] for i,x in enumerate([260,274,298,390,402,410])}
        lr,meta=run_tracks(obs,{})
        self.assertEqual(lr.locule_count,0)
        self.assertGreaterEqual(len(meta['tracks']),2)

    def test_flow_disagrees_with_apparent_crossing(self):
        obs={i:[fixed(x)] for i,x in enumerate([283,288,296,350,358])}
        rois={i:ROI for i in obs}
        flow={(i,b.label,b.x1,b.y1,b.x2,b.y2):(1.,0.) for i,bs in obs.items() for b in bs}
        lr,meta=track_video(clock(),rois,obs,{},1,"test",T,CFG["defect"],True,flow=flow)
        self.assertEqual(lr.locule_count,0)
        self.assertEqual(sum(t["flow_hits"] for t in meta["tracks"]),5)

    def test_optical_flow_and_raw_box_preservation(self):
        rng=np.random.default_rng(431)
        frame=rng.integers(0,256,(256,360,3),dtype=np.uint8)
        b=replace(fixed(180),x1=65,x2=295,y1=25,y2=225)
        flow=PeelMotion()
        flow.add(0,frame,[b])
        flow.add(1,np.roll(frame,4,axis=1),[])
        dx,dy=next(iter(flow.motion.values()))
        self.assertAlmostEqual(dx,4,delta=.5)
        self.assertAlmostEqual(dy,0,delta=.5)
        obs={i:[fixed(x)] for i,x in enumerate([280,295,305,317,335])}
        _,meta=run_tracks(obs,{})
        data=meta['tracks'][0]['observations']
        self.assertEqual(obs[1][0].cx,295)
        self.assertEqual(data[1]['box'][0],285)
        self.assertNotEqual(data[1]['box'],data[1]['display_box'])

    def test_alternating_ids_for_one_pass(self):
        def make_hit(i):
            u=(i-4)*.06
            return Hit(i,i*100/30,fixed(320+200*u),u,.5,13.,True,200)
        groups=[([make_hit(i) for i in range(offset,10,2)],False) for offset in [0,1]]
        self.assertEqual(len(reconcile_crossings(groups,T)),1)
        self.assertEqual(len(reconcile_crossings([groups[0],groups[0]],T)),2)

    def test_weak_repeated_mold_never_confirms(self):
        for score,expected in [(.31,0),(.49,0),(.58,1)]:
            with self.subTest(score=score):
                d={i:[replace(fixed(300+10*i,'nam moc'),conf=score)] for i in (0,1,3,4)}
                _,m=run_tracks({},d)
                self.assertEqual(m['confirmed_defects'],expected)
                self.assertEqual(len(m['tracks']),1)
                self.assertEqual(m['tracks'][0]['independent_views'],expected*2)

    def test_adjacent_strong_views_not_independent(self):
        d={i:[replace(fixed(300+10*i,'thoi hong'),conf=score)] for i,score in enumerate([.56,.61,.31,.26])}
        _,m=run_tracks({},d)
        self.assertEqual(m['confirmed_defects'],0)
        _,m=run_tracks({},{0:[replace(fixed(320,'thoi hong'),conf=.80)]})
        self.assertEqual(m['confirmed_defects'],1)

    def test_stationary_defect_is_not_independent_evidence(self):
        d={i:[replace(fixed(320,'nam moc'),conf=.61)] for i in range(6)}
        _,m=run_tracks({},d)
        self.assertEqual(m['confirmed_defects'],0)
        self.assertFalse(m['tracks'][0]['stable_defect_motion'])

    def test_weak_gate_exit(self):
        obs={i:[replace(fixed(x),conf=.27 if x>320 else .8)] for i,x in enumerate([285,293,311,328,346,358])}
        lr,_=run_tracks(obs,{})
        self.assertEqual(lr.locule_count,0)
