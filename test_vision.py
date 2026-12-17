"""Offline bridge tests. No robot, camera, checkpoint, or network required."""
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import main
from main import DemoDepth, Preview, camera_pair, demonstration
from vision_bridge import VisionBridge

SIZE = (1280, 720)
K = (600., 600., 640., 360.)
MOUNT = (0., 0., 0., 0.)
ZERO = (0., 0., 0.)


def box(u=640, v=480, score=.92):
    return NS(points=[[u-30,v-40], [u+30,v+40]], scores=[score, score])


def step(preview, t=0., boxes=None, z=1.2, age=0.):
    return preview.step([box()] if boxes is None else boxes, DemoDepth(z), SIZE, K, t, t+age)


class VisionTest(unittest.TestCase):
    def test_camera_only(self):
        row = step(Preview(None))
        self.assertEqual(row["state"], "CAMERA_ONLY")
        self.assertIsNone(row["measurement"]["body"])
        self.assertEqual(row["velocity"], ZERO)
        self.assertAlmostEqual(row["measurement"]["optical"][1], .24)

    def test_transform(self):
        row = step(Preview((.2,.03,.10,0)), boxes=[box(700)])
        for actual, expected in zip(row["measurement"]["body"], (1.4,-.09,-.14)):
            self.assertAlmostEqual(actual, expected)

    def test_missing_depth(self):
        for z in (0., math.nan, math.inf, 3.6):
            self.assertEqual(step(Preview(MOUNT),z=z)["state"], "WAIT")

    def test_mixed_depth(self):
        frame = DemoDepth(1)
        frame.get_distance = lambda x,y: 1.8 if x > 640 else 1.
        self.assertIsNone(VisionBridge().observe([box()],frame,SIZE,K,0))

    def test_bad_size(self):
        self.assertIsNone(VisionBridge().observe([box()], DemoDepth(1.),(640,480),K,0))

    def test_out_of_bounds_and_low_confidence(self):
        for bad in (box(1),box(1279),box(640,score=.1),box(640,score=math.nan)):
            self.assertEqual(step(Preview(MOUNT), boxes=[bad])["state"], "WAIT")

    def test_no_last_box_bias(self):
        p = Preview(MOUNT)
        a=step(p, boxes=[box(640),box(180,score=.65)])
        b=step(p, .05, [box(180,score=.99),box(643,score=.62)])
        self.assertGreater(a["velocity"][0],0)
        self.assertEqual(b["measurement"]["box"][0],613)

    def test_ambiguity_halts(self):
        p=Preview(MOUNT)
        step(p)
        row=step(p,.05,[box(636),box(644)])
        self.assertEqual((row["state"],row["velocity"]),("HOLD",ZERO))

    def test_target_loss_latches(self):
        p=Preview(MOUNT)
        step(p)
        self.assertEqual(step(p,.05,[])["state"],"HOLD")
        self.assertEqual(step(p,.10)["velocity"],ZERO)

    def test_depth_jump(self):
        p=Preview(MOUNT)
        step(p)
        self.assertEqual(step(p,.05,z=.45)["state"],"HOLD")

    def test_latency(self):
        p=Preview(MOUNT)
        self.assertEqual(step(p,age=.23)["state"],"WAIT")
        step(p,.35)
        self.assertEqual(step(p,.4,age=.25)["state"],"HOLD")

    def test_duplicate(self):
        p=Preview(MOUNT)
        step(p)
        self.assertEqual(step(p)["state"],"HOLD")

    def test_demo_stops_before_grasp(self):
        rows=list(demonstration())
        self.assertTrue(any(r["velocity"][0]>0 for r in rows))
        self.assertTrue(any(r["state"]=="RECHECK" for r in rows))
        self.assertEqual(rows[-1]["state"], "HOLD")
        self.assertTrue(all(r["preview_only"] for r in rows))

    def test_no_fake_stability_in_live_preview(self):
        p=Preview(MOUNT)
        for i in range(25):
            row=step(p,i*.05,[box(640,633)],z=.55)
            self.assertIn(row["state"],("STOP","SETTLE"))

    def test_missing_pair_after_lock(self):
        p=Preview(MOUNT)
        step(p)
        missing=NS(get_color_frame=lambda:None,get_depth_frame=lambda:None)
        row=camera_pair(None,None,None,missing,NS(process=lambda f:f),p,.05,lambda:.06)
        self.assertEqual((row["state"],row["velocity"]),("HOLD",ZERO))

    def test_distortion_correction(self):
        p=Preview(MOUNT)
        row=p.step([box()],DemoDepth(1.),SIZE,K,0.,.01,lambda u,v:(u+60,v))
        self.assertAlmostEqual(row["measurement"]["body"][1],-.1)

    def test_checkpoint_mismatch(self):
        with self.assertRaises(ValueError):
            main.verify(Path(__file__))

    def test_upstream_file_identity(self):
        src=Path(__file__).parent/"Bottle_finder"/"bottledetector_live.py"
        b=src.read_bytes()
        self.assertEqual(hashlib.sha1(b"blob %d\0"%len(b)+b).hexdigest(),
                         "2f353568fa549a0e6cb8f08b7a532df773bf6030")


@unittest.skipUnless(importlib.util.find_spec("numpy"), "Install NumPy to exercise the upstream adapter")
class UpstreamTest(unittest.TestCase):
    """Run the original predict_frame and conversion on fake model outputs."""

    def test_real_detector_adapter_and_stream(self):
        import numpy as np
        class FakeBoxes:
            cls = np.array([0,0])
            xyxy = np.array([[610,440,670,520],[130,230,190,320]])
            conf = np.array([.93,.67])

            def cpu(self):
                return self

        calls=[]
        def infer(image, conf, verbose, iou):
            calls.append((image.shape,conf))
            return [NS(boxes=FakeBoxes())]

        rs=NS(distortion=NS(none=0),format=NS(bgr8=1,rgb8=2,z16=3),
              stream=NS(color=1,depth=2))
        intr=NS(fx=600,fy=600,ppx=640,ppy=360,model=0,coeffs=[0]*5)
        profile=NS(get_intrinsics=lambda:intr,format=lambda:1)
        rgb=NS(profile=NS(as_video_stream_profile=lambda:profile),
               get_width=lambda:1280,get_height=lambda:720,
               get_frame_number=lambda:7,get_data=lambda:np.zeros((720,1280,3),dtype=np.uint8))
        depth=DemoDepth(1.2)
        depth.get_distance=lambda u,v: 1.2 if u>500 else .4
        pair=NS(get_color_frame=lambda:rgb,get_depth_frame=lambda:depth)
        closed=[]
        rs.config=lambda:NS(enable_stream=lambda *args:None)
        rs.align=lambda stream:NS(process=lambda frames:frames)
        rs.pipeline=lambda:NS(start=lambda cfg:None,stop=lambda:closed.append(True),
                              try_wait_for_frames=lambda ms:(True,pair))
        fake={"pyrealsense2":rs, "ultralytics":NS(YOLO=lambda weights:infer),
              "ultralytics.engine":NS(),"ultralytics.engine.results":NS(Results=object),
              "norfair":NS(Detection=NS),"cv2":NS()}
        args=NS(weights=Path("mock.pt"),bag=None,width=1280,height=720,fps=30,
                mount=MOUNT,goal=None,conf=.5,frames=1)
        buf=io.StringIO()
        with patch.dict(sys.modules,fake), patch.object(main,"verify",lambda p:p), redirect_stdout(buf):
            main.stream(args)
        row=json.loads(buf.getvalue())
        self.assertEqual(calls,[((720,1280,3),.5)])
        self.assertEqual(closed,[True])
        self.assertEqual(row["measurement"]["box"],[610.,440.,670.,520.])
        self.assertEqual(row["measurement"]["depth_m"],1.2)
        self.assertEqual(row["state"],"DOCK")
        self.assertGreater(row["velocity"][0],0)
        self.assertEqual(row["velocity"][2],0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
