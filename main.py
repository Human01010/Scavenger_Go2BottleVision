#!/usr/bin/env python3
"""Bottle_finder to Go2 control preview. No hardware motion or grasp commands."""

import argparse
from contextlib import redirect_stdout
from dataclasses import asdict, replace
import io
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from fetch_weights import DEFAULT, verify
from go2_bottle_pick import Config, Controller, Feedback, Intent
from vision_bridge import VisionBridge


def publish(row):
    print(json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)


class Preview:
    """Show what the controller would request with a stowed arm and clear path.

    Real streams have no robot feedback, so they cannot confirm a stable
    stance. Only the synthetic example simulates stability. Grasp planning
    always fails closed. No output here is a hardware authorization.
    """
    def __init__(self, mount, goal=None, threshold=.5, simulate_stability=False):
        self.vision = VisionBridge(mount, threshold)
        self.cfg = replace(Config(), goal=tuple(goal)) if goal is not None else Config()
        self.controller = Controller(plan_ok=lambda _: False, cfg=self.cfg)
        self.simulate_stability = simulate_stability
        self.started = False
        self.halt_reason = ""

    def step(self, detections, depth, size, K, stamp, now, rectify=None):
        if not math.isfinite(stamp) or not math.isfinite(now):
            raise ValueError("Invalid timestamp.")
        recent = 0 <= now-stamp <= self.cfg.max_age
        measurement = self.vision.observe(detections, depth, size, K, stamp, rectify)
        row = {"preview_only": True, "age_ms": round((now-stamp)*1000, 2),
               "measurement": asdict(measurement) if measurement else None}
        reason = self.vision.reason
        if not recent:
            reason = "Frame exceeds the controller age limit"
            measurement = None
        if measurement is None and not self.started:
            self.vision.last = None
        if self.halt_reason:
            intent = Intent("HOLD", reason=self.halt_reason)
        elif self.vision.mount is None:
            intent = Intent("CAMERA_ONLY", reason=reason or "Mount calibration unavailable")
        elif not self.started and measurement is None:
            intent = Intent("WAIT", reason=reason)
        else:
            self.started = True
            # These preview assumptions must never be used to drive a robot.
            fb = Feedback(now, enabled=True, arm_stowed=True, stable=self.simulate_stability)
            obs = measurement.position() if measurement is not None else None
            intent = self.controller.tick(now, obs, fb)
            if intent.state == "HOLD":
                self.halt_reason = reason or intent.reason
                if self.controller.target is not None:
                    self.halt_reason = "Grasp point rechecked. Arm planning disabled in preview."
                intent = Intent("HOLD", reason=self.halt_reason)
        row.update(state=intent.state, velocity=intent.velocity, reason=intent.reason)
        return row


def predict(detector, image, threshold):
    # Upstream prints the last box. Keep stdout reserved for structured data.
    with redirect_stdout(io.StringIO()):
        detections, _last_box = detector.predict_frame(image, threshold)
    return detections


def camera_pair(rs, np, detector, frames, align, preview, stamp, clock):
    """Use RGB and aligned depth from exactly the same RealSense frameset."""
    aligned = align.process(frames)
    color = aligned.get_color_frame()
    depth = aligned.get_depth_frame()
    if not color or not depth:
        return preview.step([], None, (0,0), (1,1,0,0), stamp, clock())
    profile = color.profile.as_video_stream_profile()
    intr = profile.get_intrinsics()
    size = (color.get_width(), color.get_height())
    image = np.asanyarray(color.get_data())
    if profile.format() == rs.format.rgb8:
        image = np.ascontiguousarray(image[:, :, ::-1])
    elif profile.format() != rs.format.bgr8:
        raise ValueError("Expected BGR8 or RGB8 color stream.")
    if image.shape != (size[1], size[0], 3):
        raise ValueError("The RGB frame shape does not match its profile.")
    K = (intr.fx, intr.fy, intr.ppx, intr.ppy)

    def rectify(u, v):
        if intr.model == rs.distortion.none or not any(intr.coeffs):
            return u, v
        if intr.model == rs.distortion.modified_brown_conrady:
            raise ValueError("This color profile needs an external rectification map.")
        x, y, z = rs.rs2_deproject_pixel_to_point(intr, [u, v], 1.0)
        if not math.isfinite(z) or z <= 0:
            raise ValueError("Invalid camera ray.")
        return intr.fx*x/z + intr.ppx, intr.fy*y/z + intr.ppy

    detections = predict(detector, image, preview.vision.threshold)
    return preview.step(detections, depth, size, K, stamp, clock(), rectify)


def stream(args):
    weights = verify(args.weights)
    import numpy as np
    import pyrealsense2 as rs
    from Bottle_finder.bottledetector_live import BottleDetector

    with redirect_stdout(sys.stderr):
        detector = BottleDetector(weights=str(weights))
    pipeline, config = rs.pipeline(), rs.config()
    if args.bag:
        rs.config.enable_device_from_file(config, str(args.bag.resolve()), repeat_playback=False)
        config.enable_stream(rs.stream.color)
        config.enable_stream(rs.stream.depth)
    else:
        config.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
        config.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, args.fps)
    preview = Preview(args.mount, args.goal, args.conf)
    align = rs.align(rs.stream.color)
    profile = pipeline.start(config)
    playback = None
    try:
        if args.bag:
            playback = profile.get_device().as_playback()
            playback.set_real_time(False)
        last_number = -1
        count = 0
        while not args.frames or count < args.frames:
            ok, frames = pipeline.try_wait_for_frames(3000)
            if not ok:
                if playback is not None and playback.current_status() == rs.playback_status.stopped and count:
                    break
                raise RuntimeError("No complete frameset within three seconds.")
            # Live age starts at host receipt, not at the end of inference.
            # Replay uses recorded color timestamps so slow offline inference is allowed.
            received = time.monotonic()
            color = frames.get_color_frame()
            if not color or color.get_frame_number() <= last_number:
                raise RuntimeError("Missing or repeated color frame.")
            last_number = color.get_frame_number()
            stamp = received if playback is None else color.get_timestamp()/1000.
            clock = time.monotonic if playback is None else lambda: stamp
            row = camera_pair(rs, np, detector, frames, align, preview, stamp, clock)
            row["frame"] = last_number
            publish(row)
            count += 1
            if row["state"] == "HOLD":
                break
    finally:
        pipeline.stop()


class DemoDepth:
    """Analytic depth field for the offline demonstration."""
    def __init__(self, meters):
        self.meters = meters

    def get_width(self):
        return 1280

    def get_height(self):
        return 720

    def get_distance(self, u, v):
        return 0.0 if (u+v) % 11 == 0 else self.meters


def demonstration():
    """Drive the real bridge and controller with synthetic Norfair-like inputs."""
    preview = Preview((0.,0.,0.,0.), simulate_stability=True)
    last = None
    for i in range(200):
        t = i/20.
        x = max(.55, 1.4 - max(0., t-2)*.15)
        y = max(0., .32 - t*.16)
        u, v = 640 - 600*y/x, 360 + 600*.25/x
        target = SimpleNamespace(points=[[u-35,v-50],[u+35,v+50]], scores=[.96,.96])
        other = SimpleNamespace(points=[[90,220],[150,330]], scores=[.71,.71])
        row = preview.step([target,other], DemoDepth(x), (1280,720), (600,600,640,360), t, t)
        phase = (row["state"], tuple(v != 0 for v in row["velocity"]))
        if phase != last:
            yield row
            last = phase
        if row["state"] == "HOLD":
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true", help="Synthetic data, standard library only")
    mode.add_argument("--live", action="store_true", help="Start a connected RealSense camera")
    mode.add_argument("--bag", type=Path, help="Replay a RealSense RGB-D recording")
    parser.add_argument("--mount", type=float, nargs=4, metavar=("X","Y","Z","PITCH"),
                        help="Optical center in body coordinates (m), pitch down (deg)")
    parser.add_argument("--goal", type=float, nargs=3, metavar=("X","Y","Z"),
                        help="Grasp zone center in body coordinates (m). Default is illustrative.")
    parser.add_argument("--weights", type=Path, default=DEFAULT, help="Pinned local bottle_weights.pt")
    parser.add_argument("--conf", type=float, default=.5)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--frames", type=int, default=0, help="Limit the number of RGB-D frames")
    args = parser.parse_args()
    if args.demo:
        for row in demonstration():
            publish(row)
        return
    if args.bag and not args.bag.is_file():
        parser.error("The recording does not exist.")
    if args.frames < 0 or min(args.width,args.height,args.fps) <= 0 or not 0 < args.conf <= 1:
        parser.error("Invalid stream settings or confidence threshold.")
    if args.goal and (not args.mount or not all(map(math.isfinite,args.goal)) or args.goal[0] <= 0):
        parser.error("A finite forward goal and mount calibration are required.")
    if not args.mount:
        print("Camera coordinates only. No mount calibration supplied.", file=sys.stderr)
    elif not args.goal:
        print("Preview only. Using an illustrative grasp zone, not a measured one.", file=sys.stderr)
    try:
        stream(args)
    except (Exception, KeyboardInterrupt) as exc:
        publish(dict(preview_only=True, state="HOLD", velocity=(0,0,0),
                     reason=str(exc) or type(exc).__name__))
        return 130 if isinstance(exc, KeyboardInterrupt) else 1
    finally:
        publish(dict(preview_only=True, state="END", velocity=(0,0,0)))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BrokenPipeError:
        # A downstream reader such as head may close the JSON stream early.
        with open(os.devnull, "w") as sink:
            os.dup2(sink.fileno(), sys.stdout.fileno())
        raise SystemExit(0)
