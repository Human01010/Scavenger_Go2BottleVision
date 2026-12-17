#!/usr/bin/env python3
"""Go2 EDU. Inspect DDS, rehearse with telemetry, or run one supervised approach."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
import math
import multiprocessing as mp
from pathlib import Path
from queue import Empty
import signal
import socket
import sys
import time

from fetch_weights import DEFAULT, verify
from go2_controller import (AGE, PERIOD, STATE_TOPICS, Approach, Driver, Interlock,
                            Telemetry, probe, sport_client)
from go2_bottle_pick import ZERO
from vision_bridge import VisionBridge
from main import camera_pair


def emit(**data):
    print(json.dumps(data,allow_nan=False,separators=(",",":")),flush=True)


class LiveTarget:
    """Only one visible bottle is allowed for a supervised trial."""
    def __init__(self,args):
        self.vision = VisionBridge(args.mount,args.conf)

    def step(self,detections,depth,size,K,stamp,now,rectify):
        if len(detections)!=1:
            self.vision.last = None
            return None,"Expected exactly one bottle"
        m = self.vision.observe(detections,depth,size,K,stamp,rectify)
        if m is None or not 0 <= time.monotonic()-stamp < AGE:
            self.vision.last = None
            return None,self.vision.reason or "Vision latency exceeds 200 ms"
        return m.position(),""


def capture(args, queue, cancel):
    """Isolate camera blocking and inference from the command loop."""
    pipe = None
    started = False
    try:
        from contextlib import redirect_stdout
        import numpy as np
        import pyrealsense2 as rs
        from Bottle_finder.bottledetector_live import BottleDetector
        with redirect_stdout(sys.stderr):
            model = BottleDetector(weights=str(verify(args.weights)))
        reader = LiveTarget(args)
        pipe, cfg = rs.pipeline(), rs.config()
        cfg.enable_stream(rs.stream.color,args.width,args.height,rs.format.bgr8,args.fps)
        cfg.enable_stream(rs.stream.depth,args.width,args.height,rs.format.z16,args.fps)
        align = rs.align(rs.stream.color)
        pipe.start(cfg)
        started = True
        numbers=(-1,-1)
        while not cancel.is_set():
            ok, frames = pipe.try_wait_for_frames(1000)
            stamp = time.monotonic()
            if not ok:
                raise Interlock("RealSense timeout")
            color, depth = frames.get_color_frame(),frames.get_depth_frame()
            if not color or not depth:
                raise Interlock("Incomplete RGB-D pair")
            ids=(color.get_frame_number(),depth.get_frame_number())
            if any(n<=prev for n,prev in zip(ids,numbers)):
                raise Interlock("Duplicate RGB or depth frame")
            numbers=ids
            if (color.get_frame_timestamp_domain()!=depth.get_frame_timestamp_domain()
                    or not abs(color.get_timestamp()-depth.get_timestamp()) <= 50):
                raise Interlock("RGB and depth timestamps are not synchronized")
            obs,reason=camera_pair(rs,np,model,frames,align,reader,stamp,time.monotonic)
            queue.put(("frame",obs,reason),timeout=.1)
    except Exception as exc:
        queue.put(("error",None,f"{type(exc).__name__}: {exc}"),timeout=.2)
    finally:
        if started:
            pipe.stop()


def scan(bus,seconds):
    start=time.monotonic()
    last_key=None
    report_at=0.
    while time.monotonic()-start < seconds:
        state,remote=bus.snapshot()
        now=time.monotonic()
        key=remote.keys if remote else None
        if now>=report_at or last_key!=key:
            emit(mode="READ_ONLY",sport_packets=bus.samples,remote_packets=bus.packets,
                 state=asdict(state) if state else None,
                 state_age_ms=round(1000*(now-state.received),1) if state else None,
                 keys_hex=hex(key) if key is not None else None,
                 sticks=remote.axes if remote else None,
                 remote_age_ms=round(1000*(now-remote.received),1) if remote else None)
            last_key=key
            report_at=now+.5
        time.sleep(.025)
    state,remote=bus.snapshot()
    now=time.monotonic()
    if bus.samples<3 or state is None or not 0<=now-state.received<AGE:
        raise Interlock("No fresh state stream. Check the NIC, DDS domain 0 and state topic.")
    emit(mode="READ_ONLY",result="SPORT_STATE_RECEIVED",state_packets=bus.samples,
         remote_fresh=remote is not None and 0<=now-remote.received<AGE,
         note="Receiving data does not prove motion authority.")


class ReadyGate:
    """Require a stationary start, three distinct frames and a fresh operator edge."""
    def __init__(self,mask):
        self.mask=mask
        self.since=None
        self.frames=0
        self.last=None
        self.neutral_at=None
        self.ready_at=None

    def reset(self):
        self.since=self.last=self.neutral_at=self.ready_at=None
        self.frames=0

    def update(self,now,state,remote,obs):
        if not state or not obs or not 0<=now-obs.stamp<AGE:
            self.reset()
            return "WAIT_TARGET"
        state.check(now)
        if not state.steady() or state.mode not in (0,1):
            self.reset()
            return "WAIT_STANDING"
        if self.last is not None:
            if (obs.stamp-self.last.stamp>=AGE or obs.stamp<self.last.stamp or
                    math.dist(obs.xyz,self.last.xyz)>.05 or obs.track_id!=self.last.track_id):
                self.reset()
        if self.since is None:
            self.since=now
        if not self.last or self.last.stamp!=obs.stamp:
            self.frames+=1
        self.last=obs
        if self.frames<3 or now-self.since<.5:
            return "WAIT_STABLE"
        if self.mask is None:
            return "START"
        if not remote or not 0<=now-remote.received<AGE or not remote.neutral_sticks():
            self.neutral_at=self.ready_at=None
            return "WAIT_REMOTE"
        if remote.keys==0:
            if self.neutral_at is None:
                self.neutral_at=remote.received
            if remote.received-self.neutral_at>=.3:
                self.ready_at=remote.received
                return "READY_HOLD_KEY"
            return "WAIT_NEUTRAL"
        if remote.keys==self.mask and self.ready_at is not None and remote.received>self.ready_at:
            return "START"
        self.neutral_at=self.ready_at=None
        return "RELEASE_KEYS"


def run_loop(args,bus,worker,queue,driver):
    start=time.monotonic()
    gate=ReadyGate(args.hold_mask)
    controller=Approach(args.goal)
    active=False
    obs=None
    status=""
    last_phase=""
    report_at=0.
    while True:
        wake=time.monotonic()+PERIOD
        if not worker.is_alive():
            raise Interlock("Vision worker exited")
        # Consume every pending observation. A lost frame cannot be masked by a good one.
        for _ in range(8):
            try:
                kind, obs, status=queue.get_nowait()
            except Empty:
                break
            if kind=="error":
                raise Interlock(status)
            if obs is None:
                gate.reset()
                if active:
                    raise Interlock(status or "Bottle lost")
        state,remote=bus.snapshot()
        now=time.monotonic()
        if not active:
            if now-start>90.:
                raise Interlock("Startup timed out")
            phase=gate.update(now,state,remote,obs)
            if phase=="START":
                if args.hold_mask is not None:
                    bus.engage(args.hold_mask)
                active=True
        if active:
            if args.hold_mask is not None:
                bus.guard()
            if state is None:
                raise Interlock("No robot state")
            intent=controller.tick(now,obs,state)
            phase=intent.state
            velocity=intent.velocity
            if driver is not None:
                driver.send(velocity,obs.stamp)
        else:
            velocity=ZERO
        if phase!=last_phase or now>=report_at:
            emit(mode="APPROACH" if driver else "SHADOW",state=phase,velocity=velocity,
                 xyz=obs.xyz if obs else None,reason=status,
                 measured_speed=math.hypot(*state.velocity) if state else None,
                 frame_age_ms=round((now-obs.stamp)*1000,1) if obs else None)
            last_phase=phase
            report_at=now+.5
        if phase=="ARRIVED":
            return
        time.sleep(max(0.,wake-time.monotonic()))


def session(args,bus):
    verify(args.weights)
    ctx=mp.get_context("spawn")
    inbox,cancel=ctx.Queue(maxsize=8),ctx.Event()
    worker=ctx.Process(target=capture,args=(args,inbox,cancel),daemon=True)
    manager=nullcontext(None)
    if args.approach:
        client=sport_client()
        emit(mode="VERSION_QUERY",**probe(client))
        client.SetTimeout(.12)
        manager=Driver(client,bus.guard)
    worker.start()
    try:
        with manager as driver:
            run_loop(args,bus,worker,inbox,driver)
    finally:
        cancel.set()
        worker.join(2.)
        if worker.is_alive():
            worker.terminate()
            worker.join(1.)
        inbox.close()


def parse(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    modes=p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--interfaces",action="store_true",help="List local NIC names only")
    modes.add_argument("--check",action="store_true",help="Subscribe to telemetry only")
    modes.add_argument("--probe",action="store_true",help="Query the sport API version without motion")
    modes.add_argument("--shadow",action="store_true",help="Live camera and state, no movement")
    modes.add_argument("--approach",action="store_true",help="REAL MOTION. One supervised approach")
    p.add_argument("--interface",help="Explicit robot-facing NIC on an isolated, single-Go2 network")
    p.add_argument("--topic",choices=STATE_TOPICS,default=STATE_TOPICS[0])
    p.add_argument("--seconds",type=float,default=6.,help="Duration of the read-only check")
    p.add_argument("--mount",type=float,nargs=4,metavar=("X","Y","Z","PITCH"))
    p.add_argument("--goal",type=float,nargs=3,metavar=("X","Y","Z"))
    p.add_argument("--weights",type=Path,default=DEFAULT)
    p.add_argument("--width",type=int,default=1280)
    p.add_argument("--height",type=int,default=720)
    p.add_argument("--fps",type=int,default=30)
    p.add_argument("--conf",type=float,default=.65)
    p.add_argument("--hold-mask",type=lambda v:int(v,0),help="Verified single remote key bit")
    p.add_argument("--arm-secured",action="store_true",help="Arm physically stowed and secured")
    p.add_argument("--lane-clear",action="store_true",help="Operator verified a clear test area")
    args=p.parse_args(argv)
    if not args.interfaces and not args.interface:
        p.error("Supply --interface with the verified robot-facing NIC")
    if args.hold_mask is not None and (not 0<args.hold_mask<65536 or args.hold_mask & (args.hold_mask-1)):
        p.error("Specify exactly one verified remote key bit")
    if args.approach and not (args.arm_secured and args.lane_clear and args.hold_mask):
        p.error("Real motion needs --arm-secured, --lane-clear, and --hold-mask")
    if args.approach or args.shadow:
        if (not args.mount or not args.goal or not all(map(math.isfinite,args.mount+args.goal))
                or args.goal[0]<=0 or abs(args.mount[3])>90):
            p.error("Measured --mount X Y Z PITCH and --goal X Y Z are required")
        if not .5<=args.conf<=1 or min(args.width,args.height,args.fps)<=0:
            p.error("Invalid confidence or stream profile")
    if not 1<=args.seconds<=120:
        p.error("Check duration must be between 1 and 120 seconds")
    return args


def interrupt(*_):
    raise KeyboardInterrupt


def main(argv=None):
    args=parse(argv)
    names=[name for _,name in socket.if_nameindex()]
    if args.interfaces:
        emit(local_interfaces=names)
        return 0
    if args.interface not in names:
        print("Unknown interface. Run --interfaces on this host.",file=sys.stderr)
        return 2
    bus=Telemetry()
    signal.signal(signal.SIGTERM,interrupt)
    try:
        bus.connect(args.interface,args.topic)
        if args.check:
            scan(bus,args.seconds)
        elif args.probe:
            emit(mode="VERSION_QUERY",**probe(sport_client()))
        else:
            session(args,bus)
        return 0
    except ModuleNotFoundError as exc:
        print(f"Missing dependency: {exc.name}. See the SDK setup in README.md.",file=sys.stderr)
        return 1
    except (KeyboardInterrupt,Exception) as exc:
        print(f"HALTED: {str(exc) or type(exc).__name__}",file=sys.stderr)
        return 130 if isinstance(exc,KeyboardInterrupt) else 1
    finally:
        bus.close()


if __name__=="__main__":
    raise SystemExit(main())
