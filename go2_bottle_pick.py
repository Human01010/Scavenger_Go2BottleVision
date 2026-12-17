#!/usr/bin/env python3
"""Go2 bottle pickup simulation. Python 3.9+ with no external dependencies.

    python3 go2_bottle_pick.py --xy 1.4 0.32
    python3 go2_bottle_pick.py --test

This offline demo assumes a stationary bottle, a known grasp direction,
and a clear, level floor. The robot approaches the bottle from the front.
Position refers to the center of the planned grasp. The visible surface
may be closer to the camera. Calibrate all parameters on the actual setup.

Controller.tick returns commands without sending them to hardware.
The hardware adapter must synchronize clocks, transform coordinates, limit
acceleration, run an independent watchdog, confirm stops, and allow manual
takeover. Map nonzero velocity commands to SportClient.Move and request
StopMove on entry to STOP. On a fault, stop the base and hold the arm safely.
Never use simulated feedback to control hardware.
"""
import argparse
import math
from dataclasses import dataclass, replace
from statistics import median
from typing import Optional, Tuple

Point = Tuple[float, float, float]
ZERO = (0.0, 0.0, 0.0)
STEPS = ("PREGRASP_OPEN", "APPROACH_ARM", "CLOSE", "LIFT", "VERIFY", "STOW_LOADED")


@dataclass(frozen=True)
class Config:
    # Set the center and half-widths of the measured zone where the stationary robot
    # can see, grasp, and lift the bottle without a collision.
    goal: Point = (0.55, 0.0, -0.25)  # The ground is usually below the base_link origin.
    tol: Point = (0.045, 0.035, 0.025)
    max_age: float = 0.20
    settle: float = 0.50
    spread: float = 0.012  # Maximum per-axis range across frames after settling.
    task_timeout: float = 40.0
    step_timeout: float = 6.0


@dataclass(frozen=True)
class Position:
    stamp: float             # Capture time in seconds on the same clock as now.
    track_id: int
    xyz: Point               # Meters in base_link (forward, left, up) at capture time.
    valid: bool              # Depth and detection quality checks passed.


@dataclass(frozen=True)
class Feedback:
    stamp: float
    enabled: bool           # Operator enabled, path clear, hardware and link healthy.
    arm_stowed: bool        # The arm is in its stowed position.
    stable: bool            # Based on measured velocity, attitude, and angular rates.
    done: str = ""          # Current step only. Set enabled=False on failure.
    held: bool = False      # The bottle is still in the gripper after lifting.


@dataclass(frozen=True)
class Intent:
    state: str
    velocity: Point = ZERO  # (vx, vy, yaw_rate) in m/s, m/s, rad/s.
    start_arm: str = ""     # Send once on entry and wait for the matching done signal.
    target: Optional[Point] = None
    reason: str = ""


def clip(v, limit):
    return max(-limit, min(limit, v))


class Controller:
    """Create one controller per task.

    plan_ok takes a target in the body frame and must check the complete
    trajectory for feasibility and collisions.
    """
    def __init__(self, plan_ok, cfg=Config(), *, approach_only=False):
        self.approach_only = approach_only
        self.cfg, self.plan_ok = cfg, plan_ok
        self.state = "DOCK"
        self.started = self.last_tick = self.still_since = None
        self.locked = self.target = None
        self.last_frame = -math.inf
        self.samples = []
        self.reason = ""

    def fault(self, reason):
        self.reason = reason
        self.state = "HOLD"
        return Intent("HOLD", reason=reason)

    def start_step(self, now, step):
        self.state, self.sent = step, now
        return Intent(step, start_arm=step, target=self.target)

    def tick(self, now: float, obs: Optional[Position], fb: Feedback) -> Intent:
        cfg = self.cfg
        if self.state in ("HOLD", "DONE", "ARRIVED"):
            return Intent(self.state, reason=self.reason)
        if not math.isfinite(now) or not fb.enabled or not 0 <= now-fb.stamp <= cfg.max_age:
            return self.fault("Check operator authorization, path clearance, and device feedback.")
        if self.started is None:
            self.started = now
        if self.last_tick is not None and not 0 < now-self.last_tick <= cfg.max_age:
            return self.fault("Control loop interrupted or clock error.")
        self.last_tick = now
        if now-self.started > cfg.task_timeout:
            return self.fault("Task timed out.")
        if self.state in STEPS:
            # The arm can block the camera. Use the verified target and keep the base still.
            if not fb.stable or now-self.sent > cfg.step_timeout:
                return self.fault("Base unstable during arm motion or arm step timed out.")
            if fb.done != self.state or fb.stamp <= self.sent:
                return Intent(self.state)
            if self.state in ("VERIFY", "STOW_LOADED") and not fb.held:
                return self.fault("Could not confirm that the gripper holds the bottle.")
            if self.state == STEPS[-1]:
                if not fb.arm_stowed:
                    return self.fault("Could not confirm that the arm is stowed.")
                self.state = "DONE"
                return Intent("DONE")
            return self.start_step(now, STEPS[STEPS.index(self.state)+1])

        if not fb.arm_stowed:
            return self.fault("Stow the arm before moving the base.")
        if (obs is None or not obs.valid or not 0 <= now-obs.stamp <= cfg.max_age
                or obs.stamp < self.last_frame or not all(map(math.isfinite, obs.xyz))):
            return self.fault("No valid, recent target observation.")
        if self.locked is None:
            self.locked = obs.track_id
        if self.locked != obs.track_id:
            return self.fault("Target ID changed.")
        fresh = obs.stamp > self.last_frame
        self.last_frame = obs.stamp
        x, y, z = obs.xyz
        gx, gy, _ = cfg.goal
        dx, dy, _ = cfg.tol
        if x <= 0:
            return self.fault("Target is outside the forward half-plane.")
        if self.state == "DOCK":
            # Turn at a distance, then strafe at a fixed heading up close. Never reverse.
            bearing = math.atan2(y-gy, x)
            if math.hypot(x, y-gy) > gx+0.20 and abs(bearing) > 0.10:
                return Intent("TURN", (0.0, 0.0, clip(1.4*bearing, 0.30)))
            if x < gx-dx:
                return self.fault("Target too close. Reposition manually.")
            # Leave room for braking and measurement error inside the verified grasp zone.
            if x > gx+dx/2 or abs(y-gy) > dy/2:
                vx = 0 if abs(y-gy) > 0.12 or x <= gx+dx/2 else clip(0.8*(x-gx), 0.15)
                vy = 0 if abs(y-gy) <= dy/2 else clip(0.9*(y-gy), 0.08)
                return Intent("DOCK", (vx, vy, 0.0))
            self.state = "SETTLE"
            return Intent("STOP")

        if not fb.stable:
            self.still_since = None
            self.samples.clear()
            return Intent("SETTLE")
        if self.still_since is None:
            self.still_since = now
        if not fresh or obs.stamp < self.still_since + cfg.settle:
            return Intent("SETTLE")
        if any(abs(p-g) > d for p, g, d in zip(obs.xyz, cfg.goal, cfg.tol)):
            return self.fault("Target outside the measured grasp zone after settling.")
        self.samples.append(obs.xyz)
        if len(self.samples) < 5:
            return Intent("RECHECK")
        axes = list(zip(*self.samples))
        if any(max(a)-min(a) > cfg.spread for a in axes):
            return self.fault("Target position varies too much across verification frames.")
        self.target = tuple(median(a) for a in axes)
        if self.approach_only:
            self.state = "ARRIVED"
            return Intent("ARRIVED", target=self.target)
        if not self.plan_ok(self.target):
            return self.fault("Path check failed for grasping, lifting, or stowing.")
        return self.start_step(now, STEPS[0])


def demo(x, y, verbose=True):
    """Simulate planar motion and braking lag with mock planning, arm, and grip feedback."""
    c = Controller(plan_ok=lambda p: True)  # Simulation only. This bypasses real path checks.
    dt, actual = 0.05, ZERO
    pending, previous, due = "", "", -1
    stowed = True
    if verbose:
        print("OFFLINE | Simulated target, base motion, and arm feedback. No hardware connected.")
        print("  t(s)    Target x,y (m)   State            vx / vy / yaw_rate")
    for i in range(1000):
        now = i*dt
        done = pending if i == due else ""
        if done == STEPS[-1]:
            stowed = True
        fb = Feedback(now, True, stowed, max(map(abs, actual)) < 0.008,
                      done, done in ("VERIFY", "STOW_LOADED"))
        obs = Position(now, 1, (x, y, c.cfg.goal[2]), True) if stowed else None
        out = c.tick(now, obs, fb)
        if verbose and (out.state != previous or (out.velocity != ZERO and i % 20 == 0)):
            print(f"{now:6.2f}  {x:6.3f},{y:6.3f}     {out.state:16} "
                  + " ".join(f"{v:+.3f}" for v in out.velocity), out.reason)
            if out.start_arm == STEPS[0]:
                print("  Verified grasp point in base_link [m]", tuple(round(a, 4) for a in out.target))
        previous = out.state
        if out.state in ("DONE", "HOLD"):
            return out.state
        if out.start_arm:
            stowed, pending, due = False, out.start_arm, i+8
        actual = tuple(0.6*a + 0.4*b for a, b in zip(actual, out.velocity))
        vx, vy, w = actual
        u, v = x-vx*dt, y-vy*dt
        a = w*dt
        x, y = u*math.cos(a)+v*math.sin(a), -u*math.sin(a)+v*math.cos(a)
    raise RuntimeError("The simulation did not reach a terminal state.")


def tests():
    import unittest

    class TestPick(unittest.TestCase):
        def setUp(self):
            self.c = Controller(lambda p: True)
            self.p = Position(0.0, 1, Config().goal, True)
            self.fb = Feedback(0.0, True, True, True)

        def feed(self, i, xyz=None, **kwargs):
            t = i/20
            return self.c.tick(t, replace(self.p, stamp=t, xyz=xyz or self.p.xyz),
                               replace(self.fb, stamp=t, **kwargs))

        def test_demo(self):
            for xy in [(1.4, 0.32), (1.5, -0.55), (0.55, 0.0), (0.75, -0.08)]:
                self.assertEqual(demo(*xy, verbose=False), "DONE")

        def test_stale_frame(self):
            self.assertEqual(self.c.tick(.3, self.p, replace(self.fb, stamp=.3)).state, "HOLD")

        def test_invalid_and_latched(self):
            self.assertEqual(self.feed(0, (math.nan, 0, 0)).state, "HOLD")
            self.assertEqual(self.feed(1).state, "HOLD")

        def test_too_close(self):
            self.assertEqual(self.feed(0, (.30, 0, -.25)).state, "HOLD")

        def test_id(self):
            self.feed(0)
            self.p = replace(self.p, track_id=2)
            self.assertEqual(self.feed(1).state, "HOLD")

        def test_stow(self):
            self.assertEqual(self.feed(0, (1.0, 0, -.25), arm_stowed=False).state, "HOLD")

        def test_drift(self):
            self.feed(0)
            for i in range(1, 16):
                out = self.feed(i, (.68, 0, -.25))
            self.assertEqual(out.state, "HOLD")

        def test_no_plan(self):
            self.c = Controller(lambda p: False)
            for i in range(20):
                out = self.feed(i)
                self.assertFalse(out.start_arm)
            self.assertEqual(out.state, "HOLD")

        def test_interlock(self):
            sent = []
            for i in range(22):
                out = self.feed(i)
                if out.start_arm:
                    sent.append(out.start_arm)
                self.assertEqual(out.velocity, ZERO)
            self.assertEqual(sent, [STEPS[0]])
            self.assertEqual(self.feed(22, stable=False).state, "HOLD")

        def test_repeat_frame(self):
            for i in range(13):
                self.feed(i)
            for i in range(13, 16):
                t = i/20
                out = self.c.tick(t, replace(self.p, stamp=.60), replace(self.fb, stamp=t))
                self.assertFalse(out.start_arm)
                self.assertEqual(len(self.c.samples), 2)

        def test_varying_depth(self):
            for i in range(18):
                out = self.feed(i, (.55, 0, -.25 + (-1)**i * .009))
            self.assertEqual(out.state, "HOLD")

        def test_no_enable(self):
            self.assertEqual(self.feed(0, enabled=False).state, "HOLD")

        def test_feedback_watchdog(self):
            self.assertEqual(self.c.tick(1, replace(self.p, stamp=1), self.fb).state, "HOLD")

        def test_target_loss(self):
            self.feed(0, (1.0, 0.2, -.25))
            out = self.c.tick(.05, None, replace(self.fb, stamp=.05))
            self.assertEqual((out.state, out.velocity), ("HOLD", ZERO))

        def test_failed_grip(self):
            for i in range(20):
                self.feed(i)
            for i, name in enumerate(STEPS[:-1], start=20):
                out = self.feed(i, arm_stowed=False, done=name)
                self.assertEqual(out.velocity, ZERO)
            self.assertEqual(out.state, "HOLD")

        def test_timeout(self):
            for i in range(150):
                out = self.feed(i)
            self.assertEqual(out.state, "HOLD")

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestPick)
    return unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--xy", type=float, nargs=2, default=(1.4, 0.32), help="Initial bottle position in meters (forward, left)")
    parser.add_argument("--test", action="store_true", help="Run offline tests")
    args = parser.parse_args()
    if args.test:
        raise SystemExit(0 if tests() else 1)
    demo(*args.xy)
