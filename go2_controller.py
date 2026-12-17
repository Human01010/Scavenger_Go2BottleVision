"""High-level, supervised Go2 approach. No joint control or arm actuation."""
from dataclasses import dataclass, replace
import math
import threading
import time

from go2_bottle_pick import Config, Controller, Feedback, Intent, ZERO, clip

STATE_TOPICS = ("rt/lf/sportmodestate", "rt/sportmodestate")
REMOTE_TOPIC = "rt/wirelesscontroller"
AGE = .20
PERIOD = .05
LIMIT = (.10, .05, .18)       # forward, lateral, yaw
SLEW = (.20, .15, .50)        # nominal maximum rate of increase per second
MAX_DRIVE_SECONDS = 12.
MAX_TRAVEL = .75              # integrated requested translation, not odometry
MAX_TURN = .65                # integrated requested yaw in radians


class Interlock(RuntimeError):
    """A latched stop requires a fresh run."""


@dataclass(frozen=True)
class State:
    received: float
    source_ns: int
    mode: int
    error: int
    velocity: tuple
    yaw_rate: float
    rpy: tuple
    gyro: tuple

    @classmethod
    def decode(cls, m, now):
        stamp = int(m.stamp.sec)*10**9 + int(m.stamp.nanosec)
        return cls(now, stamp, int(m.mode), int(m.error_code), tuple(m.velocity),
                   float(m.yaw_speed), tuple(m.imu_state.rpy), tuple(m.imu_state.gyroscope))

    def check(self, now):
        if not 0 <= now-self.received <= AGE or self.source_ns <= 0:
            raise Interlock("Missing fresh, timestamped robot state")
        if self.error or self.mode not in (0, 1, 3):
            raise Interlock(f"Check robot mode {self.mode} and error {self.error}")
        if any(len(v) != 3 for v in (self.velocity,self.rpy,self.gyro)):
            raise Interlock("Invalid state shape")
        if not all(map(math.isfinite, self.velocity+self.rpy+self.gyro+(self.yaw_rate,))):
            raise Interlock("Non-finite robot state")
        if max(map(abs, self.rpy[:2])) > .22 or math.hypot(*self.velocity) > .32:
            raise Interlock("Excessive tilt or speed")
        if abs(self.yaw_rate) > .55 or math.hypot(*self.gyro) > 1.2:
            raise Interlock("Excessive rotation")

    def steady(self):
        return (math.hypot(*self.velocity) < .025 and abs(self.yaw_rate) < .045
                and math.hypot(*self.gyro) < .09 and max(map(abs,self.rpy[:2])) < .12)


@dataclass(frozen=True)
class Remote:
    received: float
    keys: int
    axes: tuple

    def neutral_sticks(self):
        return len(self.axes) == 4 and all(abs(x) < .10 for x in self.axes)


class Telemetry:
    """DDS subscriber only. Never creates a publisher or a SportClient."""
    def __init__(self):
        self.lock = threading.Lock()
        self.state = self.remote = self.mask = None
        self.failure = ""
        self.samples = self.packets = 0
        self.subscribers = []

    def connect(self, interface, topic):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_, WirelessController_
        ChannelFactoryInitialize(0, interface)
        for name, kind, callback in ((topic,SportModeState_,self.on_state),
                                      (REMOTE_TOPIC,WirelessController_,self.on_remote)):
            sub = ChannelSubscriber(name,kind)
            sub.Init(callback,0)
            self.subscribers.append(sub)

    def on_state(self, msg):
        with self.lock:
            try:
                new = State.decode(msg,time.monotonic())
                if self.state and new.source_ns <= self.state.source_ns:
                    if self.mask is not None:
                        self.failure = "Repeated or out-of-order sport state"
                    return
                if self.mask is not None:
                    new.check(new.received)
                    if self.state and new.received-self.state.received > AGE:
                        self.failure = "Robot state stream interrupted"
                self.state = new
                self.samples += 1
            except Exception as exc:
                self.failure = f"State rejected: {exc}"

    def on_remote(self, msg):
        with self.lock:
            try:
                new = Remote(time.monotonic(),int(msg.keys),(msg.lx,msg.ly,msg.rx,msg.ry))
                if self.mask is not None and (new.keys != self.mask or not new.neutral_sticks()
                        or (self.remote and new.received-self.remote.received > AGE)):
                    self.failure = "Remote released, interrupted, or overridden"
                self.remote = new
                self.packets += 1
            except Exception as exc:
                self.failure = f"Remote rejected: {exc}"

    def snapshot(self):
        with self.lock:
            if self.failure:
                raise Interlock(self.failure)
            return self.state,self.remote

    def engage(self, mask):
        with self.lock:
            self.mask = mask
            self._check_locked(time.monotonic())

    def _check_locked(self, now):
        if self.failure:
            raise Interlock(self.failure)
        if self.state is None:
            raise Interlock("No sport state")
        self.state.check(now)
        if (not self.remote or not 0 <= now-self.remote.received <= AGE
                or self.remote.keys != self.mask or not self.remote.neutral_sticks()):
            raise Interlock("No current hold-to-run authorization")

    def guard(self):
        with self.lock:
            self._check_locked(time.monotonic())

    def close(self):
        for sub in reversed(self.subscribers):
            sub.Close()


def sport_client():
    from unitree_sdk2py.go2.sport.sport_client import SportClient
    client = SportClient()
    client.SetTimeout(.8)
    client.Init()
    return client


def probe(client):
    code, version = client.GetServerApiVersion()
    if code != 0 or not version:
        raise Interlock(f"Sport service version query failed ({code})")
    return {"server_version":version, "client_version":client.GetApiVersion()}


class Driver:
    """Single writer with a separate expiry check. Never stand up or switch modes."""
    def __init__(self, client, guard, clock=time.monotonic):
        self.client, self.guard, self.clock = client, guard, clock
        self.lock = threading.Lock()
        self.quit = threading.Event()
        self.fault = ""
        self.moving = False
        self.deadline = 0.
        self.watcher = threading.Thread(target=self._watch, daemon=True)

    def __enter__(self):
        self.watcher.start()
        return self

    def _stop(self):
        if not self.moving:
            return
        error = ""
        for _ in range(3):
            try:
                code = self.client.StopMove()
                if code == 0:
                    self.moving = False
                    return
                error = str(code)
            except Exception as exc:
                error = str(exc)
        self.fault = "StopMove unconfirmed. Use independent manual stop now: "+error
        raise Interlock(self.fault)

    def _validate(self):
        if self.fault:
            raise Interlock(self.fault)
        if self.moving and self.clock() >= self.deadline:
            raise Interlock("Motion command expired")
        self.guard()

    def poll(self):
        with self.lock:
            if not self.moving or self.fault:
                return
            try:
                self._validate()
            except Exception as exc:
                self.fault = str(exc) or "Watchdog fault"
                self._stop()

    def _watch(self):
        while not self.quit.wait(.01):
            try:
                self.poll()
            except Interlock:
                return

    def send(self, velocity, frame_stamp):
        with self.lock:
            try:
                self._validate()
                if velocity == ZERO:
                    self._stop()
                    return
                now = self.clock()
                if (len(velocity)!=3 or velocity[0]<0 or
                        not all(abs(v)<=m for v,m in zip(velocity,LIMIT)) or
                        not 0 <= now-frame_stamp < AGE):
                    raise Interlock("Invalid or expired motion request")
                self.deadline = min(frame_stamp+AGE,now+.15)
                self.moving = True
                code = self.client.Move(*velocity)
                if code != 0:
                    raise Interlock(f"Move failed ({code})")
                self._validate()
            except BaseException as exc:
                self.fault = str(exc) or "Interrupted"
                self._stop()
                raise

    def __exit__(self,*args):
        self.quit.set()
        try:
            with self.lock:
                self._stop()
        finally:
            self.watcher.join(timeout=.5)


class Approach:
    """Compute bounded commands from fresh body-frame observations and real state."""
    def __init__(self, goal):
        if len(goal)!=3 or not all(map(math.isfinite,goal)) or goal[0]<=0:
            raise ValueError("A finite, measured forward goal is required")
        cfg = replace(Config(), goal=tuple(goal), task_timeout=MAX_DRIVE_SECONDS)
        self.fsm = Controller(lambda _:False, cfg=cfg, approach_only=True)
        self.prev = ZERO
        self.last = None
        self.travel = self.turn = 0.
        self.failure = ""

    def tick(self,now,obs,state):
        if self.failure:
            raise Interlock(self.failure)
        try:
            return self._tick(now,obs,state)
        except Exception as exc:
            self.failure = str(exc) or "Approach failure"
            raise

    def _tick(self,now,obs,state):
        state.check(now)
        dt = PERIOD if self.last is None else now-self.last
        if not 0 < dt < .15:
            raise Interlock("Control loop missed its deadline")
        self.last = now
        self.travel += math.hypot(*self.prev[:2])*dt
        self.turn += abs(self.prev[2])*dt
        if self.travel >= MAX_TRAVEL or self.turn >= MAX_TURN:
            raise Interlock("Short trial motion budget exhausted")
        if (not obs or not obs.valid or not 0 <= now-obs.stamp < AGE or
                not all(map(math.isfinite,obs.xyz))):
            raise Interlock("Missing or stale target")
        gx,gy,gz = self.fsm.cfg.goal
        x,y,z = obs.xyz
        if x < gx-self.fsm.cfg.tol[0] or abs(z-gz) > .12 or abs(math.atan2(y-gy,x)) > .55:
            raise Interlock("Target outside the supervised approach corridor")
        # The operator has confirmed a mechanically secured arm and a clear lane.
        fb = Feedback(state.received,True,True,state.steady())
        result = self.fsm.tick(now,obs,fb)
        if result.state == "HOLD" or result.start_arm:
            raise Interlock(result.reason or "Arm commands are disabled")
        if result.state not in ("DOCK","TURN"):
            self.prev = ZERO
        else:
            def limited(old, requested, cap, rate):
                if requested*old < 0:
                    return 0.
                return clip(requested,min(cap,abs(old)+rate*min(dt,PERIOD)))
            self.prev = tuple(limited(*args) for args in zip(self.prev,result.velocity,LIMIT,SLEW))
        return replace(result,velocity=self.prev)
