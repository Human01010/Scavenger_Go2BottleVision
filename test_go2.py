"""Go2 EDU adapter tests with a fake transport only. No hardware is used."""
from contextlib import redirect_stderr
from queue import Empty
from dataclasses import replace
import io
import math
from types import SimpleNamespace as NS
import time
import unittest
from unittest.mock import Mock, patch

from go2_bottle_pick import Position, ZERO
from go2_controller import (Approach, Driver, Interlock, LIMIT, Remote, State,
                            Telemetry, probe)
from go2_run import LiveTarget, ReadyGate, parse, run_loop
from main import DemoDepth

GOAL = (.55,0.,-.25)
MASK = 1   # Test data, not a recommendation for a physical key.


def standing(t):
    return State(t, int(1e9*(1+t)),1,0,ZERO,0.,ZERO,ZERO)


def bottle(t,x=.95,y=0.,z=-.25):
    return Position(t,1,(x,y,z),True)


def remote(t,keys=MASK):
    return Remote(t,keys,(0.,)*4)


def fake_client():
    result=Mock()
    result.Move.return_value=0
    result.StopMove.return_value=0
    return result


class LinkTests(unittest.TestCase):
    def test_cli_defaults(self):
        with redirect_stderr(io.StringIO()):
            for argv in ([],["--approach"],["--check","--approach","--interface","nic"],
                         ["--approach","--interface","nic","--hold-mask","0x3"],
                         ["--shadow","--interface","nic"],
                         ["--approach","--interface","nic","--lane-clear","--arm-secured","--hold-mask","1"]):
                with self.assertRaises(SystemExit):
                    parse(argv)
        self.assertFalse(parse(["--check","--interface","nic"]).approach)

    def test_state_decode(self):
        m=NS(stamp=NS(sec=4,nanosec=57),mode=1,error_code=0,velocity=ZERO,
             yaw_speed=0.,imu_state=NS(rpy=ZERO,gyroscope=ZERO))
        state=State.decode(m,5)
        self.assertEqual(state.source_ns,4000000057)
        self.assertTrue(state.steady())
        self.assertFalse(replace(state,yaw_rate=.11).steady())

    def test_probe_has_no_motion(self):
        client=fake_client()
        client.GetServerApiVersion.return_value=(0,"v")
        client.GetApiVersion.return_value="v"
        self.assertEqual(probe(client)["server_version"],"v")
        client.GetServerApiVersion.return_value=(1,None)
        with self.assertRaises(Interlock):
            probe(client)
        client.Move.assert_not_called()
        client.StopMove.assert_not_called()

    def test_bad_telemetry(self):
        for changes in (dict(error=1),dict(mode=7),dict(rpy=(0.,.3,0.)),
                        dict(velocity=(math.nan,0,0)),dict(received=.45),dict(source_ns=0),
                        dict(gyro=(2.,0,0)),dict(yaw_rate=.8)):
            with self.subTest(changes=changes),self.assertRaises(Interlock):
                replace(standing(1.),**changes).check(1.)

    def test_remote_release_latched(self):
        bus=Telemetry()
        bus.state=standing(time.monotonic())
        bus.remote=remote(time.monotonic())
        bus.engage(MASK)
        for k in (0,MASK):
            bus.on_remote(NS(keys=k,lx=0.,ly=0.,rx=0.,ry=0.))
        with self.assertRaises(Interlock):
            bus.guard()

    def test_stale_or_overridden_remote(self):
        for r in (remote(time.monotonic()-1),replace(remote(time.monotonic()),axes=(.2,0,0,0)),
                  remote(time.monotonic(),3),remote(time.monotonic(),0)):
            b=Telemetry()
            b.state=standing(time.monotonic())
            b.remote=r
            with self.assertRaises(Interlock):
                b.engage(MASK)

    def test_fresh_button_edge(self):
        g=ReadyGate(MASK)
        for i in range(20):
            t=i*.05
            self.assertNotEqual(g.update(t,standing(t),remote(t),bottle(t)),"START")
        for i in range(20,30):
            t=i*.05
            phase=g.update(t,standing(t),remote(t,0),bottle(t))
        self.assertEqual(phase,"READY_HOLD_KEY")
        self.assertEqual(g.update(1.5,standing(1.5),remote(1.5),bottle(1.5)),"START")

    def test_single_bottle(self):
        target=LiveTarget(NS(mount=(0,0,0,0),conf=.65))
        d=NS(points=[[600,430],[680,515]],scores=[.96,.96])
        for det in ([],[d,d]):
            obs,_=target.step(det,DemoDepth(1.),(1280,720),(600,600,640,360),
                              time.monotonic(),time.monotonic(),None)
            self.assertIsNone(obs)


class OutputTest(unittest.TestCase):
    def setUp(self):
        self.client=fake_client()
        self.now=0.
        self.drive=Driver(self.client,lambda:None,lambda:self.now)

    def test_quiet_until_command(self):
        with self.drive as d:
            d.send(ZERO,0.)
        self.client.Move.assert_not_called()
        self.client.StopMove.assert_not_called()

    def test_stop_on_exit(self):
        with self.drive as d:
            d.send((.03,0.,0.),0.)
        self.client.StopMove.assert_called_once()

    def test_watchdog(self):
        self.drive.send((.04,0.,0.),0.)
        self.now=.16
        self.drive.poll()
        self.client.StopMove.assert_called_once()
        with self.assertRaises(Interlock):
            self.drive.send((.04,0.,0.),self.now)

    def test_expire_based_on_frame_age(self):
        self.now=.18
        self.drive.send((.03,0.,0.),0.)
        self.now=.21
        self.drive.poll()
        self.client.StopMove.assert_called_once()

    def test_remote_override(self):
        self.drive.send((.03,0.,0.),0.)
        self.drive.guard=Mock(side_effect=Interlock("lost"))
        self.drive.poll()
        self.client.StopMove.assert_called_once()

    def test_move_failure(self):
        self.client.Move.return_value=99
        with self.assertRaises(Interlock):
            self.drive.send((.04,0.,0.),0.)
        self.client.StopMove.assert_called_once()

    def test_stop_retries_and_reports_failure(self):
        self.drive.send((.04,0.,0.),0.)
        self.client.StopMove.return_value=88
        with self.assertRaisesRegex(Interlock,"manual stop"):
            self.drive.send(ZERO,0.)
        self.assertGreaterEqual(self.client.StopMove.call_count,3)

    def test_reject_bad_velocity(self):
        for v in ((-.05,0,0),(math.nan,0,0),(.5,0,0),(0,.11,0),(0,0,.8)):
            with self.assertRaises(Interlock):
                Driver(self.client,lambda:None,lambda:0.).send(v,0.)
        self.client.Move.assert_not_called()

    def test_real_watchdog_thread(self):
        with self.drive as d:
            d.send((.04,0.,0.),0.)
            self.now=.25
            for _ in range(50):
                if self.client.StopMove.called:
                    break
                time.sleep(.005)
            self.assertTrue(self.client.StopMove.called)


class ApproachTest(unittest.TestCase):
    def test_bad_target(self):
        for p in (None,bottle(1,.40),bottle(1,z=.20),bottle(.55),bottle(1,y=.99)):
            with self.assertRaises(Interlock):
                Approach(GOAL).tick(1,p,standing(1))

    def test_late_tick(self):
        task=Approach(GOAL)
        task.tick(0,bottle(0),standing(0))
        with self.assertRaises(Interlock):
            task.tick(.18,bottle(.18),standing(.18))

    def test_still_required(self):
        task=Approach(GOAL)
        for i in range(35):
            t=i*.05
            step=task.tick(t,bottle(t,.55),replace(standing(t),yaw_rate=.08))
            self.assertEqual(step.velocity,ZERO)
            self.assertIn(step.state,("STOP","SETTLE"))

    def test_limit_when_target_does_not_approach(self):
        task=Approach(GOAL)
        with self.assertRaisesRegex(Interlock,"budget"):
            for i in range(240):
                t=i*.05
                task.tick(t,bottle(t),standing(t))

    def test_synthetic_closed_loop(self):
        for initial_y in (-.16,0.,.16):
            task=Approach(GOAL)
            x,y=.98,initial_y
            v=ZERO
            phases=[]
            target=LiveTarget(NS(mount=(0,0,0,0),conf=.65))
            with patch("go2_run.time.monotonic") as clock:
                for i in range(220):
                    t=i*.05
                    clock.return_value=t
                    u,w=640-600*y/x,360+600*.25/x
                    det=NS(points=[[u-40,w-35],[u+40,w+35]],scores=[.93,.93])
                    obs,_=target.step([det],DemoDepth(x),(1280,720),(600,600,640,360),t,t,None)
                    s=replace(standing(t),velocity=(v[0],v[1],0.),yaw_rate=v[2])
                    intent=task.tick(t,obs,s)
                    phases.append(intent.state)
                    self.assertFalse(intent.start_arm)
                    v=intent.velocity
                    self.assertTrue(all(abs(k)<=cap for k,cap in zip(v,LIMIT)))
                    a,b,r=x-v[0]*.05,y-v[1]*.05,v[2]*.05
                    x,y=a*math.cos(r)+b*math.sin(r),-a*math.sin(r)+b*math.cos(r)
                    if intent.state=="ARRIVED":
                        break
            self.assertEqual(phases[-1],"ARRIVED")
            self.assertIn("RECHECK",phases)
            self.assertEqual(v,ZERO)


class SessionTests(unittest.TestCase):
    def simulate(self, live):
        now=[0.]
        worker=NS(is_alive=lambda: True)
        clock=lambda:now[0]
        def sleep(dt):
            now[0]+=dt
        class Frames:
            last=-1.
            def get_nowait(self):
                t=clock()
                if self.last==t:
                    raise Empty
                self.last=t
                x=max(.55,.73-.09*max(0.,t-1.))
                return ("frame",bottle(t,x),"")
        bus=Mock()
        bus.snapshot.side_effect=lambda:(standing(clock()),remote(clock(),0 if clock()<1. else MASK))
        client=fake_client()
        driver=Driver(client,bus.guard,clock) if live else None
        args=NS(goal=GOAL,hold_mask=MASK if live else None)
        events=[]
        with patch("go2_run.time.monotonic",side_effect=clock),patch("go2_run.time.sleep",side_effect=sleep), \
                patch("go2_run.emit",side_effect=lambda **kw:events.append(kw)):
            run_loop(args,bus,worker,Frames(),driver)
        self.assertEqual(events[-1]["state"],"ARRIVED")
        self.assertEqual(events[-1]["velocity"],ZERO)
        if live:
            bus.engage.assert_called_once_with(MASK)
            self.assertTrue(client.Move.called)
            client.StopMove.assert_called_once()
        else:
            client.Move.assert_not_called()
            client.StopMove.assert_not_called()

    def test_mock_operator_session(self):
        self.simulate(True)

    def test_shadow_session(self):
        self.simulate(False)


if __name__=="__main__":
    unittest.main(verbosity=2)
