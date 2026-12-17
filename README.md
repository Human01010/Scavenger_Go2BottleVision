# Go2 EDU | Supervised bottle approach

Goal: approach a single stationary bottle on a clear, level test lane. Stop, confirm that the base is steady, and recheck the target. ARRIVED ends the session. There is no arm actuation, autonomous search, obstacle planner, or low-level leg control.

This build targets a standard legged Go2 on an EDU configuration that exposes Unitree SDK2 sport services. Verify the installed configuration and firmware. A package name alone does not establish access. No ROS 2 installation is required.

| Entry point | Required equipment | Effect |
| --- | --- | --- |
| python3 main.py --demo | None | Simulated vision preview |
| python3 go2_run.py --interfaces | None | Lists NIC names on this computer |
| python3 go2_run.py --check | SDK2, Go2 | Subscribes to state and remote topics only |
| python3 go2_run.py --probe | SDK2, Go2 | Requests the sport service API version only |
| python3 main.py --live | Model, camera | Camera-only preview without mount parameters |
| python3 go2_run.py --shadow | SDK2, Go2, model, camera, measured geometry | Prints proposed commands. No motion RPC |
| python3 go2_run.py --approach | All of the above, verified remote and explicit opt-in | Real motion, one supervised trial |

No motion mode is selected by default. Only the last command can move a robot. Do not pipe demo data into a hardware driver.

## 1. Check the software offline

Use the extracted directory as your working directory. The offline programs run on Python 3.9+. One vision integration test uses NumPy and skips if unavailable.

```bash
python3 main.py --demo
python3 test_go2.py
python3 test_vision.py
python3 go2_bottle_pick.py --test
python3 so101_setup.py --test
```

The demo ends at HOLD by design. The new approach tests use mock motion calls, synthetic observations, and fake telemetry. These tests cannot establish hardware performance.

## 2. Check the robot link without moving

Prefer the team's existing SDK environment on the Linux computer connected to the Go2. Use an isolated network with ONE robot and no competing command sources. The adapter uses DDS domain 0. Robot selection is by network, not serial number. Confirm the interface with the operator. Do not guess an IP or reconfigure the lab network.

If the SDK is missing, install the official package in a dedicated environment. The following revision was used for API review. Consult the [official installation notes](https://github.com/unitreerobotics/unitree_sdk2_python#installation) for Cyclone DDS build instructions when wheels are unavailable.

```bash
git clone https://github.com/unitreerobotics/unitree_sdk2_python.git
git -C unitree_sdk2_python checkout 814556d15970dd2ecf1c9984e845ca02ab07e206
python3 -m pip install -e ./unitree_sdk2_python
python3 go2_run.py --interfaces
```

Set NIC to the actual robot-facing interface on that host. Replace the example name below.

```bash
NIC=enp3s0
python3 go2_run.py --check --interface "$NIC" --seconds 10
python3 go2_run.py --probe --interface "$NIC"
```

- Check for increasing sport_packets, fresh state_age_ms, mode, error, velocity, and IMU readings. The summary SPORT_STATE_RECEIVED indicates reception only. A successful probe confirms a responding sport service. Neither proves permission to move.
- If no fresh state arrives, check power, the selected NIC and the team's DDS configuration. Try the other official state topic with `--topic rt/sportmodestate`. Keep the working topic in all later commands. The default is `rt/lf/sportmodestate`.
- The adapter expects advancing robot timestamps. Repeated or missing source timestamps, unsupported firmware modes, or a nonzero error must be investigated before trials.
- Check remote_packets, keys_hex, sticks, and remote_age_ms on `rt/wirelesscontroller`. A missing or stale controller blocks motion. Confirm a single, otherwise unused hold key with the trained operator. Verify that pressing it produces one bit and releasing it returns to zero. Never guess a mask, test random combinations, or repurpose a safety control.
- If a firmware or network difference prevents these checks, stay in read-only mode. Do not disable the Go2 sport service or obstacle protection.

## 3. Verify the RealSense camera and measurements

See [VISION.md](VISION.md) for dependencies, the pinned model downloader and camera-only checks. The model weights are separate. Verify camera depth against physical measurements, especially on transparent bottles. Check the image and depth profile on the team's hardware.

Record these values in meters, with the robot standing in its intended pickup posture.

| Inputs | Definition |
| --- | --- |
| X Y Z | Optical center relative to the Go2 body origin, forward, left, up |
| PITCH | Camera pitch in degrees, positive down. Zero roll and yaw assumed |
| GX GY GZ | Body-frame location of the observed bottle point at a verified stopping pose |
| MASK | Verified single hold key value from the controller, expressed in hex or decimal |

The point comes from the depth near the box center. It is not the actual gripper contact point. Calibrate the stopping pose with this same estimator. Keep margin for braking, feet, camera occlusion and the arm. The current recheck tolerances are 45, 35 and 25 mm on the three axes. Do not use the vision demo numbers as calibration.

## 4. Rehearse without a motion client

Set the shell variables above from your measurements. The following commands assume the default topic. Keep the arm physically secured and have a trained operator present. Move a test bottle between trials to check command signs.

```bash
python3 go2_run.py --shadow --interface "$NIC" \
  --mount "$X" "$Y" "$Z" "$PITCH" --goal "$GX" "$GY" "$GZ"
```

With a stationary robot, the target does not approach just because a proposed velocity is printed. Expect a trial budget cutoff for a distant target. Place a bottle at the measured goal to test STOP, SETTLE, RECHECK and ARRIVED. Repeat with `--hold-mask "$MASK"` in shadow mode to verify the neutral-to-pressed transition, button release and stick override. Without a hold mask, shadow runs automatically and never creates a SportClient.

## 5. Opt-in physical test

**This stage can move the robot.** Proceed only after the team validates the real hardware, measured geometry, independent physical stop, operator takeover, network isolation, and SDK motion behavior. Use a clear lane with no people or obstacles within reach. Keep a second trained operator ready at the physical stop. Start already standing with the arm mechanically secured. The two flags are operator confirmations, not sensors. The camera checks bottle position only and does not detect a clear path.

Place one bottle slightly beyond the calibrated goal. Start with the hold key released and sticks centered. Wait for READY_HOLD_KEY before pressing the verified key. Release it to request a stop. Do not rely on the remote data stream or Ctrl+C as the sole emergency stop.

```bash
python3 go2_run.py --approach --interface "$NIC" \
  --mount "$X" "$Y" "$Z" "$PITCH" --goal "$GX" "$GY" "$GZ" \
  --hold-mask "$MASK" --arm-secured --lane-clear
```

The program never stands the robot up, changes gait, disables avoidance, or moves the arm. Proposed velocities are bounded per axis at 0.10 m/s forward, 0.05 m/s lateral and 0.18 rad/s yaw. No reverse. The first trial is limited to 12 seconds including settling, 0.75 m of integrated requested translation, or 0.65 rad of integrated requested rotation. Actual motion can differ. These engineering starting values are not certified safety limits.

Motion needs fresh telemetry, neutral sticks, authorization, one valid target, and a timely control loop. The camera runs in a separate process. A software watchdog requests StopMove on expiry or remote override. The nominal loop is 20 Hz with a 150 ms command deadline and a 200 ms maximum age. Camera age starts at host receipt. Delays before host receipt and packet replay cannot be excluded. The SDK sends Move without execution acknowledgment. After StopMove, the controller uses measured velocity, angular rates, tilt and five fresh observations to recheck the goal. A successful approach ends at ARRIVED. It does not certify graspability.

If a stream drops, the SDK reports an error, the process hangs, the robot moves unexpectedly, or stopping is unconfirmed, use the independent physical stop immediately. A Python watchdog cannot guarantee a stop during network loss, host failure, or a blocked SDK call. Inspect the cause before starting another run.

## Source map

- go2_controller.py implements DDS subscribers, state validation, motion rate limits, and guarded SportClient dispatch.
- go2_run.py owns the mode selection, camera worker, operator gate and control loop.
- go2_bottle_pick.py adds an opt-in approach-only terminal state to the previous planner.
- The original preview, camera conversion, detector provenance, and checkpoint instructions are in VISION.md.
- [Unitree sport client](https://github.com/unitreerobotics/unitree_sdk2_python/blob/814556d15970dd2ecf1c9984e845ca02ab07e206/unitree_sdk2py/go2/sport/sport_client.py) and [state message reference](https://github.com/unitreerobotics/unitree_ros2).
