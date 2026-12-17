# Go2 bottle vision preview

The preview entry point main.py connects the Bottle_finder detector to the Go2 approach controller in Python. It prints JSON Lines to stdout. It never imports the Unitree SDK, opens a motor port, or moves the dog or arm. Do not forward the preview velocities to hardware.

## Run first

Open a terminal in the extracted directory. Python 3.9 or newer can run the synthetic demonstration with no extra packages.

```bash
python3 main.py --demo
python3 test_vision.py
python3 go2_bottle_pick.py --test
python3 so101_setup.py --test
```

The demo supplies a scripted series of detections for two bottles and synthetic aligned depth. It exercises the coordinate conversion, target association, and controller. The first target is 1.40 m forward, 0.32 m left, and 0.25 m below the simulated body origin. Expect TURN, DOCK, STOP, SETTLE, RECHECK, and a deliberate HOLD before arm planning. The reported motion does not drive the synthetic target.

The bridge tests include an integration test that runs the original BottleDetector.predict_frame and its detection conversion using NumPy, a stub YOLO model, a stand-in Norfair object, and a mock camera. That one test skips if NumPy is missing. The demo and tests do not evaluate detection accuracy or physical performance.

## Use the team's vision environment

Use the team's existing working environment if available. Otherwise, the following is a suggested starting point for Linux x86_64 with Python 3.10. RealSense support, USB access, and PyTorch builds depend on the machine. These packages were not installed or validated as a set on the development Mac. On a Jetson, use the team's compatible PyTorch, librealsense, and pyrealsense2 builds.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-live.txt
python fetch_weights.py
python main.py --live --frames 60
```

The download helper requests only the pinned checkpoint and checks the Git blob before accepting it. If a teammate already has the same repository revision, skip the download and add `--weights /path/to/Bottle_finder/bottle_weights.pt` to the live or replay command. The checkpoint is not in this archive. Use a checkpoint only if you trust its source. Git identity checks detect changes and do not assess model safety.

Run this entry point instead of starting the original interactive script in parallel. Only one process should open the camera. By default, live capture requests 1280 x 720 color and depth at 30 FPS. If your camera rejects that profile, select a supported pair such as `--width 640 --height 480 --fps 30`. Press Ctrl+C to stop. This preview has no GUI and saves no images.

For a RealSense recording containing synchronized color and depth, run the following in the vision environment.

```bash
python main.py --bag session.bag --frames 100
```

## Calibrate before using body coordinates

Without `--mount` the program prints CAMERA_ONLY, reports optical XYZ, leaves body XYZ null, and always emits zero velocity. This is useful for comparing the depth estimate with measured distances while the robot is stationary.

The mount inputs are the camera optical center relative to the Go2 body origin in meters (forward, left, up), then positive downward pitch in degrees. The current transform assumes zero relative yaw and roll. The goal is the center of a grasp zone measured in that same body frame. It is not a distance from the camera or the shoulder. Use the following example only to inspect the syntax.

```bash
python main.py --live --mount 0.25 0 0.06 30 --goal 0.55 0 -0.25 --frames 100
```

Replace every example number with a measured value. Verify the coordinate signs on a known object at center, left, and right. Confirm the true stationary grasp zone with the arm stowed during approach. If the camera is rotated sideways, implement a full rigid transform before relying on the projection.

## Data path

1. The RealSense runtime aligns the depth map to color within one frameset. The detector receives the color image in BGR order. It returns a list of Norfair detections and a single last box. The bridge uses the list.
2. Each box has two corners and two confidence scores. The initial selection favors the highest-confidence reliable box. The bridge measures a 9 by 9 grid over the center 40 percent of the box. It rejects sparse depth, mixed depth clusters, and abrupt changes. Thresholds in vision_bridge.py are provisional.
3. Later observations need exactly one overlapping candidate and continuous depth. This is a single-target heuristic with a session-local ID. It cannot guarantee identity through occlusion. A transparent bottle can produce consistent background depth. Verify with known targets. The box center represents a visible surface and still needs a grasp-specific correction.
4. The bridge reads color intrinsics and corrects supported distortion. It passes optical depth in meters to so101_setup.box_point. For a calibrated mount, Measurement.position produces the Position object consumed by go2_bottle_pick.Controller.tick.
5. The preview prints the proposed base velocity (forward m/s, left m/s, yaw rad/s). Its feedback assumes a clear path and a stowed arm for software inspection only. It does not know whether the body is stable. In live and replay modes it waits at SETTLE until timeout. Only the demo simulates stability. All modes block arm execution.
6. After a lock, target loss, repeated timestamps, ambiguous matches, or stale measurements cause a latched HOLD. Inspect the reason and start a new session. END also carries zero velocity. Live age starts at host frame receipt, so it includes inference but excludes earlier sensor and USB delays. Replay uses recorded timestamps. The original controller has a 200 ms age and cycle limit. A slow CPU or cold model can trigger WAIT or HOLD.

For this preview, do not add physical execution without independently measured robot feedback, frame timestamps synchronized to the robot, an independent stop watchdog, operator takeover, actual clearance checks, and verified arm plans. The current preview supplies none of these hardware functions.

## Files and provenance

- main.py runs the synthetic, live, or recording preview. Only --live opens a camera.
- vision_bridge.py adapts detection arrays, depth, and coordinates to Position.
- go2_bottle_pick.py and so101_setup.py are the existing English-language offline modules. They retain their independent demos.
- Bottle_finder/bottledetector_live.py is an unmodified copy of the [upstream detector](https://github.com/marcelomirandagonzales/Bottle_finder/blob/474769027c68687bcfa780658930692a8a5239ea/bottledetector_live.py). Its source header credits Andrew Heller and Jason Davison, Botell.ai, 2024, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The integration does not run upstream main_detector.py.
- The [upstream project](https://github.com/marcelomirandagonzales/Bottle_finder/tree/474769027c68687bcfa780658930692a8a5239ea) supplies the separate model checkpoint. The original source header and license apply to the detector file. The checkpoint and third-party packages have their own terms.
