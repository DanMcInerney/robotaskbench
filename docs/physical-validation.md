# How the physics is checked

Two kinds of check, both without a robot. Neither shows that a skill transfers to a real one, and nothing here measures gripping against a recording.

## Against recordings of real robots

`uv run rtb dev validate` replays recorded commands on RTB's models and compares the joints with what the real ones reported. Each table under `validate/` is committed, and a model that gets more than 5% worse fails.

| Whole episodes, median (p90) of each episode's RMSE | SO-101, 20 episodes at 30 Hz | ALOHA's two arms, 10 at 50 Hz |
| --- | ---: | ---: |
| Arm joints together, degrees | 1.061 (1.318) | 0.585 (0.598) |
| Rate over 100 ms, degrees/s | 3.328 (3.936) | 1.996 (2.459) |
| Jaw opening, % of travel | 1.757 (2.155) | 6.441 (6.706) |

- **Method.** The arm starts in the first recorded pose at rest, then gets the commands alone: no later correction, fitted offset or time shift. It is bare and at nominal voltage, so this tests motion, not contact, load or torque.
- **Independence.** The SO-101's motor parameters were frozen before its episodes were chosen ([extract](../validate/extract/so101/README.md)); ALOHA's were never fitted to any ([extract](../validate/extract/aloha/README.md)). Fitting to either later needs a fresh holdout.
- **Servos alone.** `--kit servos --fetch --set all` replays 358 bench logs of the XL330 and STS3215 (about 150 MB). BAM's may overlap the fit upstream, so they are calibration, not evidence.
- **Other robots** were checked less or not at all: [the table](robots.md#robots-that-run-their-makers-software).

## A loaded arm, by physics

```sh
uv run rtb dev test -n 1 -k 'loaded_arm or sts_profile or lekiwi_wheels or supply_follows'
```

Deterministic MuJoCo through the development relay, so never a real-time score. It needs the SO-101's and LeKiwi's assets.

[The fixture](../tests/test_loaded_arm.py) sends the same sequence through the arm's `send_action` interface at 25 Hz. It reads motor 6 through Feetech protocol 0 and the opening through the plant. The lab profile, 200 Hz servo controller and free-body contacts stay active during a two-second command pause. A 0.25 N shove lasts 80 ms during the hold. Only the test observer sees the block pose and contact forces.

With the simulated PLA pads, SO-101 and LeKiwi carry a 55 g wooden block over 60 mm above the work surface, extend, hold and release. SO-101 lifts a 560 g smooth steel block of the same dimensions, then drops it on overload. Changing just the pad to rubber changes the outcome. Changing jaw opening at nearly equal current changes the measured normal force. Moving the mass centre 7 mm changes the moment arms. The test checks the sum of contact forces and moments about that centre. The sum of friction coefficient times normal force is only a sanity bound for parallel vertical faces.

On a failure read the first offending `Sample` in the test log. Its fields include time in seconds, position in metres, tilt in radians, current in amperes, forces in newtons and moment in newton metres. At nominal voltage the steel run first signalled overload at 7.730 s. The available friction fell below the block's weight at 7.745 s and the block was on the table by 7.865 s. The observer samples the hold at 200 Hz because contact can disappear between two 25 Hz controller messages. Halving the integration step, doubling solver iterations and tightening tolerance while retaining the servo clock must keep the landing within one command period. This bounds sensitivity to those changes. It does not establish a real slip threshold.

In recordings, inspect `world/physics.bin` with `rtb.record.capture.read_physics_dump`. The 20 Hz tail also keeps up to 21 frames around the first observed overload or three consecutive samples at an effort limit. Compare the target, shaft velocity, delivered effort, current estimate and contacts. A motor holding a grasp can be loaded and stationary. A trigger alone cannot diagnose a fault. Check the last delivered image, camera error stage and gate verdict separately. Physics checkpoints alone do not restore controller and sensor histories.

### What changes the available effort

Standard profiles keep the configured supply. Changing a task deadline must leave the contact, position and motor traces of an identical lift unchanged. The simulated motor still responds to speed, gravity, payload and overload. A case can explicitly request `realism.battery_sag_pct` to ramp a supply fault over its time limit. The old lab fixture's 1.6% drop is tested this way. No charge measurement is inferred from elapsed time. Keep runs from different physics revisions separate, even when the suite files match.

## Before a live solver run

On each idle worker run `uv run rtb check standard --require-runnable --json`, then
`uv run rtb dev test --manual -n 1 -k test_qualification`. Require the tests to **run and pass**.
The single test worker starts overlapping worlds itself. No model login is needed.

- Both seeds of missions 33–36 run with shortened limits. Check independent prompts, task channels, radio, cost records and live native sensors. The clients claim no progress.
- A 640×480 RGB-D client decodes JPEG and lossless millimetre depth at matching exposure times. Raw depth alone needs 49.15 Mbit/s at 10 Hz before transport overhead. On the modeled 50 Mbit/s link prefer the [ROS compressedDepth transport](https://github.com/ros-perception/image_transport_plugins/tree/rolling/compressed_depth_image_transport) alongside compressed RGB. Both depth topics carry the same exposure.
- Measure two simultaneous worlds, or as many as `RTB_QUALIFY_WORLDS` says. Lose and reconnect a client. Inject a camera timeout in one world, then a motor power fault in another run. Require a specific void in the affected trial and intact time, sensors and grading in its neighbor.

This catches launch and isolation regressions. It does not establish a host's maximum concurrency. [Measure capacity](qualification.md) at the intended workload before publishing scores.

## Why these models

| Decision | Evidence and limits |
| --- | --- |
| Represent a particular servo and supply | The [SO-101 follower BOM](https://github.com/TheRobotStudio/SO-ARM100#bill-of-materials) and [LeKiwi BOM](https://github.com/SIGRobotics-UIUC/LeKiwi/blob/efa608d7ee5a495a4803b1d28cd0c955b4f1e033/BOM.md) admit variants. RTB models the 345∶1 STS3215-C001 on 7.4 V. [Feetech A/1 p. 3](https://files.seeedstudio.com/products/Feetech/108090023_STS3215-C001_Datasheet.pdf) gives 19.5 kgf cm and 2.5 A at stall, 5 kgf cm rated, 52 rpm and 0.15 A running free. At 6 V the comparison points are 16.5 kgf cm, 2 A, 42 rpm and 0.13 A. These are vendor specifications. Peak torque is not continuous torque. |
| Use the simplest identifiable motor fit | [BAM](https://arxiv.org/pdf/2410.08650) and its pinned [M1 and M6 parameters](https://github.com/Rhoban/bam/tree/a3d02daa3d97c0af5736bc9f47b3209537db7141/bam/params/feetech_sts3215_7_4V) provide a measured pendulum fit. Keep M1's effective resistance, back EMF, gain, reflected inertia and losses. Count gearbox damping and Coulomb friction once at the hinge. Bound powered effort and current using the C001 stall ratings. Omit the rig's encoder offset and delay. An exploratory gravity-loaded M6 replay reduced aggregate position error, but needs an external load estimate during accelerating contacts. No independent loaded linkage recordings establish that transfer. |
| Separate target motion from shaft motion | [LeRobot 0.6.1](https://github.com/huggingface/lerobot/blob/v0.6.1/src/lerobot/motors/feetech/feetech.py) and the captured [follower writes](../tests/fixtures/lerobot_so101.txt) set the acceleration ceiling before acceleration. [BAM's firmware measurements](https://bam.readthedocs.io/en/latest/usage/actuators.html#sts3215-acceleration-profile) inform the ramp and register latching. Transfer from the measured 12 V firmware to C001, linear voltage derating, temperature, stall duration and recovery are estimates. The 6 V and 7.4 V free speeds reproduce the vendor figures within 1%, while model current is about twice the specified no-load current. Do not use it to predict runtime. |
| Make a lift falsifiable | Extend [robosuite's gripper tester](https://github.com/ARISE-Initiative/robosuite/blob/5ce6643f3092639d08f7b0f90ed1c6a84f50552c/robosuite/models/grippers/gripper_tester.py) and [DexGraspBench's tabletop disturbances](https://github.com/JYChen18/DexGraspBench/blob/d9ea6cf282de1f463c20fa54b4f68d7025bad40e/src/task/eval_func/tabletop_arm.py) with transport, command silence, overload, an offset mass, timestep refinement and release. [MuJoCo's slip guidance](https://mujoco.readthedocs.io/en/stable/modeling.html#preventing-slip) motivates checking numerical drift before changing friction. The object stays free throughout. |
| Make observations independent of polling | Adapt producer scheduling from [dm_control](https://github.com/google-deepmind/dm_control/blob/21a9dec6f27944d357ac10dd67188de049e6ac70/dm_control/composer/observation/updater.py) and [robosuite](https://robosuite.ai/docs/modules/sensors.html). Key stochastic samples by physical device and acquisition time. The 20 Hz state link follows the default episode and ROS rate. The [MuJoCo API](https://mujoco.readthedocs.io/en/stable/APIreference/APIfunctions.html#mj-objectacceleration) distinguishes local frames. Use link axes for specific force and angular velocity. Compare projected markers and depth against actual capture poses. |
| Separate capacity from validity | Borrow per-resource admission and recovery from [Google SRE](https://sre.google/sre-book/handling-overload/) and [AIMD](https://github.com/Netflix/concurrency-limits/blob/master/concurrency-limits-core/src/main/java/com/netflix/concurrency/limits/limit/AIMDLimit.java). Charge measured service by device and camera workload. After a missed deadline, lower the limit and allow one more peer once a trial admitted under the new limit finishes cleanly. Earlier trials may finish in any order. A renderer disconnect retains any measured cost without being treated as evidence of saturation. Never adjust the running trial's clock, sensor rate or score. |

Filament perspective cameras use reversed depth with a finite far plane. For a positive sample `d`, the distance in metres along the optical axis is `near * far / (near + d * (far - near))`. Zero means no return. The atlas test checks a flat surface from 2 m and 10 m and empty pixels in both views.

## What to measure next

Cheap experiments that could prove a model wrong. Reserve an entire reach, load and direction before fitting anything to them.

| Device | Low-cost experiment that can contradict the model |
| --- | --- |
| Arm | Weigh the link and load, balance to find the centre and time small pendulum oscillations to estimate inertia. Record a marked horn, encoder, supply at the servo and shunt current on a common clock. Sweep speed, voltage, reach and pose. Compare the entire angle and velocity histories, rise, overshoot, final sag and settling. Reserve an entire reach, load and motion direction before fitting. The [single-hinge test](../tests/test_sts_profile.py) independently checks gravity, inertia and positive mechanical power on every step. |
| Jaw | Weigh blocks and use a kitchen scale or load cell between pads at several openings. Measure friction separately by an incline test with the same surfaces. Film marked blocks and a ruler during slow and fast carries, a known side pull, a pause and release. Vary ballast position. Compare normal force versus current, first rotation, slip onset and time to drop. Keep one material pair unseen. |
| Base | Film one marked wheel suspended, then coasting and backdriven. Compare encoder counts with video. On each floor pull longitudinally and laterally with a spring scale at several roller angles, following [Williams et al.](https://people.ohio.edu/williams/html/PDF/IEEETRA02.pdf). Compare chassis and shaft speeds during a start, stop and blocked motion. Wheel inertia, velocity feedback and rolling resistance are estimates. The contact approximation averages roller transitions on stationary support. |
| Sensors and clock | Record six static IMU orientations and a slow turn. Estimate bias and noise on a long stationary capture using [Kalibr's method](https://github.com/ethz-asl/kalibr/wiki/IMU-Noise-Model), then repeat under motion and heat. Film a flashing timecode and a translating ruler at known depth. Compare first eligible RGB, depth, pose, timestamps and delivery age while varying polling, recording and a second client. |
| Release | Repeat `uv run pytest -q -s tests/test_qualification.py::test_mixed_camera_release` on an idle Linux host. Compare identical serial and simultaneous episodes, including overlap, valid trials per elapsed hour, missed whole seconds, frame latency and resource peaks. Shared GPU memory may have no separate VRAM reading. A pair of short runs is a smoke test, not a capacity estimate. |

Preserve old records and their fingerprints. Re-run affected robot, case, solver and seed combinations together under one revised tree before comparing scores. A changed motion, camera, sensor or clock is a different trial even when its name stays the same. Keep development runs out of real-time aggregates.
