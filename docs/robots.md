# What each robot runs

A script you write in RTB should run on the real robot with only its connection settings changed. This page says how
close each robot is to that. A robot is **drop-in** once a program its maker published runs on it unedited but for those
settings ([the gate](../tests/test_drop_in.py)). The versions are in each robot's package file (`robot.yaml`).

None of this proves that a skill learned in RTB transfers to a real robot. RTB has not run one against the other.

## Robots that run their maker's software

| Robot | Maker's software | Drop-in gate | Checked against recordings of real ones | Not the maker's, or not checked |
| --- | --- | --- | --- | --- |
| `so101` | LeRobot 0.6.1 | Port finder, calibration and the follower arm pass. Replay, recording and teleoperation can't start: the arm's PC lacks LeRobot's dataset packages | Joint motion, 20 recordings: [median error 1.06°](physical-validation.md) | Camera connection (below), gripping, the PC itself |
| `b601` | LeRobot 0.7.0, motorbridge 0.5.6 | Calibration, the camera finder and the follower arm with colour and depth pass. The port finder can't start: the arm's PC lacks pyserial | No | [What is RTB's](#the-b601s-software) |
| `aloha` | interbotix_ros_core 41ca7357, interbotix_xs_driver 0.3.7, interbotix_ros_manipulators 01c557d6, interbotix_ros_toolboxes 27f7628e, aloha 4fa6b2c4 | ALOHA's sleep script and Interbotix's two-arm demo pass. ALOHA's recording and replay can't start: the arms' PC lacks `dm_env` | Joint motion, 10 recordings: [median error 0.59°](physical-validation.md) | [What is RTB's](#alohas-software) |
| `lekiwi` | LeRobot 0.6.1 | Not yet | Its arm is the SO-101's. The base: no | Cameras come over the network, not USB. Driving |
| `turtlebot3` | turtlebot3 2.3.7, OpenCR 1.5.2 | Not yet | No | Camera node. Driving |
| `microduck` | microduck 0.18.3 | Not yet | Its servos' model, on a test bench: [358 recordings](../validate/servos.csv). Walking: no | Edited settings, the camera's source. Bluetooth and NFC don't run |
| `unitree_g1` | unifolm-decoupled-wbt f52d2842, unitree_sdk2 be1afa82 | Unitree's walking client passes in C++ and in Python, and its hand example | No | [What is RTB's](#the-g1s-software) |
| `unitree_go2` | unitree_sdk2 be1afa82 | Unitree's stand, sport and camera examples pass, the last two in Python too, and calls of its SportClient | Walking, 202 recordings: [it obeys more exactly than a real one](#the-go2s-software) | Only the interface is Unitree's. The walk and every other program on the robot are RTB's: [the Go2's software](#the-go2s-software) |
| `holybro_x500` | PX4 1.16.1 with Holybro's own start-up file | MAVSDK's examples pass: take-off and landing, telemetry, parameters, a six-waypoint mission. Offboard control is checked through its library | No | [What is RTB's](#the-x500s-software) |
| `hunter_se` | hunter_ros2 2c932a8d, ugv_sdk f2704eac, rplidar_ros 2.1.0, ublox_gps 2.3.0 | AgileX's launch command and SDK example pass. The drive command is misprinted in AgileX's README, and runs once its indentation is put back | No | [What is RTB's](#the-hunter-ses-software) |
| `stretch3` | stretch_ros2 751e701b, stretch_body 0.7.31 | Hello Robot's tutorials for several points, stowing and base motion pass | No | [What is RTB's](#the-stretch-3s-software) |
| `franka_fr3` | libfranka 0.21.3, franka_description 2.9.0 | Franka's examples pass: joint and Cartesian motions, a torque control, the hand, and the Python binding's asynchronous control | No | The controller behind Franka's interface, and the cameras: [what is RTB's](#the-fr3s-software) |
| `dexi3` | PX4 v1.16.1, dexi_bringup ce6fc4cb, dexi_offboard c4227f68, micro-ROS agent 81c801d9 | DroneBlocks' `simple_flight.py` passes: arm, take off, hold, land. A refused command, lost setpoints and MAVLink are checked beside it | No | [What is RTB's](#the-dexi-3s-software) |

## Position and heading

Treat the robot's readings as estimates. On the Stretch 3 and Microduck, heading comes from a gyro and drifts over time.
Wheel odometry can count travel while the chassis is stuck. [Sensor tests](../tests/test_solver_senses.py) check these
effects and verify that the drone's reported position and speed can differ from its actual motion.

## The arms' wrist cameras

On a real SO-101 the wrist camera is a USB camera on the arm's PC. RTB's comes over the network on that PC, so this
setting changes when you move a script to a real arm:

```python
# in RTB
cameras={"wrist": ZMQCameraConfig(server_address="127.0.0.1", port=5555, camera_name="wrist", width=480, height=640, fps=30)}
# on the real arm, with the camera's own number or path
cameras={"wrist": OpenCVCameraConfig(index_or_path=0, width=480, height=640, fps=30)}
```

RTB's picture is upright, 480 wide and 640 high. A real camera mounted sideways needs `rotation` in its config to match.

The B601's is an Intel RealSense D405, which LeRobot's RealSense camera reads in RTB as on a real arm. Only its serial
number changes:

```python
cameras={"wrist": RealSenseCameraConfig(serial_number_or_name="405000000001", width=640, height=480, fps=30, use_depth=True)}
```

`get_observation()["wrist"]` is an RGB picture on both arms. The B601's `["wrist_depth"]` is its depth, in a run whose
case turns depth on.

## The B601's software

LeRobot's follower, its calibration and its camera class run as published, and so does motorbridge, which carries their
commands to the motors.

- **RTB wrote what they talk to:** the arm's USB port with its seven motors, and the module under the camera class.
  Intel's own, `pyrealsense2`, needs the camera plugged in. RTB's has what LeRobot uses and raises an error for the rest,
  such as filters and point clouds.
- **Depth is a count of 0.1 mm**, as in Intel's source for the D405, so divide by 10 for millimetres. LeRobot's
  documentation says it is millimetres already. RTB's is rounded to a whole millimetre.
- **Name the picture's size.** RTB's camera has 640 x 480 alone, at 30, 15 or 5 frames a second. A real D405 has more
  sizes and gives 848 x 480 if you don't ask.
- **Real pictures are harder.** A D405's colour has some lens distortion, and its depth can miss shiny, clear or plain
  surfaces. RTB's has neither fault, only noise and stray missing points.
- **Calibrating anew spoils a run.** It makes the pose the arm lies in its zero. A person sets a real arm in the right
  pose first. Here it lies limp, so the wrist reads 50° off until the run ends. The arm comes calibrated.
- **Not checked:** how a motion, a grasp or a depth picture compares with a recording of a real B601. A motor switched
  on again goes back to its last goal. That is RTB's assumption: Damiao doesn't publish its motors' software.

## ALOHA's software

It is the stationary ALOHA 2. Its PC runs ALOHA's own launch file, which starts Interbotix's driver for each of the four
arms, as published. You log in to that PC and use Interbotix's Python API or ROS 2 there. A script for a real one's followers
runs as it is.

- **RTB wrote what the software talks to:** the servos on the arms' four USB ports, and the camera node that stands in for
  Intel's. The four cameras give colour alone, as ALOHA sets them.
- **Nobody holds the leader arms.** They are on their ports, so the software starts, and they lie still. They have no body in
  the world.
- **The cameras run at 30 pictures a second**, where ALOHA asks for 60. A DGX Spark runs two such trials at once at 30,
  and has room for one at 60. A case can ask for 60 with `camera: {hz: 60}`.
- **An overloaded servo turns itself off until it is rebooted**, as a real one does. Pushing a hand into the table for a
  second can do it. How long it takes, how the gripper's crank moves the fingers and the weight of the turning parts inside
  the waist and wrists are RTB's estimates.
- **Interbotix's two-arm demo wasn't written for ALOHA.** Its first pose stretches both arms out, and ALOHA's face each
  other, so their hands meet.
- **Four words of a library are changed.** `modern_robotics` uses a name that NumPy has removed.
- **Not checked:** a grasp. The grippers' opening is off by about 6% of its travel in the recordings' motions.

## The G1's software

Unitree publishes one whole-body controller with its source, `unifolm-decoupled-wbt`, and it is what balances and walks
the G1 here. On a real G1 you install it yourself, in place of the closed one the robot ships with. A script moves to a
real robot that has it.

- **The mode is 506, not 801.** 801 is the closed controller's walking mode. RTB doesn't have that controller, so what
  only it offers isn't here: `rt/arm_sdk`, the motion switcher, the arm gestures and modes 500 and 801.
- **Odometry.** The G1 estimates position and heading from its legs and IMU since power-on. The velocity in
  `rt/odommodestate` uses the same axes as position, even when the body turns.
- **RTB wrote** the motor board, the service that answers `g1_loco_client`, the position in `rt/odommodestate`, and the
  camera node that stands in for Intel's. Unitree publishes no source for its own.

## The Go2's software

Unitree publishes no source for the programs inside a Go2. It publishes how to talk to them: its SDK, its messages and
its examples. So the interface here is Unitree's, and what answers is RTB's.

- **Unitree's:** the client library, the `sport`, `motion_switcher` and `videohub` services, the topics for the state,
  the motors and the lidar, and the error codes.
- **RTB's:** the program that answers them, and the controller that stands and walks the robot. The controller uses only
  what a Go2 measures: its joints, its IMU and the force under each foot. **It is not Unitree's walk.** It reaches
  1.2 m/s ahead and 0.6 m/s to a side, where Unitree takes commands of up to 3.8 and 1.0.
- **Edges:** RTB's walk doesn't see one. It feels it with a foot, steps higher and goes on at up to 0.3 m/s. Over a block's
  edge in simulation, at any angle and at up to 0.9 m/s, it falls about once in a hundred at 10 and 12 cm, once in sixteen
  at 14 cm and once in six at 16 cm. The yard ramp's sides are harder: there and back, it fell 4 times in 32. It hasn't
  been tried on stairs.
- **Refused, as not implemented (3203):** flips, dances, the other gaits, `Pose` and `SpeedLevel`.
- **Not there:** obstacle avoidance, the map and the voxels, voice, the lights, the gamepad and the `robot_state`
  service. The battery and the temperatures read zero.
- **RTB's guesses, where Unitree says nothing:** a call the robot can't do from the state it is in returns 4205; the
  joints are left damped when the sport mode is released; the foot forces are in newtons; every lidar point has the same
  intensity, and the lidar's sweep is even.
- **The camera's picture** is as wide as an owner measured a real one, 90 degrees, but its straight lines stay straight.
  The real lens bends them.
- **A real one does less than it is told.** In [an owner's recordings](https://huggingface.co/datasets/dancher00/go2_object_approach_v1) (dancher00, CC BY 4.0) a Go2
  sent 0.3 m/s ahead reported about 0.22, sent 0.3 m/s sideways about 0.16, and turning on the spot at 0.6 rad/s about 0.25.
  RTB's reports what it was told. A script that steers by its sensors is right on both, and one that counts seconds isn't.
- **Not checked:** a stumble, other speeds, other floors and a lidar cloud.

The solver's computer has Unitree's own libraries on it: `unitree_sdk2`, `unitree_sdk2_python` and the message packages of
`unitree_ros2`.

## The X500's software

The flight code is PX4 1.16.1 as released, started with the file PX4 ships for Holybro's X500 V2, so the modes, the
refusals and the failsafes are PX4's. It reaches a solver over MAVLink, and MAVSDK works as it does with a real one.

- **It is PX4's build for its own simulator**, not the one a Pixhawk runs. The parts that fly the drone are the same code.
- **RTB wrote** the body and what its sensors read: IMU, barometer, compass, GPS, and a downward range and flow sensor
  like ARK's. An owner's settings are set as for a real one: which output each motor is on, the hover throttle, and PX4's
  own for that flow sensor.
- **The camera is RTB's.** The kit is sold without one. Its address and its pictures' format would change on a real drone.
- **The battery is PX4's simulated one**, 18 minutes a pack. It is full again each time the motors are disarmed.
- **PX4's background gyro calibration is off.** In PX4's build for a PC it can stop another part of PX4 for good when
  the motors arm. PX4's estimator still corrects the gyro in flight.
- **Not available:** a reboot, PX4's shell, its files and logs, and its simulator's own settings.

## The Hunter SE's software

AgileX's ROS 2 driver, `hunter_base_node`, runs in the robot's own computer as published, and turns `/cmd_vel` into the
messages its chassis takes. A real one needs the same launch command with `robot_model:=hunter_se`.

The driver has habits a script has to live with, there and here:

- **It steers in two ranges.** Ask for a turn tighter than 0.55 m and it sets a wide 2.15 m one instead. The tightest it
  drives, about 1.6 m at the rear axle, needs a radius just above 0.55 m.
- **Its heading drifts from the first turn.** `/odom` counts about 85% of each one, because the driver's own wheelbase is longer
  than the robot's. The turn rate in the same message uses the right one.
- **The robot stops 500 ms after the last command**, and says so in `/hunter_status`.

What isn't AgileX's:

- **RTB wrote** the chassis under the driver: its modes, limits, faults and reports. They follow the protocol and the manual
  AgileX publishes with its driver, which are the larger Hunter 2.0's. AgileX doesn't say how fast it speeds up or steers, so
  those are RTB's. So is the body, built to AgileX's dimensions and mass.
- **The sensors are RTB's choice.** The Hunter SE is sold with none. This one carries a Slamtec RPLIDAR A3 and a u-blox
  ZED-F9P GPS, each read by its real ROS 2 driver, and a RealSense D455 whose camera node is RTB's stand-in for Intel's.
- **Not here:** the hand controller, the lights and a login on the robot's computer.

## The Stretch 3's software

Hello Robot's ROS 2 driver runs as published on the robot's computer, over its own Python driver, `stretch_body`. So its
modes, speed limits, odometry, homing, self-collision guard and stop on contact are Hello Robot's.

- **RTB wrote what they talk to:** the four stepper boards, the power board, the wrist board, six servos and the lidar,
  each on its serial port. RTB read Hello Robot's firmware to get the boards' behaviour right, but doesn't run it.
- **It is slow, as the real one is.** The base goes 0.3 m/s and takes 2.5 s to get there. Half a second
  after the last velocity it brakes by itself, and from full speed that takes about half a metre.
- **It is on ROS 2 Jazzy**, as Hello Robot's installer for Ubuntu 24.04 puts it. Hello Robot documents ROS 2 Humble, and the
  driver is the same.
- **It is plugged in by cable, with no login.** Many owners write programs on the robot itself with `stretch_body`. Those
  can't run here.
- **The cameras' node is RTB's**, with the topic names and types of Intel's. The head's picture is 640 x 360, where Hello
  Robot's launch file asks for 424 x 240. The gripper camera's depth, the point clouds, the infrared pictures and the
  head's wide-angle camera aren't published. In the older worlds, such as the house, RTB draws every robot in plain
  colours, so its ArUco tags are blank there.
- **The lidar's node is Slamtec's**, in the version ROS packages.
- **It starts homed and stowed**, as its owner left it. `/home_the_robot` homes it again, in about half a minute.
- **Not checked:** how a drive, a reach or a grasp compares with a recording of a real Stretch 3. RTB set the wrist pitch's
  stiffness by how close Hello Robot's driver expects that joint to come.

## The FR3's software

A script drives the FR3 with `libfranka`, Franka's own client, or its Python binding, at the robot's address, as on a
real one. Franka doesn't publish the program in its control box that answers. **RTB wrote that program**, from
Franka's published messages, limits, error names and documentation.

- **It is the FR3, arm v2.1**, which Franka sells today. `libfranka` 0.21.3 doesn't drive the older Panda.
- **Franka's own:** the client, the messages, the limits on motion, and the arm's masses, joint friction and shape.
- **RTB's:** how the controller holds the arm and stops it, how it estimates outside forces, how fast it makes its own
  way to an asynchronous target, and the noise of the sensors.
- **There is no wrist force sensor**, as on a real FR3. The state has the outside force that the joints' torques imply.
- **The two cameras are Intel RealSense D435s**, on the ROS 2 topics Intel's node uses. RTB wrote the node, and chose
  where the cameras stand and how late a picture comes (50 ms). An FR3 is sold without them.
- **Most of Franka's examples refuse to start on a computer without a real-time kernel.** A real owner's computer has
  one. A solver's here doesn't, so it opens the robot with `RealtimeConfig` `kIgnore`, which Franka provides for that.
- **Not here:** guiding by hand, Desk, the buttons and the vacuum gripper.
- **Not checked:** a motion, a contact or a grasp. [The recordings we found](https://huggingface.co/datasets/knu-physical-ai/fr3-pick-place-lerobot) went through the owner's
  own controller, so they can't judge this one.

## The DEXI 3's software

The drone carries a Raspberry Pi, and its start-up here is DroneBlocks' own: the flight service `/dexi/flight/command`,
PX4's topics under `/fmu`, telemetry, rosbridge on port 9090 and the camera's topics under `/cam0`. The Pi speaks to PX4
over two serial ports at the real speeds, one for ROS 2 and one for MAVLink. A ROS 2 or MAVLink program that flies a
DEXI 3 from a computer beside it needs only the drone's address changed.

- **Local position.** The DEXI 3 reports `/fmu/out/vehicle_local_position` and `/fmu/out/sensor_combined` at 100 Hz.
  Its local north follows the heading at power-on. The position estimate uses optical flow and the heading uses the gyro.
  Both can drift.
- **PX4 is 1.16.1 in its simulator's build.** DroneBlocks' newest build for this drone is 1.16.2, and its shop says 1.17.
  The messages are the same. What it costs: 1.16.2 can take the height from the range sensor while it navigates by optical
  flow, as DroneBlocks sets it, and 1.16.1 can't. Here the barometer gives the height.
- **RTB wrote** the body, what its sensors read, the camera's node, and the router that puts MAVLink on the network. The
  camera's pictures have the real size, rate, encoding and field, without the lens's distortion, and `camera_info` says so.
- **Estimates, until a real one is measured:** mass, inertia, drag, the camera's mount, the thrust curve and the battery, a
  straight ten-minute discharge that landing doesn't refill. The flow sensor never loses its texture or its light.
- **The camera looks forward, 15° down.** Its mount tilts, and DroneBlocks also flies it looking straight down. On a real
  drone, set the tilt to match.
- **The raw pictures don't cross the Wi-Fi.** They are 320 Mbit/s and the link is 50, so a program beside the drone gets the
  JPEG. On a real drone a program can run on the Raspberry Pi and read them there. Here none can.
- **A transmitter is on, with nobody at it.** DroneBlocks tells owners to keep one on and maps its switches. RTB plays one
  with its sticks let go and its mode switch at Position. PX4 arms because of it, and a drone whose setpoints stop holds
  where it is instead of landing.
- **MAVLink is slow, as on the real one.** PX4 holds it to 1,200 bytes a second, so ask for the rate of what you need.
- **PX4 has the power monitor on its MAVLink port.** A real one is on a port of its own.
- **PX4's background gyro calibration is off,** for the reason above.
- **No ROS 2 message is over 1,400 bytes,** so that several trials can share a machine. One setting on the Pi and one of
  PX4's (`UXRCE_DDS_PTCFG`) do it. A real drone sends larger ones.
- **Not here:** the login, the drone's web pages, Node-RED, code-server, its hotspot, mavlink2rest, the LED strip, and the
  AprilTag detector, whose launch file takes the camera to look down. DroneBlocks leaves its object detector and its tag
  navigation off, and so does RTB.
