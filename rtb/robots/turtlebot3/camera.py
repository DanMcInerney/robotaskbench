"""The TurtleBot3 Burger's camera: ROBOTIS's documented option for the
TurtleBot3, a Raspberry Pi Camera Module v2, as `ros2 launch turtlebot3_bringup camera.launch.py` runs it on Jazzy with
camera_ros's node. What the kit's two sides share is here: the picture, the mount, the ring between the world and the
robot's computer, and the unit that publishes it. It imports no engine and nothing of ROS, as the kit's wire does.

**The world's side** (rtb/robots/turtlebot3/kit.py): the plant's renderer draws the picture from the mount on the base
(`POS`), and each one goes, on the renderer's thread, as `bgr8` into the kits' shared ring in the camera's volume, which
the robot's container reads and cannot write (rtb/kits/picture_ring.py). The plant's own frame stays as it is, for RTB's
robot tools.

**The robot's side** (`UNIT`): camera_ros and libcamera have no sensor to open here, so RTB's own node stands in for
them (rtb/kits/ros_camera_feed.py, the stated deviation), named `camera` as camera_ros's is and publishing its topics,
`/camera/image_raw` (`bgr8`), `/camera/image_raw/compressed` (a JPEG, made only while something subscribes) and
`/camera/camera_info`, each picture stamped with the time it was taken on the robot's clock, the one its other
topics' stamps are on. It runs from the boot as the
robot's login user, where an owner starts the launch by hand.

**The rate.** The real camera gives about 30 frames a second (assumed: the note's §3; `REAL_HZ`). RTB draws the case's,
5 a second, as for every robot but the Microduck, or under the case's look calibrated the real camera's 30 (rtb/mujoco/camera.py's
`served_hz`), and the node publishes each picture once, when it finds it: it looks at the ring `LOOKS_HZ` times a
second, so a picture waits under 2 ms for it.

**camera_info** carries the pinhole the picture was drawn through (`--fovy-deg`): a Burger set up as ROBOTIS's
appendix says has been calibrated, and an uncalibrated one would publish zeros.
"""

from __future__ import annotations

from rtb.hosts.realtime import PICTURES, Unit
from rtb.kits import ros_camera_feed

WIDTH, HEIGHT = 640, 480  # camera.launch.py's defaults
FOVY_DEG = 48.8  # the Camera Module v2's vertical field, the whole sensor's (its 1640 x 1232 mode)
# The lens, in the base's frame: where ROBOTIS's Gazebo model of a Burger with the camera has its camera_link, 0.076 m
# ahead of the wheels' axis and 0.093 m above base_link, which is 0.010 m above the model's base, looking level ahead
# (assumed: ROBOTIS documents no dimension of the mount; the note's §4). A site, so the module and its bracket weigh
# nothing here and no recorded run moves
POS = (0.076, 0.0, 0.103)
NAMESPACE, FRAME_ID = "/camera", "camera"  # camera_ros's node's name and its default frame_id
TOPICS = (f"{NAMESPACE}/image_raw", f"{NAMESPACE}/image_raw/compressed", f"{NAMESPACE}/camera_info")
LOOKS_HZ = 600  # the node's looks at the ring a second: a picture waits under 2 ms for it
REAL_HZ = 30.0  # the real camera's rate, which a case's look calibrated draws (assumed, as the module's text says)


def unit(user: str, cwd: str) -> Unit:
    """The camera's node in the robot's container (the module's text), under the robot's own environment."""
    return Unit("camera", ros_camera_feed.argv(PICTURES, NAMESPACE, FRAME_ID, WIDTH, HEIGHT, LOOKS_HZ, FOVY_DEG), user, cwd=cwd)
