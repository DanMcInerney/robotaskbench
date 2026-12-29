"""The TurtleBot3 Burger on the real-time host: ROBOTIS's three programs in a container (docker/turtlebot3.Dockerfile),
as robot.launch.py starts them, with RTB's camera node and relay. DDS sends no message over 1,400 bytes
(docker/turtlebot3/fastdds.xml): every episode on the host shares the kernel's pool for IP fragments."""

from __future__ import annotations


from rtb.hosts.realtime import RELAY_SOCKET, Limits, Realtime, Serial, Unit, login_env
from rtb.kits import drive
from rtb.robots import robot

from . import camera as turtlebot3_camera

ROS = "/opt/ros/jazzy"
PREFIX = "/opt/rtb/turtlebot3"  # turtlebot3 2.3.7 and coin_d4_driver 1.0.1, in the robot's image
PARAMS = "/etc/rtb/turtlebot3"  # the parameter files robot.launch.py would write (docker/turtlebot3/params.py)
OPENCR_PORT = "/dev/ttyACM0"  # robot.launch.py's usb_port
LIDAR_PORT = "/dev/tb3_lidar"  # coin_d4_driver's single_lidar_node.yaml
DOMAIN_ID = 30  # ROBOTIS's quick-start setting
USER = HOSTNAME = "ubuntu"  # as on a Burger after ROBOTIS's SBC setup, which flashes Ubuntu Server and renames nothing
HOME = f"/home/{USER}"
CPUS = 4  # a Raspberry Pi 4's
FIRMWARE_CPUS = 0.2  # the firmware's child (QEMU) in the world's container: 0.16 of a core, measured
DEVICES_CPUS = 0.3  # the devices process besides it: 0.24 to 0.30, measured in the fair class, and less at SCHED_FIFO
# SCHED_FIFO's priority for the devices process and the firmware's child, low among real-time tasks. They wake each
# other four times a millisecond, and in the fair class a wake beside a busy task can wait 1 ms, too long (inferred)
DEVICES_PRIORITY = 10
MEMORY = "4g"  # assumed: ROBOTIS's listings name a Raspberry Pi 4 and not its memory; the programs peak near 400 MB
NAMESPACE = ("-r", "__ns:=/")  # robot.launch.py's PushRosNamespace of `namespace:=` (empty), as launch_ros passes it
ROBOTIS_UNITS = (
    Unit("robot_state_publisher", (f"{ROS}/lib/robot_state_publisher/robot_state_publisher", "--ros-args", *NAMESPACE,
                                   "--params-file", f"{PARAMS}/robot_state_publisher.params.yaml"), USER, cwd=HOME),
    Unit("coin_d4_driver", (f"{PREFIX}/lib/coin_d4_driver/single_coin_d4_node", "--ros-args", *NAMESPACE,
                            "--params-file", f"{PREFIX}/share/coin_d4_driver/params/single_lidar_node.yaml"), USER, cwd=HOME),
    Unit("turtlebot3_node", (f"{PREFIX}/lib/turtlebot3_node/turtlebot3_ros", "-i", OPENCR_PORT, "--ros-args", *NAMESPACE,
                             "--params-file", f"{PREFIX}/share/turtlebot3_bringup/param/burger.yaml",
                             "--params-file", f"{PARAMS}/turtlebot3_node.params.yaml"), USER, cwd=HOME),
)
UNITS = (*ROBOTIS_UNITS, turtlebot3_camera.unit(USER, HOME))
# A solver reaches ROBOTIS's programs over DDS with no login, so one's crash on a healthy host is scored, not void
SOLVER_REACHES = tuple(u.name for u in ROBOTIS_UNITS)
ENV = {**login_env(USER), "ROS_DOMAIN_ID": str(DOMAIN_ID), "TURTLEBOT3_MODEL": "burger", "LDS_MODEL": "LDS-03",
       "FASTRTPS_DEFAULT_PROFILES_FILE": f"{PARAMS}/fastdds.xml"}  # no message over 1,400 bytes
SETUP = f". {ROS}/setup.sh && . {PREFIX}/setup.sh"
# the lidar's bytes are packets the physics makes: no answer to a write
NODES = (Serial(OPENCR_PORT, "dialout"), Serial(LIDAR_PORT, "dialout", answers=False))
# `lag_ms`: how old the physics the board reads may be, under 2 cm at 0.22 m/s. `wait_ms`: DynamixelSDK 4.0.3 gives up
# on a velocity WRITE's status after 0.01 x 11 + 2 x 16 + 2 = 34.11 ms, less 2 ms for what the world's clock doesn't
# see. It reads a later one as the next packet's, and the real OpenCR never answers that late, so one voids the run
# (`late_run`). `loop_hz`: three quarters of the node's 29 writes in the worst second of healthy runs (measured). They
# fall a second before the node dies of late replies, so a slow loop then is the death's (`loop_unit`)
LIMITS = Limits(lag_ms=75.0, loop=OPENCR_PORT, loop_hz=21, wait_ms=32.1, late_run=1, loop_unit="turtlebot3_node")
# s, a reference's time against its baseline's, for tests: 2.5 times the widest range of reruns, 0.65 s (measured)
TIME_BAND_S: float | None = 1.7



def realtime() -> Realtime:
    # it ends by itself, with 0, once the kit closes its link
    relay = drive.unit(robot("turtlebot3").drive, RELAY_SOCKET, USER, HOME)
    return Realtime("turtlebot3", cpus=CPUS, memory=MEMORY, nodes=NODES, units=UNITS, env=ENV, setup=SETUP,
                    reference_units=(relay,), limits=LIMITS, time_band_s=TIME_BAND_S, docker_args=("--hostname", HOSTNAME),
                    world_cpus=FIRMWARE_CPUS + DEVICES_CPUS, scored_deaths=SOLVER_REACHES,
                    devices_priority=DEVICES_PRIORITY)
