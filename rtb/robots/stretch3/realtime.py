"""The Stretch 3 on the real-time host: Hello Robot's own `driver` and `lidar` launch files in the robot's container,
over ttys that RTB's boards, servos and lidar answer (devices.py). The camera nodes are RTB's in the place of Intel's.
The robot is as its owner left it, on, homed and stowed, so the boot is the driver's own start."""

from __future__ import annotations

import shlex

from rtb.hosts.realtime import RELAY_SOCKET, Limits, Realtime, Serial, Unit, login_env

from . import camera, devices, ports

USER, HOME, FOLDER = "hello-robot", "/home/hello-robot", "/opt/rtb/stretch3"
FLEET = "stretch-se3-3001"
WHEELS_APART_M = 0.3153  # `stretch_body`'s, from the robot's own file


def on_port(*argv: str) -> tuple[str, ...]:
    """On the robot's Ethernet port, or on its loopback where nothing is plugged in (an unsealed run)."""
    return ("sh", "-c", f'port=$(sh {FOLDER}/port.sh ) && {{ [ "$port" = lo ] || '
                        f'export FASTRTPS_DEFAULT_PROFILES_FILE={FOLDER}/fastdds.xml ; }} && exec {shlex.join(argv)}')


UNITS = (
    Unit("driver", on_port("ros2", "launch", "stretch_core", "stretch_driver.launch.py", "broadcast_odom_tf:=True"), USER, cwd=HOME),
    Unit("lidar", on_port("ros2", "launch", "stretch_core", "rplidar.launch.py"), USER, cwd=HOME),
    *(Unit(name, on_port("python3", f"{FOLDER}/camera.py", name), USER, cwd=HOME) for name in camera.LENSES),
)
REALTIME = Realtime(
    "stretch3", cpus=4, memory="4g", units=UNITS,
    setup=f". /opt/ros/jazzy/setup.sh && . {HOME}/ament_ws/install/local_setup.sh",
    nodes=(*(Serial(port, "dialout") for port in (*ports.PORTS, *devices.CHAINS.values())),
           Serial(devices.LIDAR_PORT, "dialout", answers=False)),
    env={**login_env(USER),
         "HELLO_FLEET_ID": FLEET, "HELLO_FLEET_PATH": f"{HOME}/stretch_user"},
    reference_units=(Unit("relay", ("python3", f"{FOLDER}/relay.py", RELAY_SOCKET), USER, cwd=HOME, ends=True),),
    limits=Limits(wait_ms=32.0, late_run=3), time_band_rel=0.1)
