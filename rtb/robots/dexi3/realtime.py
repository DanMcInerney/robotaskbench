"""The DEXI 3 on the real-time host: DroneBlocks' own start.bash, unedited, on the drone's Raspberry Pi in the robot's
container, and PX4 in the world's, joined by the Pi's two serial ports. RTB's are the camera's node (camera.py),
`mavlink_router` (router.py) and the user, `dexi` in the place of root. The LED strip's service has no program."""

from __future__ import annotations

from pathlib import Path

from rtb.hosts.realtime import PICTURES, RELAY_SOCKET, Realtime, Serial, Unit, login_env

from rtb.robots.traits import traits_for

from . import uarts

HERE = Path(__file__).parent
TRAITS = traits_for(HERE)
CAMERA = next(s for s in TRAITS.sensors if s.kind == "camera")
WIDTH, HEIGHT = 768, 432  # its pictures, by dexi_config_cm5.yaml
HOME, OURS = "/home/dexi", "/opt/rtb/dexi3"
MAVLINK_PORTS = (14550, 14540)  # mavlink-router's, by DroneBlocks' main.conf
UNITS = (
    Unit("dexi", (f"{HOME}/dexi_ws/src/dexi_bringup/scripts/start.bash",), "dexi", cwd=HOME),
    Unit("mavlink_router", ("python3", "-u", f"{OURS}/router.py", uarts.MAVLINK, *map(str, MAVLINK_PORTS)), "dexi", cwd=HOME),
)
REALTIME = Realtime(
    "dexi3", cpus=4, memory="4g", units=UNITS, setup=f". /opt/ros/jazzy/setup.sh && . {HOME}/dexi_ws/install/setup.sh",
    nodes=tuple(Serial(port, "dialout", answers=False) for port in (uarts.MAVLINK, uarts.DDS)),
    env={**login_env("dexi"),
         "FASTRTPS_DEFAULT_PROFILES_FILE": f"{OURS}/fastdds.xml", "RTB_PICTURES": PICTURES,
         "RTB_LENS_FOVY_DEG": str(CAMERA.extra["fovy"])},
    reference_units=(Unit("drive", ("python3", "-u", f"{OURS}/drive.py", RELAY_SOCKET), "dexi", ends=True),),
    scored_deaths=("dexi",), time_band_rel=0.1)
# what each says once it is up: PX4's status has crossed the DDS port to the offboard manager, and the rest listen
UP = (b"Initial vehicle status received", b"Rosbridge WebSocket server started", b"camera ready")
