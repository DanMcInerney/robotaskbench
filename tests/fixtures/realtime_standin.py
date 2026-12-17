"""A stand-in kit on the real-time host, for the seal's own test (tests/test_realtime_seal.py): no product, so neither the Pupper's
kit nor the Microduck's is needed to test the seal's real-time path.

It's a box on the floor with a robot's container beside it: a chip at 0x28 on `/dev/i2c-1` that answers `rtb!`, a server on
port 8765 that reads the chip through the device layer and sends what it read to whoever connects, a talker that sends a
datagram to its network's broadcast address every 10 ms and dies on a send that fails, as a DDS participant's announcements
might (so a cut that took the robot's own network down would kill it), and a login's unit that leaves a key where
`Realtime.login` says, as a robot's `sshd` would. That unit fails the first time in each container, as a
spawner whose timeout ran out under load, and the launcher starts it once more. A boot fails, once, when the run's folder
has `FAIL_BOOT` in it. It isn't in `rtb.kits`: `register()` puts it there, in the host's test process and in the world's,
which runs this file in place of `python -m rtb.trial` (`Trial`'s `world_main`). Its chip is the devices process's, in
tests/fixtures/realtime_standin_devices.py, which the kit names by its path.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import mujoco

from rtb.hosts.realtime import WORLD_OUT, BootFailed, I2c, Realtime, Unit
from rtb.hosts.realtime.kit import RealtimeKit, RealtimeWire
from rtb.hosts.realtime.tables import Layout
from rtb.kits.sheet import Sheet
from rtb.kits.wire import WIFI, WIFI_TOLERANCE, KitLink
from rtb.mujoco.assets import attach, copy_options

NAME = "standin"
CHIP, ANSWER = 0x28, b"rtb!"
PORT = 8765
LOGIN = "/run/rtb-login"
KEY, HOST_KEY = "KEY-standin", "ssh-ed25519 AAAAstandin root@robot"

SERVER = f"""
import fcntl, os, socket
chip = os.open("/dev/i2c-1", os.O_RDWR)
fcntl.ioctl(chip, 0x0703, {CHIP})
server = socket.socket()
server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
server.bind(("0.0.0.0", {PORT}))
server.listen()
while True:
    conn, _ = server.accept()
    with conn:
        conn.sendall(b"chip " + os.read(chip, 4) + b"\\n")
"""
TALK_PORT = 7400  # DDS's discovery port, for the look of it
TALKER = f"""
import socket, struct, time
routes = [line.split() for line in open("/proc/net/route").readlines()[1:]]
nets = [(int(r[1], 16), int(r[7], 16)) for r in routes if r[0] == "eth0" and r[1] != "00000000"]
while not nets:  # a bench's robot, on no network: no one to talk to
    time.sleep(60)
net, mask = nets[0]
everyone = socket.inet_ntoa(struct.pack("<L", net | ~mask & 0xFFFFFFFF))
talk = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
talk.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
while True:
    talk.sendto(b"rtb", (everyone, {TALK_PORT}))
    time.sleep(0.01)
"""
FIRST_EXIT = 3  # the login's unit's, the first time
LOGIN_UNIT = (f"test -e /tmp/started-once || {{ touch /tmp/started-once; exit {FIRST_EXIT}; }}; "
              f"set -e; mkdir -p -m 700 {LOGIN}; echo {KEY} > {LOGIN}/id_ed25519; echo '{HOST_KEY}' > {LOGIN}/host_key.pub; "
              f"touch {LOGIN}/ready")
FAIL_BOOT = "fail-boot"  # in the run's folder: the next boot fails, and the file goes
# In the run's folder before the stack starts: the world judges the stand-in as a robot no solver logs in to, whose server
# a solver reaches all the same (`scored_deaths`), as the Burger's ROS programs. The
# host's side keeps the login, which only hands the agent the key.
NO_LOGIN = "no-login"

REALTIME = Realtime("pupper", cpus=1, memory="1g", nodes=(I2c("/dev/i2c-1", "i2c", bus_hz=100_000, nack_errno=121),),
                    units=(Unit("login", ("sh", "-c", LOGIN_UNIT), "root", ends=True),
                           Unit("server", ("python3", "-I", "-c", SERVER), "pi"),
                           Unit("talker", ("python3", "-I", "-c", TALKER), "pi")),
                    env={"PATH": "/usr/bin:/bin"}, login=LOGIN)
if Path(WORLD_OUT, NO_LOGIN).exists():
    REALTIME = replace(REALTIME, login=None, scored_deaths=("server", "talker"))

SHEET = Sheet(id=NAME, product="a stand-in", maker="RTB", category="test", price="none", sold="never",
              interface=f"TCP on port {PORT}", body="a 20 cm box", pose="none", capabilities=frozenset({"base"}),
              commands=(), sensors=(), state=())
BODY = """<mujoco><option timestep="0.001"/><worldbody>
<body name="base" pos="0 0 0.05"><freejoint/><geom type="box" size="0.1 0.1 0.05" mass="1"/></body>
</worldbody></mujoco>"""


class Kit(RealtimeKit):
    sheet = SHEET
    REALTIME = REALTIME
    DEVICES = str(Path(__file__).with_name("realtime_standin_devices.py"))
    root = "base"
    controls = 0  # `step_body`'s calls, each before a step, through the boot as in the episode
    boot: dict = {}  # the boot's steps and its calls of `step_body`, for the result

    def step_body(self, moment) -> None:
        self.controls += 1

    def own_report(self) -> dict:
        return {**super().own_report(), "boot": self.boot}

    def build(self, scene, prefix, pos, yaw):
        child = mujoco.MjSpec.from_string(BODY)
        copy_options(child, scene)
        attach(scene, child, prefix, pos, yaw)

    def layout(self) -> Layout:
        return Layout()

    def devices_config(self, seed: int) -> dict:
        return {"chip": CHIP, "answer": ANSWER.decode()}

    def booted(self, host) -> bool:
        asked = Path(WORLD_OUT, FAIL_BOOT)
        if asked.exists():
            asked.unlink()
            raise BootFailed("asked to fail, once")
        if "login" in host.exits:
            self.boot = {"steps": round(self.data.time / self.model.opt.timestep), "controls": self.controls}
        return "login" in host.exits


class Wire(RealtimeWire):
    pass


KIT_LINK = KitLink(wire=Wire, about=lambda options, look: f"A stand-in robot: connect to ROBOT_HOST, port {PORT}.",
                   realtime=REALTIME, radio=WIFI, camera_on_link=False, camera_stream=None, tolerance=WIFI_TOLERANCE,
                   task_bands_s={}, port_of=None)


def register() -> None:
    """This module as the kit `standin` and its wire module, dark."""
    import rtb.kits as kits

    me = sys.modules[__name__]
    sys.modules[f"rtb.robots.{NAME}.kit"] = sys.modules[f"rtb.robots.{NAME}.wire"] = me
    if NAME not in kits.DARK:
        kits.DARK = (*kits.DARK, NAME)


if __name__ == "__main__":  # the world's program, with the stand-in in it
    register()
    from rtb.trial.world import main

    sys.exit(main(sys.argv[1:]))
