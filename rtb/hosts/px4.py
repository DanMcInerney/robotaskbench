"""Native Linux PX4 v1.16.1, one process and its private links per aircraft: a lockstep TCP connection to the simulator,
and the flight controller's own ports as pseudo-terminals. Its shell, HIL port and DDS service stay off the solver's
network.
"""
from __future__ import annotations

import errno
import os
import shutil
import socket
import tempfile
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from pymavlink.dialects.v20 import common as mav

from .child import Child
from .room import BootFailed


@dataclass(frozen=True)
class Companion:
    """How PX4 speaks to a computer the drone carries: MAVLink on TELEM1, at `mavlink_rate` bytes a second, and DDS on
    TELEM2."""

    mavlink_baud: int
    mavlink_rate: int
    dds_baud: int


def _airframe(root: Path, name: str) -> Path:
    """The folder of PX4's start-up file for an airframe: a real vehicle's, or one of its simulated ones."""
    for folder in ("etc/init.d/airframes", "etc/init.d-posix/airframes"):
        if (root / folder / name).is_file():
            return Path(folder)
    raise RuntimeError(f"PX4 v1.16.1 has no airframe {name}")


def _startup(root: Path, airframe: str, port: int, device: str, params: dict[str, float],
             companion: Companion | None = None, dds: str = "") -> str:
    """PX4's own start-up file, given our simulator's port, its serial devices and the drone's settings. `param select`
    with no file: PX4 saves changed parameters in the background, and another change meanwhile sleeps on the simulated
    clock, which waits for that same work, so all of PX4 stops for good."""
    script = (root / "etc/init.d-posix/rcS").read_text()
    for line, replacement in {
        "param select-backup $PARAM_BACKUP_FILE": "param select",
        "for f in ${R}etc/init.d-posix/airframes/": f"for f in ${{R}}{_airframe(root, airframe).as_posix()}/",
        ". px4-rc.simulator": "\n".join(f"param set {key} {value} || exit 1" for key, value in params.items())
        + f"\nsimulator_mavlink start -t 127.0.0.1 {port}",
        ". px4-rc.mavlink": f"mavlink start -d {device} " + (
            "-b 921600 -r 80000 -m onboard" if companion is None else
            f"-b {companion.mavlink_baud} -r {companion.mavlink_rate}"),
        "uxrce_dds_client start -t udp -p $uxrce_dds_port $uxrce_dds_ns":
            "" if companion is None else f"uxrce_dds_client start -t serial -d {dds} -b {companion.dds_baud}",
    }.items():
        if script.count(line) != 1:
            raise RuntimeError("Expected PX4 v1.16.1 SITL startup script")
        script = script.replace(line, replacement)
    return script


class Autopilot:
    """PX4 and the far ends of its ports: `serial`, its MAVLink's, and `dds`, its DDS client's (None without a
    `Companion`). Its holder must read both at every tick: PX4 waits on a full port."""

    def __init__(self, airframe: str, params: dict[str, float], companion: Companion | None = None):
        root = Path("/opt/rtb/px4")
        if not (root / "bin/px4").is_file():
            exe = shutil.which("px4")
            if not exe:
                raise RuntimeError("PX4 SITL v1.16.1 is required. Use the world image or put its build's bin on PATH.")
            root = Path(exe).resolve().parents[1]
        with ExitStack() as stack, socket.create_server(("127.0.0.1", 0)) as listener:
            work = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            self.log = work / "console"
            # PX4's daemon uses paths numbered by instance even with a private working directory
            lease = stack.enter_context(socket.socket(socket.AF_UNIX))
            for instance in range(1, 100):
                try:
                    lease.bind(f"\0rtb-px4-{instance}")
                    break
                except OSError as exc:
                    if exc.errno != errno.EADDRINUSE:
                        raise
            else:
                raise RuntimeError("No free PX4 instance")
            self.serial, device = self._port(stack)
            self.dds, dds = (None, "") if companion is None else self._port(stack)
            script = _startup(root, airframe, listener.getsockname()[1], device, params, companion, dds)
            (work / "init").write_text(script)
            with self.log.open("w") as log:
                self.child = Child([str(root / "bin/px4"), "-d", "-i", str(instance), "-s", "init", str(root / "etc")],
                                   cwd=work, env={"PX4_SYS_AUTOSTART": airframe.partition("_")[0], "PATH": os.defpath},
                                   stdout=log, stderr=log)
            stack.callback(self.child.end)
            listener.settimeout(6)
            try:
                self.hil = stack.enter_context(listener.accept()[0])
            except TimeoutError as e:
                raise self.failed("startup failed") from e
            self.hil.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.hil.settimeout(.01)
            self.protocol = mav.MAVLink(None, srcSystem=1, srcComponent=51)
            self.streaming = self.armed = self.off = False
            self.resources = stack.pop_all()

    @staticmethod
    def _port(stack: ExitStack) -> tuple[int, str]:
        import tty

        far, slave = os.openpty()
        stack.callback(os.close, slave)
        stack.callback(os.close, far)
        tty.setraw(slave)
        os.set_blocking(far, False)
        return far, os.ttyname(slave)

    def failed(self, how: str) -> BootFailed:
        """What PX4 said last goes with it: its folder is about to go."""
        return BootFailed(f"PX4 {how}\n{self.log.read_text(errors='replace')[-1500:]}")

    def exchange(self, *sensors) -> tuple[float, ...] | None:
        """One sensor tick, one actuator frame: None from the first samples, which PX4 initializes from. PX4 obeys a
        command to power off, as the real one does. PX4 that ends in any other way, or stops answering, is a broken
        testbed: a robot that did not boot, until a solver has seen it."""
        if not self.off:
            try:
                return self._exchange(sensors)
            except (ConnectionError, EOFError, TimeoutError) as e:
                if isinstance(e, TimeoutError) or self.child.wait(5) != 0:
                    raise self.failed("stopped publishing motor outputs") from e
                self.off, self.armed = True, False
        return 0., 0., 0., 0.

    def _exchange(self, sensors) -> tuple[float, ...] | None:
        packet = bytearray()
        for msg in sensors:
            packet.extend(msg.pack(self.protocol))
            self.protocol.seq = (self.protocol.seq + 1) % 256
        self.hil.sendall(packet)
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline:
            try:
                data = self.hil.recv(4096)
            except TimeoutError:
                if not self.streaming:
                    return None
                raise
            if not data:
                raise EOFError
            for msg in self.protocol.parse_buffer(data) or ():
                if msg.get_msgId() == mav.MAVLINK_MSG_ID_HIL_ACTUATOR_CONTROLS:
                    if not self.streaming:
                        self.streaming = True
                        self.hil.settimeout(.5)
                    self.armed = bool(msg.mode & mav.MAV_MODE_FLAG_SAFETY_ARMED)
                    return tuple(msg.controls[:4])
        raise TimeoutError("PX4 stopped publishing motor outputs")

    def close(self):
        self.resources.close()
