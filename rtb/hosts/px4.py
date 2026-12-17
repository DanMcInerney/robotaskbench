"""Native Linux PX4 v1.16.1. One process and two private links per aircraft.

The simulator gets a lockstep TCP connection. The only flight-controller port
is a pseudo-terminal. No PX4 shell, HIL port or DDS service on the solver LAN.
"""
from __future__ import annotations

import errno
import os
import shutil
import socket
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

from pymavlink.dialects.v20 import common as mav

from .child import Child


def _startup(root: Path, port: int, device: str, params: dict[str, float]) -> str:
    script = (root / "etc/init.d-posix/rcS").read_text()
    for line, replacement in {
        ". px4-rc.simulator": "\n".join(f"param set {key} {value} || exit 1" for key, value in params.items())
        + f"\nsimulator_mavlink start -t 127.0.0.1 {port}",
        ". px4-rc.mavlink": f"mavlink start -d {device} -b 921600 -r 80000 -m onboard",
        "uxrce_dds_client start -t udp -p $uxrce_dds_port $uxrce_dds_ns": "",
    }.items():
        if script.count(line) != 1:
            raise RuntimeError("Expected PX4 v1.16.1 SITL startup script")
        script = script.replace(line, replacement)
    return script


class Autopilot:
    def __init__(self, params: dict[str, float]):
        import tty

        root = Path("/opt/rtb/px4")
        if not (root / "bin/px4").is_file():
            exe = shutil.which("px4")
            if not exe:
                raise RuntimeError("PX4 SITL v1.16.1 is required. Use the world image or put its build's bin on PATH.")
            root = Path(exe).resolve().parents[1]
        with ExitStack() as stack, socket.create_server(("127.0.0.1", 0)) as listener:
            work = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            self.log = work / "console"
            # The POSIX PX4 daemon uses instance-numbered paths even with a private working directory.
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
            self.serial, slave = os.openpty()
            stack.callback(os.close, slave)
            stack.callback(os.close, self.serial)
            tty.setraw(slave)
            os.set_blocking(self.serial, False)
            script = _startup(root, listener.getsockname()[1], os.ttyname(slave), params)
            (work / "init").write_text(script)
            with self.log.open("w") as log:
                self.child = Child([str(root / "bin/px4"), "-d", "-i", str(instance), "-s", "init", str(root / "etc")],
                                   cwd=work, env={"PX4_SYS_AUTOSTART": "10015", "PATH": os.defpath},
                                   stdout=log, stderr=log)
            stack.callback(self.child.end)
            listener.settimeout(6)
            try:
                self.hil = stack.enter_context(listener.accept()[0])
            except TimeoutError as e:
                raise RuntimeError(f"PX4 startup failed\n{self.log.read_text()[-1500:]}") from e
            self.hil.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.hil.settimeout(.01)
            self.protocol = mav.MAVLink(None, srcSystem=1, srcComponent=51)
            self.streaming = False
            self.resources = stack.pop_all()

    def exchange(self, *sensors) -> tuple[float, ...] | None:
        """One sensor tick, one actuator frame. PX4 initializes from several IMU samples before its first output."""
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
                break
            for msg in self.protocol.parse_buffer(data) or ():
                if msg.get_msgId() == mav.MAVLINK_MSG_ID_HIL_ACTUATOR_CONTROLS:
                    if not self.streaming:
                        self.streaming = True
                        self.hil.settimeout(.5)
                    return tuple(msg.controls[:4])
        raise RuntimeError("PX4 stopped publishing motor outputs")

    def close(self):
        self.resources.close()
