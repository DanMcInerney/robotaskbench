"""The PC a desk arm is plugged into, on the real-time host: a container a sealed solver logs in to, with the software
that the arm's owner would run there (docker/<robot>.Dockerfile). Its name, 4 CPUs and 8 GB are assumed: the arms'
makers name no computer. LeRobot's follower peaks near 600 MB (torch's import), a solver's own program higher.
"""

from __future__ import annotations

from collections.abc import Iterable

from ..hosts.realtime import Limits, Realtime, Serial, Unit, login_env

# in the PC: the solver's key `id_ed25519`, `host_key.pub`, and `ready`, written just before sshd starts
LOGIN_DIR = "/run/rtb-login"
SEALED_BOOT_NS = 1_000_000_000  # the boot where nothing of the arm's runs until the solver runs it: the units' start


def arm_pc(robot: str, user: str, hostname: str, ports: Iterable[str], units: tuple[Unit, ...], relay: Unit,
           wait_ms: float, time_band_s: float | None = None) -> Realtime:
    """`wait_ms`: how long the owner's software waits for a servo's answer, less 2 ms for what the world's clock doesn't
    see. A real servo answers in under a millisecond, so one later answer voids the run."""
    sshd = Unit("sshd", ("/bin/sh", f"/etc/rtb/{robot}/sshd.sh"), "root")
    return Realtime(robot, cpus=4, memory="8g", nodes=tuple(Serial(port, "dialout") for port in ports),
                    units=(*units, sshd), env=login_env(user), reference_units=(relay,), login=LOGIN_DIR,
                    limits=Limits(lag_ms=75.0, wait_ms=wait_ms, late_run=1), time_band_s=time_band_s,
                    docker_args=("--hostname", hostname), world_cpus=0.1)
