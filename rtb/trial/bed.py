"""The test bed: a simulated robot on the real-time host that a control tool the user is trying out attaches to, as it
would to the real one on his Wi-Fi. `rtb up` brings one up (rtb/bench/up.py); this is the bed itself.

`testbed` starts a trial (rtb/trial/trial.py's `Trial`, its robot's player `TOOL`) and runs no solver of its own: the
world, serving the task channel on its volume (rtb/core/channel.py); the robot's own container at its own address on
the episode's network, with its radio; the robot's camera drawn, when it has one and the caller does not turn it off.
It yields the `Bed`, whose ready line (`ready_line`) says where the robot is and carries the `docker run` that attaches
RTB's box image to it (`Trial.attach_command`); a tool of the user's own may join the line's network instead.

The run is the case's, from the ready line to its limit, and ends at that, on success, when a client sends `close`
(on the task channel: `rtb-task close`), or by its owner's stop (`Bed.stop`; leaving the `with` before the end),
which is no solver's close: the result is judged as at the limit and says who ended it (`stopped_by`,
rtb/core/bridge.py). It is written, with the run's record (rtb/record); every container, network and volume of the
episode is removed whichever it was, a failed boot's included (`Trial.__exit__`).

It is not a scored run. The trial's own verdicts (`void`, the robot's own gate) are kept, but nothing counts it: its
record's `result.json` says `testbed` and `scored: false`, and so does the result in it. The tool has the internet by
default, through the proxy, as on the user's own network (rtb/box/network.py); the radio's delay is on the robot's side
of the link only, since the tool's container is the user's, and no cut takes the tool off the robot at the end.
"""

from __future__ import annotations

import json
import os
import shlex
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

from ..box.network import PROXY, WayOut
from ..core.case_arg import CaseArg
from ..core.runner import episode_dir
from ..core.voids import void_of
from ..record import RESULT, world
from . import trial as T
from .play import write_record, write_trial
from .trial import BOX_RUN, BOX_TASKS, TOOL, Trial

RESULT_WAIT_S = 60.0  # for the world's result once it has ended: its hold window, and the trial's last look at the disk
LOOK_S = 0.5  # between looks for the episode's end


def ready_line(trial: Trial) -> dict:
    """What a tool needs of the running test bed: `ready` and `tasks` (the task channel's socket as a tool's container
    finds it, rtb/core/channel.py, the volume it is on and where that is mounted), the `robot`'s address and the
    product's own `wire` (its ports, as the kit declares them: `Wire.address`), the Docker `network` and its way out
    (`internet`, `reach`), the `containers` of the world and the robot (for `docker logs`), the `proxy` when it has
    one, and `attach`, a `docker run` command line that starts RTB's box image on this episode, which a user may paste,
    or change the image of (RTB's has `rtb-task` in its path; another image finds the channel's socket at `RTB_TASKS`,
    and speaks to it as rtb/core/channel.py says)."""
    from ..kits.wire import wire_for

    return {"ready": BOX_TASKS,
            "robot": {"name": trial.robot, "host": trial.robot_ip},
            "wire": wire_for(trial.robot, trial.robot_ip).address(),
            "network": trial.networks["robot"], **trial.way_out.block(),
            "containers": {"world": trial.stack.world_name, "robot": trial.stack.robot_name},
            "tasks": {"socket": BOX_TASKS, "volume": trial.box_volumes["robot"], "mount": BOX_RUN},
            **({"proxy": PROXY} if trial.way_out.proxied else {}),
            "attach": shlex.join(trial.attach_command()), "run": str(trial.out_dir)}


def human_line(ready: dict) -> str:
    """The ready line's words for a person."""
    where = ", ".join(f"{name} {address}" for name, address in ready["wire"].items())
    way = f", the internet through {ready['proxy']}" if "proxy" in ready else ", no way out"
    return (f"the {ready['robot']['name']} is up at {ready['robot']['host']} on the network {ready['network']} ({where}"
            f"{way}). Attach a tool with:\n  {ready['attach']}")


@dataclass
class Bed:
    """A test bed that is up (the module's text): its trial, its `ready` line, and once its episode has ended its
    `record`, the summary `rtb up` prints (its full record is `result.json` in `out`)."""

    trial: Trial
    ready: dict
    out: Path
    case: object
    seed: int
    camera: bool
    record: dict | None = None

    @property
    def robot_host(self) -> str:
        """The robot's address on the bed's network, where the product's own client reaches it."""
        return self.ready["robot"]["host"]

    @property
    def tasks(self) -> dict:
        """The task channel: its socket as a tool's container finds it, its volume and where that is mounted."""
        return self.ready["tasks"]

    @property
    def attach(self) -> str:
        """A `docker run` that starts RTB's box image on the bed's network, with the task channel mounted."""
        return self.ready["attach"]

    def wait(self, timeout_s: float | None = None) -> dict | None:
        """The record once the episode has ended (its limit, a client's `close`, or a world that stopped); None where
        `timeout_s` passed first."""
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        while self.record is None and not (world(self.out) / RESULT).exists() and self.trial.stack.world_running():
            if deadline is not None and time.monotonic() > deadline:
                return None
            time.sleep(LOOK_S)
        return self._ended()

    def stop(self) -> dict:
        """The episode ended now by its owner's stop (`Trial.stop`), whose hold window is the world's own; its record."""
        if self.record is None and not (world(self.out) / RESULT).exists():
            self.trial.stop()
        return self._ended()

    def _ended(self) -> dict:
        if self.record is None:
            self.record = _keep(self, self.trial.result(wait_s=RESULT_WAIT_S))
        return self.record


@contextmanager
def testbed(case_path: CaseArg | str | Path, case, seed: int, *, way_out: WayOut = WayOut(),
            camera: bool | None = None, run_dir: Path | None = None,
            limit_s: float | None = None, time_scale: float | None = None) -> Iterator[Bed]:
    """The test bed (the module's text) for `case`'s real-time robot on `seed`, up: its `Bed`. Leaving the `with`
    before the episode's end stops it, and keeps its record; an error leaves nothing of it. `camera`: None, the
    robot's camera as its case gives it; False, none drawn."""
    from ..core.categories import has_camera

    named = CaseArg.of(case_path)  # before anything is built: a name that is no case's is refused here
    case = case.with_limit(limit_s, time_scale=time_scale)
    robot = case.robot.name
    out = Path(run_dir) if run_dir else episode_dir(case, seed, "testbed")
    out.mkdir(parents=True, exist_ok=True)
    drawn = has_camera(case, sealed=True) and camera is not False  # the link carries it or it isn't drawn
    run = {"limit_override_s": limit_s} if limit_s is not None else None
    if time_scale is not None:
        run = {"time_scale": time_scale}
    write_trial(out, case, seed, {"robot": robot}, {"robot": TOOL}, camera, run)
    # the images hold this tree (a test run's, built once for all its workers: trial.build's `once`)
    T.build(robot=robot, once=os.environ.get("PYTEST_XDIST_TESTRUNUID"))
    with Trial(named, seed, out, robot=robot, camera=drawn, way_out=way_out,
               players={"robot": TOOL}, limit_s=limit_s, time_scale=time_scale) as trial:
        bed = Bed(trial, ready_line(trial), out, case, seed, drawn)
        yield bed  # an error in the caller's block leaves here, and `Trial.__exit__` removes what was made
        if bed.record is None:  # left before its end
            bed.stop()


def _keep(bed: Bed, result: dict | None) -> dict:
    """The trial's `result.json`, with what makes it a test bed's, and the result in it saying so too; its summary.
    A world that stopped with no result is `valid: false`, with the end of its log and how it ended."""
    trial = bed.trial
    record = {"case": bed.case.id, "robot": trial.robot, "seed": bed.seed,
              "network": trial.way_out.name, "camera": bed.camera, "testbed": True, "scored": False,
              "link": asdict(trial.link) if trial.link else None, "problems": [], "notes": [], "result": None,
              "valid": False}
    if result is None:
        record["problems"].append(f"the world ended with no result: {trial.stack.world_log()[-2000:]}")
        if trial.ended is not None:
            record["world_ended"] = trial.ended.block()  # rtb/core/ending.py
    else:
        void = void_of(result)
        record.update(result={**result, "testbed": True}, valid=void is None)
        if void:
            record["problems"].append(f"the run is void: {json.dumps(void)}")
    write_record(record, bed.out)
    return {"testbed": True, "scored": False, "valid": record["valid"], "problems": record["problems"],
            "run": str(bed.out),
            **({"success": result["success"], "time_to_success_s": result["time_to_success_s"]} if result else {})}
