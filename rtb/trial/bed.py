"""The test bed: a trial whose robot a tool of the user's own attaches to, as it would to the real one on his Wi-Fi.
`rtb up` brings one up.

It ends at the case's limit, on success, at a client's `close` (`rtb-task close`) or when its owner stops it, and is
never scored, though the trial's own verdicts are kept. The tool has the internet through the proxy. The radio's delay
is on the robot's side of the link alone, since the tool's container is the user's, and no cut takes the tool off the
robot."""

from __future__ import annotations

import json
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
from .boxes import BOX_RUN, BOX_TASKS
from .play import write_record, write_trial
from .trial import TOOL, Trial

RESULT_WAIT_S = 60.0  # for the world's result: its hold window, and the trial's last look at the disk
LOOK_S = 0.5


def ready_line(trial: Trial) -> dict:
    """What a tool needs of the running bed: where the robot and its ports are (`wire`), the Docker network to join, the
    task channel's socket and its volume, and `attach`, a `docker run` to paste. Another image may take its place: it
    speaks to the socket at `RTB_TASKS` as rtb/trial/channel.py says."""
    from ..kits.wire import wire_for

    side = trial.sides["robot"]
    return {"ready": BOX_TASKS,
            "robot": {"name": trial.robot, "host": side.host},
            "wire": wire_for(trial.robot, side.host).address(),
            "network": side.tool_network, **trial.way_out.block(),
            "containers": {"world": trial.stack.world_name, "robot": trial.stack.robot_name},
            "tasks": {"socket": BOX_TASKS, "volume": side.volume, "mount": BOX_RUN},
            **({"proxy": PROXY} if trial.way_out.proxied else {}),
            "attach": shlex.join(trial.attach_command()), "run": str(trial.out_dir)}


def human_line(ready: dict) -> str:
    where = ", ".join(f"{name} {address}" for name, address in ready["wire"].items())
    way = f", the internet through {ready['proxy']}" if "proxy" in ready else ", no way out"
    return (f"the {ready['robot']['name']} is up at {ready['robot']['host']} on the network {ready['network']} ({where}"
            f"{way}). Attach a tool with:\n  {ready['attach']}")


@dataclass
class Bed:
    """A test bed that is up. `record` is the summary `rtb up` prints, once the trial has ended."""

    trial: Trial
    ready: dict
    out: Path
    case: object
    seed: int
    camera: bool
    record: dict | None = None

    @property
    def robot_host(self) -> str:
        return self.ready["robot"]["host"]

    @property
    def tasks(self) -> dict:
        return self.ready["tasks"]

    @property
    def attach(self) -> str:
        return self.ready["attach"]

    def wait(self, timeout_s: float | None = None) -> dict | None:
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        while self.record is None and not (world(self.out) / RESULT).exists() and self.trial.stack.world_running():
            if deadline is not None and time.monotonic() > deadline:
                return None
            time.sleep(LOOK_S)
        return self._ended()

    def stop(self) -> dict:
        """End the trial as its owner, and return its record."""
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
    """A test bed for `case`'s real-time robot, up. Leaving the block before the trial's end stops it and keeps its
    record; an error keeps none. `camera`: None, as the case has it; False, none drawn."""
    from ..core.categories import has_camera

    named = CaseArg.of(case_path)  # a name that is no case's is refused before anything is built
    case = case.with_limit(limit_s, time_scale=time_scale)
    robot = case.robot.name
    out = Path(run_dir) if run_dir else episode_dir(case, seed, "testbed")
    out.mkdir(parents=True, exist_ok=True)
    drawn = has_camera(case) and camera is not False
    run = {"limit_override_s": limit_s} if limit_s is not None else None
    if time_scale is not None:
        run = {"time_scale": time_scale}
    write_trial(out, case, seed, {"robot": robot}, {"robot": TOOL}, camera, run)
    T.build(robot=robot)
    with Trial(named, seed, out, robot=robot, camera=drawn, way_out=way_out,
               players={"robot": TOOL}, limit_s=limit_s, time_scale=time_scale) as trial:
        bed = Bed(trial, ready_line(trial), out, case, seed, drawn)
        yield bed
        if bed.record is None:
            bed.stop()


def _keep(bed: Bed, result: dict | None) -> dict:
    """Write the trial's `result.json`, marked as a test bed's, and return its summary."""
    trial = bed.trial
    link = trial.sides["robot"].link
    record = {"case": bed.case.id, "robot": trial.robot, "seed": bed.seed,
              "network": trial.way_out.name, "camera": bed.camera, "testbed": True, "scored": False,
              "link": asdict(link) if link else None, "problems": [], "notes": [], "result": None, "valid": False}
    if result is None:
        record["problems"].append(f"the world ended with no result: {trial.stack.world_log()[-2000:]}")
        if trial.ended is not None:
            record["world_ended"] = trial.ended.block()
    else:
        void = void_of(result)
        record.update(result={**result, "testbed": True}, valid=void is None)
        if void:
            record["problems"].append(f"the run is void: {json.dumps(void)}")
    write_record(record, bed.out)
    return {"testbed": True, "scored": False, "valid": record["valid"], "problems": record["problems"],
            "run": bed.ready["run"],
            **({"success": result["success"], "time_to_success_s": result["time_to_success_s"]} if result else {})}
