"""Time 192 different drive speeds on the same course and check every parallel result."""

import json
from pathlib import Path

from rtb.core.agents import Agent
from rtb.core.case_arg import resolve_case
from rtb.trial.fast_batch import BatchJob, run_fast_batch


class Drive(Agent):
    name = "constant_speed"

    def __init__(self, speed):
        self.speed = speed

    def act(self, obs, truth=None):
        return [dict(verb="move_by_speed", vx=self.speed, vy=0.0, yaw_rate=0.0, ttl_s=0.15)]


def controller(job):
    return Drive(job.meta["speed"])


def compare():
    case = resolve_case(str(Path(__file__).with_name("case.yaml").resolve()))
    jobs = [BatchJob(f"speed-{i}", case, seed=i, meta={"speed": 0.15 + 0.0034 * i}) for i in range(192)]
    reference = None
    # Reverse the order on the middle pass. Each batch starts its own workers.
    for repeat, order in enumerate(((1, 4, 8, 16), (16, 8, 4, 1), (1, 4, 8, 16)), start=1):
        for workers in order:
            report = run_fast_batch(jobs, controller, workers=workers, backend="process")
            trials = report.pop("trials")
            if report["errors"] or [row["seed"] for row in trials] != list(range(len(jobs))):
                raise RuntimeError("Incomplete sweep or execution error")
            results = [{k: v for k, v in row.items() if k != "wall_s"} for row in trials]
            if reference is None:
                reference = results
            if results != reference:
                raise RuntimeError(f"Trial results differ from serial with {workers} workers")
            paths = len({row["motion_sha256"] for row in trials})
            print(json.dumps(dict(repeat=repeat, distinct_paths=paths, **report)), flush=True)


if __name__ == "__main__":
    compare()
