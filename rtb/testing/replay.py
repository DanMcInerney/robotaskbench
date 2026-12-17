"""Replay a recorded trial from its command log, so any trial, a solver's too, becomes a free regression test.

A trial's folder is what a trial saves (rtb/record): in its `world/`, the world's own `result.json`, `commands.jsonl`
and `trace.jsonl`; and the case as it ran, in its `trial.json`. The replay runs to the limit the trial had (the
result's `limit_s`), not the one its case gives today. A bridge run does not stop on success: it ends when its client
closed (`client_closed_t`), at the limit, or where whoever ran it stopped it (`stopped_t`), and its claim is checked
over the hold window that follows (`success_basis`), so its replay does the same. One no client ever spoke to, stopped
or not, was never driven (rtb/core/bridge.py): it has no tick, no window and 0 s (`sim_time_s`), and neither has its
replay.

**Where a run replays exactly.** MuJoCo is deterministic on one platform: the same commands at the same ticks give
the same trace to the bit. Across platforms it is not. The C library's sin, cos, atan2, exp and pow round differently
(Windows' against glibc), and MuJoCo's contacts and the kits' own code call them; onnxruntime's policies, numpy's
float32 maths and its random generators agree. Where the robot's motion damps a difference (a standing K1, most LeKiwi
runs) it stays under the trace's millimetre; where it grows one (a walking K1, a carton it pushes) the last
bit becomes millimetres within a few seconds of walking. A trial of the Push case with the K1 (its world in Linux),
replayed on the Windows host, was 1 mm off 3 s after it first moved and ended with the carton 0.56 m from where it
stopped and the opposite verdict; in the world's image it replays to the bit. So each result names its platform
(`platform`), and `replay_as_run` replays a trial whose world ran in the world's image in that image
(rtb/trial/trial.py, built from this checkout), any other here.

**A robot's onboard firmware** (the Crazyflie's, rtb/robots/crazyflie/firmware.py; a robot on the real-time host,
rtb/hosts/realtime/, runs on the wall's clock and no replay repeats it). A run driven over the product's wire (the
result's `plant.host.link` is "wire"), whose packets the world never saw as commands, replays from the firmware's own
log, which the record names (`plant.host.log`, the Crazyflie's `fw.log`): its firmware fed the logged inputs, which
must give the logged outputs bit for bit (and, on the platform the run ran on, the physics must give the logged
readings). The replay's `plant.host.link` is `rtb.hosts.FROM_LOG`, and `differences` leaves its program out: the log
was the check. Any other run replays through the firmware again, and `differences` names a different firmware program
(`program_sha16`) or a different log of what crossed the hardware line (`log_sha16`).

**A match** replays as its two sides: each side's rows of the one command log go to its own robot (`robot`), each
side's robot on a wire replays from its own firmware log, in its side's `robot/` (rtb/record), and both are
compared, side by side, with the match's outcome, what decided it and what ended it, and when (`MATCH_KEYS`). A match
ends itself, so no side's driver stops it, but whoever ran it may have (`ended_by`), and its replay is stopped then.
"""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path

from .. import record
from ..core.agents import ReplayAgent
from ..core.case import Case
from ..core.episode import Episode, MatchEnd, drive, platform_name
from ..core.recorder import read_commands
from ..core.runner import RecordedDriver
from ..core.side import credited_tasks
from ..engines import plant_factory
from ..hosts import FROM_LOG
from ..kits.wire import logs_commands

# What a replay must reproduce; wall time, build time and lag are the machine's, not the run's.
SAME_KEYS = ("success", "success_basis", "success_reached", "time_to_success_s", "claim", "speed_weight", "score", "safety",
             "sim_time_s", "refusals", "refused_commands", "commands_sent", "first_motion_t", "answer", "stopped_t")
# What a match's replay must reproduce beside each side's SAME_KEYS
MATCH_KEYS = ("outcome", "decided_by", "decided_t", "ended_by", "ended_t", "sim_time_s", "speed_weight",
              "winner_score", "success", "time_to_success_s", "score")


def recorded(folder: Path) -> dict:
    """The world's own result of the trial in `folder`, as it wrote it."""
    return json.loads((record.world(folder) / record.RESULT).read_text(encoding="utf-8"))


def run_case(folder: Path, expected: dict) -> Case:
    """The case as the trial had it (its `trial.json`), with the limit it ran to. A case with several tasks ran each to
    a limit of its own, which the task's row of the result has; a task the trial never gave keeps the case's."""
    case = record.case_of(folder)
    if "limit_s" not in expected:
        return case
    if not case.tasks:
        return case.model_copy(update={"limit_s": expected["limit_s"]})
    given = {row["task"] - 1: row["limit_s"] for row in expected.get("tasks") or []}
    tasks = [t.model_copy(update={"limit_s": given.get(i, t.limit_s)}) for i, t in enumerate(case.tasks)]
    return case.model_copy(update={"tasks": tasks, "limit_s": expected["limit_s"], "limit_from_reference": None})


def _stopped_t(expected: dict) -> float:
    """When whoever ran the run whose result is `expected` stopped it: a lone solver's or a match's; never, for most."""
    if expected.get("ended_by") == MatchEnd.OWNER:
        return expected["ended_t"]
    return expected.get("stopped_t", math.inf)


def replay(folder: str | Path, control_dt: float = 0.05) -> tuple[dict, list[dict], dict]:
    """Re-run a recorded trial from its commands, in this process: (the replay's result, its 10 Hz trace, the recorded
    result)."""
    folder = Path(folder)
    expected = recorded(folder)
    case = run_case(folder, expected)
    sides = expected["sides"] if case.is_multi_robot else {"robot": expected}
    plant = plant_factory(case)()
    wired = {e for e, want in sides.items() if want.get("plant", {}).get("host", {}).get("link") == "wire"}
    for e in wired:  # its client's packets never passed the world: the program's own log replays it
        plant.add_replay(e, record.robot(folder, e) / sides[e]["plant"]["host"].get("log", "fw.log"))
    try:
        ep = Episode(plant, case, expected["seed"], clock="fast", control_dt=control_dt)
        log = read_commands(record.world(folder) / "commands.jsonl")
        drivers = []
        for e, want in sides.items():
            side = ep.sides[e]
            if e in wired:  # as the run's wire declared
                side.commands_logged = logs_commands(case.kit)
            agent = ReplayAgent(log=[entry for entry in log if entry.robot == e], control_dt=control_dt)
            agent.reset(side.case, ep.world, side.obs)
            drivers.append(RecordedDriver(agent, want, e))
        stopped_t = _stopped_t(expected)
        if expected.get("sim_time_s") == 0:  # never driven (the module's text)
            if stopped_t <= 0:
                ep.stop()
        else:
            drive(ep, *drivers, stop=lambda: ep.t >= stopped_t - 1e-9)
        result = ep.result(*[ReplayAgent.name] * len(sides))
    finally:
        plant.close()
    return result, ep.recorder.trace, expected


def in_world(folder: str | Path) -> bool:
    """Whether the trial's world ran in the world's image: its platform is Linux and not this one."""
    platform = recorded(Path(folder)).get("platform") or ""
    return platform.startswith("Linux") and platform != platform_name()


def replay_in_world(folder: str | Path) -> tuple[dict, list[dict], dict]:
    """`replay` in the world's image, built from this checkout first (Docker's cache makes that quick): the platform a
    trial's world ran on. Its result's `platform` is the image's."""
    from ..trial import trial

    folder = Path(folder).resolve()
    expected = recorded(folder)
    trial.build("world")
    with tempfile.TemporaryDirectory(prefix="rtb-replay-") as out:
        run = subprocess.run(["docker", "run", "--rm", "--network", "none", "-v", f"{folder}:/run:ro",
                              "-v", f"{out}:/out", trial.IMAGES["world"], "replay", "/run", "--here", "--out", "/out"],
                             capture_output=True, text=True)
        if not (Path(out) / "result.json").exists():
            raise RuntimeError(f"the replay in {trial.IMAGES['world']} failed:\n{(run.stdout + run.stderr)[-3000:]}")
        result = json.loads((Path(out) / "result.json").read_text(encoding="utf-8"))
        trace = [json.loads(line) for line in (Path(out) / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    return result, trace, expected


def replay_as_run(folder: str | Path) -> tuple[dict, list[dict], dict]:
    """`replay` where the trial ran: a trial whose world ran in the world's image there, any other here."""
    return replay_in_world(folder) if in_world(folder) else replay(folder)


def _differs(got, want) -> bool:
    """Whether `got` is not what `want` recorded: of a mapping, only the keys the record has are compared."""
    if isinstance(want, dict) and isinstance(got, dict):
        return any(k not in got or _differs(got[k], v) for k, v in want.items())
    if isinstance(want, list) and isinstance(got, list):
        return len(want) != len(got) or any(_differs(g, w) for g, w in zip(got, want))
    return got != want


def differences(result: dict, expected: dict) -> list[str]:
    """What the replay did not reproduce, with first, when they differ, the platforms (a replay on another platform
    need not be exact) and, for a run replayed through its robot's onboard firmware, the firmware's program and its
    log (the Crazyflie's). A match's: the match's own (`MATCH_KEYS`), then each side's, named by its side."""
    out = []
    if "platform" in expected and result.get("platform") != expected["platform"]:
        out.append(f"platform: replay {result.get('platform')!r}, recorded {expected['platform']!r} (a run replays "
                   "exactly only on its own platform)")
    if "sides" not in expected:
        return out + _differences(result, expected)
    result = _as_recorded(result, expected)
    out += [f"{k}: replay {result.get(k)!r}, recorded {expected.get(k)!r}"
            for k in MATCH_KEYS if k in expected and _differs(result.get(k), expected[k])]
    return out + [f"side {e}: {d}" for e, want in expected["sides"].items()
                  for d in _differences(result.get("sides", {}).get(e, {}), want)]


def _as_recorded(result: dict, expected: dict) -> dict:
    """Compare older recordings under their original rule, using the replay's own verdicts."""
    if "speed_weight" in expected or "speed_weight" not in result or "score" not in result:
        return result
    score = result["score"]
    if result["success"]:
        value = score.get("safety_factor", 1.0)  # a cooperative team already paid for contacts
    elif result.get("tasks") and not result["safety"]["disqualified_by"]:
        credited = credited_tasks(result["tasks"], score["parts_done"])
        value = sum(1.0 if t["success"] else t["score"]["value"] for t in credited) / score["of"]
    else:
        return result
    return {**result, "score": {**score, "value": round(value, 4)}}


def _differences(result: dict, expected: dict) -> list[str]:
    """One solver's: its firmware's, then SAME_KEYS."""
    out = []
    result = _as_recorded(result, expected)
    want, got = expected.get("plant", {}).get("host"), result.get("plant", {}).get("host")
    if want and got and got.get("link") != FROM_LOG:
        out += [f"host {k}: replay {got.get(k)!r}, recorded {want[k]!r} (a run replays through its onboard firmware "
                "exactly only with the same program)"
                for k in ("program_sha16",) if k in want and got.get(k) != want[k]]
        for k in ("log_sha16",):
            if k in want and got.get(k) != want[k]:
                out.append(f"host {k}: replay {got.get(k)!r}, recorded {want[k]!r}")
    return out + [f"{k}: replay {result.get(k)!r}, recorded {expected.get(k)!r}"
                  for k in SAME_KEYS if k in expected and _differs(result.get(k), expected[k])]


def first_trace_difference(trace: list[dict], recorded: list[dict]) -> float | None:
    """The time of the first row where the replay's trace and the recorded one differ, or where the shorter one ends;
    None if they are the same."""
    for got, want in zip(trace, recorded):
        if got != want:
            return want["t"]
    if len(trace) != len(recorded):
        shorter = min(trace, recorded, key=len)
        return shorter[-1]["t"] if shorter else 0.0
    return None
