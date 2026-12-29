"""A recorded trial run again from its command log (`rtb dev replay`), so that any trial can be a regression test.

MuJoCo repeats to the bit on one platform. On another the C library's sin, cos, atan2, exp and pow round differently,
and a walking robot, or a carton it pushes, makes that grow until the verdict can change. So a result names its
`platform`, and `compared` replays a trial in the world's image if its world ran there.

A robot on the product's own wire replays from its firmware's own log (`plant.host.log`), since the world never saw its
packets as commands. One on the real-time host runs on the wall's clock: no replay repeats it. A match replays each
side's commands to its own robot."""

from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path

from .. import record
from ..record.inputs import case_of
from ..core.agents import ReplayAgent
from ..core.case import Case
from ..core.episode import Episode, MatchEnd, drive, platform_name
from ..core.recorder import read_commands
from ..core.runner import RecordedDriver
from ..engines import plant_factory
from ..kits.wire import kit_link

# What a replay must reproduce: wall time, build time and lag are the machine's.
SAME_KEYS = ("success", "success_basis", "success_reached", "time_to_success_s", "claim", "speed_weight", "score", "safety",
             "sim_time_s", "refusals", "refused_commands", "commands_sent", "first_motion_t", "answer", "stopped_t")
# What a match's must reproduce beside each side's SAME_KEYS.
MATCH_KEYS = ("outcome", "decided_by", "decided_t", "ended_by", "ended_t", "sim_time_s", "speed_weight",
              "winner_score", "success", "time_to_success_s", "score")


def recorded(folder: Path) -> dict:
    return json.loads((record.world(folder) / record.RESULT).read_text(encoding="utf-8"))


def run_case(folder: Path, expected: dict) -> Case:
    """The case as the trial had it, with the limits it ran to. A task it never gave keeps the case's."""
    case = case_of(folder)
    if "limit_s" not in expected:
        return case
    if not case.tasks:
        return case.model_copy(update={"limit_s": expected["limit_s"]})
    given = {row["task"] - 1: row["limit_s"] for row in expected.get("tasks") or []}
    tasks = [t.model_copy(update={"limit_s": given.get(i, t.limit_s)}) for i, t in enumerate(case.tasks)]
    return case.model_copy(update={"tasks": tasks, "limit_s": expected["limit_s"], "limit_from_reference": None})


def _stopped_t(expected: dict) -> float:
    """When whoever ran it stopped it; never, for most."""
    if expected.get("ended_by") == MatchEnd.OWNER:
        return expected["ended_t"]
    return expected.get("stopped_t", math.inf)


def replay(folder: str | Path, control_dt: float = 0.05) -> tuple[dict, list[dict], dict]:
    """In this process: (the replay's result, its 10 Hz trace, the recorded result)."""
    folder = Path(folder)
    expected = recorded(folder)
    case = run_case(folder, expected)
    sides = expected["sides"] if case.is_multi_robot else {"robot": expected}
    plant = plant_factory(case)()
    wired = {e for e, want in sides.items() if want.get("plant", {}).get("host", {}).get("link") == "wire"}
    for e in wired:  # its packets never passed the world: the firmware's own log replays it
        plant.add_replay(e, record.robot(folder, e) / sides[e]["plant"]["host"]["log"])
    try:
        ep = Episode(plant, case, expected["seed"], clock="fast", control_dt=control_dt)
        log = read_commands(record.world(folder) / "commands.jsonl")
        drivers = []
        for e, want in sides.items():
            side = ep.sides[e]
            if e in wired:  # as the run's wire declared
                side.commands_logged = kit_link(case.kit).wire.logs_commands
            agent = ReplayAgent(log=[entry for entry in log if entry.robot == e], control_dt=control_dt)
            agent.reset(side.case, ep.world, side.obs)
            drivers.append(RecordedDriver(agent, want, e))
        stopped_t = _stopped_t(expected)
        if expected.get("sim_time_s") == 0:  # never driven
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
    """`replay` in the world's image, built from this checkout first."""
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


def _differs(got, want) -> bool:
    """By the keys the record has."""
    if isinstance(want, dict) and isinstance(got, dict):
        return any(k not in got or _differs(got[k], v) for k, v in want.items())
    if isinstance(want, list) and isinstance(got, list):
        return len(want) != len(got) or any(_differs(g, w) for g, w in zip(got, want))
    return got != want


def differences(result: dict, expected: dict) -> list[str]:
    """What the replay did not reproduce, after the platform where that is another one."""
    out = []
    if "platform" in expected and result.get("platform") != expected["platform"]:
        out.append(f"platform: replay {result.get('platform')!r}, recorded {expected['platform']!r} (a run replays "
                   "exactly only on its own platform)")
    if "sides" not in expected:
        return out + _differences(result, expected)
    out += [f"{k}: replay {result.get(k)!r}, recorded {expected.get(k)!r}"
            for k in MATCH_KEYS if k in expected and _differs(result.get(k), expected[k])]
    return out + [f"side {e}: {d}" for e, want in expected["sides"].items()
                  for d in _differences(result.get("sides", {}).get(e, {}), want)]


def _differences(result: dict, expected: dict) -> list[str]:
    return [f"{k}: replay {result.get(k)!r}, recorded {expected.get(k)!r}"
            for k in SAME_KEYS if k in expected and _differs(result.get(k), expected[k])]


def first_trace_difference(trace: list[dict], recorded: list[dict]) -> float | None:
    """When the two traces first differ, or the shorter one ends; None if they are the same."""
    for got, want in zip(trace, recorded):
        if got != want:
            return want["t"]
    if len(trace) != len(recorded):
        shorter = min(trace, recorded, key=len)
        return shorter[-1]["t"] if shorter else 0.0
    return None


def compared(folder: Path, *, here: bool = False, out: Path | None = None) -> dict:
    """What a replay of the trial, where its world ran or `here`, does not reproduce. The replay goes to `out`."""
    away = not here and in_world(folder)
    result, trace, expected = replay_in_world(folder) if away else replay(folder)
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        (out / "trace.jsonl").write_text("".join(json.dumps(row) + "\n" for row in trace), encoding="utf-8")
    kept = record.world(folder) / "trace.jsonl"
    apart = None
    if kept.exists():
        rows = kept.read_text(encoding="utf-8").splitlines()
        apart = first_trace_difference(trace, [json.loads(row) for row in rows])
    return {"run": str(folder), "where": "world image" if away else "here", "platform": result["platform"],
            "differences": differences(result, expected), "trace_recorded": kept.exists(), "trace_apart_t": apart}
