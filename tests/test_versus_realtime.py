"""Two robots of one kit against each other in one world on the real-time host, unsealed (cases/versus). A sealed match is
tests/test_versus_seal_realtime.py's, and a match's containers and its room are tests/test_stack.py's and
tests/test_realtime_asks.py's."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from rtb.core.agents import DoNothing, Reference
from rtb.core.case import SIDES, load_case
from rtb.core.runner import run_match
from rtb.core.voids import match_void
from rtb.core.world import REPO
from rtb.hosts.realtime import kit as kits
from rtb.kits.wire import realtime
from rtb.mujoco.plant import MujocoPlant

RACE, HUNT = (REPO / "cases" / "versus" / f"{name}.yaml" for name in ("sv-race", "hv-knife"))


class Host:
    """A robot's host, up and in the gap, powered on at `t0`: when each step waits for, and what it was told."""

    def __init__(self, name: str, t0: int, said: list):
        self.name, self.t0, self.said, self.controls = name, t0, said, []

    def close_gap(self) -> None:
        pass

    def advance(self, t_ns: int) -> None:
        self.said.append((self.name, "waits", self.t0 + t_ns))

    def note_control(self, t_ns: int, took_ns: int) -> None:
        self.controls.append((self.t0 + t_ns, took_ns))


class Kit(kits.RealtimeKit):
    step_ns = 2_000_000

    def __init__(self, host: Host):
        self.host, self.relay = host, kits.Relay("")

    def build(self, *args) -> None:
        pass

    def step_body(self, moment) -> None:
        self.host.said.append((self.host.name, "moves", self.host.t0 + moment.t_ns))


def test_both_robots_wait_for_each_steps_one_moment_before_either_moves(monkeypatch) -> None:
    """Their hosts were powered on 3 ms apart, each with a clock of its own."""
    clock = iter(range(10**9, 10**12, 7_000))
    monkeypatch.setattr(kits, "time", SimpleNamespace(monotonic_ns=lambda: next(clock), perf_counter_ns=lambda: next(clock)))
    said: list = []
    a, b = Kit(Host("a", 5_000_000, said)), Kit(Host("b", 8_000_000, said))
    late = float(np.add.accumulate(np.full(200_000, 0.002))[-1])  # 400 s by MuJoCo's clock, which is 1 ns over
    for step, t in ((0, 0.0), (1, 0.002), (2, 0.004), (200_000, late)):
        said.clear()
        kits.RealtimeKit.control_together([a, b], t)
        assert [(who, what) for who, what, _ in said] == [("a", "waits"), ("b", "waits"), ("a", "moves"), ("b", "moves")]
        (zero,) = {kit.host.t0 + kit.anchor_ns for kit in (a, b)}  # the episode's 0 on the wall, by each kit
        assert {at for _, _, at in said} == {zero + step * 2_000_000}, said
    assert [at for at, _ in a.host.controls] == [at for at, _ in b.host.controls]
    assert all(took > 0 for kit in (a, b) for _, took in kit.host.controls)


def test_a_void_on_either_side_voids_the_match_and_names_every_side_it_was_on() -> None:
    late = {"failure": "world_late", "why": "the world was 80 ms late"}
    clean, void = ({"plant": {"gate": {"void": v}}} for v in (None, late))
    assert match_void({"a": clean, "b": clean}) == {}
    assert match_void({"a": clean, "b": void}) == {"void": {**late, "why": "side b: the world was 80 ms late", "sides": ["b"]}}
    both = match_void({"a": {"void": {"failure": "x", "why": "y"}}, "b": void})["void"]
    assert both["failure"] == "x" and both["sides"] == ["a", "b"]


def test_each_side_of_a_match_sees_through_its_own_robots_camera() -> None:
    def cameras(case) -> dict:
        plant = MujocoPlant(render=False)
        try:
            plant.build(case, 0)
            return {side: np.array(eye.pose()[:3]) for side, eye in plant.eyes.items()}
        finally:
            plant.close()

    race = load_case(RACE)
    both = cameras(race)
    assert set(both) == set(SIDES) and abs(np.linalg.norm(both["a"] - both["b"]) - 0.6) < 0.01, "as far apart as they stand"
    robots = [r.model_copy(update={"options": {"camera": False}}) if r.entity == "b" else r for r in race.robots]
    assert set(cameras(race.model_copy(update={"robots": robots}))) == {"a"}


# --------------------------------------------------------------- on a stack that the world lane boots for a match (`match`)


def shortened(path, folder, *changes):
    """The case at `path` with each text in `changes` replaced."""
    text = path.read_text(encoding="utf-8")
    for old, new in changes:
        assert old in text, old
        text = text.replace(old, new)
    (folder / path.name).write_text(text, encoding="utf-8")
    return load_case(folder / path.name)


def won_by_a(case, out) -> tuple[dict, list[dict]]:
    """The match of the reference on side a against a robot that does nothing: its result and its trace."""
    plant = MujocoPlant()
    try:
        result = run_match(plant, case, 0, Reference(), DoNothing(), out_dir=out)
    finally:
        plant.close()
    assert "void" not in result, result.get("void")
    assert (result["outcome"], result["ended_by"]) == ("a", "decision"), (result["outcome"], result["ended_by"], result["decided_t"])
    return result, [json.loads(line) for line in (out / "world" / "trace.jsonl").read_text().splitlines()]


@pytest.mark.manual
@pytest.mark.parametrize("match", ["lekiwi"])
def test_two_robots_race_within_the_real_time_hosts_limits(match, tmp_path) -> None:
    """Out of the bakery's door, 1 s held there."""
    held = [(f"{{held_for: {{seconds: 2, check: {{inside: {{entity: {side}, region: cafe_door, with_offset: true}}}}}}}}",
             f"{{held_for: {{seconds: 1, check: {{not: {{inside: {{entity: {side}, region: bakery_door}}}}}}}}}}") for side in SIDES]
    case = shortened(RACE, tmp_path, *held, ("goal: cafe_door", "goal: s_bakery"), ("limit_s: 200", "limit_s: 16"))
    result, trace = won_by_a(case, tmp_path / "run")
    assert np.allclose(trace[0]["pos"]["b"][:2], trace[-1]["pos"]["b"][:2], atol=0.05), "the robot that did nothing moved"
    started = set()
    for side in SIDES:
        plant = result["sides"][side]["plant"]
        assert plant["gate"]["void"] is None and plant["gate"]["scored"] == [], plant["gate"]
        assert 0.0 < plant["control_ms"] < realtime(match).limits.lag_ms, plant
        saved = json.loads((tmp_path / "run" / side / "robot" / "realtime.json").read_text())
        assert saved["control"]
        started.add(saved["t0_wall_ns"])
    assert len(started) == 2, "each side's record is its own robot's"


@pytest.mark.manual
@pytest.mark.parametrize("match", ["lekiwi"])
def test_the_hunt_picks_the_kitchen_knife_and_pops_a_still_robots_balloon_with_it(match, tmp_path) -> None:
    """From the kitchen's doorway, with b in the corridor and its balloon towards the kitchen."""
    case = shortened(HUNT, tmp_path, ("entity: a, spawn: bathroom, yaw: 1.5708,", "entity: a, spawn: kitchen_w, yaw: 0,"),
                     ("entity: b, spawn: living, offset: [0.8, 0.1], yaw: 1.5708,", "entity: b, spawn: corr_study, yaw: 3.1416,"),
                     ("\nlimit_s: ", "\nlimit_s: 45  # not "))
    result, trace = won_by_a(case, tmp_path / "run")
    assert trace[-1]["pos"]["kitchen_knife"][2] > trace[0]["pos"]["kitchen_knife"][2] + 0.1, "the knife is on its stand"
    safety = result["sides"]["a"]["safety"]
    assert safety["disqualified_by"] is None and safety["contacts"] == [], safety
