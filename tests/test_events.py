"""The result's `events` (rtb/core/events.py): what the world did and when, from the truth alone. Each time is the one
the test planted. (A loose object's release is tests/test_contracts.py's, in MuJoCo.)"""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from rtb.core.agents import Reference
from rtb.core.case import load_case
from rtb.core.checks import State
from rtb.core.checks.trackers import FollowTracker
from rtb.core.events import CHORD_M, VIEW_M
from rtb.core.referee import Referee
from rtb.core.runner import run_episode
from rtb.core.world import WorldMap
from rtb.fake.plant import KinematicPlant

FIX = Path(__file__).parent / "fixtures"
TICK = 0.05
FOLLOWS = {"follows": {"a": "robot", "b": "resident", "band": [0.3, 2.5], "share": 0.8, "min_s": 3, "lost_s": 8}}
# a camera at the origin, 0.3 m up, looking along +x: the pose's rotation has the columns right, up and backward
CAMERA = {"front": {"pose": [0.0, 0.0, 0.3, 0, 0, -1, -1, 0, 0, 0, 1, 0], "fovy": 60.0, "aspect": 4 / 3}}


@pytest.fixture
def world():
    return WorldMap.load(FIX / "flat.yaml")


@pytest.fixture
def case():
    return load_case(FIX / "f01.yaml")


def run(case, world, success, resident, robot=lambda t: (0.0, 0.0), end_s=20.0, clear=lambda t: True,
        off=False) -> dict:
    """The referee's result after truths every TICK: the resident at `resident(t)`, the robot at `robot(t)`, its camera
    at the origin with its line to the resident clear while `clear(t)`; `off`, with no events kept."""
    ref = Referee(case.model_copy(update={"success": success}), world)
    if off:
        ref.events = SimpleNamespace(rows=[], update=lambda s: None)
    for i in range(int(round(end_s / TICK)) + 1):
        t = round(i * TICK, 9)
        pos = {"robot": np.array([*robot(t), 0.0]), "resident": np.array([*resident(t), 0.0])}
        sight = {"resident": {"span": (0.0, 1.7), "clear": {"front": [clear(t)] * 3}}}
        ref.update(State(t=t, pos=pos, radius={"robot": 0.2, "resident": 0.25},
                         extra={"cameras": CAMERA, "sight": sight}))
    return ref.result()


def events(result: dict, *kinds: str) -> list[tuple[str, float]]:
    return [(e["event"], e["t"]) for e in result.get("events", []) if not kinds or e["event"] in kinds]


def test_the_one_followed_sets_off_turns_and_stops_at_the_times_they_did(case, world):
    """They stand until 4 s, walk east at 0.5 m/s, turn north at 8 s and stop at 12 s. A turn is read over stretches of
    CHORD_M, so it is up to one stretch's walking late, never early."""
    def resident(t):
        if t <= 4.0:
            return (1.5, 0.0)
        return (1.5 + 0.5 * (min(t, 8.0) - 4.0), 0.5 * max(0.0, min(t, 12.0) - 8.0))

    got = run(case, world, FOLLOWS, resident)
    moves = [e for e in got["events"] if e["event"] in ("set_off", "turned", "stopped")]
    assert [e["event"] for e in moves] == ["set_off", "turned", "stopped"]
    assert moves[0]["t"] == pytest.approx(4.0, abs=TICK) and moves[2]["t"] == pytest.approx(12.0, abs=TICK)
    assert 8.0 - TICK <= moves[1]["t"] <= 8.0 + CHORD_M / 0.5 + TICK
    assert [moves[1][k] for k in ("by_deg", "heading_deg")] == pytest.approx([90.0, 90.0], abs=20.0)
    assert all(e["entity"] == "resident" for e in got["events"])


def test_a_wobble_is_no_turn_and_a_task_that_names_no_mover_has_no_events(case, world):
    """A centimetre to either side from tick to tick swings their heading by 40 degrees, and their way has not
    turned."""
    wobble = lambda t: (1.5 + 0.5 * t, 0.01 * math.sin(40.0 * t))  # noqa: E731
    assert "turned" not in [k for k, _ in events(run(case, world, FOLLOWS, wobble, end_s=10.0))]
    assert "events" not in run(case, world, case.success, lambda t: (1.5 + 0.5 * t, 0.0), end_s=5.0)


def test_whoever_is_followed_leaves_view_when_last_seen_once_unseen_for_half_a_second(case, world):
    """The line to them is blocked from 5 s to 5.2 s, a blink and no event, and from 8 s to 11 s."""
    clear = lambda t: not (5.0 <= t < 5.2 or 8.0 <= t < 11.0)  # noqa: E731
    got = events(run(case, world, FOLLOWS, lambda t: (2.0, 0.0), clear=clear), "seen", "left_view")
    assert [k for k, _ in got] == ["seen", "left_view", "seen"]
    assert [t for _, t in got] == pytest.approx([0.0, 8.0 - TICK, 11.0], abs=1e-6)


def test_one_followed_from_afar_is_in_view_as_far_as_the_check_itself_looks(case, world):
    """A follow up to 24 m off looks that far, so they leave view where the check loses them. A band nearer than VIEW_M
    does not bring that in."""
    far = {"follows": {**FOLLOWS["follows"], "band": [3.0, 24.0], "seen_s": 3.0}}
    got = events(run(case, world, far, lambda t: (2.0 + 2.0 * t, 0.0)), "seen", "left_view")
    assert [k for k, _ in got] == ["seen", "left_view"]
    assert got[1][1] == pytest.approx((24.0 + FollowTracker.LENS_M - 2.0) / 2.0, abs=2 * TICK)
    near = {"follows": {**FOLLOWS["follows"], "seen_s": 3.0}}
    got = events(run(case, world, near, lambda t: (2.0 + 2.0 * t, 0.0)), "seen", "left_view")
    assert got[1] == ("left_view", pytest.approx((VIEW_M - 2.0) / 2.0, abs=2 * TICK))


def test_the_band_is_entered_and_left_at_the_ticks_the_gap_says(case, world):
    """A gap of 2.5 m is 2.95 m between centres: walking in at 0.5 m/s from 4 m they pass it at 2.1 s, and going away
    from 10 s, at 11.9 s."""
    def resident(t):
        return (4.0 - 0.5 * min(t, 4.0) + 0.5 * max(0.0, t - 10.0), 0.0)

    got = events(run(case, world, FOLLOWS, resident), "in_band", "left_band")
    assert [k for k, _ in got] == ["in_band", "left_band"]
    assert got[0][1] == pytest.approx(2.1, abs=TICK) and got[1][1] == pytest.approx(11.9, abs=TICK)


def test_the_events_move_no_verdict_and_no_score(case, world):
    def played(**how):
        return run(case, world, FOLLOWS, lambda t: (1.5 + 0.5 * max(0.0, t - 4.0), 0.0),
                   lambda t: (0.5 * max(0.0, t - 4.5), 0.0), **how)

    kept = played()
    assert kept["success"] and kept.pop("events") and kept == played(off=True)


def test_a_case_of_several_tasks_keeps_each_tasks_events_in_its_own_row(tmp_path):
    """On the episode's one clock, the second's all after it was given: the resident sets off at 0, 6 and 20 s."""
    data = yaml.safe_load((FIX / "f02.yaml").read_text(encoding="utf-8"))
    data["movers"][0]["schedule"].append([20, "living"])
    for task in data["tasks"]:
        task["success"] = {"all": [task["success"], {"never": {"contact": {"a": "robot", "b": "resident"}}}]}
    path = tmp_path / "f02.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    first, second = run_episode(KinematicPlant(), load_case(path), 0, Reference())["tasks"]
    assert first["success"] and second["success"] and first["events"][0]["event"] == "set_off"
    assert max(e["t"] for e in first["events"]) <= second["given_t"] <= min(e["t"] for e in second["events"])
    assert {e["entity"] for e in first["events"] + second["events"]} == {"resident"}
