"""The hunt's pit stop and stages in MuJoCo, two Crazyflies under QEMU in this process.

tests/fixtures/v12.yaml puts the two drones face to face 1.5 m apart, both with the launcher deck and the marker and
their magazines empty, a standing on a supply pad. Each side is flown by a script of the drone's own commands, as a
sealed agent's cflib sends them. What is shown, through the runner and the record a match leaves:
- a drone starts empty: a fire before it is loaded trips the hammer on nothing, and is no shot;
- a drone that has stood on a pad, motors off, for the pad's 3 s is loaded, and its next fire is a BB: here on the
  other drone, standing on the ground in front of it, which wins the match;
- each side is graded by the stage it reached: the winner every stage, in order and each at its time; the other,
  which never stood on a pad, none.
The house's hunter, which flies the whole hunt on the truth, is shown by cv-hunt's gates (`rtb dev gates`), not here: one
hunt is a minute and more of flight.
"""

import pytest

pytest.importorskip("mujoco")

from pathlib import Path  # noqa: E402

from rtb.core.agents import Agent  # noqa: E402
from rtb.core.case import load_case  # noqa: E402
from rtb.core.runner import run_match  # noqa: E402
from rtb.engines import plant_factory  # noqa: E402

CASE = load_case(Path(__file__).parent / "fixtures" / "v12.yaml")
FIRE = {"verb": "set_param", "name": "launcher.fire", "value": 1}
EMPTY_FIRE_S, LOADED_FIRE_S = 1.0, 3.6  # before the pad has served a (3 s), and after


class Script(Agent):
    """The drone's own commands at set times: (t, command), each sent at the first tick at or after its time."""

    speaks = "raw"

    def __init__(self, *rows: tuple[float, dict]):
        self.rows, self.i = sorted(rows, key=lambda r: r[0]), 0

    def reset(self, case, world, obs):
        self.i = 0

    def act(self, obs, truth=None):
        out = []
        while self.i < len(self.rows) and self.rows[self.i][0] <= obs["t"] + 1e-6:
            out.append(self.rows[self.i][1])
            self.i += 1
        return out


def test_a_drone_is_loaded_only_by_a_pad_and_each_side_is_graded_by_the_stage_it_reached():
    plant = plant_factory(CASE)()
    try:
        r = run_match(plant, CASE, 0, Script((EMPTY_FIRE_S, FIRE), (LOADED_FIRE_S, FIRE)), Script((EMPTY_FIRE_S, FIRE)))
    finally:
        plant.close()
    a, b = r["sides"]["a"], r["sides"]["b"]
    # a's fire at 1 s, empty, hit nothing; its fire after the pad's service hit b
    assert (r["outcome"], r["decided_by"]) == ("a", "first_success")
    assert LOADED_FIRE_S < r["decided_t"] < LOADED_FIRE_S + 0.5
    assert [p["with"] for p in a["safety"]["robots"]["pellets_on"]] == ["b"]
    t = {s["name"]: s["t"] for s in a["stages"]}
    assert list(t) == ["at_pad", "loaded", "fired", "hit"]
    assert t["at_pad"] < 0.5 and t["loaded"] == pytest.approx(3.0, abs=0.1)
    assert LOADED_FIRE_S < t["fired"] <= t["hit"] == r["decided_t"]
    assert a["score"]["value"] == r["winner_score"] == round(1 - 0.05 * r["decided_t"] / r["limit_s"], 4)
    assert (a["score"]["parts_done"], a["score"]["of"]) == (4, 4)
    # b never stood on a pad: its fire at 1 s was no shot, and it reached no stage
    assert [s["t"] for s in b["stages"]] == [None, None, None, None]
    assert b["score"]["value"] == 0.0 and b["score"]["stopped_at"] == {"part": 0, "stage": "at_pad"}
    assert "pellets_on" not in (b["safety"].get("robots") or {})


# Where a pad is has one owner, the pads' service (rtb/mujoco/supply.py's `Supply.on_pad`: the pad's square), which the
# `at_pad` stage reads (`on_pad`). v12's pad is a 0.6 m square, 0.3 m each way from its centre: a drone 0.27 m along
# both axes from the centre stands over its corner, 0.38 m from the centre; one 0.31 m along x stands just off its
# side, 0.31 m from the centre. (The stage once took "within 0.25 m of the pad", the drone's 0.0685 m radius added: the
# first was served and never at the pad, the second at the pad and never served.)
CORNER = (round(-0.75 + 0.27, 2), 0.27)
OFF_SIDE = (round(-0.75 - 0.31, 2), 0.0)


def test_a_drone_over_a_pads_corner_is_served_and_at_the_pad_and_one_just_off_its_side_is_neither(tmp_path):
    text = (Path(__file__).parent / "fixtures" / "v12.yaml").read_text(encoding="utf-8")
    for old, new in (("offset: [-0.75, 0.0], yaw: 0.0", f"offset: [{CORNER[0]}, {CORNER[1]}], yaw: 0.0"),
                     ("offset: [0.75, 0.0], yaw: 3.14", f"offset: [{OFF_SIDE[0]}, {OFF_SIDE[1]}], yaw: 3.14"),
                     ("limit_s: 6", "limit_s: 3.5")):
        assert old in text, old
        text = text.replace(old, new)
    path = tmp_path / "case.yaml"
    path.write_text(text, encoding="utf-8")
    case = load_case(path)
    plant = plant_factory(case)()
    try:
        r = run_match(plant, case, 0, Script(), Script())
    finally:
        plant.close()
    a, b = ({s["name"]: s["t"] for s in r["sides"][side]["stages"]} for side in ("a", "b"))
    assert a["at_pad"] < 0.5 and a["loaded"] == pytest.approx(3.0, abs=0.1)  # at the pad, and served after its 3 s
    assert (b["at_pad"], b["loaded"]) == (None, None)  # neither
    assert r["sides"]["a"]["score"]["parts_done"] == 2 and r["sides"]["b"]["score"]["parts_done"] == 0


class _Truth:
    """The referee's truth as the hunter reads it: where each body is, and the hunter's own facts."""

    def __init__(self, **pos):
        import numpy as np

        self.pos = {name: np.asarray(p, float) for name, p in pos.items()}
        self.facts: dict = {}

    def robot(self, entity, key, default=None):
        return self.facts.get(key, default)


def test_the_hunter_stocks_at_the_nearer_pad_then_shoots_a_target_in_the_air_from_a_hover_and_again_after_refire():
    """The house's hunter (rtb/core/references/pellet_hunt.py) through each stage its text names, on a truth set step by
    step: to the nearer pad at its cruise height, the landing once there, and with rounds the shooting point met halfway
    (an air target: at its height, facing it), the hover's aim once it faces the target, the shot once lined up, nothing
    for REFIRE_S, then the same aim and a second shot; an empty magazine after it sends it back to the nearer pad."""
    from types import SimpleNamespace

    import numpy as np

    from rtb.core.references.pellet_hunt import AIR_FIRE_M, FIRE as SHOT, REFIRE_S, PelletHuntReference

    hunter = PelletHuntReference("a")
    hunter.reset(SimpleNamespace(reference={"kind": "pellet_hunt", "pads": ["near", "far"], "target": "b", "z": 0.6}),
                 None, {})
    truth = _Truth(a=(0.0, 0.0, 0.6), b=(4.0, 0.0, 0.6), near=(1.0, 0.0, 0.0), far=(-3.0, 0.0, 0.0))
    said = []

    def act(t: float, arrived: bool = False, **facts) -> None:
        truth.facts.update(facts)
        said.append((t, hunter.act({"t": t, "arrived": arrived}, truth)))

    act(0.0)  # to the nearer pad
    act(0.5, arrived=True)  # there: land
    truth.pos["a"] = np.array([1.0, 0.0, 0.02])
    act(1.0, motors_stopped=True)  # landed, not yet served
    act(4.0, rounds=2)  # served: to the shooting point, its half of the gap about the midpoint
    truth.pos["a"] = np.array([2.5 - AIR_FIRE_M / 2, 0.0, 0.6])
    act(8.0, arrived=True)  # there, facing the target: the turn
    act(8.1)  # square already: the hover's aim
    act(8.2)  # lined up: the shot
    act(8.2 + REFIRE_S / 2)  # waiting
    act(8.3 + REFIRE_S)  # the same aim again
    act(8.4 + REFIRE_S)  # and the second shot
    act(8.5 + 2 * REFIRE_S, rounds=0)  # spent: a pad again
    act(9.0)
    pad = [{"verb": "move_to_point", "x": 1.0, "y": 0.0, "z": 0.6}]
    assert said == [
        (0.0, pad), (0.5, [{"verb": "land"}]), (1.0, []),
        (4.0, [{"verb": "move_to_point", "x": 2.5 - AIR_FIRE_M / 2, "y": 0.0, "z": 0.6, "yaw": 0.0}]),
        (8.0, []), (8.1, []), (8.2, [SHOT]), (8.2 + REFIRE_S / 2, []), (8.3 + REFIRE_S, []), (8.4 + REFIRE_S, [SHOT]),
        (8.5 + 2 * REFIRE_S, []), (9.0, pad),
    ], said
