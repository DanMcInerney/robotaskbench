"""A match side graded by the stage it reached, on the fake
plant. tests/fixtures/v11.yaml is v01's race with three stages a side: a quarter of the way down the lanes (2.5 to 3.5 m
on), half of it (5.5 to 6.5 m on), and the finish, its success. The fake plant drives at 0.6 m/s, so a robot enters
the quarter at 2.5 / 0.6 = 4.2 s and the half at 5.5 / 0.6 = 9.2 s.
"""

import json
from pathlib import Path

import pytest

from rtb.core.agents import Agent, DoNothing, Reference
from rtb.core.case import load_case
from rtb.core.referee import PARTIAL_MAX
from rtb.core.runner import run_match
from rtb.fake.plant import KinematicPlant

FIX = Path(__file__).parent / "fixtures"
STAGED = FIX / "v11.yaml"
TICK = 0.05


class HalfWay(Agent):
    """Drives half the way down side b's lane, into the `half` stage, and stops there."""

    name = "half-way"

    def reset(self, case, world, obs):
        self.sent = False

    def act(self, obs, truth=None):
        sent, self.sent = self.sent, True
        return [] if sent else [{"verb": "move_to_point", "x": 6.0, "y": 1.0}]


def _variant(tmp_path: Path, old: str, new: str) -> Path:
    text = STAGED.read_text(encoding="utf-8")
    assert old in text, old
    path = tmp_path / "case.yaml"
    path.write_text(text.replace(old, new), encoding="utf-8")
    return path


def test_each_side_is_graded_by_the_stage_it_reached_and_the_record_names_each_stage_and_when(tmp_path):
    """The winner did every stage and earns speed credit, a side that stopped half way reached two of three and scores
    PARTIAL_MAX times 2/3, its stop named; one that never moved reached none and scores 0. The match's record holds each
    side's stages with the time each was reached, in order."""
    r = run_match(KinematicPlant(), load_case(STAGED), 0, Reference(), HalfWay(), out_dir=tmp_path)
    assert json.loads((tmp_path / "world" / "result.json").read_text())["sides"] == json.loads(json.dumps(r["sides"]))
    a, b = r["sides"]["a"], r["sides"]["b"]
    assert r["outcome"] == "a"
    assert a["score"]["value"] == r["winner_score"] == round(1 - 0.05 * r["decided_t"] / r["limit_s"], 4)
    assert (a["score"]["parts_done"], a["score"]["of"]) == (3, 3)
    assert [s["name"] for s in a["stages"]] == ["quarter", "half", "finish"]
    ta = [s["t"] for s in a["stages"]]
    assert ta[0] == pytest.approx(2.5 / 0.6, abs=2 * TICK) and ta[1] == pytest.approx(5.5 / 0.6, abs=2 * TICK)
    assert ta[2] == a["time_to_success_s"]
    assert [s["t"] is not None for s in b["stages"]] == [True, True, False]
    assert b["score"]["value"] == pytest.approx(PARTIAL_MAX * 2 / 3, abs=1e-4)
    assert (b["score"]["parts_done"], b["score"]["of"]) == (2, 3)
    assert b["score"]["stopped_at"] == {"part": 2, "stage": "finish"}
    idle = run_match(KinematicPlant(), load_case(STAGED), 0, DoNothing(), DoNothing())["sides"]["a"]
    assert [s["t"] for s in idle["stages"]] == [None, None, None]
    assert idle["score"]["value"] == 0.0 and idle["score"]["stopped_at"] == {"part": 0, "stage": "quarter"}


def test_a_stage_reached_before_the_one_before_it_never_counts(tmp_path):
    """With b's stages in the wrong order (the half first, then the quarter), the robot that drives half way passes the
    quarter before the half and never stands in it after: one stage, not two."""
    text = STAGED.read_text(encoding="utf-8")
    quarter = "        - {name: quarter, check: {inside: {entity: b, region: quarter}}}\n"
    half = "        - {name: half, check: {inside: {entity: b, region: half}}}\n"
    case = _variant(tmp_path, quarter + half, half + quarter)
    assert text != case.read_text(encoding="utf-8")
    b = run_match(KinematicPlant(), load_case(case), 0, DoNothing(), HalfWay())["sides"]["b"]
    assert [s["t"] is not None for s in b["stages"]] == [True, False, False]
    assert b["score"]["value"] == pytest.approx(PARTIAL_MAX / 3, abs=1e-4)


@pytest.mark.parametrize("old, new, error", [
    ("        - {name: finish}\n      reference: {kind: route, goal: goal_a}",
     "        - {name: finish, check: {inside: {entity: a, region: finish}}}\n      reference: {kind: route, goal: goal_a}",
     "the last, which is the side's success"),
    ("{name: half, check: {inside: {entity: a, region: half}}}", "{name: half}", "the last, which is the side's success"),
    ("{name: half, check: {inside: {entity: a, region: half}}}", "{name: quarter, check: {inside: {entity: a, region: half}}}",
     "a name of its own"),
    ("{name: half, check: {inside: {entity: a, region: half}}}", "{name: half, check: {inside: {entity: c, region: half}}}",
     "entity c"),
    # on_pad reads where the match's supply pads are, and this match has none
    ("{name: half, check: {inside: {entity: a, region: half}}}", "{name: half, check: {on_pad: {entity: a}}}",
     "match `supply`"),
    ("category: [go]", "category: [go]\nstages: [{name: one, check: {after: 1}}, {name: two}]", "`stages` at the top"),
])
def test_stages_that_cannot_grade_a_side_are_refused_naming_why(tmp_path, old, new, error):
    with pytest.raises(ValueError, match=error):
        load_case(_variant(tmp_path, old, new))
