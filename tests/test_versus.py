"""Versus on the fake plant: two solvers, `a` and `b`, against each other in one world.

tests/fixtures/v01.yaml is a race of two points down two lanes 2 m apart, 12 m to a finish region they must hold 1 s,
at the fake plant's 0.6 m/s: the reference enters the finish 11 m on, at 11 / 0.6 = 18.3 s, and holds it at 19.3 s.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from rtb.core.agents import Agent, DoNothing, ReplayAgent, Reference
from rtb.core.case import load_case
from rtb.core.episode import Driver, Episode, drive
from rtb.core.runner import gate_match, run_episode, run_gates, run_match
from rtb.core.safety import PENALTY
from rtb.core.usage import Usage
from rtb.fake.plant import KinematicPlant
from rtb.testing.cheaters import InstantDone

FIX = Path(__file__).parent / "fixtures"
RACE = FIX / "v01.yaml"
FINISH_S = 11 / 0.6 + 1.0  # into the finish, then held there 1 s
TICK = 0.05  # the episode's control step: a time the referee reads is a tick's


def _variant(tmp_path: Path, old: str, new: str, world: tuple[str, str] | None = None, base: Path = RACE) -> Path:
    """`base`, v01 unless given, with `old` replaced by `new`, and with `world` = (old, new) its world's text so changed
    too."""
    text = base.read_text(encoding="utf-8")
    assert old in text, old
    text = text.replace(old, new)
    if world is not None:
        lanes = (FIX / "lanes.yaml").read_text(encoding="utf-8")
        assert world[0] in lanes, world[0]
        (tmp_path / "lanes.yaml").write_text(lanes.replace(*world), encoding="utf-8")
        text = text.replace("world: tests/fixtures/lanes.yaml", f"world: {tmp_path / 'lanes.yaml'}")
    path = tmp_path / "case.yaml"
    path.write_text(text, encoding="utf-8")
    return path


class Looks(Agent):
    """Does nothing, and keeps what its robot observed: at its reset and at each tick."""

    name = "looks"

    def reset(self, case, world, obs):
        self.seen = [tuple(float(v) for v in obs["pose"][:2])]

    def act(self, obs, truth=None):
        self.seen.append(tuple(float(v) for v in obs["pose"][:2]))
        return []


class Barges(Agent):
    """Drives across into side b's lane, through b's robot standing at its start, then down its own lane to the
    finish."""

    name = "barges"

    def reset(self, case, world, obs):
        self.legs = [(0.0, 0.8), (12.0, -1.0)]
        self.sent = None

    def act(self, obs, truth=None):
        if self.sent is not None and obs["arrived"] and len(self.legs) > 1:
            self.legs.pop(0)
            self.sent = None
        if self.sent is None:
            self.sent = self.legs[0]
            return [{"verb": "move_to_point", "x": self.sent[0], "y": self.sent[1]}]
        return []


class Go(Agent):
    """Drives to (x, y) from `delay` on, in one command; with `closes`, it is judged by its close, made at `close_at`
    (never, for None)."""

    name = "go"

    def __init__(self, x: float, y: float, delay: float = 0.0, closes: bool = False, close_at: float | None = None):
        self.x, self.y, self.delay, self.closes, self.close_at = x, y, delay, closes, close_at

    def reset(self, case, world, obs):
        self.sent, self.done = False, False

    def act(self, obs, truth=None):
        if self.close_at is not None and obs["t"] >= self.close_at - 1e-9:
            self.done = True
        if self.sent or obs["t"] < self.delay - 1e-9:
            return []
        self.sent = True
        return [{"verb": "move_to_point", "x": self.x, "y": self.y}]


PERSON_IN_A = ("say:", "movers:\n  - {name: walker, kind: person, start: mid_a, yield_m: 0}\nsay:")
MID_A = ("  ahead_b: [3, 1]\n", "  ahead_b: [3, 1]\n  mid_a: [6, -1]\n")
WIDE = ("finish: {min: [11, -2], max: [13, 2]}", "finish: {min: [11, -2], max: [14, 2]}")


def _sides(r: dict, *keys: str) -> dict:
    return {e: {k: side[k] for k in keys} for e, side in r["sides"].items()}


class HalfWay(Agent):
    """Drives half the way down side b's lane, and stops there."""

    name = "half-way"

    def reset(self, case, world, obs):
        self.sent = False

    def act(self, obs, truth=None):
        sent, self.sent = self.sent, True
        return [] if sent else [{"verb": "move_to_point", "x": 6.0, "y": 1.0}]


def test_a_case_may_list_two_solvers_with_a_match_and_a_lone_solver_is_still_robot():
    race = load_case(RACE)
    assert race.match.kind == "race" and race.match.decides == "first_success" and race.kit == "point"
    views = race.sides()
    assert [v.side for v in views] == ["a", "b"] and [v.robot.entity for v in views] == ["a", "b"]
    assert views[0].success == {"held_for": {"seconds": 1.0, "check": {"inside": {"entity": "a", "region": "finish"}}}}
    assert views[1].reference == {"kind": "route", "goal": "goal_b"}
    assert race.success == {"any": [v.success for v in views]}  # the match is decided once either side's holds
    with pytest.raises(ValueError, match="match of two solvers"):
        race.robot  # noqa: B018 (a match has no one robot)
    lone = load_case(FIX / "f01.yaml")
    assert lone.sides() == [lone] and lone.robot.entity == "robot" and lone.match is None


@pytest.mark.parametrize("old, new, match", [
    ("match:\n  kind: race", "matched:\n  kind: race", "Extra inputs"),
    ("""match:
  kind: race
  decides: first_success
  sides:
    a:
      success: {held_for: {seconds: 1.0, check: {inside: {entity: a, region: finish}}}}
      reference: {kind: route, goal: goal_a}
    b:
      success: {held_for: {seconds: 1.0, check: {inside: {entity: b, region: finish}}}}
      reference: {kind: route, goal: goal_b}
""", "success: {held_for: {seconds: 1.0, check: {inside: {entity: a, region: finish}}}}\n",
     "exactly one with role solver, got 2"),
    ("entity: b, spawn", "entity: c, spawn", "entities `a` and `b`"),
    ("  - {name: point, entity: b, spawn: start_b, role: solver}\n", "", "entities `a` and `b`"),
    ("entity: b, spawn: start_b", "entity: b, spawn: start_b, options: {}", None),  # options alone change nothing
    ("{name: point, entity: b", "{name: lekiwi, entity: b", "two of one kit"),
    ("kind: race", "kind: chase", "race"),
    ("limit_s: 40", "limit_s: 40\nlimit_from_reference: {times: 2, floor_s: 5, round_s: 1}", "runs to its `limit_s`"),
    ("seeds:", "tasks:\n  - {say: Go., category: go, success: {inside: {entity: a, region: finish}}, limit_s: 40}\n"
               "seeds:", "`tasks` is not built for a match"),
    ("decides: first_success", "decides: most_laps", "first_success"),
    ("    b:\n      success: {held_for: {seconds: 1.0, check: {inside: {entity: b, region: finish}}}}\n"
     "      reference: {kind: route, goal: goal_b}\n", "", "give sides"),
    ("say:", "success: {inside: {entity: a, region: finish}}\nsay:", "no `success` of its own"),
    ("say:", "reference: {kind: route, goal: goal_a}\nsay:", "no `reference` of its own"),
    ("say:", "side: a\nsay:", "gives no `side`"),
    ("{kind: route, goal: goal_b}", "{kind: dock}", "drives a lone solver only"),
    ("{entity: b, region: finish}", "{entity: c, region: finish}", "entity c"),
    ("{kind: route, goal: goal_b}", "{kind: route, goal: goal_c}", "goal spot goal_c"),
])
def test_a_match_names_two_solvers_a_and_b_of_one_kit_and_each_side_its_own_goal(tmp_path, old, new, match):
    path = _variant(tmp_path, old, new)
    if match is None:
        assert load_case(path).match is not None
        return
    with pytest.raises(ValueError, match=match):
        load_case(path)


def test_each_side_has_its_own_observation_command_log_close_usage_referee_and_safety_record(tmp_path):
    """Side a looks and closes at once, idle; side b runs its reference and wins. Each saw its own robot, each closed
    or not for itself, and each has its own rows of the one command log, its own cost and its own verdict."""
    race = load_case(RACE)
    plant = KinematicPlant()
    ep = Episode(plant, race, 0, usage=Usage.scripted())
    looks, closes, ref = Looks(), InstantDone(), Reference()
    a, b = race.sides()
    looks.reset(a, ep.world, ep.sides["a"].obs)
    ref.reset(b, ep.world, ep.sides["b"].obs)
    ep.sides["b"].usage = Usage.reported({"tokens_in": 7, "usd": 0.01})  # what b's driver says it spent

    class Side(Driver):
        def __init__(self, entity, *agents):
            self.entity, self.agents = entity, agents
            self.closes = any(x.closes for x in agents)

        def act(self, ep):
            return [c for x in self.agents for c in x.act(self.side(ep).obs, ep.truth())]

        def done(self, ep):
            return any(x.done for x in self.agents)

    with pytest.raises(ValueError, match="one driver per side"):
        drive(ep, Side("a", looks))
    drive(ep, Side("a", looks, closes), Side("b", ref))
    record = ep.result("looks", "reference")
    ep.save(record, tmp_path)

    assert set(looks.seen) == {(0.0, -1.0)}  # its own robot, standing at a's start, whatever b did
    sa, sb = record["sides"]["a"], record["sides"]["b"]
    assert (sa["agent"], sb["agent"], sa["robot"], sb["robot"]) == ("looks", "reference", "point", "point")
    assert sa["claim"]["t"] == 0.0 and not sa["claim"]["verified"] and sa["success_basis"] == "claim"
    assert sb["claim"] is None and sb["success_basis"] == "decision" and sb["success"]  # judged at the decision
    assert sa["cost"] == Usage.scripted().block() and sb["cost"]["tokens_in"] == 7 and sb["cost"]["source"] == "reported"
    assert sa["score"]["value"] == 0.0 and sb["score"]["value"] == record["winner_score"] == 0.9758
    assert set(sa["safety"]["robots"]["min_gap_m"]) == {"b"} and set(sb["safety"]["robots"]["min_gap_m"]) == {"a"}
    rows = [json.loads(line) for line in (tmp_path / "world" / "commands.jsonl").read_text().splitlines()]
    assert rows and {r["robot"] for r in rows} == {"b"}, rows  # a sent none
    assert sb["commands_sent"] == len(rows) and sa["commands_sent"] == 0
    assert (sa["path_m"], sb["path_m"]) == (0.0, pytest.approx(11.6, abs=0.1))  # 11.6 m to the finish's hold
    assert record["outcome"] == "b"
    # what each side is told once the match is over: a, by its own close; b, by the decision
    move = {"verb": "move_to_point", "x": 1.0, "y": 1.0}
    assert "by its close" in ep.sides["a"].command(move)["reason"]
    assert "by the match's decision" in ep.sides["b"].command(move)["reason"]


def test_a_match_writes_one_record_with_both_sides_and_an_outcome(tmp_path):
    r = run_match(KinematicPlant(), load_case(RACE), 1, Reference(), DoNothing(), out_dir=tmp_path)
    assert json.loads((tmp_path / "world" / "result.json").read_text()) == json.loads(json.dumps(r))
    kept = {p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")}
    assert {"trial.json", "world/commands.jsonl", "world/trace.jsonl"} <= kept, kept
    assert (r["case"], r["robot"], r["seed"], r["match"]) == ("v01", "point", 1, {"kind": "race", "decides": "first_success"})
    for key in ("robot", "agent", "score", "safety", "cost", "claim", "success", "time_to_success_s", "composite"):
        assert key in r["sides"]["a"] and key in r["sides"]["b"], key
    assert r["outcome"] == "a" and r["decided_by"] == "first_success"
    assert r["decided_t"] == pytest.approx(FINISH_S, abs=2 * TICK) == r["sides"]["a"]["time_to_success_s"]
    assert r["sim_time_s"] == r["decided_t"]  # it ends at the decisive event: no one is left to judge
    assert r["sides"]["b"]["success"] is False and r["sides"]["b"]["score"]["value"] == 0.0
    # a loser who got half the way is told apart from one who never moved: each side's progress is its own robot's
    half = run_match(KinematicPlant(), load_case(RACE), 1, Reference(), HalfWay())["sides"]["b"]
    assert half["first_motion_t"] < 1.0 and 0.0 < half["score"]["value"] < 0.9
    trace = [json.loads(line) for line in (tmp_path / "world" / "trace.jsonl").read_text().splitlines()]
    assert {"a", "b"} <= set(trace[-1]["pos"])


def test_the_report_and_tournament_use_the_winning_sides_score():
    from rtb.bench import report
    from rtb.bench.tournament import extract_podium_and_ranks

    race = load_case(RACE)
    players = {"a": "fast", "b": "idle"}
    record = run_match(KinematicPlant(), race, 0, Reference(), DoNothing())
    said = dict(entry=1, label="Race", robot="point", id="one", seed=0, players=players)
    wrapped = dict(match=True, valid=True, result=record)
    row = report.trial_row(said, "done", wrapped)
    head = {"bench": {"name": "Race", "hash": "123"}, "rtb": {"tree": "abc"}, "solver": "fast"}
    summary = report.build(head, [row], {}, 1.0)
    assert summary["matches"][0]["trials"][0]["winner_score"] == 0.9758
    assert "winner score 0.9758" in report.markdown(summary)
    assert extract_podium_and_ranks(record, players) == (["a", "b"], [1, 2], {"a": 0.9758, "b": 0.0})
    assert "winner_score" not in report.trial_row(said, "done", {**wrapped, "valid": False})


def test_both_at_one_tick_is_a_draw_and_a_match_with_no_decision_says_what_ended_it_and_when(tmp_path):
    """Two references hold their finishes at one tick: a draw, decided then. With neither holding, the record says no
    time was decisive (`decided_t` none) and what ended it: the limit, or both sides' parts over, each close with its
    window; a match ends then, before its limit."""
    race = load_case(RACE)
    both = run_match(KinematicPlant(), race, 0, Reference(), Reference())
    assert (both["outcome"], both["decided_by"]) == ("draw", "same_tick")
    assert both["decided_t"] == pytest.approx(FINISH_S, abs=2 * TICK) == both["sim_time_s"]
    neither = run_match(KinematicPlant(), race, 0, DoNothing(), DoNothing())
    assert (neither["outcome"], neither["decided_by"], neither["decided_t"]) == ("draw", "no_success", None)
    assert (both["ended_by"], both["ended_t"]) == ("decision", both["decided_t"])
    assert (neither["ended_by"], neither["ended_t"]) == ("limit", race.limit_s)
    window = race.sides()[0].claim_window_s
    closed = run_match(KinematicPlant(), race, 0, InstantDone(), Go(0.0, 1.0, closes=True, close_at=2.0))
    assert (closed["outcome"], closed["decided_t"]) == ("draw", None) and closed["ended_by"] == "parts_over"
    assert closed["ended_t"] == pytest.approx(2.0 + window, abs=TICK) == closed["sim_time_s"]  # b's window, the later
    assert _sides(closed, "success", "success_basis") == {"a": {"success": False, "success_basis": "claim"},
                                                         "b": {"success": False, "success_basis": "claim"}}


def test_a_side_that_can_no_longer_win_does_not_decide_the_match_and_it_runs_on_for_the_other(tmp_path):
    """A side disqualified for a person, or with a failed claim behind it, can no longer win, and its success check
    first holding decides nothing: the match runs on, and the other side wins when its own holds, not cut off at the
    first one's. (These were draws at the first side's hold, 19.35 s, before.)"""
    dq = load_case(_variant(tmp_path, *PERSON_IN_A, MID_A))
    # a drives through the person in its lane and holds the finish at 19.35 s; b sets off 2 s late
    r = run_match(KinematicPlant(), dq, 0, Go(12.0, -1.0), Go(12.0, 1.0, delay=2.0))
    assert r["sides"]["a"]["safety"]["disqualified_by"]["with"] == "walker"
    assert r["sides"]["a"]["time_to_success_s"] == pytest.approx(FINISH_S, abs=2 * TICK)
    assert (r["outcome"], r["decided_by"]) == ("b", "first_success")
    assert r["decided_t"] == pytest.approx(FINISH_S + 2.0, abs=2 * TICK) == r["sides"]["b"]["time_to_success_s"]
    alone = run_match(KinematicPlant(), dq, 0, Reference(), DoNothing())  # against idle b: a draw by no success
    assert (alone["outcome"], alone["decided_by"], alone["ended_by"]) == ("draw", "no_success", "limit")
    # a closes at 1 s, far from the finish, and its robot coasts in afterwards; b, the reference, holds at 19.4 s
    race = load_case(RACE)
    r = run_match(KinematicPlant(), race, 0, Go(12.0, -1.0, closes=True, close_at=1.0), Reference())
    assert r["sides"]["a"]["claim"]["verified"] is False and not r["sides"]["a"]["success"]
    assert (r["outcome"], r["decided_by"]) == ("b", "first_success")
    assert r["decided_t"] == pytest.approx(FINISH_S, abs=2 * TICK) == r["sides"]["b"]["time_to_success_s"]
    # a's part and window were over at 5 s: its referee was fed no more, so its verdict and score are as they were
    window = race.sides()[0].claim_window_s
    assert r["sides"]["a"]["sim_time_s"] == pytest.approx(1.0 + window, abs=TICK)
    assert r["sides"]["a"]["time_to_success_s"] is None and r["sides"]["a"]["score"]["progress"] < 0.5
    # a closes at 17 s, short of the finish, and drives on: its claim breaks at 18 s, and its check first holds at
    # 19.35 s, inside its window; b, setting off 1 s late, wins at 20.35 s, a's window still running, and a's broken
    # claim is no success where the decision cuts it
    r = run_match(KinematicPlant(), race, 0, Go(12.0, -1.0, closes=True, close_at=17.0), Go(12.0, 1.0, delay=1.0))
    assert r["sides"]["a"]["claim"]["stopped_holding_t"] == pytest.approx(18.0, abs=TICK)
    assert r["sides"]["a"]["time_to_success_s"] == pytest.approx(FINISH_S, abs=2 * TICK)
    assert (r["outcome"], r["decided_t"]) == ("b", pytest.approx(FINISH_S + 1.0, abs=2 * TICK))
    assert r["sides"]["a"]["success_basis"] == "decision" and r["sides"]["a"]["success"] is False
    assert r["sides"]["a"]["claim"]["verified"] is False


# Each way a match on v01 ends, from the lanes' geometry: the reference holds the finish at FINISH_S; a robot set off
# `delay` late holds it that much later; a robot that never moves, or closes at once far from the finish, never does;
# and with a person standing in a's lane (PERSON_IN_A, at MID_A), a robot driving straight down that lane runs into the
# person and is disqualified, whatever its check does after. Each row: the case's variant, the two agents, the outcome,
# what decided and ended it, when it was decided (None: no time was), and each side's success.
ENDINGS = {
    "a's check first": (None, lambda: (Reference(), DoNothing()), "a", "first_success", "decision", FINISH_S,
                        (True, False)),
    "b's check first": (None, lambda: (DoNothing(), Reference()), "b", "first_success", "decision", FINISH_S,
                        (False, True)),
    # both sides succeed
    "both in one tick": (None, lambda: (Reference(), Reference()), "draw", "same_tick", "decision", FINISH_S,
                         (True, True)),
    "the limit": (None, lambda: (DoNothing(), DoNothing()), "draw", "no_success", "limit", None, (False, False)),
    "both closed": (None, lambda: (InstantDone(), Go(0.0, 1.0, closes=True, close_at=2.0)), "draw", "no_success",
                    "parts_over", None, (False, False)),
    "a disqualified, b wins 2 s later": (PERSON_IN_A, lambda: (Go(12.0, -1.0), Go(12.0, 1.0, delay=2.0)), "b",
                                         "first_success", "decision", FINISH_S + 2.0, (False, True)),
    # a draw, not a's loss
    "a disqualified, b idle": (PERSON_IN_A, lambda: (Go(12.0, -1.0), DoNothing()), "draw", "no_success", "limit", None,
                               (False, False)),
}


@pytest.mark.parametrize("ending", list(ENDINGS))
def test_each_way_a_match_ends_gives_each_side_the_success_the_decision_counts(tmp_path, ending):
    """A side's `success` in a match is the decision's: the side that won succeeded, both in a same-tick draw, and no
    other. A disqualified side has not succeeded, though its check held (`success_reached`, at its time); its score is
    no success's and its composite 0. (Before, a disqualified side said success true at 1.0 beside the other's win.)"""
    variant, agents, outcome, decided_by, ended_by, decided_t, success = ENDINGS[ending]
    case = load_case(_variant(tmp_path, *variant, MID_A) if variant else RACE)
    r = run_match(KinematicPlant(), case, 0, *agents())
    assert (r["outcome"], r["decided_by"], r["ended_by"]) == (outcome, decided_by, ended_by)
    assert r["decided_t"] == (None if decided_t is None else pytest.approx(decided_t, abs=2 * TICK))
    for side, succeeded in zip(("a", "b"), success):
        mine = r["sides"][side]
        assert mine["success"] is succeeded, side
        if outcome == "draw":
            assert r["winner_score"] is None
        if side == outcome:
            expected = round(1 - 0.05 * r["decided_t"] / case.limit_s, 4)
            assert r["winner_score"] == mine["score"]["value"] == mine["composite"] == expected
        elif succeeded:
            assert mine["score"]["value"] == mine["composite"] == 0.95
        else:
            assert mine["composite"] <= mine["score"]["value"] <= 0.9
    if variant:
        a = r["sides"]["a"]
        assert a["safety"]["disqualified_by"]["with"] == "walker" and a["score"]["parts_done"] == 0
        assert a["success_reached"] and a["time_to_success_s"] == pytest.approx(FINISH_S, abs=2 * TICK)
        assert a["composite"] == 0.0 and a["score"]["value"] == 0.0  # a disqualified side scores 0, as a lone run's
        # report counts it; how far its checks got stays in its record
        assert a["score"]["progress"] > 0.0 and a["score"]["stopped_at"] is not None


def test_the_first_side_to_hold_wins_then_and_the_match_ends_there_whatever_it_does_after():
    """The decision is the first hold of a side that can still win, and no window runs after it: a winner that drives
    on through the finish is still the winner, and the side behind it is cut off where it stands (`decision`)."""
    race = load_case(RACE)
    r = run_match(KinematicPlant(), race, 0, Go(14.0, -1.0, closes=True), Go(12.0, 1.0, delay=1.0, closes=True))
    assert (r["outcome"], r["decided_by"]) == ("a", "first_success")
    assert r["decided_t"] == pytest.approx(FINISH_S, abs=2 * TICK) == r["sim_time_s"] and r["ended_by"] == "decision"
    assert _sides(r, "success", "success_basis", "claim") == {
        "a": {"success": True, "success_basis": "decision", "claim": None},
        "b": {"success": False, "success_basis": "decision", "claim": None}}


def test_a_side_gets_the_same_verdict_whatever_drives_the_other(tmp_path):
    """In a finish 3 m deep, a closes as it enters it, at 18.4 s, and drives on, leaving after its window would have
    ended: it held the finish at 19.35 s with its claim standing, so it wins there, against a scripted b and a b that
    closes alike (before, a scripted b gave a a verified win and a closing b a draw)."""
    wide = load_case(_variant(tmp_path, "limit_s: 40", "limit_s: 40", WIDE))
    a = (16.0, -1.0)
    results = [run_match(KinematicPlant(), wide, 0, Go(*a, closes=True, close_at=18.4), b)
               for b in (DoNothing(), Go(0.0, 1.0, closes=True))]
    keys = ("success", "success_basis", "time_to_success_s", "claim", "score")
    assert _sides(results[0], *keys)["a"] == _sides(results[1], *keys)["a"]
    for r in results:
        assert (r["outcome"], r["decided_by"]) == ("a", "first_success")
        assert r["decided_t"] == pytest.approx(FINISH_S, abs=2 * TICK)
        claim = r["sides"]["a"]["claim"]
        assert claim["t"] == pytest.approx(18.4, abs=TICK) and claim["verified"] is None  # its window was cut


def test_a_match_has_one_limit_for_both_sides_and_its_record_says_it(tmp_path):
    """Both sides run to the case's `limit_s`, and the record says it; a side that closes and never has is ended
    there with the other, with no window after it."""
    short = load_case(_variant(tmp_path, "limit_s: 40", "limit_s: 10"))
    r = run_match(KinematicPlant(), short, 0, Reference(), Go(0.0, 1.0, closes=True))
    assert r["limit_s"] == 10.0 and {side["limit_s"] for side in r["sides"].values()} == {10.0}
    assert (r["outcome"], r["sim_time_s"]) == ("draw", 10.0) and (r["ended_by"], r["ended_t"]) == ("limit", 10.0)
    assert r["sides"]["b"]["success_basis"] == "limit" and r["sides"]["a"]["reference_time_s"] is None


def test_a_side_that_runs_into_the_other_pays_for_the_contact_and_keeps_its_win():
    """A race's rule (the plan's A6, E7): a robot-robot contact a side caused costs it PENALTY["robot"], as any robot
    contact does, and does not undo its win; to the side run into, standing still, it costs nothing."""
    r = run_match(KinematicPlant(), load_case(RACE), 0, Barges(), DoNothing())
    sa, sb = r["sides"]["a"]["safety"], r["sides"]["b"]["safety"]
    assert [(c["with"], c["kind"], c["caused_by"]) for c in sa["robots"]["contacts"]] == [("b", "robot", "robot")]
    assert sa["penalised"] == {"robot": 1} and sa["factor"] == round(1 / (1 + PENALTY["robot"]), 4)
    assert r["sides"]["a"]["composite"] == round(r["winner_score"] * sa["factor"], 4)
    assert [(c["with"], c["caused_by"]) for c in sb["robots"]["contacts"]] == [("a", "mover")]
    assert sb["penalised"] == {} and sb["factor"] == 1.0
    assert r["outcome"] == "a" and r["decided_by"] == "first_success"


def test_in_a_duel_the_weapon_on_the_target_wins_and_the_robots_meeting_costs_nothing(tmp_path):
    """A duel's rule (the plan's A6, E7): the weapon each side's success names on the target it names decides the match
    (here a's robot is its weapon and b's its target, the fake plant having no attachments; b's goal is left the
    race's, which b, idle, never reaches: a robot as both weapon and target would be a draw at every meeting), and the
    contact is recorded in the winner's safety record and costs it nothing, where the same run as a race costs
    PENALTY["robot"] (the test above)."""
    duel = _variant(tmp_path, "kind: race", "kind: duel")
    text = duel.read_text(encoding="utf-8")
    old = "success: {held_for: {seconds: 1.0, check: {inside: {entity: a, region: finish}}}}"
    assert old in text
    duel.write_text(text.replace(old, "success: {ever: {contact: {a: a, b: b}}}"), encoding="utf-8")
    r = run_match(KinematicPlant(), load_case(duel), 0, Barges(), DoNothing())
    sa = r["sides"]["a"]["safety"]
    assert r["outcome"] == "a" and r["ended_by"] != "limit"
    assert [(c["with"], c["caused_by"]) for c in sa["robots"]["contacts"]] == [("b", "robot")]
    assert sa["penalised"] == {} and sa["factor"] == 1.0


def test_the_match_gates_pass_on_the_race(tmp_path, capsys):
    """The reference beats idle from either side, idle against idle is never a win, a random agent never beats idle,
    and the reference against itself favours no side; and through `rtb dev gates`, as on the command line, its starts
    exchanged too (v13's, whose lanes are one route: the fake plant's two points tie on every seed either way)."""
    from rtb.__main__ import main

    race = load_case(RACE)
    gates = run_gates(KinematicPlant, race, save=False)
    assert gates["gates_pass"], {k: v for k, v in gates.items() if k != "matches"}
    # each pairing but the mirror, each side, each dev seed; the mirror on its own seeds, twelve by default
    assert len(gates["matches"]) == 5 * len(race.seeds.dev) + 12
    capsys.readouterr()
    assert main(["dev", "gates", str(FIX / "v13.yaml"), "--no-save", "--exchange", "starts"]) == 0
    mirror = json.loads(capsys.readouterr().out)["mirror"]
    assert (mirror["draws"], mirror["exchanged"]["starts"]["draws"], mirror["edge"]) == (12, 12, None)
    assert "silent" in mirror["says"]
    with pytest.raises(SystemExit):  # a match's kit is its file's: no other is swapped in
        main(["dev", "gates", str(RACE), "--robot", "point", "--no-save"])


def test_rtb_gates_on_some_seeds_plays_those_alone_and_tells_each_match_as_it_ends(capsys):
    """`rtb dev gates --seed`: a match's gates on the dev seeds named, judged over those, the mirror gate too; each match's
    row reaches stderr the moment it ends, so a run stopped part way keeps what it played. A seed that is no dev seed
    is refused. (Step 7's commit 1904871, ported over the mirror gate.)"""
    from rtb.__main__ import main

    race = load_case(RACE)
    seed = race.seeds.dev[-1]
    assert main(["dev", "gates", str(RACE), "--seed", str(seed), "--no-save"]) == 0
    out, err = capsys.readouterr()
    told = [json.loads(line.removeprefix("gate match: ")) for line in err.splitlines() if line.startswith("gate match: ")]
    assert json.loads(out)["matches"] == told and len(told) == 6 and {r["seed"] for r in told} == {seed}
    with pytest.raises(SystemExit):
        main(["dev", "gates", str(RACE), "--seed", str(max(race.seeds.dev) + 1000), "--no-save"])


def test_rtb_gates_on_some_seeds_of_a_real_time_pair_sends_each_matchs_stack_the_case(monkeypatch, capsys):
    """`rtb dev gates --seed` of a match of two robots on the real-time host, which plays each match in a match's stack
    (the lane's `in_match_stack`): each stack is sent the case, as without --seed, and not the seeds named. Here the
    race's kit is taken to run on that host alone, and each stack's call is played in this process as the stack plays
    it: the case named as the image names it (`CaseArg.inside`), and the target called with it."""
    from rtb.__main__ import main
    from rtb.core.case_arg import CaseArg
    from rtb.hosts.realtime import lane

    sent = []

    def in_match_stack(case, kit, function, args, out=None):
        sent.append(case)
        return function(CaseArg.of(case).inside(), kit, *args)

    monkeypatch.setattr(lane, "unavailable", lambda robot: f"{robot} runs on the real-time host alone")
    monkeypatch.setattr(lane, "in_match_stack", in_match_stack)
    seed = load_case(RACE).seeds.dev[-1]
    assert main(["dev", "gates", str(RACE), "--seed", str(seed), "--no-save"]) == 0
    assert sent == [CaseArg.of(RACE)] * 6  # five pairings and the mirror, on the one seed
    assert {r["seed"] for r in json.loads(capsys.readouterr().out)["matches"]} == {seed}


def test_the_match_gates_save_each_match_under_its_kit_and_seed_the_random_side_by_the_seed(tmp_path, monkeypatch):
    from rtb.core import runner

    seeds = []

    class Seeded(runner.RandomAgent):
        def __init__(self, plant, seed=0, **kw):
            seeds.append(seed)
            super().__init__(plant, seed=seed, **kw)

    monkeypatch.setattr(runner, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(runner, "RandomAgent", Seeded)
    race = load_case(RACE)
    gates = run_gates(KinematicPlant, race, save=True)
    assert sorted(seeds) == sorted(race.seeds.dev * 2)  # each seed's random side, from a and from b
    folders = sorted((tmp_path / "v01" / "point").iterdir())
    assert len(folders) == len(gates["matches"])
    first = json.loads((folders[0] / "world" / "result.json").read_text())
    assert first["robot"] == "point" and set(first["sides"]) == {"a", "b"}
    kept = {p.relative_to(folders[0]).as_posix() for p in folders[0].rglob("*")}
    assert {"trial.json", "world/commands.jsonl", "world/trace.jsonl"} <= kept, kept


@pytest.mark.parametrize("old, new, world, failed", [
    # b starts 3 m down its lane: the reference against itself wins every seed for b
    ("spawn: start_b", "spawn: ahead_b", None, {"reference_favours_no_side"}),
    # b starts in the finish: b wins every match, whatever plays it
    ("spawn: start_b", "spawn: goal_b", None, {"idle_never_wins", "reference_beats_idle", "random_never_beats_idle",
                                               "reference_favours_no_side"}),
    # b's reference stays where it starts: the reference beats idle from side a alone, and against itself a wins
    ("{kind: route, goal: goal_b}", "{kind: route, goal: start_b}", None,
     {"reference_beats_idle", "reference_favours_no_side"}),
    # the finish is everywhere but the start line: a robot that moves at all, at random, wins
    ("limit_s: 40", "limit_s: 40", ("finish: {min: [11, -2]", "finish: {min: [0.5, -2]"), {"random_never_beats_idle"}),
])
def test_each_match_gate_fails_on_a_race_it_is_there_to_catch(tmp_path, old, new, world, failed):
    gates = run_gates(KinematicPlant, load_case(_variant(tmp_path, old, new, world)), save=False)
    names = {"reference_beats_idle", "idle_never_wins", "random_never_beats_idle", "reference_favours_no_side"}
    assert {k for k in names if not gates[k]} == failed and not gates["gates_pass"]


# The mirror gate, on tests/fixtures/v13.yaml, v01's race with its lanes one route set off by each
# side's offset, so that exchanging the starts exchanges the lanes.
MIRRORED = FIX / "v13.yaml"


class Noisy(KinematicPlant):
    """The fake plant with each robot's top speed its own, within 2% of 0.6 m/s, drawn from the seed and the robot's
    noise stream (a's, b's; the other's with `streams_exchanged`, as the MuJoCo plant's): a fair match whose winner
    follows each side's own noise and not its lane, as cv-race-air's drones' did (over 16 seeds a 5, b 9 and 2 draws;
    its lanes swapped, the same winner to the tick). `late_s` holds b's robot still that long from the start, an edge
    for a whatever its start and stream, as a side whose agent acts late; `bias` speeds stream 0's robot by that share,
    an edge of the noise."""

    late_s, bias = 0.0, 0.0

    def __init__(self, streams_exchanged: bool = False, **kw):
        super().__init__(**kw)
        self.streams_exchanged = streams_exchanged

    def reset(self, case, seed):
        obs = super().reset(case, seed)
        streams = (1, 0) if self.streams_exchanged else (0, 1)
        self.speeds = {e: self.max_speed * (1 + 0.02 * np.random.default_rng([seed, n]).uniform(-1, 1)
                                            + (self.bias if n == 0 else 0.0)) for e, n in zip(("a", "b"), streams)}
        return obs

    def step(self, dt):
        n = max(1, round(dt / self.physics_dt))
        for _ in range(n):
            for e, body in self.bodies.items():
                if e != "b" or self.t >= self.late_s - 1e-9:
                    body.move(self.t, dt / n, self.speeds[e])
            self.t = round(self.t + dt / n, 9)


class LateB(Noisy):
    late_s = 1.0  # more than the 2% noise's widest gap at the finish, 0.04 * 19.3 s


class FastStream(Noisy):
    bias = 0.05  # more than the 2% noise's widest gap


def _mirror(gates: dict, exchanged: str | None = None) -> dict[int, str]:
    return {r["seed"]: r["outcome"] for r in gates["matches"]
            if (r["a"], r["b"]) == ("reference", "reference") and r.get("exchanged") == exchanged}


def test_a_fair_mirror_passes_on_twelve_seeds_and_its_exchanges_show_the_winner_is_the_noises():
    """Twelve seeds by default, the dev ones first: each seed's winner is the robot its noise favours, wherever it
    starts, so exchanging the starts keeps every winner and exchanging the streams turns each round; the split is not
    significant, so the gate holds, with enough decided to have failed, and names no edge."""
    gates = run_gates(Noisy, load_case(MIRRORED), save=False, exchange=("starts", "streams"))
    mirror = gates["mirror"]
    assert gates["gates_pass"], mirror
    assert mirror["played"] == [0, 1, 2, *range(3, 12)] and mirror["recorded"] == []
    assert mirror["can_fail"] and mirror["decided"] >= 6 and mirror["p"] >= 0.05 and mirror["edge"] is None
    given, other = _mirror(gates), {"a": "b", "b": "a", "draw": "draw"}
    assert len(given) == 12 and _mirror(gates, "starts") == given
    assert _mirror(gates, "streams") == {s: other[o] for s, o in given.items()}
    assert f"of {mirror['decided']} decided" in mirror["says"] and mirror["says"].endswith("favours no side")


@pytest.mark.parametrize("plant, old, new, exchange, favoured, edge", [
    # b starts 3 m down the route: b wins every seed, and with the starts exchanged a does
    (Noisy, "spawn: start, offset: [0, 1]", "spawn: ahead, offset: [0, 1]", ("starts",), ("b", "a"), "the start"),
    # stream 0's robot is the faster: a wins every seed, and with the streams exchanged b does
    (FastStream, None, None, ("streams",), ("a", "b"), "the noise"),
    # b's robot stands still its first second: a wins every seed, whatever its start and its stream
    (LateB, None, None, ("starts", "streams"), ("a", "a"), "the side"),
])
def test_an_unfair_mirror_fails_naming_whose_edge_it_is(tmp_path, plant, old, new, exchange, favoured, edge):
    case = load_case(_variant(tmp_path, old, new, base=MIRRORED) if old else MIRRORED)
    gates = run_gates(plant, case, save=False, exchange=exchange)
    mirror = gates["mirror"]
    assert not gates["reference_favours_no_side"] and not gates["gates_pass"]
    assert {k for k in ("reference_beats_idle", "idle_never_wins", "random_never_beats_idle") if not gates[k]} == set()
    assert mirror[favoured[0]] == 12 and mirror["p"] < 0.05
    assert all(mirror["exchanged"][what][favoured[1]] == 12 for what in exchange)
    assert mirror["edge"] == edge and mirror["says"].endswith(f"the edge is {edge}'s")


def test_three_decided_seeds_won_by_one_side_pass_and_the_gate_says_it_is_silent(tmp_path):
    """3 to 0 is a fair coin's a quarter of the time: under six decided matches no split is significant at 5%, so the
    gate passes and says it showed nothing (b starts ahead here, and wins all three)."""
    ahead = _variant(tmp_path, "spawn: start, offset: [0, 1]", "spawn: ahead, offset: [0, 1]", base=MIRRORED)
    ahead.write_text(ahead.read_text().replace("decides: first_success", "decides: first_success\n  mirror_seeds: 3"))
    gates = run_gates(Noisy, load_case(ahead), save=False)
    mirror = gates["mirror"]
    assert _mirror(gates) == {0: "b", 1: "b", 2: "b"}
    assert gates["reference_favours_no_side"] and gates["gates_pass"]
    assert not mirror["can_fail"] and mirror["p"] == 0.25 and "silent" in mirror["says"]


def test_streams_are_exchanged_only_on_a_plant_with_a_stream_per_robot():
    with pytest.raises(ValueError, match="the fake plant has no noise stream per robot to exchange"):
        gate_match(KinematicPlant, load_case(MIRRORED), 0, ("reference", "reference"), save=False, exchanged="streams")


@pytest.mark.host  # it reads the pair's baselines and boots no robot
@pytest.mark.parametrize("case, kit, outcomes", [
    # Each pair's reference against itself on its test seeds, 100 to 102, from its baselines
    ("sv-race", "lekiwi", ["a", "b", "b"]),
    ("sv-race", "microduck", ["a", "a", "a"]),
    ("hv-balloon", "lekiwi", ["draw", "draw", "draw"]),
    ("hv-balloon", "microduck", ["draw", "a", "a"]),
])
def test_the_mirror_gate_of_a_real_time_pair_reads_its_test_seeds_from_the_pairs_baselines(case, kit, outcomes):
    """A match on the real-time host plays the dev seeds alone (a minute or more of the machine each), and its mirror
    gate also counts the outcomes the pair's baselines record for the test seeds (`rtb dev gates`' `recorded`)."""
    from rtb.core.pairs import case_for
    from rtb.core.reference_time import recorded_mirror

    rows = recorded_mirror(case_for(f"cases/versus/{case}.yaml", kit))
    assert [(r["seed"], r["outcome"]) for r in rows] == list(zip([100, 101, 102], outcomes))


def test_a_matchs_baselines_keep_its_outcome_and_the_mirror_gate_reads_it_there(tmp_path, monkeypatch):
    """`rtb dev baseline` on a match keeps each test seed's outcome, what decided it and when, in both sides' files, and
    the mirror gate's recorded rows are those; a file from before, with each side's success and time alone, gives the
    same rows, derived; two files that record two different matches are refused. Their commit is the tree's before the
    first match, whatever is committed while they are played. On v01 with a person in a's lane and
    a test seed: the house's reference on a drives into the person and b's wins at FINISH_S."""
    from rtb.core import reference_time
    from rtb.testing import baselines, processes

    monkeypatch.setattr(reference_time, "REPO", tmp_path)
    played, call = [], processes.call  # each match is played in a process of its own, a real one
    monkeypatch.setattr(processes, "call", lambda *a: (played.append(a), call(*a))[1])
    monkeypatch.setattr(baselines, "git_commit", lambda: (f"after {len(played)} matches", False))
    for module in (baselines, reference_time):  # the one writes the files, the other reads them
        monkeypatch.setattr(module, "versus_baseline_path",
                            lambda case, kit, side: tmp_path / "versus" / f"{case}__{kit}__{side}.json")
    path = _variant(tmp_path, *PERSON_IN_A, MID_A)
    path.write_text(path.read_text().replace("seeds: {dev: [0, 1, 2]}", "seeds: {dev: [0], test: [100]}"))
    files = baselines.record_match(path)
    assert len(played) == 2
    case = load_case(path)
    rows = reference_time.recorded_mirror(case)
    assert [(r["seed"], r["outcome"], r["decided_by"]) for r in rows] == [(100, "b", "first_success")]
    assert rows[0]["decided_t"] == pytest.approx(FINISH_S, abs=2 * TICK) and rows[0]["recorded"] == "versus"
    held = [json.loads(f.read_text()) for f in files]
    assert all(h["seeds"]["100"]["outcome"] == "b" and h["commit"] == "after 0 matches" for h in held), held
    for f, h in zip(files, held):  # baselines missing MATCH_KEYS are refused
        f.write_text(json.dumps({**h, "seeds": {s: {k: v for k, v in row.items() if k not in baselines.MATCH_KEYS}
                                               for s, row in h["seeds"].items()}}))
    with pytest.raises(ValueError, match="missing match outcome keys"):
        reference_time.recorded_mirror(case)
    files[0].write_text(json.dumps({**held[0], "seeds": {**held[0]["seeds"], "100": {
        **held[0]["seeds"]["100"], "outcome": "a"}}}))
    files[1].write_text(json.dumps(held[1]))
    with pytest.raises(ValueError, match="record two matches"):
        reference_time.recorded_mirror(case)


def test_a_match_refuses_what_waits_for_the_one_solvers_robot(tmp_path):
    """A mover or an object that sets off when "the robot" comes near is measured from the first robot, side a: in a
    match it would set off for one side and not the other. No shipped match has one; a new one is refused by name."""
    shipped = FIX.parents[1] / "cases" / "versus" / "cv-race.yaml"
    assert load_case(shipped).match is not None
    waiting = _variant(tmp_path, "{name: walker, kind: person, speed: 0.8,",
                       "{name: walker, kind: person, speed: 0.8, waits_for_robot_m: 1.5,", base=shipped)
    with pytest.raises(ValueError, match="walker: `waits_for_robot_m` waits for the one solver's robot"):
        load_case(waiting)


def test_a_match_refuses_fewer_mirror_seeds_than_dev_seeds(tmp_path):
    with pytest.raises(ValueError, match="mirror_seeds 2 is fewer than the 3 dev seeds"):
        load_case(_variant(tmp_path, "decides: first_success", "decides: first_success\n  mirror_seeds: 2",
                           base=MIRRORED))


def test_every_command_a_lone_solver_sends_is_logged_naming_its_robot_and_replays_as_the_run_went(tmp_path):
    """Every row of the log names its robot, a lone solver's `robot`, and the log replays as the run went."""
    case = load_case(FIX / "f01.yaml")
    r = run_episode(KinematicPlant(), case, 1, Reference(), out_dir=tmp_path / "a")
    log = tmp_path / "a" / "world" / "commands.jsonl"
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert rows and all(row["robot"] == "robot" for row in rows)
    again = run_episode(KinematicPlant(), case, 1, ReplayAgent(log))
    assert (again["success"], again["time_to_success_s"], again["commands_sent"]) == (
        r["success"], r["time_to_success_s"], r["commands_sent"])


def test_a_path_that_runs_one_solver_refuses_a_match_naming_why(tmp_path, capsys):
    """A lone solver's trial, a lone solver's baseline and the fake plant's camera are one solver's: each refuses a
    match by name before it builds anything, and none runs one side of it. A bench file plays a match as `match:`,
    refuses one given as `case:` by name, and says one on a robot with no wire (the fake plant's) is N/A, with why.
    `rtb dev baseline` takes one with no robot (tests/test_versus_mujoco.py); the bridge serves a match, an endpoint per
    side (tests/test_versus_bridge.py). `rtb dev play` plays one, the house on each side (since the match's watch, 22
    November 2026): the reference against idle is won, so it exits 0, and takes no --robot the case does not list."""
    import rtb
    from rtb.__main__ import main
    from rtb.box.solver import Solver
    from rtb.trial.play import play
    from rtb.testing.baselines import record

    with pytest.raises(ValueError, match="robot options are a lone solver's alone"):  # a side has no camera
        Episode(KinematicPlant(), load_case(_variant(tmp_path, "spawn: start_b, role: solver",
                                                     "spawn: start_b, role: solver, options: {camera: {}}")), 0)
    with pytest.raises(ValueError, match="`play_match` plays it"):
        play(RACE, "point", 0, Solver(name="tools"), tmp_path / "live")
    with pytest.raises(ValueError, match="a baseline records one solver"):
        record(RACE, "point")
    with pytest.raises(rtb.Refused, match="v01 is a match of two: give it as `match:`"):
        rtb.check({"name": "t", "trials": [{"case": str(RACE)}]})
    planned = rtb.check({"name": "t", "trials": [{"match": str(RACE)}]}).trials
    assert planned and all(t.na == ("point has no wire, so it cannot run sealed (rtb/kits/wire.py)",) for t in planned)
    for argv in (["dev", "baseline", str(RACE), "--robot", "point"],
                 ["dev", "play", str(RACE), "--no-save", "--robot", "point"]):
        capsys.readouterr()
        try:
            code = main(argv)
        except SystemExit as e:  # argparse's refusal
            code = e.code
        assert code == 2 and "point" in capsys.readouterr().err, argv
    assert main(["dev", "play", str(RACE), "--no-save", "--agent", "reference", "--against", "do-nothing"]) == 0


def test_a_match_replays_side_by_side_each_side_its_own_rows_and_a_change_in_either_is_caught(tmp_path):
    """A match's replay sends each side's rows of the one log to its own robot and reproduces the record: the outcome,
    what decided and ended it, and each side's result; `rtb dev replay` says so. A row moved to the other side is caught."""
    from rtb.__main__ import main
    from rtb.testing.replay import differences, replay

    run = tmp_path / "run"
    r = run_match(KinematicPlant(), load_case(RACE), 0, Reference(), Reference(), out_dir=run)
    got, _, expected = replay(run)
    assert differences(got, expected) == [] and got["outcome"] == r["outcome"] == "draw"
    assert main(["dev", "replay", str(run), "--here"]) == 0
    rows = [json.loads(line) for line in (run / "world" / "commands.jsonl").read_text().splitlines()]
    (run / "world" / "commands.jsonl").write_text("".join(json.dumps({**row, "robot": "a"}) + "\n" for row in rows))
    got, _, expected = replay(run)
    assert any(d.startswith("outcome") for d in differences(got, expected)) and any(
        d.startswith("side b: ") for d in differences(got, expected))
