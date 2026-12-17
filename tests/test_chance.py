"""The chance sweep (rtb/testing/chance.py): what it keeps of a run that counts and of one that doesn't, and that a
sweep goes on where it stopped. Until 1 December 2026 a batch's report showed each pair's chance level beside its mean
score; a run's report does not (rtb/bench/report.py). The real-time path is `rtb dev chance` itself, which is `rtb dev
baseline`'s (a stack per episode, tests/test_world_lane.py)."""

from __future__ import annotations

import json
import re
from collections import deque
from pathlib import Path

import pytest

from rtb.core import yamlfile
from rtb.core.case import load_case
from rtb.core.pairs import shipped
from rtb.core.runner import RunVoid
from rtb.hosts.realtime.lane import Returned, Voided
from rtb.testing.chance import CHANCE_LEVELS
from rtb.testing import chance

FIXTURE = Path(__file__).parent / "fixtures" / "f01.yaml"
PAIR = [(FIXTURE, "point")]
JOB = chance.Job("tests/fixtures/f01.yaml", "f01", "point", 0, 0)
RUN = {"seed": 0, "value": 0.1, "progress": 0.2, "parts_done": 0, "of": 1, "stopped_at": None, "composite": 0.1,
       "success": False, "reached": False, "basis": "limit", "limit_s": 40.0, "first_motion_t": 1.0, "path_m": 3.0,
       "commands_sent": 30, "refusals": 0, "wall_s": 1.0}


def test_a_sweep_runs_each_pair_to_its_limit_judged_as_a_live_agent_that_never_closes_and_goes_on_where_it_stopped(tmp_path):
    assert chance.sweep(2, workers=1, out=tmp_path, pairs=PAIR) == 0
    kept = json.loads((tmp_path / "f01__point.json").read_text(encoding="utf-8"))
    runs = kept["runs"]
    assert [r["run"] for r in runs] == [0, 1] and [r["seed"] for r in runs] == load_case(FIXTURE).seeds.dev[:2]
    # at its own limit, and judged there: the limit plus its hold window, whether the check ever held or not
    assert all(r["limit_s"] == 40.0 and r["basis"] == "limit" for r in runs)
    assert not kept["unfinished"]
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert [(p["case"], p["robot"], p["n"]) for p in summary["pairs"]] == [("f01", "point", 2)]
    assert "| f01 | point | 2 |" in (tmp_path / "summary.md").read_text(encoding="utf-8")

    # a finished pair is not run again, and asking for more runs only what is missing
    assert chance.plan(PAIR, 2, tmp_path) == []
    assert [(j.run, j.seed) for j in chance.plan(PAIR, 5, tmp_path)] == [
        (2, load_case(FIXTURE).seeds.dev[2]), (3, load_case(FIXTURE).seeds.test[0]), (4, load_case(FIXTURE).seeds.dev[0])]
    before = (tmp_path / "f01__point.json").read_bytes()
    assert chance.sweep(2, workers=1, out=tmp_path, pairs=PAIR) == 0
    assert (tmp_path / "f01__point.json").read_bytes() == before


def test_a_run_its_host_voids_is_run_again_reported_and_left_for_the_next_sweep_when_every_try_voids(tmp_path,
                                                                                                   monkeypatch):
    void = {"failure": "world_late", "why": "the world was late"}
    tries = iter([Voided([void]), Returned(RUN)])
    monkeypatch.setattr(chance.lane, "call", lambda robot, function, args: next(tries))
    counted = chance._in_stack(JOB)
    assert counted["value"] == 0.1 and counted["voids"] == [void]  # kept beside the run that counted

    def once_void(*args):
        raise RunVoid([void])

    monkeypatch.setattr(chance, "run_once", once_void)
    voided = chance._here(JOB)
    assert "value" not in voided and len(voided["voids"]) == 3 and "void" in voided["why"]
    chance._keep(tmp_path, JOB, voided, "c")
    assert [j.run for j in chance.plan(PAIR, 1, tmp_path)] == [0]  # not finished: the next sweep runs it
    level = chance.level(chance._read(tmp_path, "f01", "point"))
    assert level["n"] == 0 and level["mean"] is None and "void" in level["unfinished"][0]["why"]

    chance._keep(tmp_path, JOB, counted, "c")  # the next sweep's run counts: its row takes the place of the unfinished one
    level = chance.level(chance._read(tmp_path, "f01", "point"))
    assert (level["n"], level["mean"], level["voids"], level["unfinished"]) == (1, 0.1, 1, [])
    assert chance.plan(PAIR, 1, tmp_path) == []


def test_the_stacks_are_started_as_the_keeper_has_room_for_them(keeper_here):
    """A sweep starts each job the machine's keeper has room for beside those under way, whose trials the keeper may
    not hold yet. With none under way the first starts whatever the keeper says: it waits at the keeper's door."""
    from rtb.hosts.realtime import lane
    from rtb.keeper.room import Use

    robots = ("turtlebot3", "turtlebot3", "turtlebot3", "microduck", "pupper", "lekiwi")

    def started() -> tuple[list, deque]:
        waiting = deque(chance.Job("c", "c", robot, 0, i) for i, robot in enumerate(robots))
        running: list = []
        while (job := chance._next_stack(waiting, running)) is not None:  # as the sweep's pool starts them
            waiting.remove(job)
            running.append(job)
        return running, waiting

    running, waiting = started()  # no kind measured: each at its board's whole limits, and the machine is soon full
    assert 1 <= len(running) < len(robots) and running[0].robot == "turtlebot3", running
    for robot in set(robots):  # as their trials were measured to use it: there is room for them all
        keeper_here.kinds.add(lane.ask(robot).kind, Use(world_cpus=0.4, robot_cpus=0.1, memory_gb=0.5))
    running, waiting = started()
    assert len(running) == len(robots) and not waiting
    keeper_here.look(free_gb=0.5)  # a machine with no memory to spare: the first alone, with none running
    running, waiting = started()
    assert [job.run for job in running] == [0] and len(waiting) == len(robots) - 1


@pytest.mark.contract
def test_the_committed_table_holds_only_shipped_pairs_each_with_its_seeds_and_date():
    table = yamlfile.load(CHANCE_LEVELS)
    pairs = {f"{path.stem}__{robot}" for path, robot in shipped()}
    assert table and set(table) <= pairs
    for pair, row in table.items():
        assert 0.0 <= row["mean"] <= row["max"] <= 1.0, pair
        assert 1 <= len(row["seeds"]) <= row["n"] and 0 <= row["success"] <= row["moved"] <= row["n"], pair
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", row["date"]), pair
