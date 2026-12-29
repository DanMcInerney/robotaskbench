"""The chance sweep (rtb/testing/chance.py): what it keeps of a run, and that it goes on where it stopped."""

from __future__ import annotations

import json
import re
from pathlib import Path
from unittest.mock import Mock

from rtb.core import yamlfile
from rtb.core.case import load_case
from rtb.core.pairs import shipped
from rtb.core.runner import RunVoid
from rtb.testing.chance import CHANCE_LEVELS
from rtb.testing import chance

FIXTURE = Path(__file__).parent / "fixtures" / "f01.yaml"
PAIR = [(FIXTURE, "point")]
JOB = chance.Job("tests/fixtures/f01.yaml", "f01", "point", 0, 0)
RUN = {"run": 0, "seed": 0, "value": 0.1, "progress": 0.2, "success": False, "basis": "limit", "limit_s": 40.0,
       "moved": True, "path_m": 3.0, "commands_sent": 30}


def test_a_sweep_runs_each_pair_to_its_limit_and_goes_on_where_it_stopped(tmp_path):
    assert chance.sweep(2, workers=1, out=tmp_path, pairs=PAIR) == 0
    runs = json.loads((tmp_path / "f01__point.json").read_text(encoding="utf-8"))
    assert [r["run"] for r in runs] == [0, 1] and [r["seed"] for r in runs] == load_case(FIXTURE).seeds.dev[:2]
    assert all(r["limit_s"] == 40.0 and r["basis"] == "limit" for r in runs)

    # a finished pair is not run again, and asking for more runs only what is missing
    assert chance.plan(PAIR, 2, tmp_path) == []
    seeds = load_case(FIXTURE).seeds
    assert [(j.run, j.seed) for j in chance.plan(PAIR, 5, tmp_path)] == [
        (2, seeds.dev[2]), (3, seeds.test[0]), (4, seeds.dev[0])]
    before = (tmp_path / "f01__point.json").read_bytes()
    assert chance.sweep(2, workers=1, out=tmp_path, pairs=PAIR) == 0
    assert (tmp_path / "f01__point.json").read_bytes() == before


def test_a_void_run_is_run_again_and_left_for_the_next_sweep_when_every_try_voids(tmp_path, monkeypatch, capsys):
    void = {"failure": "world_late", "why": "the world was late"}
    monkeypatch.setattr(chance.lane, "call", Mock(side_effect=[RunVoid([void]), RUN]))
    counted = chance._in_stack(JOB)
    assert counted == RUN

    monkeypatch.setattr(chance, "run_once", Mock(side_effect=RunVoid([void])))
    chance._keep(tmp_path, JOB, chance._or_why(lambda: chance._here(JOB)), "c")
    assert "not counted: RunVoid" in capsys.readouterr().out
    assert [j.run for j in chance.plan(PAIR, 1, tmp_path)] == [0]  # not finished: the next sweep runs it
    chance._keep(tmp_path, JOB, counted, "c")
    level = chance.level(chance._read(tmp_path, "f01", "point"))
    assert (level["n"], level["mean"], level["moved"]) == (1, 0.1, 1) and chance.plan(PAIR, 1, tmp_path) == []


def test_the_committed_table_holds_only_shipped_pairs_each_with_its_seeds_and_date():
    table = yamlfile.load(CHANCE_LEVELS)
    pairs = {f"{path.stem}__{robot}" for path, robot in shipped()}
    assert table and set(table) <= pairs
    for pair, row in table.items():
        assert 0.0 <= row["mean"] <= row["max"] <= 1.0, pair
        assert 1 <= len(row["seeds"]) <= row["n"] and 0 <= row["success"] <= row["moved"] <= row["n"], pair
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", row["date"]), pair
