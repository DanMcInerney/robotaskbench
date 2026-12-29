"""How far a reference's time may be from its baseline's (rtb/testing/baselines.py's `compare`): a lockstep run repeats
exactly, and one on the wall's clock within its kit's measured band."""

from __future__ import annotations

import pytest

from rtb.core.case import load_case
from rtb.core.pairs import shipped
from rtb.core.world import REPO
from rtb.kits.wire import kit_link
from rtb.testing import baselines


def problems(case: str, robot: str, was: float, t: float, parts=(), were=()) -> list[str]:
    """Of a run whose reference took `t` s where its baseline's took `was`, and its tasks `parts` where they `were`."""
    counts = {"contacts": 0, "near_misses": 0, "static_bumps": 0, "falls": 0}
    base = {"success": True, "time_to_success_s": was, **counts, **({"parts_s": list(were)} if parts else {})}
    run = {"seed": 0, "robot": robot, "success": True, "time_to_success_s": t, "tasks": [{"time_s": p} for p in parts],
           "safety": {k: [] for k in baselines.COUNTS}}
    return baselines.compare([run], {"case": case, "robot": robot, "seeds": {"0": base}})


@pytest.mark.host  # it names robots, and runs none
@pytest.mark.parametrize("robot, case, was, band, why", [
    ("holybro_x500", "h1-go", 30.0, 0.1, "repeats exactly"),
    # each measured: beside the band in its kit's file
    ("turtlebot3", "h1-go", 30.0, 1.7, "time_band_s"),
    ("turtlebot3", "h1-go", 300.0, 1.7, "rtb/robots/turtlebot3/wire.py"),
    ("lekiwi", "h1-go", 50.0, 0.5, "time_band_s"),
    ("lekiwi", "o1-carry", 50.0, 29.8, "for carry"),
    ("lekiwi", "h1-push", 50.0, 3.9, "TASK_BANDS_S"),
    ("microduck", "h1-cover", 300.0, 66.0, "22% of the baseline's time (300 s)"),
    ("microduck", "h1-go", 45.0, 9.9, "time_band_rel")])
def test_a_references_time_is_compared_within_its_band_and_a_failure_says_which(robot, case, was, band, why):
    assert problems(case, robot, was, was + band) == [] and problems(case, robot, was, was - band) == []
    (said,) = problems(case, robot, was, was + band + 0.05)
    assert f"±{band:g} s" in said and why in said, said


def test_each_task_of_a_chain_has_its_own_band_and_the_whole_theirs_together(monkeypatch, tmp_path):
    """The Carry's wide band is no room for the Dock after it. The task is the case's category, whatever its id says."""
    (tmp_path / "h1-push-b.yaml").write_text((REPO / "cases" / "h1-push.yaml").read_text(encoding="utf-8").replace(
        "id: h1-push", "id: h1-push-b"), encoding="utf-8")
    (tmp_path / "h2-carry-dock.yaml").write_text(
        "{id: h2-carry-dock, world: house, robot: {name: lekiwi, spawn: living_e, yaw: 3.14}, "
        "tasks: ['carry:red_cup>kitchen', dock]}", encoding="utf-8")
    monkeypatch.setattr(baselines, "CASES", tmp_path)
    assert problems("h1-push-b", "lekiwi", 50.0, 53.9) == [] != problems("h1-push-b", "lekiwi", 50.0, 53.95)

    def chain(whole: float, *parts: float) -> list[str]:
        return problems("h2-carry-dock", "lekiwi", 50.0, 50.0 + whole, parts, (40.0, 10.0))

    assert chain(30.3, 69.8, 10.5) == [] and chain(-29.8, 10.2, 10.0) == []
    (said,) = chain(30.35, 69.8, 10.5)
    assert "±30.3 s" in said and "for carry" in said and "time_band_s" in said, said
    (said,) = chain(3.0, 40.0, 13.0)
    assert "task 2 (dock) 13.0 s, baseline 10.0 s (allowed ±0.5 s" in said, said


def test_a_task_band_is_wider_than_its_kits_and_of_a_task_that_the_robot_has():
    link = kit_link("lekiwi")
    tasks = {task for path, robot in shipped() if robot == "lekiwi" for task in load_case(path).category}
    assert all(task in tasks and band > link.realtime.time_band_s for task, band in link.task_bands_s.items())
