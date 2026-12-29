"""What a solver is told first (rtb/box/task.py): the task, its limit and its robot, and nothing of how it is judged."""

import re
from pathlib import Path

import yaml
from casefiles import case as cached_case
from casefiles import case_files, world

from rtb.box.task import first_task
from rtb.core.case import Case
from rtb.core.pairs import case_for, robots_of
from rtb.core.world import WorldMap
from rtb.kits.wire import has_wire

CASE_FILES = case_files()


def test_the_prompt_tells_the_sentence_and_limit_but_never_the_check_or_the_reference(monkeypatch):
    """To each robot that a solver can drive, on every case."""
    monkeypatch.setattr(WorldMap, "load", staticmethod(world))  # nine maps serve every case
    for path in CASE_FILES:
        case = cached_case(path)
        told = [first_task(case_for(case, robot)) for robot in robots_of(case) if has_wire(robot)]
        for prompt in told:
            text = prompt.lower()
            assert case.brief.directions in prompt, path.stem
            # it names no robot tool of RTB's: a sealed solver has the product's own client
            assert not re.search(r"\bobserve\b|`command` tool", text), path.stem
            assert case.say.lower() in text and f"{case.legs()[0].limit_s:g} s" in text, path.stem
            for later in (case.tasks or [])[1:]:
                assert later.say.lower() not in text, (path.stem, later.say)
            for secret in ["held_for", "milestone", "reference", "seed", case.id.lower(), ".yaml"]:
                assert secret not in text, (path.stem, secret)
            for name in [m.name.lower() for m in case.movers]:  # as a word: a "watchdog" does not name the dog
                assert not re.search(rf"\b{re.escape(name)}\b", text), (path.stem, name)
            for answer in case.answer:  # a question's answers are its sentence's words
                assert answer.lower() in case.say.lower() and "rtb-task report" in text, (path.stem, answer)


def test_a_drone_is_told_how_to_close_and_where_its_camera_streams_if_it_has_one():
    go, chain = (case_for(cached_case(next(p for p in CASE_FILES if p.stem == name)), "holybro_x500")
                 for name in ("h1-go", "h2-go-go"))
    assert '`{"op": "close"}`' in first_task(go) and '`{"op": "close", "task": 1}`' in first_task(chain)
    off = go.robot.model_copy(update={"options": {**go.robot.options, "camera": False}})
    assert ":19860/" in first_task(go) and "19860" not in first_task(go.model_copy(update={"robot": off}))


def test_a_robot_of_a_team_is_told_its_own_directions_and_the_others_the_teams():
    """One robot's camera sees the floor at its feet; its way is not the way of the robot it works with."""
    spec = yaml.safe_load(Path("suites/standard/cases/task-34-team-depot-relay.yaml").read_text())
    first, second = spec["roster"]
    spec["brief"] = {"directions": "The office is behind you."}
    first["directions"] = "Go straight on."
    second.pop("directions", None)
    case = Case.model_validate(spec)
    told = {view.side: first_task(view) for view in case.sides()}
    assert "Go straight on." in told[first["id"]] and "The office" not in told[first["id"]]
    assert "The office is behind you." in told[second["id"]]
