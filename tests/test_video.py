"""A trial's film (rtb/record/video.py): every trial has one, at the poses' own rate, and it shows what was so."""

import math
from contextlib import closing
from pathlib import Path

import mujoco
import numpy as np

from rtb.__main__ import main
from rtb.core.case import Case, load_case
from rtb.core.checks.stl import labelled
from rtb.core.pairs import case_for
from rtb.mujoco.plant import MujocoPlant
from rtb.mujoco.spectator import clear_view
from rtb.record.inputs import goals_of
from rtb.record.video import VideoOptions, checklist, render_trial_video


def test_a_teams_trial_has_a_film_of_its_20_poses_a_second(tmp_path):
    trial, out = tmp_path / "trial", tmp_path / "team.mp4"
    main(["run", "suites/standard/cases/task-33-team-dexi-home-retrieve.yaml", "--solver", "still", "--clock", "step_locked",
          "--limit-s", "1.2", "--out", str(trial), "--json"])
    assert main(["video", str(trial), "-o", str(out), "--fps", "10", "--width", "640", "--height", "360"]) == 0
    assert out.stat().st_size > 1000
    assert render_trial_video(trial, out, VideoOptions(width=640, height=360, fps=10))["frames"] >= 11


def test_the_checklist_ticks_what_is_forbidden_while_it_does_not_happen():
    case = Case.model_validate({**load_case("cases/h1-go.yaml").model_dump(mode="json"), "success": {"all": [
        {"inside": {"entity": "robot", "region": "kitchen"}},
        {"never": {"inside": {"entity": "robot", "region": "bathroom"}}},
        {"held_for": {"seconds": 1.0, "check": {"not": {"upright": {"entity": "robot"}}}}}]}})
    goals = goals_of(case, 0, "")
    inside, never, tipped = labelled(goals[0])
    row = {"t": 1.0, "leaves": {inside: 0.4, never: -2.0, tipped: 0.9}}
    ticked = checklist(goals, row)
    assert [met for _, met in ticked] == [True, True, False] and ticked[1][0] == "robot not inside bathroom"
    row["leaves"][never] = 0.1
    assert [met for _, met in checklist(goals, row)] == [True, False, False]


def test_a_replays_view_sees_the_robot_from_every_spot_in_the_house():
    """Walls hide some spots from the view asked for. The view taken in its place stays while it sees the robot."""
    asked = (145.0, -40.0, 3.0)
    with closing(MujocoPlant(render=False, direct_dev=True)) as plant:
        plant.reset(case_for(Path("cases/h1-go.yaml"), "lekiwi"), 0)
        adapter = plant.adapters["robot"]

        def sees(target: np.ndarray, az: float, el: float, left: float) -> bool:
            """From `left` metres away, with nothing between but the robot itself."""
            az, el, hit = math.radians(az), math.radians(el), np.empty(1, np.int32)
            toward = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
            while (gone := mujoco.mj_ray(plant.model, plant.data, target - toward * left, toward, None, 1, -1, hit)) >= 0:
                left -= gone + 1e-3
                if left <= 0.02:
                    return True
                if int(plant.model.geom_bodyid[hit[0]]) not in adapter.view.bodies:
                    return False
            return True

        people = [plant.data.body(f"mover/{name}").xpos[:2] for name in ("guest", "resident")]
        targets = [np.array([x, y, 0.45]) for x, y, z in plant.world.spots.values()
                   if z == 0 and min(np.linalg.norm(at - (x, y)) for at in people) > 0.5]
        assert len(targets) > 10 and not all(sees(t, *asked) for t in targets)
        for target in targets:
            view = clear_view(plant, adapter, target, *asked)
            assert sees(target, *view) and view[2] > 0.5, (target, view)
            assert clear_view(plant, adapter, target, *asked, held=view)[:2] == view[:2]
