"""The city (worlds/city.yaml) before any versus case: a lone Crazyflie flies the drone race's first leg in it (fixture
cy01), by the scripted reference through its firmware, and over that course its Flow deck has the asphalt under it at
its cruise height, in its down-ranger's reach and with texture enough for its flow sensor to track. The world's map
against its geometry is tests/test_layout_worlds.py's, its render scene tests/test_render.py's. The committed world is
what its script makes of the committed crop, so a hand edit of it, or a change to the script left unrun, fails here.
"""

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mujoco")

from rtb.blender import city  # noqa: E402
from rtb.core.agents import Reference  # noqa: E402
from rtb.core.case import load_case  # noqa: E402
from rtb.core.episode import Episode  # noqa: E402
from rtb.robots.crazyflie.sensing import SQUAL_FULL  # noqa: E402
from rtb.kits.pilot import pilot_for  # noqa: E402
from rtb.kits.wire import relayed  # noqa: E402
from rtb.mujoco.plant import MujocoPlant  # noqa: E402

FIX = Path(__file__).parent / "fixtures"


@pytest.mark.contract
def test_the_committed_world_is_what_its_script_makes_of_the_committed_crop():
    assert city.make(json.loads(city.REDUCED.read_text(encoding="utf-8"))) == city.WORLD.read_text(encoding="utf-8")


def test_a_crazyflie_flies_up_vine_with_the_ground_in_its_flow_decks_sight():
    """The reference to `air_vine` at 0.6 m, clean. Every tick of the cruise (the truth 0.5 to 0.7 m up, outside the
    take-off), the Flow deck's down-ranger reads the asphalt within 10 cm of the drone's true height, and its flow
    sensor's quality is at or above the level at which it tracks every sample."""
    case = relayed(load_case(FIX / "cy01.yaml"))
    ep = Episode(MujocoPlant(), case, 0)
    try:
        agent = pilot_for(case, Reference(), ep.plant)
        agent.reset(case, ep.world, ep.solver.obs)
        rows = []  # t, x, y, true z, down-range (m) or None, squal
        while not ep.solver.over and not ep.solver.referee.done:
            for cmd in agent.act(ep.solver.obs, ep.truth()):
                ep.solver.command(cmd)
            ep.tick()
            flow = ep.plant.adapter.senses()["flow"]
            x, y, z = ep.truth().pos["robot"][:3]
            rows.append((ep.t, x, y, z, None if flow["height"] is None else flow["height"] / 1000, flow["squal"]))
        r = ep.result("reference")
    finally:
        ep.plant.close()
    assert r["success"], r["score"]
    s = r["safety"]
    assert not (s["contacts"] or s["static_bumps"] or s["falls"]), s
    assert r["refused_commands"] == []
    cruise = [row for row in rows if 0.5 <= row[3] <= 0.7]
    path = sum(np.hypot(b[1] - a[1], b[2] - a[2]) for a, b in zip(cruise, cruise[1:]))
    assert path > 8.0, path  # the leg, not a hop
    unseen = [row for row in cruise if row[4] is None or abs(row[4] - row[3]) > 0.1]
    assert unseen == [], unseen[:5]
    weak = [row for row in cruise if row[5] < SQUAL_FULL]
    assert weak == [], weak[:5]
