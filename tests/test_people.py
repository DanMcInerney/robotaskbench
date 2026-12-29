"""The people's and the pet's model (rtb/places/people.py) and how a picture poses them (rtb/mujoco/people.py)."""

import hashlib
import json
import math
from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pytest

from rtb.places.people import MODEL, library_info, people_visual

DT = 0.1
MOVERS = [{"name": "resident", "kind": "person"}, {"name": "guest", "kind": "person", "character": "man_track"},
          {"name": "cat", "kind": "pet"}]


@pytest.fixture(scope="module")
def people():
    return people_visual(), library_info()["characters"]


def test_a_machine_with_an_empty_cache_unpacks_the_model_its_name_pins(tmp_path, monkeypatch):
    monkeypatch.setenv("RTB_CACHE", str(tmp_path))
    out = people_visual()
    assert (out / "done").exists() and [p.name for p in out.parent.iterdir()] == [MODEL]
    assert hashlib.sha256((out / "model.npz").read_bytes()).hexdigest().startswith(MODEL.removeprefix("people-"))


def _poses(visual) -> dict[str, np.ndarray]:
    """Each pose's vertices, by its group's name."""
    groups = json.loads((visual / "model.json").read_text(encoding="utf-8"))["groups"]
    z = np.load(visual / "model.npz")
    out: dict[str, list] = {}
    for grp, _m, v0, nv, *_ in z["M"]:
        out.setdefault(groups[grp], []).append(z["V"][v0:v0 + nv])
    return {g: np.concatenate(v) for g, v in out.items()}


def test_each_mover_gets_a_character_of_its_kind_and_people_differ(people):
    from rtb.mujoco.people import choose

    _, info = people
    chars = choose(MOVERS, info)
    assert {name: info[c]["kind"] for name, c in chars.items()} == {m["name"]: m["kind"] for m in MOVERS}
    assert chars["guest"] == "man_track" != chars["resident"], "the case names the guest's, and the others avoid it"


def test_poses_stand_on_the_floor_at_their_height_facing_minus_y(people):
    visual, info = people
    poses, bad = _poses(visual), []
    for c in info.values():
        for pose in c["poses"] + [c["idle"]]:
            if pose not in poses:
                bad.append(f"{pose}: not in the visual model")
                continue
            v = poses[pose]
            lo, hi, target = v.min(axis=0), v.max(axis=0), c["height_m"]
            idle = pose == c["idle"]
            if abs(lo[2]) > 1e-3:
                bad.append(f"{pose}: lowest point at z = {lo[2]:.4f}, not on the floor")
            tol = 0.01 if idle else 0.06  # the idle pose sets the scale; walking bobs and bends
            if abs(hi[2] - lo[2] - target) > tol * target:
                bad.append(f"{pose}: {hi[2] - lo[2]:.3f} m tall, not {target} m")
            if np.abs((lo + hi)[:2] / 2).max() > (0.15 if idle else 0.4):
                bad.append(f"{pose}: not centred on its place ({((lo + hi)[:2] / 2).round(3)})")
            if c["kind"] == "person":
                feet = v[v[:, 2] < lo[2] + 0.05]
                if idle and not feet[:, 1].mean() < v[:, 1].mean() - 0.01:  # toes point forward
                    bad.append(f"{pose}: the feet are not toward -y")
            elif not v[v[:, 1] < lo[1] + 0.02][:, 2].mean() > 0.4 * (hi[2] - lo[2]):  # the snout, not a paw, leads
                bad.append(f"{pose}: the head is not toward -y")
    assert not bad, bad


def test_a_walkers_pose_follows_the_distance_it_has_walked_and_a_still_one_idles(people):
    """East at 1 m/s for 3 s, and then it stands. The picture has one of its poses where it is, turned to its heading,
    and the rest under the floor."""
    from rtb.core.case import load_case
    from rtb.mujoco.people import cast
    from rtb.mujoco.picture import PARK_Z, TrialPicture
    from rtb.mujoco.plant import MujocoPlant

    with closing(MujocoPlant(direct_dev=True)) as plant:
        plant.reset(load_case("cases/h1-go.yaml"), 0)
        picture, (body, who) = TrialPicture(plant.model), next(iter(cast(plant.model).items()))
        mine, character = picture._bodies == body, people[1][who]
        xpos, xquat = plant.data.xpos.copy(), plant.data.xquat.copy()
    n, last_moved = len(character["poses"]), -math.inf
    for k in range(41):
        t = k * DT
        walked, yaw = min(t, 3.0), 0.7
        xpos[body], xquat[body] = [1 + walked, 2, 0], [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        poses = picture.poses(SimpleNamespace(xpos=xpos, xquat=xquat, time=t))[mine]
        (shown,), = np.nonzero(poses[:, 2] > PARK_Z / 2)
        np.testing.assert_allclose(poses[shown], [1 + walked, 2, 0, math.cos(yaw / 2 + math.pi / 4), 0, 0,
                                                  math.sin(yaw / 2 + math.pi / 4)], atol=1e-6)
        last_moved = t if 0 < t <= 3.0 + 1e-6 else last_moved
        if t - last_moved > 0.3 + 1e-6:
            assert shown == n, f"t {t:.1f}: pose {shown}, not the idle"
        elif t > 0:
            assert (shown - int(walked / character["stride_m"] * n)) % n in (0, 1, n - 1), f"t {t:.1f}: pose {shown}"
