"""The baked people and pet (rtb/blender/people.py), their visual model (rtb/blender/visual.py) and how the cameras pose
them (rtb/render/part.py).

These need Blender 5.2 and the Rocketbox files in the cache (`python -m rtb.blender.people` downloads them, about
290 MB); they skip when either is missing. The first run bakes the library and exports its visual model (about a
minute); later runs reuse them. Nothing here draws a picture.
"""

import json
import math

import numpy as np
import pytest

from rtb.blender import blender_exe


def _ready() -> str | None:
    if blender_exe() is None:
        return "Blender is not installed"
    from rtb.blender import people

    if not people._complete(people.source_dir(), people.wanted_files()):
        return "the Rocketbox files are not downloaded (python -m rtb.blender.people)"
    return None


pytestmark = pytest.mark.skipif(_ready() is not None, reason=str(_ready()))
DT = 0.1
MOVERS = [{"name": "resident", "kind": "person"}, {"name": "guest", "kind": "person", "character": "man_track"},
          {"name": "cat", "kind": "pet"}]


def _frames():
    """A person walks east at 1 m/s for 3 s then stands for 1 s; a pet walks north at 0.5 m/s throughout."""
    out = []
    for k in range(41):
        t = k * DT
        px = 1.0 + min(t, 3.0)
        out.append({"t": round(t, 3), "movers": {"resident": [px, 2.0, 0.0], "cat": [4.0, 1.0 + 0.5 * t, math.pi / 2]}})
    return out


@pytest.fixture(scope="module")
def people():
    from rtb.blender import people
    from rtb.blender.visual import build_people_visual

    visual = build_people_visual()
    return visual, people.library_info()["characters"], people.CHARACTERS


def _poses(visual) -> dict[str, np.ndarray]:
    """Each pose's vertices, by its group's name."""
    groups = json.loads((visual / "model.json").read_text(encoding="utf-8"))["groups"]
    z = np.load(visual / "model.npz")
    out: dict[str, list] = {}
    for grp, _m, v0, nv, *_ in z["M"]:
        out.setdefault(groups[grp], []).append(z["V"][v0:v0 + nv])
    return {g: np.concatenate(v) for g, v in out.items()}


def test_each_mover_gets_a_character_of_its_kind_and_people_differ(people):
    from rtb.render.part import choose

    _, info, _ = people
    chars = choose(MOVERS, info)
    assert set(chars) == {"resident", "guest", "cat"}
    assert info[chars["resident"]]["kind"] == info[chars["guest"]]["kind"] == "person"
    assert info[chars["cat"]]["kind"] == "pet"
    assert chars["guest"] == "man_track"  # named in the case; the others avoid it
    assert chars["resident"] != chars["guest"]


def test_poses_stand_on_the_floor_at_their_height_facing_minus_y(people):
    visual, info, wanted = people
    poses, bad = _poses(visual), []
    for character, c in info.items():
        for pose in c["poses"] + [c["idle"]]:
            if pose not in poses:
                bad.append(f"{pose}: not in the visual model")
                continue
            v = poses[pose]
            lo, hi, target = v.min(axis=0), v.max(axis=0), wanted[character]["height"]
            idle = pose == c["idle"]
            if abs(lo[2]) > 1e-3:
                bad.append(f"{pose}: lowest point at z = {lo[2]:.4f}, not on the floor")
            tol = 0.01 if idle else 0.06  # the idle pose sets the scale; walking bobs and bends
            if abs(hi[2] - lo[2] - target) > tol * target:
                bad.append(f"{pose}: {hi[2] - lo[2]:.3f} m tall, not {target} m")
            if np.abs((lo + hi)[:2] / 2).max() > (0.15 if idle else 0.4):
                bad.append(f"{pose}: not centred on its place ({((lo + hi)[:2] / 2).round(3)})")
            if wanted[character]["kind"] == "person":
                feet = v[v[:, 2] < lo[2] + 0.05]
                if idle and not feet[:, 1].mean() < v[:, 1].mean() - 0.01:  # toes point forward
                    bad.append(f"{pose}: the feet are not toward -y")
            elif not v[v[:, 1] < lo[1] + 0.02][:, 2].mean() > 0.4 * (hi[2] - lo[2]):  # the snout, not a paw, leads
                bad.append(f"{pose}: the head is not toward -y")
    assert not bad, bad


def test_walk_phase_follows_distance_and_a_still_mover_idles(people):
    """A camera's part shows one pose of each mover at its place, turned to its heading, the rest parked under the
    floor: the walk pose for the distance walked, and the idle pose once still for 0.3 s. Posed in a world's scene
    that holds the people's images (scene.py's `World.people`), stood in for: nothing here draws."""
    from collections import defaultdict
    from types import SimpleNamespace

    from rtb.render.model import PARK_Z
    from rtb.render.part import Part, choose

    visual, info, _ = people
    frames = _frames()
    world = SimpleNamespace(people=True, open_sky=False, objects=np.zeros(0, object), people_mats=defaultdict(int))
    rm = Part(world, [{"width": 64, "height": 48, "fovy": 60.0}], movers=MOVERS, people=visual)
    picks = choose(MOVERS, info)
    m, d = rm.model, rm.data
    for name in ("resident", "cat"):
        assert "walker" in rm.movers[name], name
    dist = {"resident": 0.0, "cat": 0.0}
    still_since: dict = {"resident": None, "cat": None}
    for k, fr in enumerate(frames):
        rm.pose([[0, 0, 1.5, 1, 0, 0, 0, 1, 0, 0, 0, 1]], fr["movers"], t=fr["t"])
        for name in ("resident", "cat"):
            c = info[picks[name]]
            n, stride = len(c["poses"]), c["stride_m"]
            x, y, yaw = fr["movers"][name]
            bodies = rm.movers[name]["bodies"]
            shown = [i for i, b in enumerate(bodies) if d.xpos[m.body(b).id][2] > PARK_Z / 2]
            assert len(shown) == 1, f"{name} frame {k}: {len(shown)} poses above the floor"
            b = m.body(bodies[shown[0]]).id
            assert np.allclose(d.xpos[b], [x, y, 0.0], atol=1e-4)
            r = d.xmat[b].reshape(3, 3)
            assert np.allclose(r[:2, 0], [math.cos(yaw + math.pi / 2), math.sin(yaw + math.pi / 2)], atol=1e-4)
            if k > 0:
                px, py, _ = frames[k - 1]["movers"][name]
                step = math.hypot(x - px, y - py)
                dist[name] += step
                still_since[name] = None if step > 0.01 else (still_since[name] if still_since[name] is not None
                                                              else frames[k - 1]["t"])
            if k == 0 or (still_since[name] is not None and fr["t"] - still_since[name] > 0.3 + 1e-6):
                assert shown[0] == n, f"{name} frame {k}: pose {shown[0]}, expected idle"
            elif still_since[name] is None:
                want = int(dist[name] / stride * n) % n
                assert (shown[0] - want) % n in (0, 1, n - 1), f"{name} frame {k}: walk pose {shown[0]}, not {want}"
