"""Each world map in worlds/ against what it describes, and the cameras of the robots that the cases put in them. A new
world is picked up without editing this file. That each case's world builds and runs with each of its robots is shown by
the reference episodes."""

import math
from contextlib import closing

import mujoco
import networkx as nx
import numpy as np
import pytest
from casefiles import case as cached_case

from rtb.core.footprints import convex_hull, segment_polygon_distance
from rtb.places.solids import obstacle_polygons
from rtb.core.pairs import case_for, robots_of, shipped
from rtb.core.world import REPO, WorldMap, stand_of
from rtb.places.compiler import build

DEFAULT_CLEARANCE_M = 0.45
WALKWAY_CLEARANCE_M = 0.3

WORLDS = sorted(p.stem for p in (REPO / "worlds").glob("*.yaml") if p.stem != "assets")
CASES = [p for p in sorted({p for p, _ in shipped()}) if cached_case(p).engine == "mujoco"]


def _camera_cases() -> dict[str, tuple]:
    """For each kit, the first case that gives it a camera."""
    out = {}
    for p in CASES:
        case = cached_case(p)
        if case.robot.options.get("camera") in (None, False):
            continue
        for robot in robots_of(case):
            out.setdefault(robot, p)
    return out


CAMERA_CASES = _camera_cases()


def _floor_spots(world, walkways: bool = False) -> list[str]:
    """Without those on furniture, where objects start, and, unless asked, those that only movers walk to."""
    return [s for s, p in world.spots.items() if p[2] == 0.0 and (walkways or s not in world.walkway_spots)]


@pytest.mark.parametrize("name", WORLDS)
def test_the_maps_regions_spots_and_walkable_graph_are_in_its_rooms(name):
    world = WorldMap.load(name)
    wide, deep = world.extra["place"]["size"]
    for rname, r in world.regions.items():
        assert -1e-6 <= r.min[0] <= r.max[0] <= wide + 1e-6 and -1e-6 <= r.min[1] <= r.max[1] <= deep + 1e-6, rname
    for spot, p in world.spots.items():
        assert any(world.regions[r].contains(p[:2]) for r in world.rooms), f"spot {spot} is in no room"
    assert nx.is_connected(world.graph.subgraph(_floor_spots(world)))
    assert nx.is_connected(world.movers_graph.subgraph(_floor_spots(world, walkways=True)))
    assert all(world.spots[s][2] == 0.0 for e in world.movers_graph.edges for s in e), "an edge leaves the floor"


def _gaps(segments, polys, reach: float):
    """(distance to the nearest polygon, or inf where none is within `reach`, label) of each segment."""
    lo = np.array([p.min(axis=0) for p in polys]) - reach
    hi = np.array([p.max(axis=0) for p in polys]) + reach
    out = []
    for a, b, label in segments:
        near = np.flatnonzero((lo <= np.maximum(a, b)).all(axis=1) & (hi >= np.minimum(a, b)).all(axis=1))
        out.append((min((segment_polygon_distance(a, b, polys[i]) for i in near), default=float("inf")), label))
    return out


@pytest.mark.parametrize("name", WORLDS)
def test_spots_and_edges_keep_clear_of_everything_solid(name):
    world = WorldMap.load(name)
    polys = obstacle_polygons(world)
    need = float(world.extra.get("clearance_m", DEFAULT_CLEARANCE_M))
    segs = [(world.spot(a)[:2], world.spot(b)[:2], f"{a}-{b}") for a, b in world.graph.edges]
    segs += [(world.spots[s][:2], world.spots[s][:2], s) for s in _floor_spots(world)]
    worst = sorted(_gaps(segs, polys, need))
    assert worst[0][0] >= need, f"closer than {need} m to an obstacle: " + ", ".join(
        f"{n} {g:.2f} m" for g, n in worst if g < need)
    # the walkways, and the spots on them alone: wide enough for a person
    segs = [(world.spot(a)[:2], world.spot(b)[:2], f"{a}-{b}") for a, b in world.walkways]
    segs += [(world.spot(s)[:2], world.spot(s)[:2], s) for s in world.walkway_spots]
    worst = _gaps(segs, polys, WALKWAY_CLEARANCE_M)
    assert all(g >= WALKWAY_CLEARANCE_M for g, _ in worst), [(n, round(g, 3)) for g, n in worst]


def _solid(model) -> list[tuple[str, np.ndarray, float]]:
    """Each solid geom of a world: its name, its corners in the world, and its bottom."""
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    out = []
    for g in np.flatnonzero(model.geom_contype | model.geom_conaffinity):
        if model.geom_type[g] in (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_MESH):
            half = model.geom_aabb[g][3:]
            corners = model.geom_aabb[g][:3] + (np.array(list(np.ndindex(2, 2, 2))) * 2 - 1) * half
            corners = corners @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
            out.append((model.geom(g).name, corners[:, :2], float(corners[:, 2].min())))
    return out


@pytest.mark.parametrize("name", WORLDS)
def test_things_stand_inside_the_world_and_clear_of_walls(name):
    world = WorldMap.load(name)
    solid = _solid(build(world, 0).compile())
    walls = [xy for geom, xy, low in solid if geom.startswith("place/") and "/wall_" in geom and low < 0.1]
    wide, deep = world.extra["place"]["size"]
    assets = {p["name"] for p in world.extra["place"]["props"] if p.get("asset")}
    bad = []
    for geom, xy, _ in solid:
        if geom.split("/")[1:2] and geom.split("/")[1] in assets:
            if (xy.min(0) < 0).any() or (xy.max(0) > (wide, deep)).any():
                bad.append(f"{geom} leaves the world")
            if any(_overlap(convex_hull(xy), w.min(0) + 0.01, w.max(0) - 0.01) for w in walls):
                bad.append(f"{geom} is in a wall")
    assert not bad, bad


@pytest.mark.parametrize("name", [w for w in WORLDS if WorldMap.load(w).per_seed])
def test_a_per_seed_thing_stands_only_where_its_seed_puts_it(name):
    """The map's spot and region of its name follow it."""
    world = WorldMap.load(name)
    for seed in range(4):
        seeded, model = world.for_seed(seed), build(world, seed).compile()
        for thing, choice in world.extra["place"]["choices"].items():
            stand = stand_of(thing, choice, seed)
            assert np.allclose(model.body(f"choice/{thing}").pos[:2], stand["at"])
            assert seeded.region(thing).contains(stand["at"])
            assert np.allclose(seeded.spot(thing), seeded.spot(stand["spot"]))
        assert sum(model.body(b).name.startswith("choice/") for b in range(model.nbody)) == len(world.per_seed)


@pytest.mark.parametrize("name", [w for w in WORLDS if "mat" in WorldMap.load(w).spots])
def test_the_mat_has_nothing_over_it_lies_on_no_rug_in_one_room_and_is_on_the_robots_graph(name):
    """A flyer lands on it and a ground robot parks on it, and it is the one orange thing on the floor."""
    world = WorldMap.load(name)
    lo, hi = np.array(world.regions["mat"].min[:2]), np.array(world.regions["mat"].max[:2])
    props = {p["name"]: p for p in world.extra["place"]["props"]}
    top = max(r.get("height_m", 2.7) for r in world.extra["place"]["rooms"]) - 0.01
    assert np.allclose(props["mat"]["pos"][:2], (lo + hi) / 2) and np.allclose(props["mat"]["size"][:2], hi - lo)
    over = [q for q in obstacle_polygons(world, z_range=(0.02, top)) if _overlap(q, lo, hi)]
    assert not over, f"{len(over)} obstacles stand over the mat"
    for rug, p in props.items():
        if "rug" in rug or "runner" in rug:
            c, s = math.cos(p.get("yaw", 0.0)), math.sin(p.get("yaw", 0.0))
            corners = np.array([[x, y] for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]) * np.array(p["size"][:2]) / 2
            assert not _overlap(corners @ np.array([[c, s], [-s, c]]) + p["pos"][:2], lo, hi), f"the mat lies on {rug}"
    assert any(x0 <= lo[0] and y0 <= lo[1] and hi[0] <= x1 and hi[1] <= y1 for x0, y0, x1, y1 in world.rooms.values())
    assert world.graph.degree("mat") > 0, "no edge of the robots' graph names the mat"


def _overlap(pts: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> bool:
    """Separating axis test: an axis-aligned wall against a rotated box."""
    rect = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
    axes = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    for i in range(len(pts)):
        e = pts[(i + 1) % len(pts)] - pts[i]
        axes.append(np.array([-e[1], e[0]]) / (np.linalg.norm(e) + 1e-12))
    for ax in axes:
        a, b = pts @ ax, rect @ ax
        if a.max() <= b.min() or b.max() <= a.min():
            return False
    return True


def test_a_robot_with_no_adapter_is_refused_by_name():
    from rtb.mujoco.plant import MujocoPlant

    case, scripted = (cached_case(REPO / "tests" / "fixtures" / f"{name}.yaml") for name in ("w01", "r05"))
    with pytest.raises(ValueError, match="no MuJoCo adapter for robot 'point'"):
        MujocoPlant().build(case.model_copy(update={"robots": [case.robot, scripted.scripted[0]]}), 0)


def test_the_streets_graph_crosses_the_road_only_at_the_crosswalk_and_only_one_door_is_blue():
    world = WorldMap.load("street")
    road, crosswalk = world.regions["road"], world.regions["crosswalk"]
    for a, b in world.graph.edges:
        pa, pb = world.spot(a)[:2], world.spot(b)[:2]
        for t in np.linspace(0, 1, 101):
            p = pa + t * (pb - pa)
            assert not road.contains(p) or crosswalk.contains(p), f"edge {a}-{b} crosses the road at {p.round(2)}"
    leaves = {o["name"]: o["fill"] for o in world.extra["place"]["openings"] if not o.get("sill_m")}
    assert all(leaves.values())
    blue = [n for n, m in leaves.items() if m.startswith("rgb:") and
            (lambda r, g, b: b > 0.6 and b > 1.5 * r and b > 1.5 * g)(*map(float, m[4:].split(",")))]
    assert blue == ["blue_door"], leaves


@pytest.mark.host  # the scene is built with no robot started
@pytest.mark.parametrize("robot", sorted(CAMERA_CASES))
def test_each_robots_camera_is_its_products_and_no_push_puts_it_inside_a_wall(robot):
    """Whatever robot the case was written for, and whatever picture's size it asks for."""
    from rtb.mujoco.plant import MujocoPlant
    from rtb.render.optics import camera_pose

    case = case_for(cached_case(CAMERA_CASES[robot]), robot)
    with closing(MujocoPlant()) as plant:
        plant.build(case, case.seeds.dev[0])
        kit, m, d = plant.adapter, plant.model, plant.data
        assert ("camera.front" in plant.capabilities) == bool(kit.sheet.cameras)
        if not kit.sheet.cameras:
            return
        camera, body = kit.sheet.cameras[0], kit.camera_body()

        def shapes(b: int) -> list[int]:
            return [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g])]

        mujoco.mj_kinematics(m, d)
        axis = d.xmat[body].reshape(3, 3)[:, 0]  # a kit's first camera looks along its body's +x
        # a body that is a frame alone (the SO-101's `lens`) is inside the housing it is fixed to
        reach = max(float((d.geom_xpos[g] - d.xpos[body]) @ axis + m.geom_rbound[g])
                    for g in shapes(body) or shapes(int(m.body_parentid[body])))
        assert kit.camera_mount["pos"][0] <= reach
        for size in ({"width": 320, "height": 240}, {"width": 640, "height": 360}):
            cfg = kit.camera_config(size)
            assert cfg["width"] / cfg["height"] == pytest.approx(camera.width / camera.height, rel=0.01), "stretched"
        if camera.stands is not None:  # where its datasheet says
            lens, yaw = camera_pose(kit, kit.camera_config(None)), kit.view.yaw()
            off = np.array(lens[:3]) - kit.view.pos()
            ahead = off[0] * math.cos(yaw) + off[1] * math.sin(yaw)
            assert (ahead, lens[2]) == pytest.approx(camera.stands[:2], abs=0.03)
            assert math.degrees(math.asin(np.clip(lens[11], -1, 1))) == pytest.approx(camera.stands[2], abs=0.6)
