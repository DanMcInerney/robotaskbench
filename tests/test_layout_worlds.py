"""Every world described by a layout (worlds/<name>.yaml with a `layout:` block), and every MuJoCo case set in one.

Contracts per world (gate 3 for its cases; they run before any episode):
- each layout room is a map region with the same box, and every region lies inside the world;
- spots sit in rooms and the walkable graph is connected, with and without the walkways (edges only movers take);
- every spot and edge keeps `clearance_m` (the map file's, default 0.45 m) from what
  MuJoCo collides with between 2 cm and 2 m: walls, jambs, glass, fixtures and the models' collision shapes; a walkway
  and a spot on walkways alone keep WALKWAY_CLEARANCE_M (a person's 0.25 m radius plus 5 cm);
- models with collision stand inside the world and clear of its walls;
- a per-seed thing is built at its seed's place only;
- the mat (`layout.mat`) has nothing over it at any height, lies on no other rug and inside one room, and its spot is
  on the robots' graph.
Per robot: a robot camera sits inside the robot's own collision shape, so pushing against a wall cannot put it inside
the wall (a live run saw black that way), and the case's camera follows a swapped-in robot (a kit has its product's
camera, or none). That every case's world builds and runs with each of its robots is shown by the reference episodes.
New layout worlds and cases are picked up without editing this file.
"""

import math
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest
from casefiles import case as cached_case

from rtb.core import yamlfile
from rtb.core.footprints import obstacle_polygons, segment_polygon_distance
from rtb.core.layout import MAT, chosen, footprint, mat_box, wall_boxes
from rtb.core.pairs import case_for, robots_of, shipped
from rtb.core.world import REPO, WorldMap
from rtb.core.world_layout import asset_shapes, layout_of, resolved_placements

DEFAULT_CLEARANCE_M = 0.45
WALKWAY_CLEARANCE_M = 0.3
pytestmark = pytest.mark.contract


def _layout_worlds() -> list[str]:
    out = []
    for p in sorted((REPO / "worlds").glob("*.yaml")):
        data = yamlfile.load(p) or {}
        if isinstance(data, dict) and "layout" in data:
            out.append(p.stem)
    return out


WORLDS = _layout_worlds()
CHOICE_WORLDS = [w for w in WORLDS if layout_of(WorldMap.load(w)).choices]
CASES = [p for p in sorted({p for p, _ in shipped()})
         if cached_case(p).engine == "mujoco" and cached_case(p).world in WORLDS]


def _camera_cases() -> dict[str, tuple]:
    """For each kit, the first case in a layout world that gives it a camera."""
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
    """Spots on the floor. A spot with a height is a place on furniture (where objects start on a table): no one walks
    there, so the walkable checks leave it out. A spot on walkways alone is the movers'."""
    return [s for s, p in world.spots.items() if p[2] == 0.0 and (walkways or s not in world.walkway_spots)]


@pytest.mark.parametrize("name", WORLDS)
def test_the_map_matches_its_layout_rooms_regions_spots_and_walkable_graph(name):
    world = WorldMap.load(name)
    layout = layout_of(world)
    for room, (x0, y0, x1, y1) in layout.rooms.items():
        r = world.regions.get(room)
        assert r is not None, f"room {room} is not a region"
        assert tuple(r.min[:2]) == pytest.approx((x0, y0)) and tuple(r.max[:2]) == pytest.approx((x1, y1)), room
    wx0, wy0, wx1, wy1 = layout.size()
    for rname, r in world.regions.items():
        inside = wx0 - 1e-6 <= r.min[0] <= r.max[0] <= wx1 + 1e-6 and wy0 - 1e-6 <= r.min[1] <= r.max[1] <= wy1 + 1e-6
        assert inside, rname
    for spot, p in world.spots.items():
        assert any(world.regions[r].contains(p[:2]) for r in layout.rooms), f"spot {spot} is in no room"
    assert nx.is_connected(world.graph.subgraph(_floor_spots(world)))
    assert nx.is_connected(world.movers_graph.subgraph(_floor_spots(world, walkways=True)))
    assert all(world.spots[s][2] == 0.0 for e in world.movers_graph.edges for s in e), "an edge leaves the floor"


def _gaps(segments, polys, reach: float):
    """(gap, label) for each segment: its distance to the nearest polygon, or inf when none is within `reach`. Only
    polygons whose bounding box comes within `reach` of the segment's can be that near, so the rest are skipped."""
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
    polys = obstacle_polygons(SimpleNamespace(options={}), world)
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


@pytest.mark.parametrize("name", WORLDS)
def test_models_stand_inside_the_world_and_clear_of_walls(name):
    """Collision models sit inside the outer walls, and their footprints overlap no wall (wall-hung art has no
    collision, so it may touch)."""
    layout = layout_of(WorldMap.load(name))
    places, bbox = resolved_placements(layout)
    walls = [b for b in wall_boxes(layout) if b.part in ("wall", "sill")]
    x0, y0, x1, y1 = layout.size()
    bad = []
    for p in places:
        if asset_shapes(p.asset)["collision"]["mode"] == "none":
            continue
        pts = np.array(footprint(p, bbox[p.asset]))
        if pts[:, 0].min() < x0 or pts[:, 0].max() > x1 or pts[:, 1].min() < y0 or pts[:, 1].max() > y1:
            bad.append(f"{p.name} leaves the world")
        for w in walls:
            if w.centre[2] - w.half[2] > p.z + bbox[p.asset][2] * p.scale:  # a sill above the model
                continue
            lo = np.array(w.centre[:2]) - np.array(w.half[:2]) + 0.01
            hi = np.array(w.centre[:2]) + np.array(w.half[:2]) - 0.01
            if _overlap(pts, lo, hi):
                bad.append(f"{p.name} overlaps wall {w.name}")
                break
    assert not bad, bad


@pytest.mark.parametrize("name", CHOICE_WORLDS)
def test_a_per_seed_thing_stands_only_where_its_seed_puts_it(name):
    """MuJoCo builds a per-seed thing (layout `choices`) at the seed's place only; the camera is told to hide the
    others; the map's spot and region of that name follow it."""
    from rtb.mujoco.camera import hidden_models
    from rtb.mujoco.worlds.layout_world import build

    world = WorldMap.load(name)
    layout = layout_of(world)
    every = {f"choice.{c}.{k}" for c, spec in layout.choices.items() for k in range(len(spec["at"]))}

    def place(n: str) -> str:  # "model/choice.sign.3" (a model), "choice.printer.3_body" (a fixture's box) -> place
        n = n.split("/")[1] if n.startswith("model/") else n
        return ".".join(n.split(".")[:3]).split("_")[0] if n.startswith("choice.") else ""

    for seed in range(4):
        seeded, pick = world.for_seed(seed), chosen(layout, seed)
        model = build(SimpleNamespace(options={}, objects=[]), seeded, seed).compile()
        built = {place(model.geom(i).name) for i in range(model.ngeom)} - {""}
        want = {f"choice.{c}.{k}" for c, k in pick.items()}
        assert built == want, f"seed {seed}"
        assert {place(n) for n in hidden_models(world, seed)} == every - want, f"seed {seed}"
        for c, k in pick.items():
            x, y, _, beside = layout.choices[c]["at"][k]
            assert seeded.region(c).contains([x, y]) and np.allclose(seeded.spot(c), seeded.spot(beside))


MAT_WORLDS = [w for w in WORLDS if layout_of(WorldMap.load(w)).mat is not None]


@pytest.mark.parametrize("name", MAT_WORLDS)
def test_the_mat_has_nothing_over_it_lies_on_no_other_rug_in_one_room_and_is_on_the_robots_graph(name):
    """A flyer lands on the mat and a ground robot parks on it, so nothing may stand over it at any height (the Dock
    check then needs no band of heights), no other rug may lie under it (it is the one orange thing on the floor), it
    stays in one room, and the map's `mat` spot (derived from `layout.mat`, which keeps `clearance_m` like any other
    spot) is joined to the graph a robot's route follows."""
    world = WorldMap.load(name)
    layout = layout_of(world)
    x0, y0, x1, y1 = mat_box(layout)
    lo, hi = np.array([x0, y0]), np.array([x1, y1])
    over = [i for i, q in enumerate(obstacle_polygons(SimpleNamespace(options={}), world, z_range=(0.02, layout.lid_z())))
            if _overlap(q, lo, hi)]
    assert not over, f"{len(over)} obstacles stand over the mat {mat_box(layout)}"
    for rug, (cx, cy, sx, sy, yaw, _) in layout.rugs.items():
        if rug != MAT:
            c, s_ = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
            corners = np.array([(cx + c * dx - s_ * dy, cy + s_ * dx + c * dy)
                                for dx, dy in ((-sx / 2, -sy / 2), (sx / 2, -sy / 2), (sx / 2, sy / 2),
                                               (-sx / 2, sy / 2))])
            assert not _overlap(corners, lo, hi), f"the mat lies on the rug {rug}"
    assert any(rx0 <= x0 and ry0 <= y0 and x1 <= rx1 and y1 <= ry1
               for rx0, ry0, rx1, ry1 in layout.rooms.values()), "the mat is not inside one room"
    assert world.graph.degree(MAT) > 0, "no edge of the robots' graph names the mat"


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


# The scene is built with no robot started (`MujocoPlant.build`): a robot on the real-time host needs no stack for it
@pytest.mark.host
@pytest.mark.parametrize("robot", sorted(CAMERA_CASES))
def test_each_robots_camera_sits_inside_its_own_collision_shape_and_follows_a_swapped_in_robot(robot):
    from rtb.mujoco.plant import MujocoPlant

    path = CAMERA_CASES[robot]
    case = case_for(cached_case(path), robot)
    plant = MujocoPlant()  # no render: these tests draw no frames
    plant.build(case, case.seeds.dev[0])
    # the case's camera follows a swapped-in robot: a kit has its product's camera, or none
    assert ("camera.front" in plant.capabilities) == bool(plant.adapter.sheet.cameras)
    if "camera.front" not in plant.capabilities:
        plant.close()
        return
    import mujoco

    m, d, body = plant.model, plant.data, plant.adapter.camera_body()  # the root, or the link a kit's camera is on

    def shapes(b: int) -> list[int]:
        return [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g])]

    # its body's collision shapes, or where that body is a frame with none (the SO-101's `lens`), the shapes of the
    # body it is fixed to (its camera's housing, `camera_mount`): how far ahead each reaches along the camera's axis
    held = shapes(body) or shapes(int(m.body_parentid[body]))
    mujoco.mj_kinematics(m, d)
    axis = d.xmat[body].reshape(3, 3)[:, 0]  # a kit's first camera looks along its body's +x
    reach = max(float((d.geom_xpos[g] - d.xpos[body]) @ axis + m.geom_rbound[g]) for g in held)
    x = plant.adapter.camera_mount["pos"][0]
    plant.close()
    assert x <= reach, f"{path.stem}/{robot}: camera {x} m forward, collision reaches {reach:.3f} m"
