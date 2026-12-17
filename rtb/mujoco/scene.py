"""Scene assembly: a case's MuJoCo world, markers, loose objects, movers and robots put together in one `MjSpec`.

The order is fixed, because it decides the element order the compiled model has: the world builder's geometry
(`worlds.builder_for(case, world_map).build(case, world_map, seed)`), the region markers, the station the solver
spawns at, if any (rtb/mujoco/stations.py: its board and tray, which no other case has), the loose objects, the
overview camera, the movers as mocap bodies, then the solvers' robots, each attached at its spawn spot under the
prefix of its entity (`prefix_of`: a lone solver's "robot/", a match's "a/" then "b/") with its <option> copied into
the scene. A match is two of one kit (rtb/core/case.py), so the two copies agree on the <option> and none of their
names clash. Scripted peers have their own physical bodies and
controllers. The episode runs their routes through the kit pilots.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco

from ..actors.movers import MoverSet
from ..core.case import Case, RobotSpec
from ..core.world import WorldMap
from .debug_views import add_overview_camera, add_region_markers
from .movers import add_mover_bodies
from .multirate import MultiRateSchedule, compute_multirate, reconcile_options, snapshot_option
from .objects import add_objects
from .robots import adapter_for
from .robots.base import Robot
from .stations import add_station
from .tribology import apply_tribology
from .worlds import builder_for


def prefix_of(entity: str) -> str:
    """What a robot's elements are named under in the compiled model: a lone solver's are "robot/...", a match's
    "a/..." and "b/..."."""
    return f"{entity}/"


@dataclass
class Scene:
    spec: mujoco.MjSpec
    movers: MoverSet
    adapters: dict[str, Robot]  # every robot by entity, built into `spec` and awaiting binding
    schedule: MultiRateSchedule | None = None


def robot_specs(case: Case) -> list[RobotSpec]:
    """The physical bodies in build order. Solver units keep their indices when scripted peers are added."""
    return [*(view.robot for view in case.sides()), *case.scripted]


def assemble(
    case: Case,
    world: WorldMap,
    seed: int,
    *,
    direct_dev: bool = False,
    headless_physics: bool = False,
) -> Scene:
    builder = builder_for(case, world)
    if headless_physics and "place" in world.extra:
        spec = builder.build(case, world, seed, include_visuals=False)
    else:
        spec = builder.build(case, world, seed)
    world_wind = [float(x) for x in spec.option.wind]
    world_density = float(spec.option.density)
    world_viscosity = float(spec.option.viscosity)
    add_region_markers(spec, world)
    add_station(spec, case, world)
    add_objects(spec, case, world, seed)
    add_overview_camera(spec, **builder.overview(world))
    movers = MoverSet(case.movers, world, seed, case.physics)
    add_mover_bodies(spec, movers)
    robots = robot_specs(case)
    adapters: dict[str, Robot] = {}
    snapshots: list[dict] = []
    entity_dts: dict[str, float] = {}
    for robot in robots:
        adapter = _attach(spec, robot, world, case.physics, case.look, direct_dev=direct_dev)
        adapters[robot.entity] = adapter
        snap = snapshot_option(spec)
        snapshots.append(snap)
        entity_dts[robot.entity] = float(snap["timestep"])
    schedule = compute_multirate(entity_dts)
    if len(robots) > 1 and (schedule.is_multirate or len({r.name for r in robots}) > 1):
        reconcile_options(spec, snapshots, schedule.dt_base_s)
    for entity, adapter in adapters.items():
        adapter.step_divider = schedule.dividers[entity]
    if any(abs(v) > 1e-12 for v in world_wind):
        spec.option.wind = world_wind
        if world_density > 0.0:
            spec.option.density = world_density
        if world_viscosity > 0.0:
            spec.option.viscosity = world_viscosity
    apply_tribology(spec, case, world, robots, seed, adapters=adapters)
    if case.physics == "calibrated":
        # Preserve Microduck's RL-trained solver dynamics (ELLIPTIC+impratio=10 tips its passive-backlash feet)
        has_microduck = any(r.name == "microduck" for r in robots)
        if not has_microduck:
            # Isotropic elliptic friction cones, anti-ooze frictional impedance ratio, and converged pinch contacts
            spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
            if float(spec.option.impratio) < 10.0:
                spec.option.impratio = 10.0
            if int(spec.option.noslip_iterations) < 3:
                spec.option.noslip_iterations = 3
        if int(spec.option.iterations) < 35:
            spec.option.iterations = 35
    return Scene(spec, movers, adapters, schedule)


def _attach(
    spec: mujoco.MjSpec,
    robot: RobotSpec,
    world: WorldMap,
    physics: str,
    look: str,
    *,
    direct_dev: bool = False,
) -> Robot:
    adapter = adapter_for(robot.name, robot.options, direct_dev=direct_dev)
    adapter.physics = physics  # select the body model before building it
    adapter.look = look  # its cameras' model, which `camera_config` reads
    spawn = robot.start(world)  # z is 0 unless the spot gives a height
    adapter.build(spec, prefix_of(robot.entity), (spawn[0], spawn[1], spawn[2]), robot.yaw)
    return adapter
