"""A case's MuJoCo world, stations, loose objects, movers and robots put together in one `MjSpec`. The order is fixed,
because it decides the compiled model's: the world's geometry, the stations, the loose objects, the movers as mocap
bodies, then each robot at its spawn under its entity's prefix, with its <option> copied into the scene.
"""

from __future__ import annotations

import mujoco

from ..actors.movers import MoverSet
from ..core.case import Case, RobotSpec
from ..core.placement import may_start
from ..core.world import WorldMap
from ..places import compiler
from .friction import pair_up
from .movers import add_mover_bodies, body_name
from .multirate import common_step, options_of, reconcile
from .objects import add_objects, objects_present
from .robots.base import Robot
from .stations import add_station


def prefix_of(entity: str) -> str:
    """What a robot's elements are named under in the compiled model: "robot/", or a match's "a/" and "b/"."""
    return f"{entity}/"


def step_divider_of(entity: str) -> str:
    """The compiled model's number for how many physics steps a robot's own is (multirate.py)."""
    return prefix_of(entity) + "step_divider"


def robot_specs(case: Case) -> list[RobotSpec]:
    """The physical bodies in build order: the solvers' keep their indices when scripted peers are added."""
    return [*(view.robot for view in case.sides()), *case.scripted]


def assemble(case: Case, world: WorldMap, seed: int, movers: MoverSet, adapters: dict[str, Robot]) -> mujoco.MjSpec:
    """`adapters`: every robot by entity, which is built into the scene."""
    spec = compiler.build(world, seed)
    world_wind = [float(x) for x in spec.option.wind]
    world_density = float(spec.option.density)
    world_viscosity = float(spec.option.viscosity)
    add_station(spec, case, world)
    add_objects(spec, case, world, seed)
    add_mover_bodies(spec, movers)
    for m in movers:  # people, pets and cars pass through loose things and leave them lying; a held knife still touches
        for o in objects_present(case, seed) if m.kind != "object" else ():
            if o.shape != "knife":
                spec.add_exclude(bodyname1=body_name(m.name), bodyname2=f"object/{o.name}")
    steps, options = [], []
    for robot in robot_specs(case):
        x, y, z = robot.start(world)  # z is 0 unless the spot gives a height
        adapters[robot.entity].build(spec, prefix_of(robot.entity), (x, y, z), robot.yaw)
        steps.append(spec.option.timestep)
        options.append(options_of(spec))
    spec.option.timestep, dividers = common_step(steps)
    reconcile(spec, options)
    for entity, divider in zip(adapters, dividers):
        spec.add_numeric(name=step_divider_of(entity), data=[divider])
    if any(abs(v) > 1e-12 for v in world_wind):
        spec.option.wind = world_wind
        if world_density > 0.0:
            spec.option.density = world_density
        if world_viscosity > 0.0:
            spec.option.viscosity = world_viscosity
    pair_up(spec, adapters, may_start(case, world))
    for site in spec.sites:  # a place that only RTB measures by: MuJoCo draws those of groups 0 to 2, as coloured balls
        site.group = max(site.group, 4)
    if not any(robot.own_contacts for robot in adapters.values()):
        # round friction cones, and a grip that is worked out until it holds instead of creeping
        spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        spec.option.impratio = max(10.0, spec.option.impratio)
        spec.option.noslip_iterations = max(3, spec.option.noslip_iterations)
    spec.option.iterations = max(35, spec.option.iterations)
    return spec
