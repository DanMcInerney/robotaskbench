"""Would a robot that does nothing pass a case? The referee itself (rtb/core/referee.py), over a robot frozen where it
spawned, the case's objects at their seeded starts and its real movers stepped around it, on the plant's clock and with
no engine: milliseconds for a (case, robot, seed).

A line of sight is taken as clear, so `in_view` holds at least as often as in the plant, and a verdict that nothing
passes is sound. What only physics sees (a walker that drifts, a body or a thing that someone pushes) is
tests/test_cases.py's do-nothing.

A check that can never hold for a robot that stands still is not evaluated, and a mover that only it names is not
stepped. A run ends once nothing can change."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from rtb.actors.movers import MoverSet
from rtb.core import checks as C
from rtb.core.case import Case
from rtb.core.checks import State, entities_in
from rtb.core.placement import object_starts
from rtb.core.referee import Referee
from rtb.core.world import WorldMap
from rtb.engines import plant_factory
from rtb.mujoco.plant import MOVER_DT

CONTROL_DT = 0.05  # the episode's control tick (rtb/core/episode.py)
SETTLED_TICKS = 500  # mover ticks (10 s) that movers with nothing left to do must stand still to count as settled

NEVER, MAYBE, ALWAYS = "never", "maybe", "always"  # a check on a frozen robot: holds on no tick, on some, on every one


@dataclass(frozen=True)
class Resting:
    """The facts of a robot standing at its spawn, as the plant's first truth reports them."""
    pos: tuple[float, float, float]
    radius: float
    zspan: tuple[float, float]
    timestep: float  # the physics step (s)
    hand: tuple[float, float, float] | None = None
    extra: dict = field(default_factory=dict)  # the robot's facts (motors_stopped, ...) and its cameras' views
    mover_zspan: dict = field(default_factory=dict)


_FACTS: dict[tuple, Resting] = {}
_WORLDS: dict[str, WorldMap] = {}


def _world(name: str) -> WorldMap:
    if name not in _WORLDS:
        _WORLDS[name] = WorldMap.load(name)  # read-only: `for_seed` copies
    return _WORLDS[name]


def resting_facts(case: Case, seed: int) -> Resting:
    """From one MuJoCo reset without a step, kept for every seed of the same robot, options and spawn."""
    r = case.robot
    per_seed = r.spawn in _world(case.world).per_seed
    movers = tuple((m.name, m.kind, m.radius) for m in case.movers)  # their footprints are part of the truth too
    key = (case.world, r.name, r.spawn, r.offset, r.yaw, repr(sorted(r.options.items())), movers,
           seed if per_seed else None)
    if key not in _FACTS:
        plant = plant_factory(case)()
        try:
            plant.build(case, seed)  # no robot started: a kit's firmware and programs play no part in standing still
            s = plant.truth()
            views = plant.sight_views()
            _FACTS[key] = Resting(
                pos=tuple(float(v) for v in s.pos["robot"]), radius=float(s.radius["robot"]),
                zspan=tuple(float(v) for v in s.zspan["robot"]), timestep=float(plant.model.opt.timestep),
                hand=tuple(float(v) for v in s.pos["hand"]) if "hand" in s.pos else None,
                extra={**{k: v for k, v in s.extra.items() if k == "robots"},
                       **({"cameras": views} if views is not None else {})},
                mover_zspan={m.name: tuple(s.zspan[m.name]) for m in case.movers})
        finally:
            plant.close()
    return _FACTS[key]


# ------------------------------------------------------------------------------------------------------- the check tree
def _entities(leaf) -> list[str]:
    """The entity names a compiled leaf reads."""
    return [entity for name in leaf.names if (entity := getattr(leaf, name, None))]


def _flip(v: str) -> str:
    return {NEVER: ALWAYS, ALWAYS: NEVER}.get(v, MAYBE)


def _outlook(check, s: State, movers: set[str]) -> str:
    """What the check can do while the robot stands still: hold NEVER, on every tick (ALWAYS), or MAYBE on some. NEVER
    and ALWAYS are sound."""
    if isinstance(check, C._All):
        v = [_outlook(p, s, movers) for p in check.parts]
        return NEVER if NEVER in v else ALWAYS if all(x == ALWAYS for x in v) else MAYBE
    if isinstance(check, C._Any):
        v = [_outlook(p, s, movers) for p in check.parts]
        return ALWAYS if ALWAYS in v else NEVER if all(x == NEVER for x in v) else MAYBE
    if isinstance(check, C._Count):
        v = [_outlook(p, s, movers) for p in check.parts]
        always, never = v.count(ALWAYS), v.count(NEVER)
        return ALWAYS if always >= check.at_least else NEVER if len(v) - never < check.at_least else MAYBE
    if isinstance(check, C._Not):
        return _flip(_outlook(check.part, s, movers))
    if isinstance(check, C._Always):  # with `turns` `never`: holds until its part first holds
        v = _outlook(check.part, s, movers)
        return _flip(v) if check.turns else v
    if isinstance(check, C._Ever):
        v = _outlook(check.part, s, movers)
        return v if v in (NEVER, ALWAYS) else MAYBE
    if isinstance(check, (C._HeldFor, C._Then)):  # needs every part, in time
        return NEVER if any(_outlook(p, s, movers) == NEVER for p in check.parts) else MAYBE
    if isinstance(check, (C._After, C._AtRest)) or not movers.isdisjoint(_entities(check)):
        return MAYBE  # time, or a mover
    if isinstance(check, C._InView) and check(s):
        return MAYBE  # in the field, but its line of sight is only taken to be clear
    return ALWAYS if check(s) else NEVER  # a leaf over what stands still is constant


def _timers(check) -> float:
    """Seconds in a check's `held_for` and `after`: past their sum a frozen state can't change its outcome."""
    own = check.seconds if isinstance(check, (C._HeldFor, C._After)) else 0.0
    return own + sum(_timers(p) for p in check.parts)


def _nodes(check) -> int:
    return 1 + sum(_nodes(p) for p in check.parts)


# -------------------------------------------------------------------------------------------------------------- the run
def _clock(resting: Resting, limit_s: float):
    """The plant's accumulated step times, the step at the end of each control tick, and the step at which each mover
    tick fires: a schedule's time falls on the tick it does in the plant."""
    n, t = 0, 0.0
    while t < limit_s - 1e-9:  # Side.over, with its rounding
        t = round(t + CONTROL_DT, 9)
        n += 1
    h = resting.timestep
    times = np.concatenate(([0.0], np.cumsum(np.full(int((n * CONTROL_DT + 1.0) / h) + 2, h))))  # d.time per step
    targets = np.cumsum(np.full(n, CONTROL_DT))  # `t_target += dt`
    ends = np.searchsorted(times + 0.5 * h, targets, side="right")  # steps run while d.time + h/2 <= t_target
    due = np.concatenate(([0.0], np.cumsum(np.full(int(times[ends[-1]] / MOVER_DT) + 2, MOVER_DT))))
    fires = np.searchsorted(times + 1e-9, due, side="left")  # the first step with `t + 1e-9 >= next`
    return times, ends, fires


def inaction(case: Case, seed: int, resting: Resting | None = None, *, exhaustive: bool = False) -> dict:
    """Success, time_to_success_s and score, as an episode's result has them. `exhaustive` takes no shortcut."""
    resting = resting or resting_facts(case, seed)
    world = _world(case.world).for_seed(seed)
    dynamic = {m.name for m in case.movers}
    referee, probe = Referee(case, world, seed), Referee(case, world, seed)  # the probe only answers `_outlook`
    still = _still_state(case, world, seed, resting, referee.sighted)

    if exhaustive or _outlook(probe.success, still, dynamic) != NEVER:
        # the movers the referee reads: the success check's, and a question's answers', which it evaluates every tick
        named = {e for tree in referee.trees for e in entities_in(tree)} & dynamic
        horizon = None if exhaustive else _timers(referee.success) + CONTROL_DT * (4 + _nodes(referee.success))
        _run(case, seed, world, resting, referee, still, named, horizon)
    r = referee.result()
    return {"success": r["success"], "time_to_success_s": r["time_to_success_s"], "score": r["score"]}


def _still_state(case: Case, world: WorldMap, seed: int, resting: Resting, sighted=()) -> State:
    """Nothing moving, and no mover yet. The things an `in_view` looks for (`sighted`) are in clear sight."""
    pos = {"robot": np.array(resting.pos, float)}
    if resting.hand is not None:
        pos["hand"] = np.array(resting.hand, float)
    for name, (x, y, z, _) in object_starts(case, world, seed).items():
        pos[name] = np.array([x, y, z], float)
    spans = {**{o.name: o.zspan(float(pos[o.name][2])) for o in case.objects if o.name in pos},
             **resting.mover_zspan}
    extra = dict(resting.extra)
    if "cameras" in extra:
        extra["sight"] = {n: {"span": spans[n], "clear": {cam: [True, True, True] for cam in extra["cameras"]}}
                          for n in sighted if n in spans}
    return State(t=0.0, pos=pos, radius={"robot": resting.radius}, engine_contacts=True,
                 zspan={"robot": resting.zspan}, extra=extra)


def _idle(movers) -> bool:
    """Nothing left for any of these movers to do, or they wait for a robot that will never come up."""
    return all(m.waiting or (not m.walker.path and not m.spec.wander and m.goals.schedule_i >= len(m.spec.schedule))
               for m in movers)


def _run(case, seed, world, resting, referee, still, named, horizon) -> None:
    """Tick the referee as the episode does, until it succeeds or the limit, or with a `horizon` until that many
    seconds after the last named mover came to rest."""
    movers = MoverSet(case.movers, world, seed)  # each keeps its own generator, keyed by its place in the case
    movers.movers = [m for m in movers.movers if m.name in named]
    limit_s = referee.limit_s
    limit = limit_s if horizon is None or named else min(limit_s, horizon + CONTROL_DT)
    times, ends, fires = _clock(resting, limit)
    robot_at, radius = np.array(resting.pos, float), resting.radius
    zspan = {**still.zspan, **{n: resting.mover_zspan[n] for n in named}}
    radii = {**still.radius, **movers.radii()}
    mover_i, calm, last_change = 0, 0, 0.0
    for end in ends:
        while fires[mover_i] < end:  # the mover ticks that ran during this control tick
            idle = _idle(movers)
            before = [m.pos for m in movers] if idle else []
            movers.step(float(times[fires[mover_i]]), MOVER_DT, [(robot_at, radius)])
            calm = calm + 1 if idle and all(np.array_equal(b, m.pos) for b, m in zip(before, movers)) else 0
            mover_i += 1
        t = float(times[end])
        if calm == 0:
            last_change = t
        s = State(t=t, pos={**still.pos, **movers.positions()}, radius=radii, engine_contacts=True, zspan=zspan,
                  extra=still.extra)
        for name in named:  # the engine's contact for a frozen robot: a mover whose footprint overlaps it
            if s.gap("robot", name) <= 0.0:
                s.contacts.add(frozenset(("robot", name)))
        referee.update(s)
        if referee.done or (horizon is not None and named and calm >= SETTLED_TICKS and t - last_change > horizon):
            return
