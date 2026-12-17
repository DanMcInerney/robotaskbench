"""Inaction without physics: would a robot that does nothing pass this case? (`DoNothing` must fail every case: a task
that inaction can pass is broken. This answers it for a (case, robot, seed) in milliseconds.)

A robot that does nothing stays where it spawned. So the verdict depends only on its spawn pose and footprint, the
movers' seeded behaviour around a robot that stands still, the case's objects where the seed puts them, and the case's
checks. This module runs the referee itself (rtb/core/referee.py: the success check) over
exactly that, on no engine:
- The robot is frozen at its resting facts (`Resting`): where it stands, its footprint radius and vertical extent, its
  hand, a flyer's motors-stopped. They come from one MuJoCo reset with no step (`resting_facts`), kept per robot,
  options and spawn, whatever the seed; nothing is simulated.
- The movers are the real `MoverSet` (rtb/actors), stepped around the frozen robot at the plant's 50 Hz on the plant's
  own clock (the physics step's accumulated time, the control tick's end, the ticker's rule), so a schedule time falls
  on the same tick it does in the plant. A mover that comes up to a robot that stands still yields to it, as it does
  there.
- Objects are at their seeded starts (rtb/core/placement.py), and a mover touches the robot when their footprints
  overlap.
- The cameras stay where they were at the reset (LeKiwi's wrist camera with its arm at rest), and every line of sight
  from them is taken as clear: `in_view` holds whenever the entity is in a camera's field and within reach, which is
  at least as often as it does in the plant, so a verdict that nothing passes stays sound. (A check that rewards not
  seeing something, `not: in_view`, would be under-approximated by the run; its outlook below stays MAYBE.)

Cheap by looking at the check tree first. A leaf that names only the robot and the objects is constant, so it is
evaluated once: an `all` with such a leaf that is false can never hold, nor can a `held_for`, `then` or `ever` of
something that cannot. A success check that can never hold is not evaluated, and a mover that only it names is not
stepped. What is left runs on the real referee, with the movers it reads stepped: those its checks name, a question's
answers as well as the success check, since it evaluates every answer every tick. A check that names no mover runs for
as long as its timers can change the outcome (its `held_for` and `after` seconds); one that names movers runs until it
succeeds, until the movers have all come to rest and the timers have run out, or the limit.

Limits. It sees what a robot that stands still and that nobody touches would show, and only that. What only the
physics do-nothing sees (tests/test_cases.py, on a representative pair and LeKiwi's h1-push in `rtb dev test`, on
every seed of every pair under RTB_SWEEP=1):
- a walking robot (the K1) that drifts or sways while it stands, and a flyer that settles;
- a body or an object pushed by someone: a person or a ball walking through the robot, or into an object, which then
  moves; an object that rolls or settles after its start;
- contacts as the engine reports them: here only a mover whose footprint overlaps the robot's touches it.
`rtb dev gates` still runs the physics do-nothing on every dev seed when a case is admitted.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..actors.movers import MoverSet
from ..core import checks as C
from ..core.case import Case
from ..core.checks import State, entities_in
from ..core.placement import object_starts
from ..core.referee import Referee
from ..core.world import WorldMap

CONTROL_DT = 0.05  # the episode's control tick (rtb/core/episode.py)
SETTLED_TICKS = 500  # mover ticks (10 s) that movers with nothing left to do must stand still to count as settled

NEVER, MAYBE, ALWAYS = "never", "maybe", "always"  # a check on a frozen robot: holds on no tick, on some, on every one


@dataclass(frozen=True)
class Resting:
    """The facts of a robot standing at its spawn, as the plant's first truth reports them (no step taken)."""

    pos: tuple[float, float, float]
    radius: float
    zspan: tuple[float, float]
    timestep: float  # the physics step (s): it sets the clock the movers and the referee are sampled on
    mover_dt: float  # the plant's mover period (s)
    hand: tuple[float, float, float] | None = None  # an arm's hand point
    # the truth's robot facts (`robots`: motors_stopped for a flyer, and so on), and the robot cameras' views (`cameras`)
    extra: dict = field(default_factory=dict)
    mover_zspan: dict = field(default_factory=dict)  # each mover's vertical extent, as the plant reports it


_FACTS: dict[tuple, Resting] = {}
_WORLDS: dict[str, WorldMap] = {}


def _world(name: str) -> WorldMap:
    if name not in _WORLDS:
        _WORLDS[name] = WorldMap.load(name)  # read-only: `for_seed` copies
    return _WORLDS[name]


def resting_facts(case: Case, seed: int) -> Resting:
    """The robot's resting facts from one MuJoCo reset without a step, kept for every seed of the same robot, options
    and spawn (a spawn that is a per-seed thing of the world is kept per seed)."""
    r = case.robot
    per_seed = r.spawn in _world(case.world).per_seed
    movers = tuple((m.name, m.kind, m.radius) for m in case.movers)  # their footprints are part of the truth too
    key = (case.world, r.name, r.spawn, r.offset, r.yaw, repr(sorted(r.options.items())), movers,
           seed if per_seed else None)
    if key not in _FACTS:
        from ..engines import plant_factory  # MuJoCo comes in only here
        from ..mujoco.plant import MOVER_DT

        plant = plant_factory(case)()
        try:
            plant.build(case, seed)  # no robot started: a kit's firmware and programs play no part in standing still
            s = plant.truth()
            views = plant.sight_views()  # whatever the case's checks: the facts serve every case with this robot
            _FACTS[key] = Resting(
                pos=tuple(float(v) for v in s.pos["robot"]), radius=float(s.radius["robot"]),
                zspan=tuple(float(v) for v in s.zspan["robot"]), timestep=float(plant.model.opt.timestep),
                mover_dt=MOVER_DT, hand=tuple(float(v) for v in s.pos["hand"]) if "hand" in s.pos else None,
                extra={**{k: v for k, v in s.extra.items() if k == "robots"},
                       **({"cameras": views} if views is not None else {})},
                mover_zspan={m.name: tuple(s.zspan[m.name]) for m in case.movers})
        finally:
            plant.close()
    return _FACTS[key]


# ------------------------------------------------------------------------------------------------- the check tree


def _parts(check) -> list:
    """The compiled checks directly under a combinator."""
    if isinstance(check, C._If):
        return [p for p in (check.cond, check.then, check.else_) if p is not None]
    if isinstance(check, C._On):
        return [check.trigger, check.then]
    if hasattr(check, "parts"):
        return list(check.parts)
    return [check.part] if hasattr(check, "part") else []


def _entities(leaf) -> list[str]:
    """The entity names a compiled leaf reads."""
    if isinstance(leaf, (C._Near, C._Contact, C._Follows, C._Separation, C._Relative)):
        return [leaf.a, leaf.b]
    if isinstance(leaf, C._OnTop):
        return [leaf.entity, leaf.base]
    if isinstance(leaf, C._Covered):
        return [leaf.tracker.entity]
    if isinstance(leaf, C._Held):
        out = [leaf.entity]
        if getattr(leaf, "by", None):
            out.append(leaf.by)
        return out
    return [leaf.entity] if hasattr(leaf, "entity") else []  # motors_stopped names a robot, after names nothing


def _flip(v: str) -> str:
    return {NEVER: ALWAYS, ALWAYS: NEVER}.get(v, MAYBE)


def _outlook(check, s: State, movers: set[str]) -> str:
    """What the check can do while the robot stands still: NEVER holds, holds on every tick (ALWAYS), or MAYBE some
    (it needs time or a mover). A claim of NEVER or ALWAYS is sound; MAYBE is not a claim. A leaf over entities that
    stand still is constant, so one evaluation on `s` settles it."""
    if isinstance(check, C._All):
        v = [_outlook(p, s, movers) for p in check.parts]
        return NEVER if NEVER in v else ALWAYS if all(x == ALWAYS for x in v) else MAYBE
    if isinstance(check, (C._Any, C._Fallback)):
        v = [_outlook(p, s, movers) for p in check.parts]
        return ALWAYS if ALWAYS in v else NEVER if all(x == NEVER for x in v) else MAYBE
    if isinstance(check, C._Count):
        v = [_outlook(p, s, movers) for p in check.parts]
        always_n = sum(1 for x in v if x == ALWAYS)
        possible_n = sum(1 for x in v if x != NEVER)
        if check.at_least is not None and possible_n < check.at_least:
            return NEVER
        if check.at_most is not None and always_n > check.at_most:
            return NEVER
        if all(x in (ALWAYS, NEVER) for x in v):
            ok = (check.at_least is None or always_n >= check.at_least) and (
                check.at_most is None or always_n <= check.at_most
            )
            return ALWAYS if ok else NEVER
        return MAYBE
    if isinstance(check, C._If):
        cv = _outlook(check.cond, s, movers)
        if cv == ALWAYS:
            return _outlook(check.then, s, movers)
        if cv == NEVER:
            return _outlook(check.else_, s, movers) if check.else_ is not None else ALWAYS
        return MAYBE
    if isinstance(check, C._On):
        tv = _outlook(check.trigger, s, movers)
        if tv == NEVER:
            return NEVER
        return _outlook(check.then, s, movers) if tv == ALWAYS else MAYBE
    if isinstance(check, C._Not):
        return _flip(_outlook(check.part, s, movers))
    if isinstance(check, C._Never):  # holds until its part first holds
        return _flip(_outlook(check.part, s, movers))
    if isinstance(check, C._Always):
        return _outlook(check.part, s, movers)
    if isinstance(check, C._Ever):
        v = _outlook(check.part, s, movers)
        return v if v in (NEVER, ALWAYS) else MAYBE
    if isinstance(check, (C._HeldFor, C._Then)):  # needs every part, in time
        return NEVER if any(_outlook(p, s, movers) == NEVER for p in _parts(check)) else MAYBE
    if isinstance(check, (C._After, C._AtRest)) or not movers.isdisjoint(_entities(check)):
        return MAYBE  # time, or a mover
    if isinstance(check, C._InView) and check(s):
        return MAYBE  # in the field, but its line of sight is only taken to be clear
    # a constant leaf: inside, near, contact, on_top, motors_stopped, covered, in_view, follows, held, aligned, joint_state
    return ALWAYS if check(s) else NEVER


def _timers(check) -> float:
    """Seconds in a compiled check's `held_for` and `after`: past their sum a frozen state cannot change its outcome."""
    own = check.seconds if isinstance(check, (C._HeldFor, C._After)) else 0.0
    return own + sum(_timers(p) for p in _parts(check))


def _nodes(check) -> int:
    return 1 + sum(_nodes(p) for p in _parts(check))


# ------------------------------------------------------------------------------------------------- the clock


def _clock(resting: Resting, limit_s: float):
    """The plant's clock as it runs: the physics-step index at the end of each control tick, and the step at which
    each mover tick fires, over the accumulated step times (so a schedule time that falls between two sums lands on
    the tick it does in the plant: rtb/mujoco/plant.py `step`, rtb/core/schedule.py `Ticker`)."""
    n, t = 0, 0.0
    while t < limit_s - 1e-9:  # Side.over, with its rounding
        t = round(t + CONTROL_DT, 9)
        n += 1
    h = resting.timestep
    times = np.concatenate(([0.0], np.cumsum(np.full(int((n * CONTROL_DT + 1.0) / h) + 2, h))))  # d.time per step
    targets = np.cumsum(np.full(n, CONTROL_DT))  # `t_target += dt`
    ends = np.searchsorted(times + 0.5 * h, targets, side="right")  # steps run while d.time + h/2 <= t_target
    due = np.concatenate(([0.0], np.cumsum(np.full(int(times[ends[-1]] / resting.mover_dt) + 2, resting.mover_dt))))
    fires = np.searchsorted(times + 1e-9, due, side="left")  # the first step with `t + 1e-9 >= next`
    return times, ends, fires


# ------------------------------------------------------------------------------------------------- the check


def inaction(case: Case, seed: int, resting: Resting | None = None, *, exhaustive: bool = False) -> dict:
    """The referee's verdict on a robot that does nothing, as the fields of an episode result: success,
    time_to_success_s and score, from the robot frozen at `resting` (default: `resting_facts`). `exhaustive`
    takes none of the shortcuts: the check, and every mover it or the case's answers name, to the limit or the
    success."""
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
    """The state with nothing moving: the frozen robot, the objects at their starts, no mover yet. The entities the
    in_view checks look for (`sighted`) have their extents and every line of sight to them clear, as the plant would
    report them (rtb/mujoco/sight.py) with nothing in the way."""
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
    """Nothing left for any of these movers to do: no path, no wandering, the schedule used up; or still waiting for
    the robot to come up, which a resting robot never does once it has not."""
    return all(m.waiting or (not m.walker.path and not m.spec.wander and m.goals.schedule_i >= len(m.spec.schedule))
               for m in movers)


def _run(case, seed, world, resting, referee, still, named, horizon) -> None:
    """Tick the referee as the episode does, until it succeeds or the limit; with no mover named, only as long as
    `horizon` seconds; with movers, until they have come to rest and `horizon` seconds have passed since. Without a
    horizon (exhaustive), to the limit."""
    movers = MoverSet(case.movers, world, seed)  # each keeps its own generator, keyed by its place in the case
    movers.movers = [m for m in movers.movers if m.name in named]
    limit_s = referee.limit_s
    limit = limit_s if horizon is None or named else min(limit_s, horizon + CONTROL_DT)
    times, ends, fires = _clock(resting, limit)
    robot_xy, radius = np.array(resting.pos[:2], float), resting.radius
    zspan = {**still.zspan, **{n: resting.mover_zspan[n] for n in named}}
    radii = {**still.radius, **movers.radii()}
    mover_i, calm, last_change = 0, 0, 0.0
    for end in ends:
        while fires[mover_i] < end:  # the mover ticks that ran during this control tick
            idle = _idle(movers)
            before = [m.pos for m in movers] if idle else []
            movers.step(float(times[fires[mover_i]]), resting.mover_dt, [(robot_xy, radius)])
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
