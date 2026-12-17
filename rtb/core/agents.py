"""Baseline agents. Live agents (Claude Code or Codex, or another project's runtime) connect through the bridge instead.

- `DoNothing` must fail every case: a task that inaction can pass is broken.
- `Reference` is the scripted reference, by the case's `reference.kind`: `RouteReference` drives a base along the
  map (route), `CoverageReference` sweeps a region (coverage), `FetchReference` moves objects with a mobile
  manipulator's arm (fetch). All are privileged: they read the case's `reference` block and the referee's truth (movers
  to pause for, where objects are), which a real agent never sees. They live in rtb/core/references/.
- `LateReference` is the reference after a live agent's cold start (COLD_START_S): every case must still be passed so.
- `RandomAgent` sends random commands from what the body accepts: no case may be won by chance (RoboTHOR's Random). It
  is the random side of a match's gates (runner.py's `gate_match`), a cheater (tests/test_cheaters.py) and what
  `rtb dev chance` runs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..moves import no_move
from .case import Case
from .checks import State
from .commands import VERBS, refuse_reason
from .recorder import Logged, read_commands
from .requests import Item
from .world import WorldMap


class Agent:
    """An in-process agent. `act` returns the commands to send this tick, each a dict as the robot takes it, and the
    answer to the case's question among them as a `Report` (rtb/core/requests.py; an Inspect case's, of which only the
    first the episode takes counts): the episode's side takes that, as it takes the bridge's `report` op, and the robot
    never sees it."""

    name = "agent"
    privileged = False
    # "verbs": RTB's generic verbs; a kit's runs wrap such an agent in the kit's pilot (rtb/kits/pilot.py).
    # "raw": whatever it sends goes to the robot as it is (a replay of a recorded run).
    speaks = "verbs"
    # An agent that `closes` declares itself done by setting `done`, as a client does over the bridge: its episode is
    # judged at that close, or at the limit if it never comes (rtb/core/episode.py), and success does not stop it.
    # A scripted agent does not close: its success is the first time the check holds.
    closes = False
    done = False

    @classmethod
    def looks_for(cls, case: Case) -> dict[str, float]:
        """The entities whose lines of sight from the robot's cameras this agent reads from the truth, each with the
        farthest it looks (m): the engine traces them beside those the case's `in_view` checks need (`Plant.look_for`).
        A scripted solver that looks as a camera would declares its own; the referee knows nothing of it. A client
        outside the process declares none."""
        return {}

    @classmethod
    def escort_for(cls, case: Case) -> str | None:
        """The mover this agent follows on purpose in `case`, which a kit's pilot does not step aside from and keeps up
        with (rtb/kits/): decided by the case alone, so known before the agent has made any plan. None for most."""
        return None

    def reset(self, case: Case, world: WorldMap, obs: dict) -> None:
        pass

    @classmethod
    def prepare(cls, case: Case, world: WorldMap) -> None:
        """Make ready, before the episode's first step, what of the world this agent reads when it is given `case`'s
        task: a later task of several is given on the world's thread in a run in process, where a tick that waits for
        it is the world's lateness (`Reference.reset`). Nothing for most."""

    def give(self, case: Case, world: WorldMap, obs: dict) -> None:
        """The next task is given, as `next_task` says: the agent's close was of the task before, so it is not done
        with this one (`done`), and `next_task` sets it to work. The runner calls this, never `next_task`."""
        self.done = False
        self.next_task(case, world, obs)

    def next_task(self, case: Case, world: WorldMap, obs: dict) -> None:
        """A case with several tasks (`Case.tasks`) has given the next: `case` is the case of that task alone
        (`Case.leg`), and `obs` what the robot reports where it stands. `reset` was given the whole case."""

    def act(self, obs: dict, truth: State | None = None) -> list[dict | Item]:
        return []


class DoNothing(Agent):
    name = "do-nothing"


class ReplayAgent(Agent):
    """Replays a recorded command log (`commands.jsonl`) of a lone solver: each entry is sent at the tick it first
    arrived, as the kind of request it was (`recorder.read_commands`), and a refused one to be refused again.

    MuJoCo is deterministic on one platform, so replaying a run there reproduces its result exactly (a sealed run's
    platform is the world's image: rtb/testing/replay.py).
    An agent's run (over the bridge or a wire) was judged at its close, or at the limit: `closes` replays that too,
    closing at `close_t` (the run's `client_closed_t`) or, with none, letting the limit end it, so the world runs on
    through the claim window as it did.
    """

    name = "replay"
    speaks = "raw"

    def __init__(self, path: str | Path | None = None, log: list[Logged] | None = None, control_dt: float = 0.05,
                 closes: bool = False, close_t: float | None = None):
        log = read_commands(path) if log is None else log
        self.log, self.i, self.half = sorted(log, key=lambda e: e.t), 0, control_dt / 2
        self.closes, self.close_t = closes, close_t

    def reset(self, case, world, obs):
        self.i = 0

    def act(self, obs, truth=None):
        out = []
        while self.i < len(self.log) and self.log[self.i].t < obs["t"] + self.half:
            out.append(self.log[self.i].item)
            self.i += 1
        if self.close_t is not None and obs["t"] + self.half > self.close_t:
            self.done = True
        return out


class Reference(Agent):
    """The case's scripted, privileged reference, chosen by `reference.kind`: route (RouteReference, the default),
    coverage (CoverageReference), fetch (FetchReference, an arm on a base), dock (DockReference, to the world's mat: a
    flyer lands), track (TrackReference, after a mover), push (PushReference, a box along the floor) or inspect
    (InspectReference, looks and answers the case's question), stops (StopsReference, a route by way of places it
    stands at in turn) or crossing (CrossingReference, a route across the ways of people who do not see it). The kinds
    live in rtb/core/references/."""

    name = "reference"
    privileged = True

    @staticmethod
    def kind_of(case: Case) -> type[Agent]:
        from .references import kind  # the references derive from Agent, above

        return kind(case).plays

    @classmethod
    def made_for(cls, case: Case) -> Agent:
        """The case's reference, for its robot: a lone solver's, or one side's of a match (`Case.sides`), which only the
        kinds that drive any robot by its entity can be (`references.Kind.drives_sides`)."""
        from .references import kind

        plays, entity = cls.kind_of(case), case.robot.entity
        if entity == "robot":
            return plays()
        if not kind(case).drives_sides:
            raise ValueError(f"{case.id}: a reference of kind {case.reference.get('kind')!r} drives a lone solver only, "
                             f"not side {entity}")
        return plays(entity)

    @classmethod
    def looks_for(cls, case):
        reach: dict[str, float] = {}
        for leg in case.legs():  # each task's reference looks for its own
            for entity, max_m in cls.kind_of(leg).looks_for(leg).items():
                reach[entity] = max(reach.get(entity, 0.0), max_m)
        return reach

    @classmethod
    def escort_for(cls, case):
        """The first task's kind's (track with `escort`), whose reference the pilot is reset with."""
        leg = case.legs()[0]
        return cls.kind_of(leg).escort_for(leg)

    def reset(self, case, world, obs):
        """The first task's reference, set to work; and each later task's makes ready what of the world it reads
        (`prepare`) now, before the episode's first step, since each is given on the world's thread (`next_task`)."""
        first, *later = case.legs()
        for leg in later:
            self.kind_of(leg).prepare(leg, world)
        self.impl = self.made_for(first)
        self.impl.reset(first, world, obs)

    def next_task(self, case, world, obs):
        """The next task's own reference, from where the robot stands."""
        self.impl = self.made_for(case)
        self.impl.reset(case, world, obs)

    def act(self, obs, truth=None):
        return self.impl.act(obs, truth)


# A live agent's cold start: the seconds before it first moves the robot, while it reads the SDK, connects and looks.
# Of 66 sealed episodes (Claude Code with Sonnet and Opus, and Codex; October 2026), half had moved by 20 s and nine in
# ten by 47 s.
COLD_START_S = 50.0


@dataclass(frozen=True)
class Cold:
    """A `LateReference` before its start: the case and the world its reference will start on."""

    case: Case
    world: WorldMap


@dataclass(frozen=True)
class Started:
    """A `LateReference` driving as the reference does."""


STARTED = Started()
_NEXT: dict[type, frozenset[type]] = {Cold: frozenset({Cold, Started}), Started: frozenset()}


class LateReference(Reference):
    """The reference after a live agent's cold start: it sends nothing for `start_s`, then plans from where things
    are and drives as the reference does. A case it cannot pass within its limit is one that only a scripted pilot
    moving at once can pass (tests/test_cases.py).

    Its `phase` is `Cold` from its reset, a task given while it is cold the one it will start on, and `Started` from its
    first `act` at or after `start_s`; each move is `_to`'s, by its table (`_NEXT`). What it escorts is the case's
    (`escort_for`), started or not."""

    name = "late-reference"

    def __init__(self, start_s: float = COLD_START_S):
        self.start_s = start_s

    def reset(self, case, world, obs):
        """Cold; and what each task's reference reads of the world is made ready now (`prepare`), before the episode's
        first step, the first task's too: its reference is set to work at `start_s`, on the world's thread. The push
        reference's floor, worked out there, made the world 140 to 290 ms late on a Spark."""
        for leg in case.legs():
            self.kind_of(leg).prepare(leg, world)
        self.phase: Cold | Started = Cold(case, world)

    def next_task(self, case, world, obs):
        """The cold start is the first task's alone: by the next, a live agent is long since at work."""
        if isinstance(phase := self.phase, Cold):
            self._to(Cold(case, phase.world))
        else:
            super().next_task(case, world, obs)

    def act(self, obs, truth=None):
        if isinstance(phase := self.phase, Cold):
            if obs["t"] < self.start_s:
                return []
            super().reset(phase.case, phase.world, obs)
            self._to(STARTED)
        return super().act(obs, truth)

    def _to(self, new: Cold | Started) -> None:
        if type(new) not in _NEXT[type(self.phase)]:
            raise no_move("LateReference.phase", self.phase, new)
        self.phase = new


# The share of the reference's pace the house's `paced` level flies at (rtb/core/runner.py's `HOUSE_LEVELS`).
PACED_SHARE = 0.5


class PacedReference(Reference):
    """The case's reference at a share of its pace (`pace`, PACED_SHARE unless given): the same route and verbs, flown by
    the kit's pilot at that share of its speed limits (rtb/kits/pilot.py). A kit's own pace, so only a pilot keeps it,
    and an agent with no pilot is refused it (`kits.pilot.piloted`)."""

    name = "paced-reference"

    def __init__(self, pace: float = PACED_SHARE):
        self.pace = pace


class RandomAgent(Agent):
    """Sends a random command from what the body accepts every half second to two, with random arguments in range, and
    never closes: a body with no idea of the task, moving about the world. The menu is the body's own: a kit's commands
    from its datasheet (at the levels the case allows), or the generic verbs its capabilities allow. A point is
    anywhere in the world's extent and a speed is what a person might ask for; the body refuses or clips what it must.
    Seeded, so a run repeats. It holds the plant only to ask what the body accepts (`_plant`, not a setting). With
    `closes` it is judged as a live agent that never closes is, at the limit and through the hold window, and goes on to
    the limit whether the check held or not (the chance sweep's, rtb/testing/chance.py)."""

    name = "random"
    speaks = "raw"  # a kit's own commands, or the generic verbs, as they are
    SPEED_MPS, TURN_RPS, SPAN_M = 1.0, 1.5, 3.0  # speeds asked for, and the range of an open argument of a sheet
    LOCKS = {"send_emergency_stop"}  # locks the body until a reboot no run has: one draw and the rest of the run is idling

    def __init__(self, plant, seed: int = 0, every_s: tuple[float, float] = (0.5, 2.0), closes: bool = False):
        self._plant = plant
        self.seed, self.every_s, self.closes = seed, every_s, closes

    def reset(self, case, world, obs):
        from ..kits import sheet_for

        self.rng, self.next_t = np.random.default_rng(self.seed), 0.0
        xy = np.array([p[:2] for p in world.spots.values()])
        self.lo, self.hi = xy.min(axis=0) - 0.5, xy.max(axis=0) + 0.5
        sheet = sheet_for(case.robot.name)
        interface = (self._plant.interface(case.robot.entity) or {}) if sheet is not None else {}
        if sheet is not None and "commands" in interface:
            allowed = set(interface["commands"])
            self.menu, self.make = [c for c in sheet.commands if c.name in allowed - self.LOCKS], self._sdk
        else:
            caps = self._plant.capabilities
            self.flyer = "base.flight" in caps
            self.menu = [v for v in VERBS if v != "look" and refuse_reason({"verb": v}, caps) is None]
            if "verbs" in interface:
                self.menu = [v for v in self.menu if v in interface["verbs"]]
            self.make = self._generic
        if not self.menu:
            raise ValueError(f"{case.robot.name} has no supported random actions")

    def act(self, obs, truth=None):
        if obs["t"] + 1e-9 < self.next_t:
            return []
        self.next_t = obs["t"] + self.uniform(*self.every_s)
        return [self.make(self.menu[int(self.rng.integers(len(self.menu)))], obs)]

    def uniform(self, lo: float, hi: float) -> float:
        return float(self.rng.uniform(lo, hi))

    def point(self) -> list[float]:
        """Anywhere in the world's extent (a flyer's at a height too)."""
        return [self.uniform(self.lo[0], self.hi[0]), self.uniform(self.lo[1], self.hi[1])] + (
            [self.uniform(0.3, 2.0)] if self.flyer else [])

    def _generic(self, verb: str, obs: dict) -> dict:
        v, w = self.SPEED_MPS, self.TURN_RPS
        if verb == "move_by_speed":
            cmd = {"vx": self.uniform(-v, v), "vy": self.uniform(-v, v), "yaw_rate": self.uniform(-w, w),
                   "ttl_s": self.uniform(0.3, 2.0)}
            return {"verb": verb, **cmd, **({"vz": self.uniform(-0.5, 0.5)} if self.flyer else {})}
        if verb == "move_to_point":
            return {"verb": verb, **dict(zip("xyz", self.point()))}
        if verb == "follow_path":
            return {"verb": verb, "points": [self.point() for _ in range(int(self.rng.integers(1, 4)))]}
        if verb == "rotate":
            return {"verb": verb, "yaw": self.uniform(-math.pi, math.pi)}
        if verb == "move_hand_to":  # within an arm's reach of where it stands
            x, y, z = (float(c) for c in obs["pose"][:3])
            return {"verb": verb, "x": x + self.uniform(-0.35, 0.35), "y": y + self.uniform(-0.35, 0.35),
                    "z": z + self.uniform(0.05, 0.6)}
        if verb == "grip":
            return {"verb": verb, "close": bool(self.rng.integers(2))}
        return {"verb": verb}  # land, stop, hold

    def _sdk(self, command, obs: dict) -> dict:
        return {"verb": command.name, **{a.name: self._arg(a) for a in command.args}}

    def _arg(self, a):
        """A value for one argument of a kit's command, inside the datasheet's range."""
        if a.choices:
            return a.choices[int(self.rng.integers(len(a.choices)))]
        if a.type == "bool":
            return bool(self.rng.integers(2))
        if a.type == "int":
            return int(self.rng.integers(-5 if a.lo is None else int(a.lo), (5 if a.hi is None else int(a.hi)) + 1))
        span = math.pi if a.unit == "rad" else self.SPAN_M  # a float the sheet leaves open (a position, an angle)
        return self.uniform(-span if a.lo is None else a.lo, span if a.hi is None else a.hi)


@dataclass(frozen=True)
class _AutoHold:
    pass


@dataclass(frozen=True)
class _AutoDelegated:
    delegate: Agent


@dataclass(frozen=True)
class _AutoDrivePending:
    target_xy: tuple[float, float] | None
    target_entity: str | None


@dataclass(frozen=True)
class _AutoDriving:
    pass


@dataclass(frozen=True)
class _AutoApproachJoint:
    entity: str
    target_xy: tuple[float, float] | None
    sent_goto: bool = False
    t0: float | None = None


@dataclass(frozen=True)
class _AutoActuateJoint:
    entity: str
    t0: float


@dataclass(frozen=True)
class _AutoGraspApproach:
    entity: str
    sent_goto: bool = False


@dataclass(frozen=True)
class _AutoGrasping:
    entity: str


_AutoState = (
    _AutoHold
    | _AutoDelegated
    | _AutoDrivePending
    | _AutoDriving
    | _AutoApproachJoint
    | _AutoActuateJoint
    | _AutoGraspApproach
    | _AutoGrasping
)

_AUTO_NEXT: dict[type, frozenset[type]] = {
    _AutoHold: frozenset(),
    _AutoDelegated: frozenset(),
    _AutoDrivePending: frozenset({_AutoDriving}),
    _AutoDriving: frozenset(),
    _AutoApproachJoint: frozenset({_AutoApproachJoint, _AutoActuateJoint}),
    _AutoActuateJoint: frozenset(),
    _AutoGraspApproach: frozenset({_AutoGraspApproach, _AutoGrasping}),
    _AutoGrasping: frozenset(),
}


class AutoAgent(Agent):
    """Universal baseline agent: uses `Reference` when `case.reference` exists, else drives `case.success` directly."""

    name = "auto"
    privileged = True
    speaks = "verbs"

    def __init__(self):
        self._state: _AutoState = _AutoHold()

    def _to(self, state: _AutoState) -> None:
        if type(state) not in _AUTO_NEXT[type(self._state)]:
            raise no_move("AutoAgent", self._state, state)
        self._state = state

    def reset(self, case: Case, world: WorldMap, obs: dict) -> None:
        from .auto_agent import extract_goal

        has_ref = bool(case.reference) or (bool(case.tasks) and all(bool(t.reference) for t in case.tasks))
        if has_ref:
            delegate = Reference()
            delegate.reset(case, world, obs)
            self._state = _AutoDelegated(delegate)
            return

        first_success = case.tasks[0].success if case.tasks else case.success
        goal = extract_goal(first_success)
        if goal is None:
            self._state = _AutoHold()
            return

        def _region_center_xy(region_obj) -> tuple[float, float] | None:
            if hasattr(region_obj, "min") and hasattr(region_obj, "max"):
                return (
                    0.5 * (float(region_obj.min[0]) + float(region_obj.max[0])),
                    0.5 * (float(region_obj.min[1]) + float(region_obj.max[1])),
                )
            if isinstance(region_obj, dict):
                if "min" in region_obj and "max" in region_obj:
                    return (
                        0.5 * (float(region_obj["min"][0]) + float(region_obj["max"][0])),
                        0.5 * (float(region_obj["min"][1]) + float(region_obj["max"][1])),
                    )
                if "center" in region_obj:
                    return (float(region_obj["center"][0]), float(region_obj["center"][1]))
            return None

        goal_kind, goal_params = goal
        if goal_kind == "inside":
            reg = goal_params.get("region")
            target_xy = _region_center_xy(world.regions[reg]) if reg in world.regions else None
            self._state = _AutoDrivePending(target_xy=target_xy, target_entity=None)
        elif goal_kind == "near":
            tgt = goal_params.get("b") or goal_params.get("target") or goal_params.get("spot")
            if isinstance(tgt, str) and tgt in world.spots:
                p = world.spots[tgt]
                self._state = _AutoDrivePending(target_xy=(float(p[0]), float(p[1])), target_entity=None)
            elif isinstance(tgt, str) and tgt in world.regions:
                self._state = _AutoDrivePending(target_xy=_region_center_xy(world.regions[tgt]), target_entity=None)
            elif isinstance(tgt, str):
                self._state = _AutoDrivePending(target_xy=None, target_entity=tgt)
            else:
                self._state = _AutoHold()
        elif goal_kind == "joint_state":
            ent = str(goal_params.get("entity", ""))
            target_xy = None
            for cand in (f"{ent}_front", "approach"):
                if cand in world.spots:
                    p = world.spots[cand]
                    target_xy = (float(p[0]), float(p[1]))
                    break
            if target_xy is None and ent in world.regions:
                target_xy = _region_center_xy(world.regions[ent])
            self._state = _AutoApproachJoint(entity=ent, target_xy=target_xy)
        elif goal_kind == "held":
            ent = str(goal_params.get("entity") or "")
            self._state = _AutoGraspApproach(entity=ent) if ent else _AutoHold()
        else:
            self._state = _AutoHold()

    def next_task(self, case: Case, world: WorldMap, obs: dict) -> None:
        if isinstance(self._state, _AutoDelegated):
            self._state.delegate.next_task(case, world, obs)
            return
        self.reset(case, world, obs)

    def act(self, obs: dict, truth=None) -> list[dict]:
        st = self._state
        if isinstance(st, _AutoDelegated):
            return st.delegate.act(obs, truth)
        if isinstance(st, (_AutoHold, _AutoDriving)):
            return []

        t = float(obs.get("t", 0.0))

        if isinstance(st, _AutoDrivePending):
            txy = st.target_xy
            if txy is None and st.target_entity and truth is not None and st.target_entity in truth.pos:
                p = truth.pos[st.target_entity]
                txy = (float(p[0]), float(p[1]))
            if txy is not None:
                self._to(_AutoDriving())
                return [{"verb": "move_to_point", "x": txy[0], "y": txy[1]}]
            return []

        if isinstance(st, _AutoApproachJoint):
            t0 = t if st.t0 is None else st.t0
            if st.target_xy is not None and not st.sent_goto:
                self._to(_AutoApproachJoint(entity=st.entity, target_xy=st.target_xy, sent_goto=True, t0=t0))
                return [{"verb": "move_to_point", "x": st.target_xy[0], "y": st.target_xy[1]}]
            if st.t0 is None:
                self._to(_AutoApproachJoint(entity=st.entity, target_xy=st.target_xy, sent_goto=st.sent_goto, t0=t0))
            if obs.get("arrived") or (t - t0) > 2.5:
                self._to(_AutoActuateJoint(entity=st.entity, t0=t))
            return []

        if isinstance(st, _AutoActuateJoint):
            handle_pos = None
            if truth is not None:
                if f"{st.entity}/handle" in truth.pos:
                    handle_pos = truth.pos[f"{st.entity}/handle"]
                elif st.entity in truth.pos:
                    handle_pos = truth.pos[st.entity]
            dt = t - st.t0
            cmds: list[dict] = []
            if handle_pos is not None:
                z_lift = float(handle_pos[2]) + min(0.35, 0.08 + 0.14 * dt)
                cmds.append({"verb": "arm_to", "target": [float(handle_pos[0]), float(handle_pos[1]), z_lift]})
            cmds.append({
                "verb": "set_joints",
                "targets": {
                    "shoulder_lift": min(0.9, 0.25 + 0.25 * dt),
                    "elbow_flex": max(-0.8, -0.2 - 0.15 * dt),
                },
            })
            return cmds

        if isinstance(st, _AutoGraspApproach):
            if truth is None or st.entity not in truth.pos:
                return []
            p = truth.pos[st.entity]
            pose = obs.get("pose")
            if pose is not None and math.hypot(float(p[0]) - float(pose[0]), float(p[1]) - float(pose[1])) > 0.35:
                if not st.sent_goto:
                    self._to(_AutoGraspApproach(entity=st.entity, sent_goto=True))
                    return [{"verb": "move_to_point", "x": float(p[0]), "y": float(p[1])}]
                return []
            self._to(_AutoGrasping(entity=st.entity))
            return [
                {"verb": "arm_to", "target": [float(p[0]), float(p[1]), float(p[2]) + 0.05]},
                {"verb": "grip", "close": True},
            ]

        if isinstance(st, _AutoGrasping):
            if truth is None or st.entity not in truth.pos:
                return []
            p = truth.pos[st.entity]
            return [
                {"verb": "arm_to", "target": [float(p[0]), float(p[1]), float(p[2]) + 0.05]},
                {"verb": "grip", "close": True},
            ]

        return []


AGENTS = {"do-nothing": DoNothing, "reference": Reference, "paced-reference": PacedReference, "auto": AutoAgent}
