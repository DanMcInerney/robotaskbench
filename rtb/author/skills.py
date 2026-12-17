"""Privileged authoring skills for writing concise (~10-line) task-owned references.

Every skill executes strictly through RTB's pilot verbs (`move_to_point`, `follow_path`, `move_hand_to`, `grip`,
`look_at`, `hold`) and delegates to RTB's battle-tested reference primitives (`RouteReference`, `FetchReference`,
`StationReference`). Solvers never get access to `rtb.author`.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any

from ..core.agents import Agent
from ..core.blocks import ARM
from ..core.case import Case, ObjectSpec
from ..core.checks.reach import holds
from ..core.references.arm import FetchReference
from ..core.references.route import DockReference, Leg, RouteReference
from ..core.references.station import StationReference
from ..core.world import Region, WorldMap
from ..moves import no_move


@dataclass(frozen=True)
class Skill:
    """One high-level skill step yielded by `AuthorReference.plan(scene)`."""

    kind: str
    params: dict[str, Any]
    hold_s: float = 0.0


class _Skills:
    """Namespace of composable authoring skills (`from rtb.author import skills`)."""

    @staticmethod
    def go(spot: str, *, clear_m: float = 0.15, z: float | None = None, hold_s: float = 0.0) -> Skill:
        params: dict[str, Any] = {"kind": "route", "goal": spot, "clear_m": clear_m}
        if z is not None:
            params["z"] = float(z)
        return Skill("route", params, hold_s=float(hold_s))

    @staticmethod
    def dock(*, goal: str = "mat", hold_s: float = 0.0) -> Skill:
        return Skill("dock", {"kind": "dock", "goal": goal}, hold_s=float(hold_s))

    @staticmethod
    def pickup(thing: str, *, via: str | dict[str, str], face: float | dict[str, float],
               hold_s: float = 0.0, **arm_overrides) -> Skill:
        return Skill("fetch", {"kind": "fetch", **ARM, **arm_overrides, "steps": [{"pick": thing, "via": via, "face": face}]},
                     hold_s=float(hold_s))

    @staticmethod
    def place(thing: str, region: str, *, via: str, face: float, set_down: bool = True,
              hold_s: float = 0.0, **arm_overrides) -> Skill:
        step = {"place": region, "object": thing, "via": via, "face": face, "set_down": set_down}
        return Skill("fetch", {"kind": "fetch", **ARM, **arm_overrides, "steps": [step]}, hold_s=float(hold_s))

    @staticmethod
    def carry(thing: str, region: str, *, pick_via: str | dict[str, str], pick_face: float | dict[str, float],
              drop_via: str, drop_face: float, set_down: bool = True, hold_s: float = 0.0, **arm_overrides) -> Skill:
        steps = [
            {"pick": thing, "via": pick_via, "face": pick_face},
            {"place": region, "object": thing, "via": drop_via, "face": drop_face, "set_down": set_down},
        ]
        return Skill("fetch", {"kind": "fetch", **ARM, **arm_overrides, "steps": steps}, hold_s=float(hold_s))

    @staticmethod
    def station_find(thing: str, *, hold_s: float = 0.0) -> Skill:
        return Skill("station", {"kind": "station", "find": thing}, hold_s=float(hold_s))

    @staticmethod
    def station_pickup(thing: str, *, hold_s: float = 0.0) -> Skill:
        return Skill("station", {"kind": "station", "pickup": thing}, hold_s=float(hold_s))

    @staticmethod
    def station_place(thing: str, tray: str, *, hold_s: float = 0.0) -> Skill:
        return Skill("station", {"kind": "station", "place": thing, "tray": tray}, hold_s=float(hold_s))

    @staticmethod
    def wait(seconds: float) -> Skill:
        return Skill("wait", {"seconds": float(seconds)})

    @staticmethod
    def cmd(command: dict[str, Any]) -> Skill:
        return Skill("cmd", {"command": dict(command)})


skills = _Skills()


class AuthorScene:
    """Privileged scene query object passed to `AuthorReference.plan(scene)`."""

    def __init__(self, case: Case, world: WorldMap):
        self.case = case
        self.world = world

    def things(self, *, tag: str | None = None, name: str | None = None) -> list[ObjectSpec]:
        out = list(self.case.objects)
        if tag is not None:
            out = [o for o in out if tag in o.tags]
        if name is not None:
            out = [o for o in out if o.name == name]
        return out

    def region(self, name: str) -> Region:
        return self.world.region(name)

    def spot(self, name: str):
        return self.world.spot(name)


def _skill_done(skill: Skill, delegate: Agent, obs: dict, truth) -> bool:
    """Detect completion of a delegated RTB reference skill."""
    if skill.kind in ("route", "dock"):
        return getattr(delegate, "leg", None) == Leg.DONE
    if skill.kind == "fetch":
        return type(getattr(delegate, "state", None)).__name__ == "Holding"
    if skill.kind == "station":
        script = getattr(delegate, "script", None)
        return getattr(script, "gi_frame", None) is None and getattr(delegate, "wait", None) is None
    return False


@dataclass(frozen=True)
class _WaitSkill:
    skill: Skill
    until: float


@dataclass(frozen=True)
class _CmdPending:
    skill: Skill


@dataclass(frozen=True)
class _CmdSent:
    skill: Skill


@dataclass(frozen=True)
class _RunSkill:
    skill: Skill
    delegate: Agent


@dataclass(frozen=True)
class _HoldSkill:
    skill: Skill
    until: float


@dataclass(frozen=True)
class _DoneSkill:
    pass


_AuthorState = _WaitSkill | _CmdPending | _CmdSent | _RunSkill | _HoldSkill | _DoneSkill

_NEXT_STEP = frozenset({_WaitSkill, _CmdPending, _RunSkill, _DoneSkill})
_AUTHOR_NEXT: dict[type, frozenset[type]] = {
    _WaitSkill: _NEXT_STEP,
    _CmdPending: frozenset({_CmdSent}),
    _CmdSent: _NEXT_STEP,
    _RunSkill: _NEXT_STEP | frozenset({_HoldSkill}),
    _HoldSkill: _NEXT_STEP,
    _DoneSkill: frozenset(),
}


class AuthorReference(Agent):
    """Base class for concise task-owned references: override `plan(self, scene)` and yield `skills.*` steps."""

    name = "reference"
    privileged = True

    def __init__(self) -> None:
        self._state: _AuthorState = _DoneSkill()

    def plan(self, scene: AuthorScene) -> Iterable[Skill]:
        raise NotImplementedError("override `plan(self, scene)` and yield `skills.*` steps")

    def _to(self, state: _AuthorState) -> None:
        if type(state) not in _AUTHOR_NEXT[type(self._state)]:
            raise no_move("AuthorReference", self._state, state)
        self._state = state

    def _make_state(self, skill: Skill | None, obs: dict) -> _AuthorState:
        if skill is None:
            return _DoneSkill()
        if skill.kind == "wait":
            return _WaitSkill(skill, float(obs["t"]) + float(skill.params["seconds"]))
        if skill.kind == "cmd":
            return _CmdPending(skill)
        sub_case = self._case.model_copy(update={"reference": dict(skill.params)})
        if skill.kind == "route":
            delegate: Agent = RouteReference()
        elif skill.kind == "dock":
            delegate = DockReference()
        elif skill.kind == "fetch":
            delegate = FetchReference()
        elif skill.kind == "station":
            delegate = StationReference()
        else:
            raise ValueError(f"unknown authoring skill {skill.kind!r}")
        delegate.reset(sub_case, self._world, obs)
        return _RunSkill(skill, delegate)

    def reset(self, case: Case, world: WorldMap, obs: dict) -> None:
        self._case = case
        self._world = world
        self._iter: Iterator[Skill] = iter(self.plan(AuthorScene(case, world)))
        self._state = self._make_state(next(self._iter, None), obs)

    def _advance(self, obs: dict) -> bool:
        nxt = self._make_state(next(self._iter, None), obs)
        self._to(nxt)
        return not isinstance(nxt, _DoneSkill)

    def act(self, obs: dict, truth=None):
        while not isinstance(self._state, _DoneSkill):
            st = self._state
            if isinstance(st, _WaitSkill):
                if float(obs["t"]) < st.until - 1e-9:
                    return []
                self._advance(obs)
                continue
            if isinstance(st, _CmdPending):
                self._to(_CmdSent(st.skill))
                return [st.skill.params["command"]]
            if isinstance(st, _CmdSent):
                self._advance(obs)
                continue
            if isinstance(st, _HoldSkill):
                if float(obs["t"]) < st.until - 1e-9:
                    return []
                self._advance(obs)
                continue
            cmds = st.delegate.act(obs, truth)
            if _skill_done(st.skill, st.delegate, obs, truth):
                if st.skill.hold_s > 0.0:
                    self._to(_HoldSkill(st.skill, float(obs["t"]) + st.skill.hold_s))
                    return cmds
                if not self._advance(obs):
                    return cmds
                continue
            return cmds
        return []
