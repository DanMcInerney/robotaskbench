"""A task's own reference: a class whose `plan` yields steps, each done by one of RTB's references
(rtb/core/references/) through the verbs a robot takes. It is privileged: no solver ever has it.

    class Tidy(AuthorReference):
        def plan(self, case, world):
            for thing in case.objects:
                yield skills.pickup(thing.name, via="desk", face=180)
                yield skills.place(thing.name, "bin", via="hall", face=90)
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from ..core.agents import Agent, Reference, Script
from ..core.blocks import ARM
from ..core.case import Case
from ..core.world import WorldMap


@dataclass(frozen=True)
class Skill:
    """One step: what a case's `reference` would say, or one command, or neither; then a pause."""

    reference: dict[str, Any] | None = None
    command: dict[str, Any] | None = None
    hold_s: float = 0.0


class skills:  # noqa: N801 (read as `skills.go("kitchen")`)

    @staticmethod
    def go(spot: str, *, clear_m: float = 0.15, hold_s: float = 0.0, **more) -> Skill:
        return Skill({"kind": "route", "goal": spot, "clear_m": clear_m, **more}, hold_s=hold_s)

    @staticmethod
    def dock(*, goal: str = "mat", hold_s: float = 0.0) -> Skill:
        return Skill({"kind": "dock", "goal": goal}, hold_s=hold_s)

    @staticmethod
    def pickup(thing: str, *, via, face, hold_s: float = 0.0, **arm) -> Skill:
        return Skill({"kind": "fetch", **ARM, **arm, "steps": [{"pick": thing, "via": via, "face": face}]}, hold_s=hold_s)

    @staticmethod
    def place(thing: str, region: str, *, via, face, set_down: bool = True, hold_s: float = 0.0, **arm) -> Skill:
        step = {"place": region, "object": thing, "via": via, "face": face, "set_down": set_down}
        return Skill({"kind": "fetch", **ARM, **arm, "steps": [step]}, hold_s=hold_s)

    @staticmethod
    def station_place(thing: str, tray: str, *, hold_s: float = 0.0) -> Skill:
        return Skill({"kind": "station", "place": thing, "tray": tray}, hold_s=hold_s)

    @staticmethod
    def wait(seconds: float) -> Skill:
        return Skill(hold_s=seconds)

    @staticmethod
    def cmd(command: dict[str, Any]) -> Skill:
        return Skill(command=command)


class AuthorReference(Script):
    name = "reference"
    privileged = True

    def plan(self, case: Case, world: WorldMap) -> Iterable[Skill]:
        raise NotImplementedError("say what it does: `yield skills.go(...)`")

    def play(self, case, world, obs):
        obs, truth = yield []
        for step in self.plan(case, world):
            if step.command:
                obs, truth = yield [step.command]
            if step.reference:
                part = case.model_copy(update={"reference": step.reference})
                doing: Agent = Reference.made_for(part)
                doing.reset(part, world, obs)
                while not doing.finished:
                    obs, truth = yield doing.act(obs, truth)
            until = obs["t"] + step.hold_s - 1e-9
            while obs["t"] < until:
                obs, truth = yield []
