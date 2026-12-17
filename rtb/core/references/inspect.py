"""The inspect reference: scripted and privileged, it goes where the answer to the case's question can be seen and
gives it (an Inspect case: "Which room is the dog in?", "Is anyone in the kitchen?").

It reads the truth, which a real agent never sees: where the target is, whether the robot's camera sees it, and which
of the case's answers holds. It shows that the question can be answered through the body's commands, from where the
body's camera sees the answer, not that an agent would find it.
"""

from __future__ import annotations

from ..agents import Agent
from ..checks import compile_check, seen
from ..requests import Report
from .route import Leg, RouteReference, unknown_names
from .track import TrackReference


def unknown_inspect_names(case, world) -> list[str]:
    """What an inspect `reference` block names that the case or the world lacks: its goal spot, its target mover and
    the route's own (`unknown_names`)."""
    missing = unknown_names(case, world)
    target = case.reference.get("target")
    if target is not None and target not in {m.name for m in case.movers}:
        missing.append(f"reference target mover {target}")
    return missing


class InspectReference(Agent):
    """Looks, then answers. Two ways to look:

    - **A target** (a mover: the dog): it goes after `target` as the track reference does (standoff_m, z, goal_z,
      clear_m, look_m, hold_max_s) and answers once one of the robot's cameras sees it within `see_m` (`checks.seen`;
      it declares the target (`looks_for`) for the engine to trace the cameras' lines of sight to it).
    - **A place** (no target): it walks the graph to `goal` as the route reference does (yaw, z, goal_z) and
      answers on arriving there.

    The answer is the one of the case's `answer` whose check holds on the truth at that tick; while none holds, or
    more than one (the dog in a doorway), it waits and looks again. After answering it holds where it is.

    Its `setup` is the route reference's (rtb/core/references/route.py): LeKiwi's wrist camera sees only the floor just
    ahead until its wrist is raised, as an agent's must be to look farther with it.

    `goal` with a target names a spot for the cheaters only (where the target is on the first dev seed).

    Case block: reference: {kind: inspect, goal: <spot>, target: <mover>, see_m: 3.0, standoff_m: 1.0, yaw, z, goal_z,
                            clear_m, look_m, hold_max_s, setup: {<robot>: [<command>, ...]}}
    """

    name = "reference"
    privileged = True

    @classmethod
    def looks_for(cls, case):
        ref = case.reference
        return {ref["target"]: float(ref.get("see_m", 3.0))} if ref.get("kind") == "inspect" and ref.get("target") else {}

    def reset(self, case, world, obs):
        ref = case.reference
        if ref.get("kind") != "inspect":
            raise ValueError(f"InspectReference cannot run reference kind {ref.get('kind')!r}")
        if not case.answer:
            raise ValueError(f"case {case.id}: an inspect reference needs the case's `answer`")
        self.target, self.see_m = ref.get("target"), float(ref.get("see_m", 3.0))
        inner = {k: v for k, v in ref.items() if k != "see_m"}
        if self.target is None:
            self.look: RouteReference = RouteReference()
            inner = {**inner, "kind": "route"}
        else:
            self.look = TrackReference()
            inner = {**inner, "kind": "track"}
        self.look.reset(case.model_copy(update={"reference": inner}), world, obs)
        self.answers = {name: compile_check(tree, world, {}) for name, tree in case.answer.items()}
        self.answered = False

    def act(self, obs, truth=None):
        if self.answered:
            return []
        out = self.look.act(obs, truth)
        if truth is None:
            return out
        holding = [name for name, check in self.answers.items() if check(truth)]  # every tick, as the referee does
        there = (seen(truth, self.target, self.see_m) if self.target is not None
                 else self.look.leg is Leg.DONE)
        if not there or len(holding) != 1:
            return out
        self.answered = True
        return [{"verb": "hold"}, Report(holding[0])]
