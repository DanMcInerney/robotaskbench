"""The inspect reference: it goes where the robot's camera sees the answer to the case's question, and gives it. Where
the target is and which answer holds are the referee's truth, which an agent never sees."""

from __future__ import annotations

from ..agents import Agent
from ..checks import compile_check, seen
from ..requests import Report
from .route import RouteReference, unknown_names
from .track import TrackReference


def unknown_inspect_names(case, world) -> list[str]:
    missing = unknown_names(case, world)
    target = case.reference.get("target")
    if target is not None and target not in {m.name for m in case.movers}:
        missing.append(f"reference target mover {target}")
    return missing


class InspectReference(Agent):
    """Looks, then gives the one answer whose check holds, or looks again while none or more than one does. It goes
    after a `target` as the track reference does until a camera sees it within `see_m`; without one it goes to `goal`.

        reference: {kind: inspect, goal: <spot; with a target, for the cheaters only>, target: <mover>, see_m: 3.0, and
        a track's or route's own keys}"""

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
        there = seen(truth, self.target, self.see_m) if self.target is not None else self.look.finished
        if not there or len(holding) != 1:
            return out
        self.answered = True
        return [{"verb": "hold"}, Report(holding[0])]
