"""A bridge client's episode without the bridge or the wall's clock: what the client asks of its side, at set ticks."""

import math
from collections.abc import Callable
from pathlib import Path

from rtb.core.case import SIDES, Case
from rtb.core.episode import Driver, Episode, drive
from rtb.core.side import Side
from rtb.fake.plant import KinematicPlant
from rtb.record import write_trial

Script = dict[float, Callable[[Side], object]]


class ScriptedClient(Driver):
    """Does what `script` has for a tick at that tick, as the bridge would have done it as the request came. What each
    returned is kept in `replies`, by its time."""

    closes = True

    def __init__(self, script: Script, entity: str = "robot"):
        self.script, self.entity, self.replies = script, entity, {}

    def serve(self, ep: Episode) -> None:
        if (ask := self.script.get(round(ep.t, 3))) is not None:
            self.replies[round(ep.t, 3)] = ask(self.side(ep))


def own(case: Case, out_dir: Path | None, player: str = "bridge") -> None:
    """What a trial's owner writes in its folder as the trial starts (rtb/record's `trial.json`, which a replay reads
    the case from), written by a test that serves or drives an episode in its own process, in the owner's place."""
    if out_dir is not None:
        robots = {side: case.kit for side in SIDES} if case.match is not None else {"robot": case.robot.name}
        write_trial(out_dir, case, 0, robots, {side: player for side in robots})


def client_run(case: Case, script: Script, out_dir: Path | None = None, stop_t: float = math.inf,
               plant: KinematicPlant | None = None) -> tuple[dict, dict]:
    """`case` (one solver's, or a match's side `a`), driven by `script`, and stopped by its owner at `stop_t`: its result,
    with what the bridge adds that a replay reads, saved in `out_dir`; and the replies."""
    own(case, out_dir)
    ep = Episode(plant or KinematicPlant(), case, 0, out_dir=out_dir)
    clients = [ScriptedClient(script if side in ("robot", "a") else {}, side) for side in ep.sides]
    drive(ep, *clients, stop=lambda: ep.t >= stop_t - 1e-9)
    result = ep.result(*["bridge"] * len(clients))
    for e, part in (result["sides"] if case.match is not None else {"robot": result}).items():
        part.update(client_closed_t=ep.sides[e].closed_t, client_connected=True)
    ep.save(result, out_dir)
    ep.close()
    return result, clients[0].replies
