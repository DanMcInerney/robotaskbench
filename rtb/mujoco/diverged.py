"""One physics step, refused by name when MuJoCo could not take it. Every step of a run goes through `step`.

MuJoCo raises nothing: a position, speed or acceleration that is not a number, or is past 1e10, resets the whole
simulation, its clock too, and a control that is one zeroes every control. It only counts them, in `data.warning`. A
step therefore moves the clock forward or is refused, and the loops that run until a time end because of it.

It is always RTB's fault, whatever was commanded: a number from outside is bounded where it is decoded. The run is never
scored.
"""

from __future__ import annotations

import mujoco

_W = mujoco.mjtWarning
# the warnings that a step could not be taken as it was, each with what was bad
BAD = {_W.mjWARN_BADQPOS: "a position", _W.mjWARN_BADQVEL: "a speed", _W.mjWARN_BADQACC: "an acceleration",
       _W.mjWARN_BADCTRL: "a control"}


class Diverged(RuntimeError):
    """MuJoCo could not take a step: the world's fault, which ends the run."""


def step(model, data) -> None:
    t = data.time
    mujoco.mj_step(model, data)
    counts = data.warning.number
    if counts.any():  # rare: the other warnings (a contact buffer's, say) are no divergence
        for warning, what in BAD.items():
            if counts[warning]:
                raise Diverged(f"MuJoCo could not take the step at {t:.4f} s of its clock: {what} was not a number, or "
                               "past 1e10. The world's fault, never a solver's: the run ends, unscored")
    if not data.time > t:
        raise Diverged(f"MuJoCo's clock went from {t:.4f} s to {data.time:.4f} s in one step, not forward. The world's "
                       "fault, never a solver's: the run ends, unscored")
