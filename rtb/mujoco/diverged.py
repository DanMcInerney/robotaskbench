"""One physics step, refused by name when MuJoCo could not take it: `step`, which every step of a run goes through (the
plant's, and a real-time kit's in its boot and the seal's hold).

MuJoCo raises nothing. A position, a speed or an acceleration that is not a number, or is past its `mjMAXVAL` (1e10),
resets the whole simulation to its first state: its clock goes back to 0, and the robot, the movers and the things with
it. A control that is one zeroes every control for the step. Each prints a warning, counts it in `data.warning`, which
keeps the count through the reset, and goes on (seen with MuJoCo's defaults, 30 November 2026). Before, nothing read
the counts: a lockstep robot's run would have started over and been scored. Where the cause stayed, as a spoiled model's
does, each step put the clock back, and the plant's loop, which runs until the clock reaches its tick, never ended.

**A step moves the clock forward, or is refused,** whatever the counts say: the loops that run until the clock reaches a
time (the plant's tick, a boot's limit, the seal's hold) end because of it.

**Whose fault it is: the world's, always.** Real physics doesn't stop, so neither a solver nor a robot's program can be
charged with it, whatever was commanded: the run ends here, with no result, which is invalid and never scored
(rtb/trial/classify.py). Nothing a solver sends should reach it: a number from outside is bounded where it is decoded
(rtb/kits/damiao.py's `MOST`, the Pupper's `Board.apply`, the other buses' integers), so a run that ends this way is a
fault of RTB's to find.
"""

from __future__ import annotations

import mujoco

_W = mujoco.mjtWarning
# MuJoCo's warnings that a step could not be taken as it was, each with what was bad
BAD = {_W.mjWARN_BADQPOS: "a position", _W.mjWARN_BADQVEL: "a speed", _W.mjWARN_BADQACC: "an acceleration",
       _W.mjWARN_BADCTRL: "a control"}


class Diverged(RuntimeError):
    """MuJoCo could not take a step (the module's text): the world's fault, which ends the run."""


def step(model, data) -> None:
    """`mj_step`, or `Diverged`."""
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
