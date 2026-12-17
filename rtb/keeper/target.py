"""The machine's target: how much of its free CPUs the keeper lets trials' measured use fill.

Nobody sets it. It starts at `START`, the gate corrects it, and it follows the machine as other load comes and goes:

- a void the machine caused lowers it by a fifth (`BACK_OFF`) and holds it there for `HOLD_S`: `BackedOff`;
- **congestion-epoch deduplication (`EPOCH_S`):** multiple concurrent trials voided by the same transient host stall
  drop the target ONCE rather than collapsing it geometrically (`0.8^k -> LEAST`) from a single hiccup;
- **CUBIC rapid recovery (`share_max` memory):** once the hold is over, clean trials and clean running time recover
  quickly back toward the pre-drop ceiling (`share_max`) so temporary background noise never permanently cuts machine
  parallelism, while repeated voids below `share_max` trigger Fast Convergence downward;
- every `CLEAN_RUN` trials in a row that counted also step it up by `STEP`, once the hold is over;
- it is never under `LEAST` nor over `MOST`.

A machine with no trial on record is `Profiling`: it has the starting share, and says that it is not yet known.

One frozen value, moved by `moved` along `MOVES`, and nothing else changes it.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from ..moves import no_move

START, LEAST, MOST = 0.50, 0.25, 0.85  # the share of the free CPUs trials' measured use may fill
BACK_OFF = 0.8  # what a void the machine caused leaves of it: down by a fifth
EPOCH_S = 30.0  # concurrent machine voids inside one epoch trigger at most one multiplicative drop
HOLD_S = 90.0  # how long after a machine void nothing raises it again (reduced from 600s to avoid long stalls)
RECOVERY_K_S = 180.0  # CUBIC recovery horizon back toward `share_max` once clean running resumes
STEP, CLEAN_RUN = 0.05, 10  # additive step after this many clean trials in a row once the hold is over


class What(StrEnum):
    """What a trial's end tells the target (the gate's verdict, rtb/hosts/realtime/gate.py's `cause`)."""

    COUNTED = "counted"  # judged, and not void
    CAMERA_LATE = "camera_late"
    CAMERA_FAILED = "camera_failed"
    MACHINE = "machine"  # void, and the machine was measured to be why
    OTHER = "other"  # anything else: a void with no cause measured, RTB's own failure, a boot that failed, no verdict


@dataclass(frozen=True)
class Profiling:
    """No trial has ended here yet: the starting share."""

    share: float = START


@dataclass(frozen=True)
class Steady:
    """`share`, with `clean` trials in a row counted since it last moved, remembering `share_max`."""

    share: float
    clean: int = 0
    share_max: float = START
    last_clean_at: float | None = None


@dataclass(frozen=True)
class BackedOff:
    """`share`, lowered by a void the machine caused, held until `until`, with epoch deduplication until `epoch_until`."""

    share: float
    until: float
    clean: int = 0
    share_max: float = START
    drop_share: float = START
    epoch_until: float = 0.0
    clean_s: float = 0.0
    last_clean_at: float | None = None


Target = Profiling | Steady | BackedOff
MOVES: dict[type, frozenset[type]] = {
    Profiling: frozenset({Steady, BackedOff}),
    Steady: frozenset({Steady, BackedOff}),
    BackedOff: frozenset({Steady, BackedOff}),
}


def _cubic_target(share_max: float, drop_share: float, clean_s: float) -> float:
    """Concave CUBIC recovery from `drop_share` back to `share_max` over `RECOVERY_K_S` seconds of clean work."""
    delta = max(0.0, share_max - drop_share)
    if delta <= 1e-6:
        return share_max
    t = min(RECOVERY_K_S, max(0.0, clean_s))
    c = delta / (RECOVERY_K_S ** 3)
    return min(MOST, round(c * ((t - RECOVERY_K_S) ** 3) + share_max, 4))


def moved(target: Target, what: What, now: float) -> Target:
    """The target after a trial that ended as `what` at `now` (the module's text)."""
    if what is What.MACHINE:
        # Epoch deduplication: concurrent voids from the same transient host stall only cut once.
        if isinstance(target, BackedOff) and now < target.epoch_until:
            new: Target = BackedOff(
                share=target.share,
                until=max(target.until, now + HOLD_S),
                clean=0,
                share_max=target.share_max,
                drop_share=target.drop_share,
                epoch_until=target.epoch_until,
                clean_s=0.0,
                last_clean_at=None,
            )
        else:
            prev_max = getattr(target, "share_max", target.share)
            # CUBIC Fast Convergence: if another void occurs before reaching previous share_max, lower share_max
            if isinstance(target, (Steady, BackedOff)) and target.share < prev_max - 1e-6:
                share_max = max(LEAST, round(target.share * (1.0 + BACK_OFF) / 2.0, 4))
            else:
                share_max = max(target.share, prev_max)
            dropped = max(LEAST, round(target.share * BACK_OFF, 4))
            new = BackedOff(
                share=dropped,
                until=now + HOLD_S,
                clean=0,
                share_max=share_max,
                drop_share=dropped,
                epoch_until=now + EPOCH_S,
                clean_s=0.0,
                last_clean_at=None,
            )
    elif what is not What.COUNTED:
        new = target if not isinstance(target, Profiling) else Steady(target.share, share_max=target.share)
    else:
        clean = getattr(target, "clean", 0) + 1
        held = isinstance(target, BackedOff) and now < target.until
        if held:
            new = BackedOff(
                share=target.share,
                until=target.until,
                clean=clean,
                share_max=target.share_max,
                drop_share=target.drop_share,
                epoch_until=target.epoch_until,
                clean_s=0.0,
                last_clean_at=now,
            )
        elif isinstance(target, BackedOff):
            # Hold is over: accumulate genuine clean elapsed time past `until` (zero if clock hasn't moved between trials)
            dt = max(0.0, now - max(target.until, target.last_clean_at or target.until)) if target.last_clean_at is not None else 0.0
            clean_s = target.clean_s + dt
            cubic = _cubic_target(target.share_max, target.drop_share, clean_s)
            # Time-driven CUBIC concave step when clean time advances meaningfully past the hold
            if dt > 0.0 and (cubic >= target.share + STEP - 1e-6 or clean_s >= RECOVERY_K_S):
                snapped = min(MOST, round(max(cubic, target.share_max if clean_s >= RECOVERY_K_S else cubic), 4))
                if snapped >= target.share_max - 1e-6 or clean_s >= RECOVERY_K_S:
                    new = Steady(snapped, clean=0, share_max=max(target.share_max, snapped), last_clean_at=now)
                else:
                    new = BackedOff(
                        share=snapped,
                        until=target.until,
                        clean=0,
                        share_max=target.share_max,
                        drop_share=target.drop_share,
                        epoch_until=target.epoch_until,
                        clean_s=clean_s,
                        last_clean_at=now,
                    )
            elif clean >= CLEAN_RUN:
                stepped = min(MOST, round(target.share + STEP, 4))
                new = Steady(stepped, clean=0, share_max=max(target.share_max, stepped), last_clean_at=now)
            else:
                new = BackedOff(
                    share=target.share,
                    until=target.until,
                    clean=clean,
                    share_max=target.share_max,
                    drop_share=target.drop_share,
                    epoch_until=target.epoch_until,
                    clean_s=clean_s,
                    last_clean_at=now,
                )
        elif clean >= CLEAN_RUN:
            stepped = min(MOST, round(target.share + STEP, 4))
            prev_max = getattr(target, "share_max", target.share)
            new = Steady(stepped, clean=0, share_max=max(prev_max, stepped), last_clean_at=now)
        else:
            prev_max = getattr(target, "share_max", target.share)
            new = Steady(target.share, clean=clean, share_max=max(prev_max, target.share), last_clean_at=now)
    if type(new) not in MOVES[type(target)]:
        raise no_move("the machine's target", target, new)
    return new
