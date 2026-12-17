"""A kit's pace, fitted again from the recorded runs: `rtb dev pace`. It is benchmark maintenance, as a baseline is, and no
test.

A kit's sheet ships a `Pace` (rtb/kits/sheet.py), from which a task with no recorded run gets its time limit
(rtb/core/estimate.py). The pace is a fit to the kit's recorded Go, Dock and Find tasks in tests/baselines/, so it
is fitted again when baselines are recorded. This reads every baseline in the tree, asks `estimate.py` for the way
of each recorded task (`reference_ways`: the one owner of the geometry, which gives no way where the case's people
may come near it) and fits, per kit by least squares,

    time = start_s + length / speed_mps + leg_s * (legs - 1) + dock_s [a Dock] + find_s [a Find]

to the recorded time less what the pilot's and the reference's own code fix of a Find's end, which is not fitted
(`Way.fixed_s`: a flyer's descent to the thing, and the reference's wait for a thing that is a mover). A term is
fitted only where the kit's runs can tell it from the terms before it and give a body's numbers (a start and a speed
above nothing, a leg that costs time): a kit recorded over few ways has a start and a speed and little more, and the
tool says which terms it left at nothing. The
speed also says how far a Go carries on while its check holds, which moves where the next task starts, so the fit is
run again on the ways its own speed gives, ROUNDS times: it settles in two.

The fit is the middle of the runs, and a limit must not be set by the middle: what is required of an estimate is that
its limit is never under the one the recorded time gives (`outside`). So the pace carries a `margin`, worked out
here: the most any recorded task took over its fitted time, and HEADROOM more, so that a recording a little slower
than any so far still holds. A margin far over 1 says the fit misses something the runs show; the tool prints the
task that sets it.

It prints, per kit, the fitted pace beside the pace its sheet ships, and for each how it stands on the kit's recorded
tasks: how many are outside what is required, the fit's error, the estimate over the recorded time and the estimated
limit over the recorded limit, lowest and highest. It changes no file: a person puts the fitted numbers in the kit's
sheet. tests/test_estimate.py is the guard, with the same `outside`: a shipped pace need not equal the fit.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from ..core.case import Case, LimitFromReference, load_case
from ..core.estimate import Way, pace_for, reference_ways
from ..core.reference_time import BASELINES
from ..core.world import REPO
from ..kits import KITS
from ..kits.sheet import Pace

HEADROOM = 0.10  # how much slower than the slowest recorded task, against its fitted time, the next recording may be
# An estimate this many times the recorded time is a fault of the estimate, not caution: a pin against a way read
# wrongly, since too long a limit harms nobody.
MOST_TIMES = 3.0
ROUNDS = 4
START_MPS = 0.3  # the first round's speed for a kit whose sheet has no pace yet
TERMS = ("leg_s", "dock_s", "find_s")  # after the start and the speed, in the order they are tried


def outside(form: LimitFromReference, estimate_s: float, recorded_s: float) -> str | None:
    """Why an estimate of a recorded task is outside what is required of it, or None: the limit it gives through the
    case's own form is never under the limit the recorded time gives, and it is not `MOST_TIMES` the recorded time.
    The one owner of that verdict: the test of every recorded task and `rtb dev pace` both ask it."""
    if form.of(estimate_s) < form.of(recorded_s):
        return (f"the estimate, {estimate_s:.1f} s, gives a limit of {form.of(estimate_s):g} s, under the "
                f"{form.of(recorded_s):g} s the recorded {recorded_s:g} s gives")
    if estimate_s > MOST_TIMES * recorded_s:
        return f"the estimate, {estimate_s:.1f} s, is over {MOST_TIMES:g} times the recorded {recorded_s:g} s"
    return None


@dataclass(frozen=True)
class Run:
    """One recorded task with an estimate: where it is, its way, and how long the reference took."""

    where: str
    case: Case
    form: LimitFromReference  # the task's own, or its case's (`Case.limits`)
    way: Way
    took_s: float


@dataclass(frozen=True)
class Fit:
    pace: Pace
    left_out: tuple[str, ...]  # the terms the kit's runs cannot tell from the others: left at nothing
    sets_margin: Run  # the recorded task that took the most over its fitted time


def recorded(robot: str, speed_mps: float) -> list[Run]:
    """Every recorded task of the kit in tests/baselines/ that has a way."""
    runs = []
    for path in sorted(BASELINES.glob(f"*__{robot}.json")):
        base = json.loads(path.read_text(encoding="utf-8"))
        case = load_case(REPO / "cases" / f"{base['case']}.yaml").with_robot(robot)
        for seed, row in base["seeds"].items():
            if not row.get("success") or row.get("time_to_success_s") is None:
                continue
            took = row.get("parts_s") or [row["time_to_success_s"]]
            forms = [task.limit_from_reference or case.limit_from_reference for task in case.tasks or [case]]
            for part, (way, t) in enumerate(zip(reference_ways(case, int(seed), speed_mps), took)):
                if way is not None:
                    runs.append(Run(f"{case.id} seed {seed} task {part + 1}", case, forms[part], way, float(t)))
    return runs


def fit(robot: str) -> Fit | None:
    """The kit's pace by least squares on its recorded tasks, with the margin that makes it err long; None for a kit
    whose runs do not give a start and a speed (none recorded, or one length only)."""
    shipped = pace_for(robot)
    speed, found = (START_MPS if shipped is None else shipped.speed_mps), None
    for _ in range(ROUNDS):
        runs = recorded(robot, speed)
        column = {"start_s": [1.0 for _ in runs], "length": [r.way.length_m for r in runs],
                  "leg_s": [float(r.way.legs - 1) for r in runs], "dock_s": [float(r.way.dock) for r in runs],
                  "find_s": [float(r.way.find) for r in runs]}
        took = np.array([r.took_s - r.way.fixed_s for r in runs])

        def solved(names: list[str]) -> dict[str, float] | None:
            """The least-squares terms, where the runs tell them apart and they are a body's: a start and a speed
            above nothing, and a leg that costs time."""
            a = np.array([column[n] for n in names]).T
            if np.linalg.matrix_rank(a) < len(names):
                return None
            got = dict(zip(names, (float(v) for v in np.linalg.lstsq(a, took, rcond=None)[0])))
            return got if got["start_s"] > 0 and got["length"] > 0 and got.get("leg_s", 0.0) >= 0 else None

        names = ["start_s", "length"]
        for term in TERMS:
            if solved([*names, term]) is not None:
                names.append(term)
        got = solved(names) if runs else None
        if got is None:
            return None
        speed = 1.0 / got["length"]
        pace = Pace(start_s=got["start_s"], speed_mps=speed, **{t: got[t] for t in TERMS if t in got})
        slowest = max(runs, key=lambda r: r.took_s / r.way.fitted_s(pace))
        margin = (1.0 + HEADROOM) * slowest.took_s / slowest.way.fitted_s(pace)
        found = Fit(Pace(**{**pace.__dict__, "margin": margin}), tuple(t for t in TERMS if t not in got), slowest)
    return found


def _said(pace: Pace | None) -> str:
    if pace is None:
        return "none"
    return (f"Pace(start_s={pace.start_s:.2f}, speed_mps={pace.speed_mps:.4f}, dock_s={pace.dock_s:.2f}, "
            f"leg_s={pace.leg_s:.2f}, find_s={pace.find_s:.2f}, margin={pace.margin:.3f})")


def standing(robot: str, pace: Pace) -> tuple[list[str], list[str]]:
    """How a pace stands on the kit's recorded tasks: the lines `rtb dev pace` prints, and each task outside what is
    required of an estimate (`outside`), with why."""
    runs = recorded(robot, pace.speed_mps)
    if not runs:
        return ["    no recorded Go, Dock or Find with an estimate"], []
    wrong = [f"{r.where}: {why}" for r in runs
             if (why := outside(r.form, r.way.time_s(pace), r.took_s)) is not None]
    errors = [abs(r.way.fitted_s(pace) / r.took_s - 1.0) for r in runs]
    ratio = [(r.way.time_s(pace) / r.took_s, r) for r in runs]
    limit = [(r.form.of(r.way.time_s(pace)) / r.form.of(r.took_s), r)
             for r in runs]
    low, high = min(ratio, key=lambda p: p[0]), max(ratio, key=lambda p: p[0])
    blocks = ", ".join(f"{sum(1 for r in runs if _block(r) == b)} {b}" for b in ("go", "dock", "find"))
    lines = [f"    on {len(runs)} recorded tasks ({blocks}): {len(wrong)} outside what is required",
             f"    the fit's error, before the margin: mean {100 * sum(errors) / len(errors):.1f}%, worst "
             f"{100 * max(errors):.1f}%",
             f"    estimate over recorded: {low[0]:.3f} ({low[1].where}) to {high[0]:.3f} ({high[1].where}); under 1 "
             f"is too short, and {MOST_TIMES:g} is the most",
             f"    estimated limit over recorded limit: {min(q for q, _ in limit):.2f} to "
             f"{max(q for q, _ in limit):.2f}; never under 1"]
    return lines + [f"    OUTSIDE {w}" for w in wrong], wrong


def _block(run: Run) -> str:
    return "dock" if run.way.dock else "find" if run.way.find else "go"


def report(robots: list[str] | None = None) -> int:
    """Print each kit's fit beside its shipped pace and how each stands on the recorded tasks. 1 if a shipped pace
    has a recorded task outside what is required of an estimate, else 0."""
    unknown = sorted(set(robots or []) - set(KITS))
    if unknown:
        raise ValueError(f"no kit {unknown}; kits: {', '.join(KITS)}")
    failed = False
    for robot in robots or list(KITS):
        shipped, fitted = pace_for(robot), fit(robot)
        print(robot)
        print(f"  shipped: {_said(shipped)}")
        if shipped is not None:
            lines, wrong = standing(robot, shipped)
            print("\n".join(lines))
            failed |= bool(wrong)
        if fitted is None:
            print("  fitted:  not fitted: its recorded tasks with an estimate do not give a start and a speed")
            continue
        print(f"  fitted:  {_said(fitted.pace)}")
        if fitted.left_out:
            print("    left at nothing, since its runs cannot tell them from the other terms as a body's: "
                  + ", ".join(fitted.left_out))
        slow = fitted.sets_margin
        print(f"    the margin is set by {slow.where}: {slow.took_s:g} s recorded, "
              f"{slow.way.fitted_s(fitted.pace):.1f} s fitted, and {100 * HEADROOM:g}% more")
        print("\n".join(standing(robot, fitted.pace)[0]))
    return int(failed)
