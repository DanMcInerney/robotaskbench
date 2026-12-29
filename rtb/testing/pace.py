"""`rtb dev pace`: each kit's `Pace` fitted again to its recorded Go, Dock and Find tasks, beside the one its sheet
ships. The time limit of a task with no recorded run comes from it (rtb/core/estimate.py). It changes no file.

    time = start_s + length / speed_mps + leg_s * (legs - 1) + dock_s [a Dock] + find_s [a Find]

A term is fitted by least squares where the kit's runs can tell it from those before it. The speed changes the ways, so
the fit is run again ROUNDS times. A limit must never be under the one the recorded time gives, so the pace has a
`margin`: the most any recorded task took over its fitted time, and HEADROOM more."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from ..core.case import Case, LimitFromReference, load_case
from ..core.estimate import Way, pace_for, reference_ways
from ..core.reference_time import BASELINES
from ..core.world import REPO
from ..robots import KITS
from ..kits.sheet import Pace

HEADROOM = 0.10  # how much slower than the slowest recorded task, over its fitted time, the next recording may be
# An estimate this many times the recorded time means that a way was read wrongly.
MOST_TIMES = 3.0
ROUNDS = 4
START_MPS = 0.3  # the first round's, for a kit whose sheet has no pace
TERMS = ("leg_s", "dock_s", "find_s")  # after the start and the speed, in the order they are tried


def outside(form: LimitFromReference, estimate_s: float, recorded_s: float) -> str | None:
    """Why an estimate of a recorded task is wrong, or None."""
    if form.of(estimate_s) < form.of(recorded_s):
        return (f"the estimate, {estimate_s:.1f} s, gives a limit of {form.of(estimate_s):g} s, under the "
                f"{form.of(recorded_s):g} s the recorded {recorded_s:g} s gives")
    if estimate_s > MOST_TIMES * recorded_s:
        return f"the estimate, {estimate_s:.1f} s, is over {MOST_TIMES:g} times the recorded {recorded_s:g} s"
    return None


@dataclass(frozen=True)
class Run:
    where: str
    case: Case
    form: LimitFromReference  # the task's own, or its case's (`Case.limits`)
    way: Way
    took_s: float


@dataclass(frozen=True)
class Fit:
    pace: Pace
    left_out: tuple[str, ...]  # the terms the kit's runs cannot tell from the others
    sets_margin: Run  # the task that took the most over its fitted time


def recorded(robot: str, speed_mps: float) -> list[Run]:
    """Those that have a way."""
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
    """The kit's pace, with its margin; None where its runs do not give a start and a speed."""
    shipped = pace_for(robot)
    speed, found = (START_MPS if shipped is None else shipped.speed_mps), None
    for _ in range(ROUNDS):
        runs = recorded(robot, speed)
        column = {"start_s": [1.0 for _ in runs], "length": [r.way.length_m for r in runs],
                  "leg_s": [float(r.way.legs - 1) for r in runs], "dock_s": [float(r.way.dock) for r in runs],
                  "find_s": [float(r.way.find) for r in runs]}
        took = np.array([r.took_s - r.way.fixed_s for r in runs])

        def solved(names: list[str]) -> dict[str, float] | None:
            """None where the runs don't tell the terms apart, or a body couldn't have them."""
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
    """How a pace stands on the kit's recorded tasks, in lines, and each task it is wrong for."""
    runs = recorded(robot, pace.speed_mps)
    if not runs:
        return ["    no recorded Go, Dock or Find with an estimate"], []
    wrong = [f"{r.where}: {why}" for r in runs
             if (why := outside(r.form, r.way.time_s(pace), r.took_s)) is not None]
    errors = [abs(r.way.fitted_s(pace) / r.took_s - 1.0) for r in runs]
    ratio = [(r.way.time_s(pace) / r.took_s, r) for r in runs]
    low, high = min(ratio, key=lambda p: p[0]), max(ratio, key=lambda p: p[0])
    lines = [f"    on {len(runs)} recorded tasks: {len(wrong)} outside what is required",
             f"    the fit's error, before the margin: mean {100 * sum(errors) / len(errors):.1f}%, worst "
             f"{100 * max(errors):.1f}%",
             f"    estimate over recorded: {low[0]:.3f} ({low[1].where}) to {high[0]:.3f} ({high[1].where}); under 1 "
             f"is too short, and {MOST_TIMES:g} is the most"]
    return lines + [f"    OUTSIDE {w}" for w in wrong], wrong


def report(robots: list[str] | None = None) -> int:
    """1 if a shipped pace is wrong for a recorded task, else 0."""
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
