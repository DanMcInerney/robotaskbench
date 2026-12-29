"""A kit's fidelity table, a CSV under validate/. A row is one quantity at one horizon: RTB's error and the error of
holding the first state, each the median over the windows with the 90th percentile. Its `set` is `all`, every recording
of the source, or `extract`, the few committed under validate/extract/."""

from __future__ import annotations

import csv
import io
import math
from dataclasses import astuple, dataclass, fields
from pathlib import Path

import numpy as np

from ..core.world import REPO

FOLDER = REPO / "validate"
MARGIN = 0.05  # how much of the committed error a row's may rise by
FLOOR = 1e-6
SAME = 1e-3  # a hold error further than this from the committed one means other recordings or windows
DIGITS = 6


@dataclass(frozen=True)
class Row:
    set: str
    quantity: str
    horizon_s: float | None
    rtb: float
    rtb_p90: float
    hold: float
    hold_p90: float
    unit: str
    recordings: int
    windows: int
    source: str

    @property
    def key(self) -> tuple:
        return (self.set, self.source, self.quantity, self.horizon_s)


def spread(values) -> tuple[float, float]:
    """(the median, the 90th percentile) of a row's windows."""
    x = np.asarray(values, float)
    return float(np.median(x)), float(np.percentile(x, 90))


def _fig(x: float) -> str:
    return f"{x:.{DIGITS}g}"


def text(rows: list[Row]) -> str:
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow([f.name for f in fields(Row)])
    for r in rows:
        w.writerow([r.set, r.quantity, "" if r.horizon_s is None else f"{r.horizon_s:g}", _fig(r.rtb), _fig(r.rtb_p90),
                    _fig(r.hold), _fig(r.hold_p90), r.unit, r.recordings, r.windows, r.source])
    return out.getvalue()


def parse(body: str) -> list[Row]:
    rows = []
    for d in csv.DictReader(io.StringIO(body)):
        rows.append(Row(d["set"], d["quantity"], float(d["horizon_s"]) if d["horizon_s"] else None, float(d["rtb"]),
                        float(d["rtb_p90"]), float(d["hold"]), float(d["hold_p90"]), d["unit"], int(d["recordings"]),
                        int(d["windows"]), d["source"]))
    return rows


def path_of(kit: str) -> Path:
    return FOLDER / f"{kit}.csv"


def read(kit: str) -> list[Row]:
    p = path_of(kit)
    return parse(p.read_text(encoding="utf-8")) if p.exists() else []


def write(kit: str, rows: list[Row]) -> Path:
    p = path_of(kit)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text(rows), encoding="utf-8")
    return p


def rounded(rows: list[Row]) -> list[Row]:
    """The rows as the file keeps them."""
    return parse(text(rows))


def show(kit: str, rows: list[Row]) -> str:
    lines = [f"{kit}: RTB's error against the recording, beside the error of holding the last state "
             "(median over the windows; 90th percentile in brackets)",
             f"  {'set':8s} {'quantity':18s} {'horizon':>8s} {'RTB':>24s} {'held':>24s}  {'unit':12s} "
             f"{'recordings':>10s} {'windows':>8s}  source"]
    for r in rows:
        h = "" if r.horizon_s is None else f"{r.horizon_s:g} s"
        a, b = f"{r.rtb:.4g} ({r.rtb_p90:.4g})", f"{r.hold:.4g} ({r.hold_p90:.4g})"
        if r.horizon_s is None:
            verdict = ""
        else:
            verdict = "  RTB better" if r.rtb < r.hold else "  HELD BETTER: the model says less than no model"
        lines.append(f"  {r.set:8s} {r.quantity:18s} {h:>8s} {a:>24s} {b:>24s}  {r.unit:12s} {r.recordings:>10d} "
                     f"{r.windows:>8d}  {r.source}{verdict}")
    return "\n".join(lines)


def _name(r: Row) -> str:
    return f"{r.source} {r.quantity}" + ("" if r.horizon_s is None else f" at {r.horizon_s:g} s") + f" ({r.set})"


def worse(committed: list[Row], now: list[Row]) -> tuple[list[str], list[str]]:
    """(what fails the check, what is only said). A row fails when RTB's error rose by more than MARGIN (and FLOOR),
    when its hold error moved, or when only one of the tables has it: the table is then not this tree's."""
    old = {r.key: r for r in committed}
    sets = {r.set for r in now}
    fails, says = [], []
    seen = set()
    for r in now:
        seen.add(r.key)
        name = _name(r)
        o = old.get(r.key)
        if o is None:
            fails.append(f"{name}: measured, but the committed table has no such row: write the table again "
                         "(`rtb dev validate --write`)")
            continue
        if not math.isclose(r.hold, o.hold, rel_tol=SAME, abs_tol=FLOOR) or r.windows != o.windows:
            fails.append(f"{name}: the held state's error is {r.hold:.6g} {r.unit} over {r.windows} windows, the "
                         f"committed table's {o.hold:.6g} over {o.windows}: the recordings or the windows changed, "
                         "not the model; write the table again (`rtb dev validate --write`)")
            continue
        if r.rtb > o.rtb * (1.0 + MARGIN) + FLOOR:
            fails.append(f"{name}: RTB's error is {r.rtb:.6g} {r.unit}, the committed table's {o.rtb:.6g}: worse by "
                         f"{(r.rtb / o.rtb - 1.0) * 100.0 if o.rtb else float('inf'):.1f}%, over the {MARGIN:.0%} "
                         "allowed. If the model changed on purpose, say why and write the table again "
                         "(`rtb dev validate --write`)")
        elif r.rtb < o.rtb * (1.0 - MARGIN) - FLOOR:
            says.append(f"{name}: RTB's error is {r.rtb:.6g} {r.unit}, better than the committed {o.rtb:.6g}: write "
                        "the table again so the check holds the gain (`rtb dev validate --write`)")
    for key, o in old.items():
        if o.set in sets and key not in seen and any(r.source == o.source for r in now):
            fails.append(f"{_name(o)}: committed, but not measured now: write the table again (`rtb dev validate --write`)")
    return fails, says


__all__ = ["FOLDER", "MARGIN", "Row", "astuple", "parse", "path_of", "read", "rounded", "show", "spread", "text",
           "worse", "write"]
