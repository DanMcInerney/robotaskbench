"""`rtb dev validate`: RTB's models against recordings of real robots, with no robot (docs/physical-validation.md).

Each replay puts one of RTB's models at a recorded state, drives it open loop with the recorded inputs, and compares
it with the recording at several horizons (rtb/robots/crazyflie/kit.py, servos.py). A row of a kit's table is one
quantity at one horizon: RTB's error, beside the error of holding the state the window started at, each the median over
the windows with the 90th percentile beside it (table.py). Where the held state's error is the smaller, the model says
less than no model at all.

The tables, committed under validate/:
- `crazyflie.csv`: the Crazyflie's plant (rtb/robots/crazyflie/plant.py) against NanoBench's 85 flights that leave the
  floor (set `all`), and against the three stretches of them committed under validate/extract/nanobench/ (`extract`);
- `so101.csv` uses whole held-out SO-101 episodes from the committed extract.
- `servos.csv`: the XL330 (the Microduck's) and the STS3215 (LeKiwi's arm) against BAM's bench logs, `all` only: the
  logs carry no licence, so no extract of them is committed.
For fetched datasets, `<kit>-notes.json`: what the replays keep of each recording (a flight's imbalance, its thrust against
the weight; a servo's error by gain and by goal), written with the `all` rows.

`rtb dev validate` measures the committed extracts and compares them with the table: it fails when a
row's error rose by more than 5 %, or when the table is not what this tree measures (`table.worse`). `--set all`
measures every recording as well, which `--fetch` downloads first (about 150 MB under the cache, sources.py), and
takes about four minutes. `--write` writes what it measured into the tables instead of comparing; with `--set all`
it also cuts the Crazyflie's extract again from the fetched flights (`crazyflie.EXTRACT`).

Not covered: LeKiwi's drive and arm, which no public recording can be replayed against
(none says how the base moved, and an arm's calibration is each unit's own); the Burger, the Pupper and the
Microduck as whole robots, of which no public logs exist; the makers' parameter tables.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from . import sources
from .table import FOLDER, Row, read, rounded, show, worse, write

KITS = {"crazyflie": (sources.NANOBENCH,), "servos": (sources.BAM_XL330, sources.BAM_STS3215), "so101": ()}
SETS = ("extract", "all")
EXTRACT = FOLDER / "extract"


def notes_path(kit: str) -> Path:
    return FOLDER / f"{kit}-notes.json"


def _progress(kit: str):
    if not sys.stderr.isatty():
        return None
    return lambda n, total, name: print(f"\r  {kit}: {n + 1}/{total} {name:40s}", end="", file=sys.stderr, flush=True)


def measure(kit: str, set_name: str, progress=None) -> tuple[list[Row], dict]:
    """A kit's rows over one set of recordings, and its notes; sources.Missing if the set is `all` and the recordings
    are not fetched."""
    if kit == "crazyflie":
        from . import crazyflie

        folder = EXTRACT / crazyflie.SOURCE if set_name == "extract" else sources.need(sources.NANOBENCH)
        return crazyflie.measure(crazyflie.flights(folder), set_name, progress=progress)
    if kit == "so101":
        from . import so101

        return so101.measure(EXTRACT / "so101" / "held-out.npz", progress), {}
    if kit == "servos":
        from . import servos

        if set_name == "extract":  # BAM's logs carry no licence: nothing of them is committed
            return [], {}
        rows, notes = [], {}
        for motor, source in (("xl330", sources.BAM_XL330), ("sts3215", sources.BAM_STS3215)):
            got, notes[motor] = servos.measure(motor, servos.logs(sources.need(source)), set_name, progress=progress)
            rows += got
        return rows, notes
    raise ValueError(f"no kit {kit!r}: {', '.join(KITS)}")


def cut_extract() -> list[Path]:
    """The Crazyflie's committed extract cut again from the fetched flights (`crazyflie.EXTRACT`), NanoBench's licence
    beside it; a stretch no longer named is removed."""
    from . import crazyflie

    src = sources.need(sources.NANOBENCH)
    out = EXTRACT / crazyflie.SOURCE
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, first in crazyflie.EXTRACT:
        p = out / f"{name}_rows{first}-{first + crazyflie.EXTRACT_ROWS - 1}.csv"
        p.write_text(crazyflie.cut(src / f"{name}.csv", first), encoding="utf-8")
        written.append(p)
    for stale in set(out.glob("*.csv")) - set(written):
        stale.unlink()
    (out / "LICENSE").write_bytes((src / "LICENSE").read_bytes())
    return written


def run(kits=None, set_name: str | None = None, fetch: bool = False, write_tables: bool = False, out=print) -> int:
    """`rtb dev validate` (the module's text): 0 when every kit's table holds (or was written), 1 when a row got worse,
    and 2 when recordings to measure were not fetched and nothing measured got worse: until 30 November 2026 that was
    1 too, which a CI job read as a model that got worse."""
    kits = list(kits or KITS)
    set_name = set_name or ("all" if fetch else "extract")
    sets = ("all", "extract") if set_name == "all" else ("extract",)
    if fetch:
        for source in dict.fromkeys(s for kit in kits for s in KITS[kit]):
            out(f"{source.name}: {sources.fetch(source)} ({source.licence})")
    if write_tables and "all" in sets and "crazyflie" in kits:
        for p in cut_extract():
            out(f"cut {p.relative_to(FOLDER.parent)}")
    code, unread = 0, False
    for kit in kits:
        measured, notes = [], {}
        for s in sets if KITS[kit] else ("extract",):
            try:
                rows, notes[s] = measure(kit, s, _progress(kit))
            except sources.Missing as e:  # not fetched: nothing was measured, which is no verdict (rtb/exits.py)
                out(f"{kit}: {e}")
                unread = True
                continue
            finally:
                if sys.stderr.isatty():
                    print(file=sys.stderr)
            if not rows:
                out(f"{kit}: nothing committed to measure in set {s!r}; "
                    "`rtb dev validate --fetch` measures every recording")
            measured += rows
        if not measured:
            continue
        out(show(kit, measured))
        committed = read(kit)
        if write_tables:
            done = {r.set for r in measured}
            rows = [r for r in committed if r.set not in done] + measured
            path = write(kit, sorted(rows, key=lambda r: ("all", "extract").index(r.set)))
            out(f"wrote {path.relative_to(FOLDER.parent)}")
            if notes.get("all"):
                notes_path(kit).write_text(json.dumps(notes["all"], indent=1) + "\n", encoding="utf-8")
                out(f"wrote {notes_path(kit).relative_to(FOLDER.parent)}")
            continue
        fails, says = worse(committed, rounded(measured))
        for line in says:
            out(f"  better: {line}")
        for line in fails:
            out(f"  FAILS: {line}")
        out(f"{kit}: {len(fails)} of {len(measured)} rows fail against validate/{kit}.csv" if fails else
            f"{kit}: every one of {len(measured)} rows holds against validate/{kit}.csv")
        code = code or (1 if fails else 0)
    return code or (2 if unread else 0)
