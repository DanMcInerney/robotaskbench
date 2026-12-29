"""`rtb dev validate`: RTB's models against recordings of real robots (docs/physical-validation.md).

Each replay puts a model at a recorded state, drives it open loop with the recorded inputs, and compares it with the
recording: a servo at several horizons (servos.py), an arm over whole episodes (so101.py, aloha.py). Where holding the
first state would err less, the model says less than no model.

The tables are committed under validate/. `so101.csv` and `aloha.csv` come from the committed extracts, to which nothing
was fitted. `servos.csv` needs `--set all` and logs that `--fetch` downloads: they carry no licence, so no extract of
them is committed. Not covered, for want of a usable public recording: LeKiwi's drive and arm, and the Burger and the
Microduck as whole robots."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from . import sources
from .table import FOLDER, Row, read, rounded, show, worse, write

KITS = {"servos": (sources.BAM_XL330, sources.BAM_STS3215), "so101": (), "aloha": ()}
EXTRACT = FOLDER / "extract"


def notes_path(kit: str) -> Path:
    return FOLDER / f"{kit}-notes.json"


def _progress(kit: str):
    if not sys.stderr.isatty():
        return None
    return lambda n, total, name: print(f"\r  {kit}: {n + 1}/{total} {name:40s}", end="", file=sys.stderr, flush=True)


def measure(kit: str, set_name: str, progress=None) -> tuple[list[Row], dict]:
    if kit == "so101":
        from . import so101

        return so101.measure(EXTRACT / "so101" / "held-out.npz", progress), {}
    if kit == "aloha":
        from . import aloha

        return aloha.measure(EXTRACT / "aloha" / "episodes.npz", progress), {}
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


def run(kits=None, set_name: str | None = None, fetch: bool = False, write_tables: bool = False, out=print) -> int:
    """0 when every kit's table holds or was written, 1 when a row got worse, 2 when recordings were not fetched."""
    kits = list(kits or KITS)
    set_name = set_name or ("all" if fetch else "extract")
    sets = ("all", "extract") if set_name == "all" else ("extract",)
    if fetch:
        for source in dict.fromkeys(s for kit in kits for s in KITS[kit]):
            out(f"{source.name}: {sources.fetch(source)} ({source.licence})")
    code, unread = 0, False
    for kit in kits:
        measured, notes = [], {}
        for s in sets if KITS[kit] else ("extract",):
            try:
                rows, notes[s] = measure(kit, s, _progress(kit))
            except sources.Missing as e:  # nothing was measured, which is no verdict (rtb/exits.py)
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
