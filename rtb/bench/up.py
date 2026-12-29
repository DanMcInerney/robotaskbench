"""`rtb up FILE [--trial N|ID]`: one trial of a bench file brought up as a test bed, without a solver, and how to attach
a tool to it. It is `rtb.up(...)` in Python: `bed.robot_host` and `bed.tasks`, then `bed.wait()` for its record.

It must be a lone trial of a robot on the real-time host, whose network a tool's container joins. The episode runs from
the ready line to its limit, a client's `close` or its owner's stop, and its record says that it is no scored trial. The
exit code is 0 where the record counts, 2 where it is void, 130 after a Ctrl-C before it ran."""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from ..exits import Exit, Refused
from . import bench as B


def chosen(bench: B.Bench, trial: int | str = 0) -> B.Planned:
    from ..kits.wire import realtime

    planned = B.plan(bench)
    can = [t.id for t in planned if not t.is_multi_robot and not t.worker_limitation and not t.na
           and realtime(t.robot) is not None]
    where = (f"the trials that can be: {', '.join(can)}" if can else
             "none of its trials can be: a test bed is a lone trial of a robot on the real-time host")
    if isinstance(trial, int) or str(trial).isdigit():
        if not 0 <= int(trial) < len(planned):
            raise Refused(f"{bench.name} has {len(planned)} trials, from 0: no trial {trial}; {where}")
        found = planned[int(trial)]
    else:
        found = next((t for t in planned if t.id == trial), None)
        if found is None:
            raise Refused(f"{bench.name} has no trial {trial!r}; {where}")
    if found.worker_limitation:
        raise Refused(f"{found.id}: {found.worker_limitation}")
    if found.roster:
        raise Refused(f"{found.id} is a roster: a test bed is one robot's; {where}")
    if found.match:
        raise Refused(f"{found.id} is a match: a test bed is one robot's; {where}")
    if found.na:
        raise Refused(f"{found.id} is N/A ({'; '.join(found.na)}); {where}")
    if realtime(found.robot) is None:
        raise Refused(f"{found.id}'s {found.robot} runs in its world's own process, with no network of its own for a "
                      f"tool to join: a test bed is a robot on the real-time host's; {where}")
    return found


@contextmanager
def up(file: str | Path | dict | B.Bench, *, trial: int | str = 0, internet: bool = True,
       reach: Sequence[str] = (), out: str | Path | None = None,
       limit_s: float | None = None, time_scale: float | None = None,
       robot: str | None = None, seed: int | None = None) -> Iterator:
    from ..box.network import WayOut
    from ..core.case import load_case
    from ..core.case_arg import CaseArg
    from ..core.pairs import case_for
    from ..trial.bed import testbed

    bench = B.requested(file, limit_s, time_scale, robot=robot, seed=seed)
    picked = chosen(bench, trial)
    named = CaseArg.from_root(picked.case)
    case = case_for(load_case(named.source), picked.robot)
    with testbed(named, case, picked.seed, way_out=WayOut.of(internet, list(reach)),
                 camera=False if bench.conditions.cameras is False else None,
                 run_dir=Path(out) if out else None,
                 limit_s=picked.limit_override_s, time_scale=picked.time_scale) as bed:
        yield bed


def command(file: str | Path, *, trial: int | str = 0, internet: bool = True, reach: Sequence[str] = (),
            out: str | Path | None = None, limit_s: float | None = None, time_scale: float | None = None,
            robot: str | None = None, seed: int | None = None) -> int:
    """Says the ready lines, then the record. The first signal ends the episode with its result; none cuts its teardown
    short."""
    from ..hosts.teardown import owner
    from ..trial.bed import human_line

    record = failed = None
    with owner():
        try:
            with up(file, trial=trial, internet=internet, reach=reach, out=out,
                    limit_s=limit_s, time_scale=time_scale, robot=robot, seed=seed) as bed:
                try:
                    _say(json.dumps(bed.ready))
                    _say(human_line(bed.ready))
                    try:
                        record = bed.wait()
                    except KeyboardInterrupt:
                        _say("interrupted: ending the episode")
                        record = bed.stop()
                except Exception as error:
                    failed = error
                    raise
        except KeyboardInterrupt:  # before the episode ran, or twice, or in its teardown
            # a signal held by an error's teardown is raised in its place, but the error is the one said
            if record is None and failed is None:
                _say("interrupted: nothing of the episode is left")
                return Exit.INTERRUPTED
    if failed is not None:
        raise failed
    _say(json.dumps(record))  # an interrupt in the teardown changes nothing: the result is in
    return Exit.PASSED if record["valid"] else Exit.NO_VERDICT


def _say(line: str) -> None:
    """A line for the caller, if it still listens."""
    try:
        print(line, flush=True)
    except (OSError, ValueError):
        pass
