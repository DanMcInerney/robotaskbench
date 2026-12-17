"""`rtb up FILE`: one trial of a bench file brought up as a test bed, and how to attach a tool to it; it starts no
solver.

    rtb up house-errands.yaml                  # the file's first trial
    rtb up house-errands.yaml --trial 3        # its fourth, as `rtb check` lists them; or --trial ID

    import rtb
    with rtb.up("house-errands.yaml", trial=0) as bed:
        bed.robot_host, bed.tasks                # then drive it with the product's own client
        bed.wait()                               # its record, once the episode is over

**Which trial.** One of the file's trials, as `rtb check` lists them: its place, from 0, or its id. It must be a lone
trial of a robot on the real-time host, one with its own containers: a test bed is that robot on a network of its own,
which a tool's container joins. A match, an N/A trial and any other robot's are refused by name, with the trials that
can be brought up. Its case, robot and seed are the trial's, and the file's `conditions` hold.

**The bed** (rtb/trial/bed.py) is the trial's world and robot with no solver's box. Its ready line says where the robot
is, on which network, its task channel, and a `docker run` that attaches RTB's box image to it; the tool has the
internet through the proxy unless `internet` is False, and may reach `reach` too. The episode runs from the ready line
to its limit, a client's `close`, or its owner's stop (Ctrl-C; leaving the `with`), and its record is kept in `out`
(by default a folder under runs/ named for the case). It is no scored trial: its record says so.

**The command's code** is 0 where the episode ran and its record counts, whatever came of its task and whoever ended
it (a tool's trial is its own, and Ctrl-C is how one is commonly ended); 2 where it was void or ended with no result;
130 where Ctrl-C came before it ran.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

from ..exits import Exit, Refused
from . import bench as B


def chosen(bench: B.Bench, trial: int | str = 0) -> B.Planned:
    """The trial of `bench` that `trial` names (the module's text), or `rtb.Refused` saying which can be brought up."""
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
       limit_s: float | None = None, time_scale: float | None = None) -> Iterator:
    """`rtb up FILE` (the module's text): the bed of the file's trial `trial`, up (rtb/trial/bed.py's `Bed`)."""
    from ..box.network import WayOut
    from ..core.case import load_case
    from ..core.case_arg import CaseArg
    from ..core.pairs import case_for
    from ..trial.bed import testbed

    bench = B.requested(file, limit_s, time_scale)
    picked = chosen(bench, trial)
    named = CaseArg.from_root(picked.case)
    case = case_for(load_case(named.source), picked.robot)
    with testbed(named, case, picked.seed, way_out=WayOut.of(internet, list(reach)),
                 camera=False if bench.conditions.cameras is False else None,
                 run_dir=Path(out) if out else None,
                 limit_s=picked.limit_override_s, time_scale=picked.time_scale) as bed:
        yield bed


def command(file: str | Path, *, trial: int | str = 0, internet: bool = True, reach: Sequence[str] = (),
            out: str | Path | None = None, limit_s: float | None = None, time_scale: float | None = None) -> int:
    """`rtb up`'s run (the module's text): the ready line and the human one, then the record once the episode is over;
    its exit code. Every signal ends it in the main thread, and none cuts its teardown short (rtb/hosts/teardown.py):
    the first ends the episode with its result, as its owner's stop."""
    from ..hosts.teardown import owner
    from ..trial.bed import human_line

    record = failed = None
    with owner():
        try:
            with up(file, trial=trial, internet=internet, reach=reach, out=out,
                    limit_s=limit_s, time_scale=time_scale) as bed:
                try:
                    _say(json.dumps(bed.ready))
                    _say(human_line(bed.ready))
                    try:
                        record = bed.wait()
                    except KeyboardInterrupt:
                        _say("interrupted: ending the episode")
                        record = bed.stop()
                except Exception as error:  # the episode's own error, which begins its teardown
                    failed = error
                    raise
        except KeyboardInterrupt:  # before the episode ran, or twice, or in its teardown: what it made is removed
            # (`Trial.__exit__`, which runs to its end). A signal held by a teardown that the episode's error began is
            # raised at its end in the error's place: the error is the one said.
            if record is None and failed is None:
                _say("interrupted: nothing of the episode is left")
                return Exit.INTERRUPTED
    if failed is not None:
        raise failed
    _say(json.dumps(record))  # an interrupt in the teardown, the result in: it ends as it would have
    return Exit.PASSED if record["valid"] else Exit.NO_VERDICT


def _say(line: str) -> None:
    """A line on stdout, for the caller; nothing if it has gone, its end of the pipe closed."""
    try:
        print(line, flush=True)
    except (OSError, ValueError):
        pass
