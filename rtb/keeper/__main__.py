"""The keeper's own process, in its container: `python -m rtb.keeper FOLDER IDENT MEASURED` (rtb/keeper/__init__.py
says what a keeper is; client.py starts this): its own folder, its name, and the folder of what this machine's
trials were measured to use (kinds.py).

It listens in FOLDER, measures each second, removes what owners that went left, and ends once it has been idle
for `IDLE_S`: no line open, no trial held. Its folder goes with it then; one that died leaves its log there. What it knows it either measures again or finds by its label, so one that
ends, or dies, loses nothing a later keeper needs but the trials' own lines, which their owners take up again.
"""

from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

from ..hosts import machine
from . import disk, placing
from .cleaning import Cleaning
from .engine import Engine, EngineError
from .keeper import Keeper
from .kinds import Kinds
from .measuring import Measuring
from .serve import Server
from .wire import KEEPER, TRIAL

IDLE_S = 300.0  # with no line open and no trial held for this long, the keeper ends
LOOK_S = 1.0
SWEEP_S = 60.0  # how often it looks for things with its label whose trial it does not hold
LOG = "keeper.log"  # in its folder: what it says, since its container is removed with it
# A GPU's interrupts are kept off only where they come in on under one CPU in this many. A DGX Spark's GB10 fires on
# 2 of 20. A line routed to every CPU, as an interrupt balancer may leave one, would else leave a trial no CPU at all
# (not met on a machine: a guard).
WIDE = 4


def cores() -> tuple[placing.Core, ...]:
    """The machine's whole cores as placing.py takes them: each class's cores, the fastest class first, and whether
    a GPU's interrupts come in on one of its CPUs."""
    host = machine.host()
    interrupts = set(host.gpu_interrupt_cpus())
    if len(interrupts) * WIDE > host.cpu_count():  # a routing that names so much of the machine names no CPU to keep off
        interrupts = set()
    found = tuple(placing.Core(tuple(core), rank, bool(interrupts & set(core)))
                  for rank, klass in enumerate(host.classes()) for core in klass.cores)
    return found or tuple(placing.Core((cpu.index,), 0, cpu.index in interrupts) for cpu in host.cpus() if cpu.online)


def main(argv: list[str]) -> int:
    folder, ident, measured = Path(argv[1]), argv[2], Path(argv[3])
    log = open(folder / LOG, "a", encoding="utf-8")

    def say(text: str) -> None:
        try:
            log.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {text}\n")
            log.flush()
        except OSError:  # a full disk: a log unwritten ends no keeper, and decides nothing of a trial
            pass

    engine, layout = Engine(), cores()
    kinds = Kinds(measured)
    keeper = Keeper(kinds)
    cleaning = Cleaning(engine, ident, sum(len(core.cpus) for core in layout))
    measuring = Measuring(keeper, engine, folder, ident, layout)

    def remove(trial: str, only: list[str] | None) -> tuple[list[str], list[str]]:
        """A trial's things, removed, and its samplers' last lines written before its owner hears of it."""
        done = cleaning.remove(trial, only)
        if only is None:
            measuring.settle(trial)
        return done

    server = Server(keeper, folder, remove, kinds.use_of,
                    lambda trial, names, *, caps=None, exact=False: disk.look(engine, ident, trial, names,
                                                                              caps=caps, exact=exact),
                    say, measuring.place)
    say(f"the keeper {ident} listens in {folder}: {len(layout)} cores, "
        f"{sum(core.interrupts for core in layout)} of them a GPU's interrupts'")
    try:
        found = {(row.get("Labels") or {}).get(TRIAL) for row in engine.containers({KEEPER: ident})}
        server.adopt({trial for trial in found if trial})
    except (OSError, EngineError) as why:
        say(f"what a keeper before this one left was not looked for: {why}")
    measuring.start_canary()
    swept, ended = time.monotonic(), False
    try:
        while not server.close_if_idle(IDLE_S):
            began = time.monotonic()
            try:
                measuring.look()
                if began - swept >= SWEEP_S:  # what trials it does not hold left: an owner and a keeper that both died
                    swept = began
                    done, left = cleaning.sweep(lambda: set(keeper.trials) | server.waited_for())
                    if done or left:
                        say(f"swept {', '.join(done) or 'nothing'}" + (f"; left {'; '.join(left)}" if left else ""))
                for trial in server.orphans():
                    done, left = cleaning.remove(trial)
                    keeper.gone(trial)  # one it held, whose line failed in the keeper: its room is free
                    say(f"the trial {trial} had no owner: removed {', '.join(done) or 'nothing'}"
                        + (f"; left {'; '.join(left)}" if left else ""))
            except Exception as why:  # noqa: BLE001 (a second's work that failed is said, and the next is tried: a
                # keeper that ended here would leave every trial on the machine unmeasured, and void)
                say(f"a second's work failed: {type(why).__name__}: {why}")
            time.sleep(max(0.0, LOOK_S - (time.monotonic() - began)))
        say(f"idle for {IDLE_S:g} s: the keeper ends")
        ended = True
        return 0
    finally:
        server.close()
        measuring.stop_canary()
        log.close()
        if ended:  # nothing in its folder is of use to the next keeper: its socket, its canary's lines, its log
            shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
