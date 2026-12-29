"""The keeper's process, in its container: `python -m rtb.keeper FOLDER IDENT MEASURED`, its own folder, its name, and
the folder of the machine's measured kinds.

It ends once it has been idle for `IDLE_S`, and its folder goes with it; one that died leaves its log there. Nothing is
lost but the trials' lines, which their owners take up again."""

from __future__ import annotations

import shutil
import sys
import time
from functools import partial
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

IDLE_S = 300.0  # with no line open and no trial held
LOOK_S = 1.0
SWEEP_S = 60.0
LOG = "keeper.log"  # in its folder, since its container is removed with it
# A GPU's interrupts are kept off trials only where they come in on fewer than one CPU in this many (2 of 20 on a DGX
# Spark). A balancer may route them to every CPU, which would leave trials none: a guard, not met on a machine
WIDE = 4


def cores() -> tuple[placing.Core, ...]:
    """The machine's whole cores, the fastest class ranked 0."""
    host = machine.host()
    interrupts = set(host.gpu_interrupt_cpus())
    if len(interrupts) * WIDE > host.cpu_count():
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
        except OSError:  # a full disk must not end the keeper
            pass

    engine, layout = Engine(), cores()
    kinds = Kinds(measured)
    keeper = Keeper(kinds)
    cleaning = Cleaning(engine, ident, sum(len(core.cpus) for core in layout))
    measuring = Measuring(keeper, engine, folder, ident, layout)

    def remove(trial: str, only: list[str] | None) -> tuple[list[str], list[str]]:
        """Remove a trial's things, and write its samplers' last lines before its owner hears of it."""
        done = cleaning.remove(trial, only)
        if only is None:
            measuring.settle(trial)
        return done

    server = Server(keeper, folder, remove, kinds.use_of, partial(disk.look, engine, ident), say, measuring.place)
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
                if began - swept >= SWEEP_S:
                    swept = began
                    done, left = cleaning.sweep(lambda: set(keeper.trials) | server.waited_for())
                    if done or left:
                        say(f"swept {', '.join(done) or 'nothing'}" + (f"; left {'; '.join(left)}" if left else ""))
                for trial in server.orphans():
                    done, left = cleaning.remove(trial)
                    keeper.gone(trial)
                    say(f"the trial {trial} had no owner: removed {', '.join(done) or 'nothing'}"
                        + (f"; left {'; '.join(left)}" if left else ""))
            except Exception as why:  # noqa: BLE001 (the next second is tried: a keeper that ended here would void
                # every trial on the machine)
                say(f"a second's work failed: {type(why).__name__}: {why}")
            time.sleep(max(0.0, LOOK_S - (time.monotonic() - began)))
        say(f"idle for {IDLE_S:g} s: the keeper ends")
        ended = True
        return 0
    finally:
        server.close()
        measuring.stop_canary()
        log.close()
        if ended:
            shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
