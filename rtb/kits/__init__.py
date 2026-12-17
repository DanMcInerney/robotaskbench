"""Robot kits: one real product each, with its sensors, its body and its own SDK's commands,
and what every robot's package is built on (the pilot, the sheet, the wire's types, the buses and chips, the picture
ring and the camera node).

A kit is a robot package (rtb/robots/__init__.py): a folder with its manifest, whose `kit.py` holds three things:
- `SHEET`, the datasheet (`rtb.kits.sheet.Sheet`): the product, its sensors, its commands and the state it reports,
  with sources. It validates every command and writes what the agent is told.
- `Kit`, the MuJoCo emulation (`rtb.kits.base.KitAdapter`): the body, the sensors with their noise, the SDK's command
  semantics and the pose the real robot would report.
- `Pilot`, the privileged translator (`rtb.kits.pilot.Pilot`) that lets the scripted reference and the cheaters,
  which speak RTB's generic verbs, drive the kit through its SDK commands only. That proves every task a kit is
  admitted to can be done through the real interface.
A kit whose sensing is long keeps it in a module of its own beside it (the Crazyflie's, rtb/robots/crazyflie/sensing.py:
its sensors from the parts' own limits, and the firmware's Kalman filter), and the `Kit` wires it in. How its solver
reaches it is the package's `wire.py` (rtb/kits/wire.py).

`KITS` is every robot package RTB finds, by name. This module imports no kit (and no MuJoCo) until one is asked for, so
`rtb.core` can ask `is_kit` without an engine. The kit contract tests (tests/test_kits.py, tests/test_wire.py) run on
every kit listed here. `DARK` holds the stand-ins a test registers by name for itself
(tests/fixtures/realtime_counter.py is one): run as kits, in no case, and in no folder.
"""

from __future__ import annotations

from importlib import import_module

from .. import robots

KITS = robots.names()  # every robot package RTB finds (rtb/robots/__init__.py), by name
DARK: tuple[str, ...] = ()


def is_kit(name: str) -> bool:
    return name in KITS or name in DARK


def kit_module(name: str):
    if not is_kit(name):
        raise ValueError(f"no kit {name!r}; kits: {', '.join(KITS + DARK)}")
    return import_module(f"rtb.robots.{name}.kit")


def sheet_for(name: str, options: dict | None = None):
    """The kit's datasheet, or None for a robot that is not a kit; for a kit whose options change its sheet (the
    Crazyflie's launcher deck: its module's `sheet_with`), the sheet for these robot options."""
    if not is_kit(name):
        return None
    module = kit_module(name)
    with_options = getattr(module, "sheet_with", None)
    return with_options(options) if options and with_options is not None else module.SHEET
