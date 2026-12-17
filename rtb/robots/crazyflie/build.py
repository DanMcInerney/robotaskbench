"""The Crazyflie 2.1+'s firmware build, as RTB runs it: Bitcraze's release 2026.08, unmodified, built for the PC, with one function of its commander.c renamed and
wrapped by RTB's firmware/crazyflie/deviation/hover.c, a stated deviation (a flying drone's setpoint 2 s old makes it
hover, where 2026.08 locks it). This module says which build the sources give and where it is; the exchange with the
running program, the board and the replays are rtb/robots/crazyflie/firmware.py's.

- `key()`: the build's identity, a hash of the world image's `crazyflie-firmware` stage (the pinned tag and commit,
  the toolchains) and of every file under firmware/crazyflie/ (build.sh among them) and firmware/common/, with line
  endings as committed (LF). `firmware_dir()`: where a build of that key lives, assets/cache/crazyflie-firmware/<key>/.
- `build()`: `rtb dev assets --only crazyflie-firmware`, which exports both programs, for local episodes, with `docker build
  -f docker/world.Dockerfile --target crazyflie-firmware-out -o DIR .`: Docker is needed once per key, never per
  episode. The world image builds the Linux program itself, from the same stage. The firmware's tests call it first
  (tests/test_crazyflie_firmware.py's `firmware_build`), so no tier runs them without the key's build.
- `program()` and `toc()`: this platform's program and the firmware's tables (`toc.json`: CRTP's ids of every
  parameter and log variable).
- `LAUNCHER`: the second build, with the launcher deck's out-of-tree driver (firmware/crazyflie/launcher/), from the
  same stage and key: its programs `cf2-rtb-launcher` and `cf2-rtb-launcher.exe`, its tables `toc-launcher.json`. A
  drone that carries the launcher runs it (rtb/robots/crazyflie/kit.py's `launcher` option); every other runs `BUILD`'s.

What every firmware built for the PC shares (the key, the cache, Docker, the program) is firmware_build.py's; this
module is its Crazyflie instance, `BUILD`, and the Crazyflie's tables.
"""

from __future__ import annotations

import dataclasses
import json
from functools import lru_cache
from pathlib import Path

from rtb.core.world import REPO
from rtb.kits.firmware_build import FirmwareBuild, Source, program_sha16  # noqa: F401 (firmware.py's)

FIRMWARE = REPO / "firmware" / "crazyflie"
COMMON = REPO / "firmware" / "common"  # the board layer every firmware in the loop shares: transport, event clock
IMAGE = Path("/opt/rtb/crazyflie")  # the world image's build
OUTPUTS = ("cf2-rtb.exe", "cf2-rtb", "toc.json", "toc-arm.json", "toc-linux.json", "toc-windows.json",
           "source.tar.gz", "COPYING", "NOTICE", "libm-arm.json", "libm-check", "libm-check.exe",
           "cf2-rtb-launcher.exe", "cf2-rtb-launcher", "toc-launcher.json", "toc-launcher-arm.json",
           "toc-launcher-linux.json", "toc-launcher-windows.json")
TOCS = {"cf2-rtb": "toc.json", "cf2-rtb-launcher": "toc-launcher.json"}  # each program's tables, by its name
RELEASE = "2026.08"
BUILD = FirmwareBuild(stage="crazyflie-firmware", title="Crazyflie",
                      sources=(Source("", FIRMWARE), Source("common/", COMMON)), outputs=OUTPUTS,
                      program_name="cf2-rtb", windows_program="cf2-rtb.exe", image_dir=IMAGE,
                      how="run `uv run python -m rtb dev assets --only crazyflie-firmware`")
LAUNCHER = dataclasses.replace(BUILD, program_name="cf2-rtb-launcher", windows_program="cf2-rtb-launcher.exe")
CACHE = BUILD.cache
stage_text, key, firmware_dir, built, build, program = (BUILD.stage_text, BUILD.key, BUILD.firmware_dir, BUILD.built,
                                                        BUILD.build, BUILD.program)


@lru_cache(maxsize=4)
def _toc(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def toc(program_path: Path | None = None) -> dict:
    """The firmware's tables (`TOCS`' file beside the program, this platform's first build by default): every
    parameter's and log variable's CRTP id and type."""
    p = Path(program_path or program())
    return _toc(p.with_name(TOCS[p.name.removesuffix(".exe")]))
