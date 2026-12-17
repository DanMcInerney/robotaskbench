"""The TurtleBot3 Burger's OpenCR firmware build, as RTB runs it: ROBOTIS's OpenCR 1.5.2 with Dynamixel2Arduino 0.6.2,
unmodified, built for the PC as a static 32-bit Linux program.
This module is the build's `FirmwareBuild` (firmware_build.py, the one owner of what every firmware built for the PC
shares); the exchange with the running program, the board and the replay are rtb/robots/turtlebot3/firmware.py's. It
imports nothing outside the standard library, so it runs in the build stage's own image too.

- `key()`: the build's identity, a hash of the world image's `opencr-firmware` and `opencr-firmware-out` stages (the
  pinned tags, commits and toolchain), of every file under firmware/opencr/ and firmware/common/, and of the two of the
  Crazyflie's tools the stage copies (its hostbuild.py, whose HOST_FLAGS the OpenCR's host build takes, and
  layoutparity.py), with line endings as committed (LF). `firmware_dir()`: assets/cache/opencr-firmware/<key>/.
- `build()`: `docker build -f docker/world.Dockerfile --target opencr-firmware-out -o DIR`, once per key, never per
  episode, and the stage's image tagged `rtb-opencr-firmware:<key>` for running the program on Windows. Test workers
  that ask at once take turns. Nothing prunes the images of earlier keys: they accumulate, one per key.
- `program()`: the program of the current key.
- `linux(args)`: runs `python3 -m <args>` where the program can run: here on Linux; on Windows in the stage's image,
  with this checkout read-only at /repo and the build at /fw (the design's §4.4: the OpenCR's program is Linux's, and
  on Windows it runs in a container; no Windows build exists).
"""

from __future__ import annotations

from pathlib import Path

from rtb.kits.firmware_build import REPO, FirmwareBuild, Source, program_sha16  # noqa: F401 (turtlebot3.firmware's)

FIRMWARE = REPO / "firmware" / "opencr"
COMMON = REPO / "firmware" / "common"
CRAZYFLIE_TOOLS = REPO / "firmware" / "crazyflie" / "tools"
BORROWED = ("hostbuild.py", "layoutparity.py")  # the stage copies them from the Crazyflie's tools
OUTPUTS = ("opencr-rtb", "report.json", "link.cmd", "surface.json", "layoutparity.json", "NOTICE", "COPYING")
PROGRAM = "opencr-rtb"
IMAGE_DIR = Path("/opt/rtb/opencr")  # the world image's copy, with its NOTICE and COPYING (docker/world.Dockerfile)
RELEASE = "OpenCR 1.5.2, Dynamixel2Arduino 0.6.2"
BUILD = FirmwareBuild(stage="opencr-firmware", title="OpenCR",
                      # in their names' order (common/, crazyflie/tools/, opencr/), as the key has hashed them since T4a
                      sources=(Source("common/", COMMON), Source("crazyflie/tools/", CRAZYFLIE_TOOLS, BORROWED),
                               Source("opencr/", FIRMWARE)),
                      outputs=OUTPUTS, program_name=PROGRAM, image_tag="rtb-opencr-firmware", image_dir=IMAGE_DIR,
                      how="build it (rtb.robots.turtlebot3.build.build())")
CACHE = BUILD.cache
stage_text, key, firmware_dir, image, built, build, program, linux, platform_name = (
    BUILD.stage_text, BUILD.key, BUILD.firmware_dir, BUILD.image, BUILD.built, BUILD.build, BUILD.program, BUILD.linux,
    BUILD.platform_name)
