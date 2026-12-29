"""The TurtleBot3 Burger's OpenCR firmware build: ROBOTIS's sources, unmodified, as a static 32-bit Linux program
(firmware/opencr/). Standard library only, since it runs in the build stage's image too. It builds once per `key()`, a
hash of the sources, and on Windows the program runs in the stage's image."""

from __future__ import annotations

from pathlib import Path

from rtb.kits.firmware_build import REPO, FirmwareBuild

FIRMWARE = REPO / "firmware" / "opencr"
RELEASE = "OpenCR 1.5.2, Dynamixel2Arduino 0.6.2"
BUILD = FirmwareBuild(
    stage="opencr-firmware", title="OpenCR", sources=(REPO / "firmware" / "common", FIRMWARE),
    outputs=("opencr-rtb", "report.json", "link.cmd", "surface.json", "layoutparity.json", "NOTICE", "COPYING"),
    image_dir=Path("/opt/rtb/opencr"))  # the world image's copy, with its NOTICE and COPYING (docker/world.Dockerfile)
