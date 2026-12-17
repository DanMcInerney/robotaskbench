"""What the PC's program keeps of the Burger's firmware, what RTB replaces, what it leaves out, and what it adds. sketch.py says what the Arduino builder compiles; this module says what
becomes of each of those files in the host build, and is the one place that says it (hostbuild.py builds by it,
surface.py measures by it, NOTICE is written from it).

A unit is named as sketch.Sketch.relative names it: `sketch/<name>.ino.cpp`, `board/<path in the board package>`,
`d2a/<path in Dynamixel2Arduino>`. Every unit must match exactly one rule, or the build stops.
"""

from __future__ import annotations

import re
from pathlib import Path

V = "board/variants/OpenCR/"
# (pattern, disposition, detail): "kept" (compiled as ROBOTIS wrote it), "replaced" (RTB's file in its place: detail
# is its path under firmware/opencr/), "left out" (detail says what takes its place)
RULES = [
    (V + r"lib/STM32F7xx_HAL_Driver/Src/[^/]+\.c", "left out",
     "ST's HAL sources: RTB's HAL functions (port/hal_*.c) take their place; ST's headers are compiled as they are"),
    (V + r"hw/usb_cdc/[^/]+\.c", "left out",
     "ST's USB device library and ROBOTIS's CDC interface (MCD-ST Liberty V2): RTB's USB device takes their place"),
    (V + r"bsp/opencr/stm32f7xx_it\.c", "left out", "the core exceptions' handlers: RTB's vectors (port/vectors.c)"),
    (V + r"bsp/opencr/system_stm32f7xx\.c", "left out",
     "CMSIS's SystemInit and SystemCoreClock: the process frame (port/boot.c) and RTB's RCC model (port/hal.c)"),
    (V + r"bsp/opencr/startup/startup_stm32f746xx\.S", "left out",
     "the reset handler and the vector table: the process frame (port/boot.c) and port/vectors.c"),
    (V + r"bsp/opencr/syscalls\.c", "left out", "newlib's system calls: the host C library"),
    (V + r"hw/driver/drv_micros\.c", "replaced", "port/drv_micros.c"),
    (V + r"bsp/opencr/system_clock\.c", "replaced", "port/system_clock.c"),
    (r"sketch/turtlebot3_burger\.ino\.cpp", "kept", "the sketch"),
    (r"board/libraries/(turtlebot3_ros2/src|IMU|SPI|OLLO|RC100)/.+\.(c|cpp)", "kept", "ROBOTIS's libraries"),
    (r"d2a/src/.+\.(c|cpp)", "kept", "Dynamixel2Arduino 0.6.2"),
    (r"board/cores/arduino/.+\.(c|cpp)", "kept", "ROBOTIS's Arduino core"),
    (V + r"(variant|main)\.cpp", "kept", "the variant"),
    (V + r"hw/(hw\.c|driver/(?!drv_micros\.c)[^/]+\.c)", "kept", "ROBOTIS's drivers (hw/driver)"),
    (V + r"bsp/opencr/bsp\.c", "kept", "the board's init"),
]
# RTB's own C, added to the program (firmware/opencr/ and firmware/common/)
ADDED_DIRS = ("port", "bsp", "chips")
COMMON_DIR = "../common"


def disposition(unit: str) -> tuple[str, str]:
    hits = [(kind, detail) for pattern, kind, detail in RULES if re.fullmatch(pattern, unit)]
    if len(hits) != 1:
        raise SystemExit(f"fileset.py: {unit} matches {len(hits)} rules, not one")
    return hits[0]


def added(rtb: Path) -> list[Path]:
    """RTB's own sources, by directory and name, but those that replace ROBOTIS's: this robot's, then the shared
    ones"""
    replacements = {detail for _, kind, detail in RULES if kind == "replaced"}
    out = [p for d in ADDED_DIRS for p in sorted((rtb / d).glob("*.c"))
           if p.relative_to(rtb).as_posix() not in replacements]
    return out + sorted((rtb / COMMON_DIR).resolve().glob("*.c"))
