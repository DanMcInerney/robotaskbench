"""The pin: the ARM reference build of OpenCR 1.5.2 with Dynamixel2Arduino
0.6.2 against the binary ROBOTIS ships for a ROS 2 Burger, OpenCR-Binaries' turtlebot3/ROS2/0.2.1 burger.opencr.

    python3 pin.py --built OUT/burger.bin --shipped burger.opencr

A .opencr file is the loader's header (made by `opencr_ld_shell make BIN NAME VERSION`) and then the image as built:
- 0x000: the magic 0x5555AAAA (bytes AA AA 55 55);
- 0x004: the name, NUL-padded ("burger");
- 0x084: the version, NUL-padded ("V230127R1", the release date);
- 0x104: the image's length in bytes, u32;
- the image from 0x508 (HEADER bytes in), the rest of the header zero.
The pin holds when the header is that and the image equals the reference build byte for byte. It was so the first
time it ran, so any difference fails the build: a build that is not ROBOTIS's own binary
would not be the firmware a buyer's Burger runs.
"""

from __future__ import annotations

import argparse
import hashlib
import struct
import sys
from pathlib import Path

HEADER = 0x508
MAGIC = 0x5555AAAA
NAME, VERSION = b"burger", b"V230127R1"
SHIPPED_SHA256 = "6b445fde733740e9aa35b00ec41843305a609ec3bd9ef602e7bcde415168b1be"  # 0.2.1's burger.opencr


def fail(why: str) -> None:
    sys.exit(f"pin.py: the pin does not hold: {why}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--built", type=Path, required=True)
    ap.add_argument("--shipped", type=Path, required=True)
    a = ap.parse_args()
    built, shipped = a.built.read_bytes(), a.shipped.read_bytes()
    digest = hashlib.sha256(shipped).hexdigest()
    if digest != SHIPPED_SHA256:
        fail(f"{a.shipped} is not 0.2.1's burger.opencr (SHA-256 {digest})")
    header, image = shipped[:HEADER], shipped[HEADER:]
    magic, = struct.unpack_from("<I", header, 0)
    name = header[4:0x84].rstrip(b"\0")
    version = header[0x84:0x104].rstrip(b"\0")
    length, = struct.unpack_from("<I", header, 0x104)
    rest = header[0x108:]
    if magic != MAGIC or name != NAME or version != VERSION or length != len(image) or any(rest):
        fail(f"the header is magic {magic:#x}, name {name!r}, version {version!r}, length {length} for an image of "
             f"{len(image)} bytes, {sum(1 for b in rest if b)} other non-zero bytes")
    if built != image:
        n = min(len(built), len(image))
        first = next((i for i in range(n) if built[i] != image[i]), n)
        fail(f"the reference build is {len(built)} bytes, the shipped image {len(image)}; "
             f"{sum(built[i] != image[i] for i in range(n))} of the first {n} differ, the first at {first:#x} "
             f"(0x{0x08040000 + first:08x} in flash)")
    print(f"pin.py: the reference build is ROBOTIS's burger.opencr {VERSION.decode()} byte for byte: {len(image)} "
          f"bytes, SHA-256 {hashlib.sha256(image).hexdigest()}")


if __name__ == "__main__":
    main()
