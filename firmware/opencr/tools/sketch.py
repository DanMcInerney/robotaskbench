"""What ROBOTIS's Burger sketch compiles, as the Arduino builder decides it for the OpenCR board: the one owner of the firmware's file set, for both builds (armbuild.py, the reference with
platform.txt's recipes; hostbuild.py, the PC's program).

    python3 sketch.py --opencr OPENCR --d2a D2A [--json]

OPENCR is ROBOTIS's OpenCR checkout at tag 1.5.2 (its `arduino/opencr_arduino/opencr/` is the board package: cores,
variants, libraries, platform.txt, boards.txt); D2A is Dynamixel2Arduino at tag 0.6.2, the one library the Burger's
sketch needs that the board package does not hold (on the build machine it sits in the sketchbook's libraries).

The Arduino builder's rules this follows (arduino-builder 1.x, the IDE 1.8 series ROBOTIS's sketches target; read,
not run, since no Arduino IDE is in the build):
- **The sketch**: the .ino becomes `<name>.ino.cpp`: `#include <Arduino.h>`, a `#line 1` back to the .ino, then the
  .ino's text. (The builder also inserts prototypes for the .ino's functions after its includes; setup and loop are
  declared already by Arduino.h, so there are none to add here.)
- **Libraries** are found from the sketch's includes: the sketch is preprocessed with the include path so far, and
  each header the preprocessor cannot find names the library that provides it, which joins the path (its `src/` for a
  library with library.properties and src/, else its root, plus `utility/` for that library's own files); then each
  library's own sources are scanned the same way, in the order the libraries were found. `libraries()` reproduces
  that search with the ARM compiler, so the order is the builder's, not a guess.
- **What compiles, in what order**: per directory the .S files, then .c, then .cpp, each sorted by name. The sketch
  first; then each library, in the order found (a src/ library recursively, directory by directory; a flat library's
  root, then its utility/); then the core (cores/arduino, recursively, every .S, then every .c, then every .cpp, in
  walk order) into core.a; and the variant (variants/OpenCR, the same way) as objects.
- **The link** takes the sketch's, the libraries' and the variant's objects in that order, then core.a whole
  (platform.txt's recipe.c.combine.pattern).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

SKETCH = "libraries/turtlebot3_ros2/examples/turtlebot3_burger/turtlebot3_burger.ino"
BOARD = "arduino/opencr_arduino/opencr"  # the board package inside the OpenCR checkout
VARIANT = "variants/OpenCR"
CORE = "cores/arduino"
# boards.txt's OpenCR.build.inc1..7 (inc7 is empty, which the recipe turns into the variant directory itself)
VARIANT_INCLUDES = ["bsp/opencr", "bsp/opencr/include", "hw", "hw/driver", "hw/usb_cdc",
                    "lib/STM32F7xx_HAL_Driver/Inc/", ""]
# platform.txt's defines for the OpenCR board: compiler.warning_flags (the IDE's default, "None"), -DBOARD_{variant},
# boards.txt's build.common_flags and the recipe's own. ARDUINO is the IDE's version (runtime.ide.version), 1.8.19
# (assumed: nothing in the kept code reads it).
DEFINES = ["-DDEBUG_LEVEL=DEBUG_NONE", "-DBOARD_OpenCR", "-DF_CPU=216000000L", "-DARDUINO=10819",
           "-DARDUINO_OpenCR", "-DARDUINO_ARCH_OPENCR", "-DSTM32F746xx", "-D__OPENCR__"]
SOURCE_SUFFIXES = (".S", ".c", ".cpp")


@dataclass
class Library:
    name: str
    root: Path
    recursive: bool  # library.properties and src/: compile src/ recursively; else the root and utility/

    @property
    def source_dir(self) -> Path:
        return self.root / "src" if self.recursive else self.root

    @property
    def include_dirs(self) -> list[Path]:
        return [self.source_dir]

    @property
    def own_include_dirs(self) -> list[Path]:
        """What the library's own files also see: a flat library's utility/"""
        u = self.root / "utility"
        return [u] if not self.recursive and u.is_dir() else []

    def sources(self) -> list[Path]:
        if self.recursive:
            return by_directory(self.source_dir)
        out = in_directory(self.root)
        u = self.root / "utility"
        return out + (in_directory(u) if u.is_dir() else [])


@dataclass
class Unit:
    """One compiled file: its source, which part of the build it belongs to, and the include path its compile sees"""
    source: Path
    part: str  # "sketch", "library:<name>", "core", "variant"
    includes: list[Path] = field(default_factory=list)


def in_directory(d: Path) -> list[Path]:
    """One directory's sources, not recursing: .S, then .c, then .cpp, each sorted by name"""
    files = sorted(p for p in d.iterdir() if p.is_file())
    return [p for suffix in SOURCE_SUFFIXES for p in files if p.suffix == suffix]


def by_directory(d: Path) -> list[Path]:
    """A src/ library: this directory's sources, then each subdirectory's, sorted by name"""
    out = in_directory(d)
    for sub in sorted(p for p in d.iterdir() if p.is_dir()):
        out += by_directory(sub)
    return out


def walk_by_suffix(d: Path) -> list[Path]:
    """The core and the variant: every .S under d in walk order, then every .c, then every .cpp"""
    walk = _walk_order(d)
    return [p for suffix in SOURCE_SUFFIXES for p in walk if p.suffix == suffix]


def _walk_order(d: Path) -> list[Path]:
    """Every file under d in filepath.Walk's order: entries by name, a directory's contents where it falls"""
    out: list[Path] = []
    for p in sorted(d.iterdir(), key=lambda q: q.name):
        if p.is_dir():
            out += _walk_order(p)
        else:
            out.append(p)
    return out


class Sketch:
    """The Burger's firmware as the Arduino builder compiles it"""

    def __init__(self, opencr: Path, d2a: Path):
        self.opencr = opencr.resolve()
        self.board = self.opencr / BOARD
        self.d2a = d2a.resolve()
        self.variant = self.board / VARIANT
        self.core = self.board / CORE
        self.ino = self.board / SKETCH
        for p in (self.board / "platform.txt", self.ino, self.d2a / "src" / "Dynamixel2Arduino.h"):
            if not p.is_file():
                sys.exit(f"sketch.py: no {p}")

    # ---- what the builder can choose from
    def candidates(self) -> list[Library]:
        libs = []
        for root in sorted(p for p in (self.board / "libraries").iterdir() if p.is_dir()) + [self.d2a]:
            recursive = (root / "library.properties").is_file() and (root / "src").is_dir()
            name = root.name if root != self.d2a else "Dynamixel2Arduino"
            libs.append(Library(name, root, recursive))
        return libs

    def base_includes(self) -> list[Path]:
        """The recipe's compiler.libs.c.flags (boards.txt's inc1..7), then the builder's {includes}: the core and the
        variant (the libraries follow, for the sketch's and the libraries' own compiles)"""
        return [self.variant / i for i in VARIANT_INCLUDES] + [self.core, self.variant]

    def sketch_cpp(self, out: Path) -> Path:
        """The builder's <sketch>.ino.cpp, written into out"""
        cpp = out / (self.ino.name + ".cpp")
        text = self.ino.read_text(encoding="utf-8")
        cpp.write_text(f'#include <Arduino.h>\n#line 1 "{self.ino.as_posix()}"\n{text}', encoding="utf-8")
        return cpp

    # ---- the builder's library search
    def libraries(self, cc: str, flags: list[str], work: Path) -> list[Library]:
        """The libraries the sketch uses, in the order the builder finds them (the docstring), by preprocessing with
        the compiler `cc` and `flags` (the ARM build's)"""
        cands = self.candidates()
        found: list[Library] = []
        queue = [self.sketch_cpp(work)]
        scanned: set[Path] = set()
        while queue:
            src = queue.pop(0)
            if src in scanned:
                continue
            scanned.add(src)
            owner = next((lib for lib in found if lib.root in src.parents), None)
            while True:
                incs = self.base_includes() + [d for lib in found for d in lib.include_dirs]
                if owner:
                    incs += owner.own_include_dirs
                cmd = [cc, *flags, "-E", "-o", os.devnull, *[f"-I{d}" for d in incs], str(src)]
                if src.suffix == ".c":
                    cmd.insert(1, "-xc")
                r = subprocess.run(cmd, capture_output=True, text=True)
                if r.returncode == 0:
                    break
                m = re.search(r"fatal error: ([^:\s]+): No such file or directory", r.stderr)
                if not m:
                    sys.exit(f"sketch.py: preprocessing {src} failed:\n{r.stderr[-2000:]}")
                lib = self.provider(m.group(1), cands, found)
                found.append(lib)
                queue += lib.sources()
        return found

    def provider(self, header: str, cands: list[Library], found: list[Library]) -> Library:
        have = [lib for lib in cands if (lib.source_dir / header).is_file() and lib not in found]
        if not have:
            sys.exit(f"sketch.py: no library provides {header}")
        named = [lib for lib in have if lib.name == Path(header).stem]
        if len(named) == 1:
            return named[0]
        if len(have) > 1:
            sys.exit(f"sketch.py: {header} is in several libraries: {[lib.name for lib in have]}")
        return have[0]

    # ---- the units, in the builder's order
    def units(self, libs: list[Library], work: Path) -> list[Unit]:
        incs = self.base_includes() + [d for lib in libs for d in lib.include_dirs]
        out = [Unit(self.sketch_cpp(work), "sketch", incs)]
        for lib in libs:
            out += [Unit(s, f"library:{lib.name}", incs + lib.own_include_dirs) for s in lib.sources()]
        base = self.base_includes()  # the core's and the variant's compiles see no library
        out += [Unit(s, "variant", base) for s in walk_by_suffix(self.variant)]
        out += [Unit(s, "core", base) for s in walk_by_suffix(self.core)]
        return out

    def relative(self, p: Path) -> str:
        """A source's name as RTB's file set knows it: board/<path in the board package>, d2a/<path>, or the sketch"""
        p = p.resolve()
        if self.board in p.parents:
            return "board/" + p.relative_to(self.board).as_posix()
        if self.d2a in p.parents:
            return "d2a/" + p.relative_to(self.d2a).as_posix()
        return "sketch/" + p.name


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--opencr", type=Path, required=True)
    ap.add_argument("--d2a", type=Path, required=True)
    ap.add_argument("--cc", default="arm-none-eabi-g++")
    ap.add_argument("--work", type=Path, required=True)
    a = ap.parse_args()
    import armbuild  # noqa: E402  (the reference build's flags)

    s = Sketch(a.opencr, a.d2a)
    a.work.mkdir(parents=True, exist_ok=True)
    libs = s.libraries(a.cc, armbuild.CPP_FLAGS, a.work)
    units = s.units(libs, a.work)
    print(json.dumps({"libraries": [lib.name for lib in libs],
                      "units": [[s.relative(u.source), u.part] for u in units]}, indent=1))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
