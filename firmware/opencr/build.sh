#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
#
# The TurtleBot3 Burger's OpenCR firmware, built for the PC from ROBOTIS's own sources (research/2026-11-02/
# turtlebot3.md §3); docker/world.Dockerfile's opencr-firmware stage runs it:
#
#     bash build.sh OPENCR D2A GCC5 SHIPPED OUT
#
# OPENCR is ROBOTIS's OpenCR checkout at tag 1.5.2 (the board package under arduino/opencr_arduino/opencr/), D2A
# Dynamixel2Arduino at tag 0.6.2, GCC5 ARM's gcc-arm-none-eabi-5_4-2016q2 unpacked, SHIPPED the burger.opencr that
# OpenCR-Binaries' turtlebot3/ROS2/0.2.1 holds. Both checkouts must be clean before and after. This file's directory
# is RTB's side (firmware/opencr/), with RTB's files every robot's program shares beside it (firmware/common/). Steps:
#   1. the ARM reference build, by platform.txt's recipes with 5-2016-q2 (tools/armbuild.py): OUT/arm/burger.elf,
#      burger.map, burger.bin;
#   2. the pin (tools/pin.py): that build must be the shipped burger.opencr's image byte for byte;
#   3. the host build (tools/hostbuild.py, which compiles abi/check.cpp's type identities on the way): OUT/opencr-rtb,
#      a static 32-bit Linux program, with -g (debug information changes no code) for gdb and step 5;
#   4. the surface (tools/surface.py): OUT/surface.json, what ROBOTIS's kept objects need of RTB, by owner;
#   5. the layouts (tools/layoutparity.py): OUT/layoutparity.json, every struct, union and enum the
#      ARM build's DWARF and the host's both define, compared member by member;
#   6. the licence beside the program: NOTICE and COPYING (B0.md §6).
# The tests read 4 and 5 (tests/test_turtlebot3_firmware.py); the build fails only on what cannot be a program.
# JOBS (default 8) sets the compiles' parallelism. Any check that fails ends the build.
#
# Reproducible: two builds of one key are byte-identical. The work goes in one fixed directory, WORK, since the
# program's debug information and the reports name the paths they were built at, and step 3 runs twice there, the
# build failing unless the two hosts' outputs are equal byte for byte (fixed path
# rather than -fdebug-prefix-map, which would leave report.json's and link.cmd's paths random).
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 LC_ALL=C
[ $# -eq 5 ] || { echo "usage: bash build.sh OPENCR D2A GCC5 SHIPPED OUT" >&2; exit 2; }
OPENCR=$(cd "$1" && pwd)
D2A=$(cd "$2" && pwd)
GCC5=$(cd "$3" && pwd)
SHIPPED=$4
OUT=$5
RTB=$(cd "$(dirname "$0")" && pwd)
JOBS=${JOBS:-8}
WORK=/tmp/rtb-opencr-build
[ ! -e "$WORK" ] || { echo "build.sh: $WORK exists; the build's fixed work directory must start empty" >&2; exit 1; }
mkdir -p "$WORK" "$OUT"

clean() {
    local s repo
    for repo in "$OPENCR" "$D2A"; do
        s=$(git -C "$repo" status --porcelain)
        if [ -n "$s" ]; then
            echo "build.sh: $repo is modified $1:" >&2
            echo "$s" >&2
            exit 1
        fi
    done
}
clean "before the build"
# ARM's 2016 toolchain is a 32-bit x86 program: under QEMU where this stage runs none itself (../common/run32.sh)
sh "$RTB/../common/run32.sh" setup "$GCC5"

echo "== 1. ARM reference build"
python3 "$RTB/tools/armbuild.py" --opencr "$OPENCR" --d2a "$D2A" --toolchain "$GCC5" --out "$WORK/arm" -j "$JOBS"

echo "== 2. the pin"
python3 "$RTB/tools/pin.py" --built "$WORK/arm/burger.bin" --shipped "$SHIPPED"
mkdir -p "$OUT/arm"
cp "$WORK/arm/burger.elf" "$WORK/arm/burger.map" "$WORK/arm/burger.bin" "$WORK/arm/units.json" "$OUT/arm/"

echo "== 3. the host build"
python3 "$RTB/tools/hostbuild.py" --arm "$WORK/arm" --rtb "$RTB" --out "$WORK/host" -j "$JOBS" --debug-info
mv "$WORK/host" "$WORK/host-first"
python3 "$RTB/tools/hostbuild.py" --arm "$WORK/arm" --rtb "$RTB" --out "$WORK/host" -j "$JOBS" --debug-info
for f in opencr-rtb report.json link.cmd; do
    cmp "$WORK/host-first/$f" "$WORK/host/$f" || { echo "build.sh: two host builds differ in $f" >&2; exit 1; }
done
echo "build.sh: two host builds are byte-identical"
cp "$WORK/host/opencr-rtb" "$WORK/host/report.json" "$WORK/host/link.cmd" "$OUT/"

echo "== 4. the surface"
python3 "$RTB/tools/surface.py" "$WORK/host" > "$OUT/surface.json"

echo "== 5. the layouts"
python3 "$RTB/tools/layoutparity.py" "$WORK/arm/burger.elf" "$WORK/host/opencr-rtb" > "$OUT/layoutparity.json"

echo "== 6. the licence"
cp "$RTB/NOTICE" "$RTB/COPYING" "$OUT/"
clean "after the build"
rm -rf "$WORK"
ls -l "$OUT" "$OUT/arm"
