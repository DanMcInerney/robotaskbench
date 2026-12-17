#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
#
# The Crazyflie 2.1+ firmware, built three ways from Bitcraze's checkout, and again with the launcher deck's out-of-tree driver (launcher/);
# docker/world.Dockerfile's crazyflie-firmware stage runs it:
#
#     bash build.sh FW OUT
#
# FW is Bitcraze's checkout at the pinned tag with the three submodules the build uses (vendor/FreeRTOS, vendor/CMSIS,
# vendor/libdw1000). It must be clean before and after (`git status --porcelain` empty), so the firmware reports its
# tag and not "modified". This file's directory is RTB's side (firmware/crazyflie/), with RTB's files every robot's
# program shares beside it (firmware/common/). Eight steps:
#   1. the ARM reference build, Bitcraze's own: `make cf2_defconfig && make` (FW/build/cf2.elf, cf2.bin, cf2.map);
#   2. the drone's libm for the hosts (tools/libm.py): the newlib
#      members the ARM link takes from libm.a, compiled from the same newlib source (Ubuntu's newlib-source, checked to
#      be the ARM toolchain's version) for each host, into libnewlibm.a;
#   3. the host builds from its compile commands (tools/hostbuild.py), linked with that libm: cf2-rtb, a static 32-bit
#      Linux program, and cf2-rtb.exe, a static 32-bit Windows one; then the proof, from each link's map and inputs,
#      that every libm function the firmware calls is newlib's member as on the drone (libm.py proof), and that
#      FreeRTOS's heap is aligned in each as in the ARM build (tools/heapalign.py);
#   4. libm's contract test (tools/libmcheck.py, libm/check.c): the drone's libm on QEMU's Cortex-M4 and the Linux
#      host's over the same inputs must agree bit for bit. Its Windows side runs in tests/test_crazyflie_firmware.py,
#      natively, against the ARM run's digest: libm-arm.json, with libm-check and libm-check.exe;
#   5. RTB's #define constants against ST's, Arm's and FreeRTOS's (tools/constcheck.py);
#   6. the tables of all three (tools/toc.py), which must be equal, order, CRCs and defaults included: toc.json and
#      toc-{arm,linux,windows}.json;
#   7. the second build, with the launcher deck's driver: Bitcraze's out-of-tree build (its docs/development/oot.md)
#      of a copy of launcher/ in a directory of its own, so neither checkout gains a file; its two host builds, linked
#      with step 2's libm, whose proof must hold for them too, as must the heap's alignment; the three builds' tables,
#      equal (toc-launcher.json and toc-launcher-{arm,linux,windows}.json), and the first build's plus the launcher's
#      group and deck driver and nothing else (toc.py --adds). Steps 4 and 5 hold for it unchanged: it links the same
#      libm, and its host objects are compiled with the same headers and flags as the first build's. Its programs are
#      cf2-rtb-launcher and cf2-rtb-launcher.exe;
#   8. the corresponding source: source.tar.gz, the tag's tree with the three submodules (CMSIS trimmed to the Core
#      and DSP files), newlib's files the host builds read, and RTB's two directories (this file's and common/),
#      plus BUILD-INFO (the pin and the toolchains).
# OUT also gets COPYING (GPL-3.0) and NOTICE. JOBS (default 8) sets make's and the host compiles' parallelism. Any check
# that fails ends the build. QEMU is this stage's only: nothing it runs or builds goes into the world image.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 LC_ALL=C
[ $# -eq 2 ] || { echo "usage: bash build.sh FW OUT" >&2; exit 2; }
FW=$(cd "$1" && pwd)
OUT=$2
RTB=$(cd "$(dirname "$0")" && pwd)
COMMON=$(cd "$RTB/../common" && pwd)
JOBS=${JOBS:-8}
WORK=$(mktemp -d)
mkdir -p "$OUT"

clean() {
    local s
    s=$(git -C "$FW" status --porcelain)
    if [ -n "$s" ]; then
        echo "build.sh: Bitcraze's checkout is modified $1:" >&2
        echo "$s" >&2
        exit 1
    fi
}
clean "before the build"

echo "== 1. ARM reference build"
make -C "$FW" cf2_defconfig > "$WORK/arm.log" 2>&1
if ! make -C "$FW" -j"$JOBS" >> "$WORK/arm.log" 2>&1; then
    tail -60 "$WORK/arm.log" >&2
    exit 1
fi
ls -l "$FW/build/cf2.elf" "$FW/build/cf2.bin"

echo "== 2. the drone's libm for the hosts"
NEWLIB_VERSION=$(dpkg-query -W -f '${Version}' libnewlib-arm-none-eabi)
SOURCE_VERSION=$(dpkg-query -W -f '${Version}' newlib-source)
if [ "$NEWLIB_VERSION" != "$SOURCE_VERSION" ]; then
    echo "build.sh: newlib-source is $SOURCE_VERSION, the ARM toolchain's libnewlib-arm-none-eabi $NEWLIB_VERSION" >&2
    exit 1
fi
TARBALLS=(/usr/src/newlib/newlib-*.tar.xz)
if [ ${#TARBALLS[@]} -ne 1 ] || [ ! -f "${TARBALLS[0]}" ]; then
    echo "build.sh: not one newlib source tarball in /usr/src/newlib: ${TARBALLS[*]}" >&2
    exit 1
fi
mkdir "$WORK/newlib"
tar -xJf "${TARBALLS[0]}" -C "$WORK/newlib"
NEWLIB=$WORK/newlib/$(basename "${TARBALLS[0]}" .tar.xz)
case "$NEWLIB_VERSION" in
    "${NEWLIB##*/newlib-}"-*) ;;
    *) echo "build.sh: $(basename "$NEWLIB") is not the source of newlib $NEWLIB_VERSION" >&2; exit 1 ;;
esac
for t in linux windows; do
    python3 "$RTB/tools/libm.py" build --map "$FW/build/cf2.map" --newlib "$NEWLIB" --rtb "$RTB" --target "$t" \
        --out "$WORK/libm-$t"
done

echo "== 3. host builds"
for t in linux windows; do
    python3 "$RTB/tools/hostbuild.py" --fw "$FW" --rtb "$RTB" --target "$t" --out "$WORK/host-$t" -j "$JOBS" \
        --libm "$WORK/libm-$t/libnewlibm.a"
done
python3 "$RTB/tools/libm.py" proof --map "$FW/build/cf2.map" --archive "$WORK/libm-linux/libnewlibm.a" \
    --target linux --exe "$WORK/host-linux/cf2-rtb"
python3 "$RTB/tools/libm.py" proof --map "$FW/build/cf2.map" --archive "$WORK/libm-windows/libnewlibm.a" \
    --target windows --exe "$WORK/host-windows/cf2-rtb.exe"
python3 "$RTB/tools/heapalign.py" "$FW/build/cf2.elf" "$WORK/host-linux/cf2-rtb" "$WORK/host-windows/cf2-rtb.exe"
cp "$WORK/host-linux/cf2-rtb" "$WORK/host-windows/cf2-rtb.exe" "$OUT/"

echo "== 4. libm's contract test"
CHECK=$WORK/libm-check
python3 "$RTB/tools/libmcheck.py" build --map "$FW/build/cf2.map" --members "$WORK/libm-linux/members.json" \
    --rtb "$RTB" --libm-linux "$WORK/libm-linux/libnewlibm.a" --libm-windows "$WORK/libm-windows/libnewlibm.a" \
    --out "$CHECK"
python3 "$RTB/tools/libmcheck.py" qemu --out "$CHECK"
sh "$COMMON/run32.sh" exec "$CHECK/libm-check" "$CHECK/libm-linux.bin"  # under QEMU where the stage runs no 32-bit program
python3 "$RTB/tools/libmcheck.py" compare "$CHECK/libm-arm.bin" "$CHECK/libm-linux.bin"
python3 "$RTB/tools/libmcheck.py" digest "$CHECK/libm-arm.bin" > "$OUT/libm-arm.json"
cp "$CHECK/libm-check" "$CHECK/libm-check.exe" "$OUT/"

echo "== 5. constants"
python3 "$RTB/tools/constcheck.py" --fw "$FW" --rtb "$RTB"

echo "== 6. tables"
python3 "$RTB/tools/toc.py" "$FW/build/cf2.elf" --build arm > "$OUT/toc-arm.json"
python3 "$RTB/tools/toc.py" "$OUT/cf2-rtb" --build linux > "$OUT/toc-linux.json"
python3 "$RTB/tools/toc.py" "$OUT/cf2-rtb.exe" --build windows > "$OUT/toc-windows.json"
python3 "$RTB/tools/toc.py" --equal "$OUT/toc-arm.json" "$OUT/toc-linux.json" "$OUT/toc-windows.json"
cp "$OUT/toc-arm.json" "$OUT/toc.json"
clean "after the build"

echo "== 7. the launcher deck's build"
OOT=$WORK/launcher
cp -r "$RTB/launcher" "$OOT"
if ! { make -C "$OOT" CRAZYFLIE_BASE="$FW" cf2_defconfig && make -C "$OOT" CRAZYFLIE_BASE="$FW" -j"$JOBS"; } \
        > "$WORK/oot.log" 2>&1; then
    tail -60 "$WORK/oot.log" >&2
    exit 1
fi
ls -l "$OOT/build/cf2.elf"
for t in linux windows; do
    python3 "$RTB/tools/hostbuild.py" --fw "$FW" --rtb "$RTB" --build "$OOT/build" --target "$t" \
        --out "$WORK/launcher-$t" -j "$JOBS" --libm "$WORK/libm-$t/libnewlibm.a"
done
python3 "$RTB/tools/libm.py" proof --map "$OOT/build/cf2.map" --archive "$WORK/libm-linux/libnewlibm.a" \
    --target linux --exe "$WORK/launcher-linux/cf2-rtb"
python3 "$RTB/tools/libm.py" proof --map "$OOT/build/cf2.map" --archive "$WORK/libm-windows/libnewlibm.a" \
    --target windows --exe "$WORK/launcher-windows/cf2-rtb.exe"
python3 "$RTB/tools/heapalign.py" "$OOT/build/cf2.elf" "$WORK/launcher-linux/cf2-rtb" \
    "$WORK/launcher-windows/cf2-rtb.exe"
cp "$WORK/launcher-linux/cf2-rtb" "$OUT/cf2-rtb-launcher"
cp "$WORK/launcher-windows/cf2-rtb.exe" "$OUT/cf2-rtb-launcher.exe"
python3 "$RTB/tools/toc.py" "$OOT/build/cf2.elf" --build arm > "$OUT/toc-launcher-arm.json"
python3 "$RTB/tools/toc.py" "$OUT/cf2-rtb-launcher" --build linux > "$OUT/toc-launcher-linux.json"
python3 "$RTB/tools/toc.py" "$OUT/cf2-rtb-launcher.exe" --build windows > "$OUT/toc-launcher-windows.json"
python3 "$RTB/tools/toc.py" --equal "$OUT/toc-launcher-arm.json" "$OUT/toc-launcher-linux.json" \
    "$OUT/toc-launcher-windows.json"
cp "$OUT/toc-launcher-arm.json" "$OUT/toc-launcher.json"
python3 "$RTB/tools/toc.py" --adds launcher rtbLauncher "$OUT/toc.json" "$OUT/toc-launcher.json"
clean "after the launcher's build"

echo "== 8. source"
{
    echo "Bitcraze crazyflie-firmware $(git -C "$FW" describe --tags --exact-match) at $(git -C "$FW" rev-parse HEAD)"
    git -C "$FW" submodule status vendor/FreeRTOS vendor/CMSIS vendor/libdw1000
    echo "ARM: $(arm-none-eabi-gcc --version | head -1)"
    echo "Linux: $(gcc --version | head -1), $(ld --version | head -1), glibc $(ldd --version | head -1 | awk '{print $NF}')"
    echo "Windows: $(i686-w64-mingw32-gcc --version | head -1), $(i686-w64-mingw32-ld --version | head -1)"
    echo "libm: newlib $NEWLIB_VERSION (libnewlib-arm-none-eabi's thumb/v7e-m+fp/hard libm.a on the drone; the hosts'"
    echo "  from $(basename "$NEWLIB") in newlib-source $SOURCE_VERSION, by tools/libm.py)"
    echo "Contract test: $(qemu-system-arm --version | head -1), machine mps2-an386 (Cortex-M4)"
    echo "Built by firmware/crazyflie/build.sh in RTB's docker/world.Dockerfile (stage crazyflie-firmware, Ubuntu 24.04)"
} > "$OUT/BUILD-INFO"
SRC="$WORK/source.tar"
P=crazyflie-firmware
git -C "$FW" archive --format=tar --prefix="$P/" HEAD > "$SRC"
for s in vendor/FreeRTOS vendor/libdw1000; do
    git -C "$FW/$s" archive --format=tar --prefix="$P/$s/" HEAD > "$WORK/part.tar"
    tar -Af "$SRC" "$WORK/part.tar"
done
git -C "$FW/vendor/CMSIS" archive --format=tar --prefix="$P/vendor/CMSIS/" HEAD \
    CMSIS/Core/Include CMSIS/DSP/Include CMSIS/DSP/PrivateInclude CMSIS/DSP/Source LICENSE.txt README.md \
    > "$WORK/part.tar"
tar -Af "$SRC" "$WORK/part.tar"
TAROPTS=(--sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner --exclude=__pycache__ --exclude='*.pyc')
python3 "$RTB/tools/libm.py" sources "$WORK/libm-linux" "$WORK/libm-windows" > "$WORK/newlib-files"
tar -rf "$SRC" "${TAROPTS[@]}" -C "$NEWLIB" --transform "s,^,$(basename "$NEWLIB")/," -T "$WORK/newlib-files"
tar -rf "$SRC" "${TAROPTS[@]}" -C "$WORK/libm-linux/newlib-config" \
    --transform "s,^,$(basename "$NEWLIB")/arm-none-eabi-config/," newlib.h _newlib_version.h
tar -rf "$SRC" "${TAROPTS[@]}" -C "$RTB" --transform 's,^\.,rtb/firmware/crazyflie,' .
tar -rf "$SRC" "${TAROPTS[@]}" -C "$COMMON" --transform 's,^\.,rtb/firmware/common,' .
tar -rf "$SRC" "${TAROPTS[@]}" -C "$OUT" --transform 's,^,rtb/,' BUILD-INFO
gzip -n -9 < "$SRC" > "$OUT/source.tar.gz"
cp "$RTB/COPYING" "$RTB/NOTICE" "$OUT/"
rm -rf "$WORK"
ls -l "$OUT"
