#!/bin/sh
# SPDX-License-Identifier: GPL-3.0-or-later
#
# 32-bit x86 programs in a firmware stage that can't run them itself. An x86-64 machine runs a stage's 32-bit programs
# (ARM's 2016 toolchain for the OpenCR, the Crazyflie's libm-check) as they are. An ARM64 machine builds the stage for
# x86-64 through BuildKit's QEMU (rtb/kits/firmware_build.py), whose emulator runs x86-64 programs only, so there they
# run under Ubuntu's qemu-i386 instead, inside the stage. Here nothing changes, as the probe runs:
#
#     sh run32.sh setup DIR...      where 32-bit programs don't run: install QEMU, and wrap every 32-bit x86
#                                   executable under each DIR in a script that runs it under QEMU (QEMU runs what it
#                                   execs as the kernel would, so a program's children must be wrapped too)
#     sh run32.sh exec PROGRAM ARG...   run a 32-bit x86 program, under QEMU where it must
#
# QEMU's floating point is IEEE-exact, so what a program computes is what it computes on x86-64, and each stage checks
# its own results all the same (the OpenCR's pin, the Crazyflie's libm against the drone's).
set -eu
QEMU_VERSION=1:8.2.2+ds-0ubuntu1  # Ubuntu noble's release build, which the archive keeps (a build tool here only)
QEMU=/usr/bin/qemu-i386-static

runs_here() {
    probe=/tmp/run32-probe
    [ -x "$probe" ] || printf 'int main(void) { return 0; }\n' | gcc -m32 -static -x c -o "$probe" - 2>/dev/null || return 0
    "$probe" 2>/dev/null
}

# ELF, 32-bit, little-endian, an executable (ET_EXEC: not a shared object), for i386
i386_executable() {
    h=$(od -An -tx1 -N20 "$1" 2>/dev/null | tr -d ' \n')
    case "$h" in 7f454c460101????????????????????02000300) return 0 ;; esac
    return 1
}

install_qemu() {
    [ -x "$QEMU" ] && return 0
    echo "run32.sh: this stage runs no 32-bit x86 program itself: they run under QEMU $QEMU_VERSION" >&2
    apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends "qemu-user-static=$QEMU_VERSION" >/dev/null
    rm -rf /var/lib/apt/lists/*
}

case "${1:-}" in
setup)
    shift
    if runs_here; then exit 0; fi
    install_qemu
    for dir in "$@"; do
        find "$dir" -type f -perm -u+x | while read -r f; do
            if i386_executable "$f"; then
                mv "$f" "$f.i386"
                printf '#!/bin/sh\nexec %s -cpu max -0 "%s" "%s.i386" "$@"\n' "$QEMU" "$f" "$f" > "$f"
                chmod 755 "$f"
            fi
        done
    done
    ;;
exec)
    shift
    if runs_here; then exec "$@"; fi
    install_qemu
    exec "$QEMU" -cpu max "$@"
    ;;
*)
    echo "usage: run32.sh setup DIR... | exec PROGRAM ARG..." >&2
    exit 2
    ;;
esac
