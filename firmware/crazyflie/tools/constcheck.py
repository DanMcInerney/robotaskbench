"""RTB's #define constants against ST's and Arm's, wherever both define a name.

    python3 constcheck.py --fw FW --rtb RTB

RTB's include/ and port/ take the place of ST's device and peripheral-library headers, Arm's CMSIS core headers and
FreeRTOS's Cortex-M4F port in the host build (fileset.DROPPED_INCLUDES), so a value RTB writes differently from theirs
would change the firmware silently. tools/layoutparity.py compares types and enums; this compares the macros.

Both sides preprocess the same file, which includes "stm32f4xx.h" (and through it stm32f4xx_conf.h, every StdPeriph
module header and core_cm4.h) and "FreeRTOS.h" (and through it portmacro.h), with the compile command of one of
Bitcraze's kept objects: the ARM build's own command, and the host build's for the same object (tools/hostbuild.py,
Linux). -dD tells which file made each macro's last definition. For every object-like macro defined last by RTB on the
host side (include/, port/) and by ST, Arm or FreeRTOS on the ARM side (the dropped directories and
src/config/stm32f4xx_conf.h), each compiler evaluates (unsigned long long)(NAME) into a constant array, read back from
its object's bytes: the ARM side with arm-none-eabi-gcc's types, RTB's with the host's (gcc -m32 and the drone-ABI
flags). A name whose two values differ fails the check. Not compared, and counted: a name that is a constant on one side
only (RTB's core peripherals are RTB's own objects, SCB being &rtb_scb where ST's is a fixed address), and one that is
no integer constant on either (types, qualifiers, attributes, register dereferences); function-like macros are left
out."""

import argparse
import re
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fileset  # noqa: E402
import hostbuild  # noqa: E402
import objlist  # noqa: E402

TU = '#include "stm32f4xx.h"\n#include "FreeRTOS.h"\n'
ARRAY = "rtb_constcheck"
RTB_DIRS = ("include", "port")
THEIRS = fileset.DROPPED_INCLUDES + fileset.ST_FILES_ON_PATH
MARK = re.compile(r'^# \d+ "([^"]*)"')
DEFINE = re.compile(r"^#define ([A-Za-z_]\w*)(\(?)(.*)$")
UNDEF = re.compile(r"^#undef ([A-Za-z_]\w*)")
ROUNDS = 20


def strip(cmd: list, src: str) -> list:
    """A compile command without its source, output, -c and dependency-file arguments"""
    out, skip = [], False
    for a in cmd:
        if skip:
            skip = False
        elif a in ("-o", "-MF"):
            skip = True
        elif a not in ("-c", "-MD", src) and not a.startswith("-Wp,-MD,"):
            out.append(a)
    return out


def macros(cmd: list, src: Path, cwd: Path) -> dict:
    """{name: (defining file, resolved; definition)} of each object-like macro's last definition"""
    r = subprocess.run(cmd + ["-E", "-dD", str(src)], cwd=cwd, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"{shlex.join(cmd)} -E -dD {src}:\n{r.stderr[-3000:]}")
    defs, where = {}, Path()
    for line in r.stdout.splitlines():
        m = MARK.match(line)
        if m:
            where = (cwd / m.group(1)).resolve() if not m.group(1).startswith("<") else Path(m.group(1))
            continue
        m = DEFINE.match(line)
        if m:
            if m.group(2):  # function-like
                defs.pop(m.group(1), None)
            else:
                defs[m.group(1)] = (where, m.group(3).strip())
            continue
        m = UNDEF.match(line)
        if m:
            defs.pop(m.group(1), None)
    return defs


def under(path: Path, dirs: list) -> bool:
    return any(path == d or d in path.parents for d in dirs)


def values(cmd: list, objcopy: str, names: list, cwd: Path, tmp: Path, tag: str) -> dict:
    """{name: value, as unsigned 64 bits} for those names the compiler takes as integer constants. First each name in
    a declaration of its own, from which the parser recovers at the semicolon, dropping every name an error names until
    the file compiles; then the rest in one array, whose bytes are the values."""
    first = TU.count("\n") + 2  # the line of the first name in either form
    obj, src = tmp / f"{tag}.o", tmp / f"{tag}.c"
    forms = (lambda ns: "\n" + "".join(f"static const unsigned long long rtb_c{i} = (unsigned long long)({n});\n"
                                        for i, n in enumerate(ns)),
             lambda ns: f"__attribute__((used)) const unsigned long long {ARRAY}[] = {{\n" +
             "".join(f"(unsigned long long)({n}),\n" for n in ns) + "0};\n")
    for form in forms:
        for _ in range(ROUNDS):
            src.write_text(TU + form(names))
            r = subprocess.run(cmd + ["-w", "-Wno-error", "-fdata-sections", "-c", "-o", str(obj), str(src)],
                               cwd=cwd, capture_output=True, text=True)
            if r.returncode == 0:
                break
            # every line of this file an error or its notes name (with -w, only errors have notes)
            lines = {int(n) for n in re.findall(rf"^{re.escape(str(src))}:(\d+):\d+: (?:error|note):", r.stderr,
                                                re.M)}
            bad = {ln - first for ln in lines if 0 <= ln - first < len(names)}
            if not bad:
                sys.exit(f"constcheck ({tag}): the check's own file does not compile:\n{r.stderr[-3000:]}")
            names = [n for i, n in enumerate(names) if i not in bad]
        else:
            sys.exit(f"constcheck ({tag}): still not compiling after {ROUNDS} rounds:\n{r.stderr[-3000:]}")
    raw = tmp / f"{tag}.bin"
    subprocess.run([objcopy, "-O", "binary", f"--only-section=.rodata.{ARRAY}", str(obj), str(raw)], check=True)
    data = raw.read_bytes()
    if len(data) != 8 * (len(names) + 1):
        sys.exit(f"constcheck ({tag}): {len(data)} bytes of .rodata.{ARRAY} for {len(names) + 1} values")
    return dict(zip(names, struct.unpack(f"<{len(names)}Q", data[:-8])))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fw", type=Path, required=True)
    ap.add_argument("--rtb", type=Path, required=True)
    a = ap.parse_args()
    fw, rtb = a.fw.resolve(), a.rtb.resolve()
    build = fw / "build"
    entries: list = []
    for top in shlex.split(objlist.cmd_of(build, "firmware")):
        if top.endswith("built-in.o"):
            objlist.expand(build, top, entries)
    entry = next(e for e in entries if fileset.disposition(hostbuild.norm(build, fw, e["src"]))[0] == "kept")
    tmp = Path(tempfile.mkdtemp(prefix="constcheck-"))
    try:
        arm = strip(shlex.split(entry["cmd"]), entry["src"])
        job = hostbuild.host_command(entry, fw, build, rtb, hostbuild.TARGETS["linux"], tmp, False)
        host = strip(job["cmd"], job["file"])
        src = tmp / "constcheck.c"
        src.write_text(TU)
        theirs = macros(arm, src, build)
        ours = macros(host, src, build)
        theirs = {n: d for n, d in theirs.items() if under(d[0], [(fw / x).resolve() for x in THEIRS]) and d[1]}
        ours = {n: d for n, d in ours.items() if under(d[0], [rtb / x for x in RTB_DIRS]) and d[1]}
        both = sorted(set(theirs) & set(ours))
        tv = values(arm, "arm-none-eabi-objcopy", both, build, tmp, "arm")
        ov = values(host, "objcopy", both, build, tmp, "host")
    finally:
        shutil.rmtree(tmp)
    differ = [n for n in both if n in tv and n in ov and tv[n] != ov[n]]
    equal = [n for n in both if n in tv and n in ov and tv[n] == ov[n]]
    theirs_only = [n for n in both if n in tv and n not in ov]
    ours_only = [n for n in both if n in ov and n not in tv]
    neither = [n for n in both if n not in tv and n not in ov]
    if differ:
        sys.exit("constcheck: RTB's value differs from ST's, Arm's or FreeRTOS's:\n" + "\n".join(
            f"  {n}: theirs 0x{tv[n]:x} ({theirs[n][1]}, {theirs[n][0].relative_to(fw)}), RTB 0x{ov[n]:x} "
            f"({ours[n][1]}, {ours[n][0].relative_to(rtb)})" for n in differ))
    print(f"constcheck: {len(both)} macros defined by both RTB ({len(ours)} in {', '.join(RTB_DIRS)}) and ST, Arm or "
          f"FreeRTOS ({len(theirs)}): {len(equal)} integer constants equal; a constant on their side only: "
          f"{len(theirs_only)} ({' '.join(theirs_only)}); on RTB's side only: {len(ours_only)} ({' '.join(ours_only)});"
          f" no integer constant on either: {len(neither)}")


if __name__ == "__main__":
    main()
