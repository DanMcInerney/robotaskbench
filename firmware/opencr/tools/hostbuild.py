"""The host build: the Burger's firmware as a 32-bit Linux program (research/2026-11-02/turtlebot3.md §3.2), from the
ARM reference build's own compile commands (armbuild.py's units.json).

    python3 hostbuild.py --arm ARM --rtb RTB --out OUT [-j 8] [--debug-info] [--objects-only]

ARM is armbuild.py's output, its sources still at the paths its commands name; RTB is firmware/opencr/, with RTB's
files every robot's program shares in firmware/common/ beside it. Each unit the Arduino builder compiles becomes what
fileset.py says: kept units compile from the same command with the same defines and include path, except
- the ARM flags (-mcpu, -mthumb, -mfloat-abi, -mfpu, -nostdlib, -g) give way to the host's, HOST_FLAGS below
  (the board's ABI where i686's differs, SSE arithmetic, contraction off);
- abi/ comes first on the include path and abi/stdint.h and abi/newlib.h are forced into every compile: newlib's
  type identities and the declarations kept code takes from newlib's headers (abi/stdint.h says why);
- CMSIS's core headers (the variant's bsp/opencr/include/) are copied to OUT/cmsis with RTB's port/cmsis_gcc.h in
  place of ARM's, since core_cm7.h includes cmsis_gcc.h from its own directory: the core intrinsics become RTB's.
RTB's own files compile with the variant's defines and include path, RTB's directories first, and warnings as errors.
abi/check.cpp, the type identities, compiles with the first kept C++ unit's command (its flags and include path, after
glibc's and libstdc++'s headers): a header that typedefs a fixed-width type its own way fails the build there. It is
not linked.
The link keeps ROBOTIS's order (the objects, then core.a's members, as --whole-archive takes them), collects garbage as
the board's does, and puts the program's text at 0x10000000, clear of the STM32's flash at 0x08000000, which the port
maps (port/boot.c). The libm is glibc's (D3 is not built for the OpenCR: B0.md §1). --objects-only stops after the
compiles (surface.py measures them).
report.json records the build: the units by kind, each object, the failures, the compilers (`gcc --version`'s and
`g++ --version`'s first lines: the stage's Ubuntu packages, unpinned until the stage's image is pinned by digest),
the effective host flags (`flags`: HOST_FLAGS as this build uses them, OPENCR_FLAGS, RTB_WARNINGS),
and the ARM build's compiler and fused multiply-adds by function (`arm`, from units.json)."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fileset  # noqa: E402

ARM_FLAG_PREFIXES = ("-mcpu=", "-mfloat-abi=", "-mfpu=")
ARM_FLAGS = {"-mthumb", "-nostdlib", "-g", "-c", "-MMD"}
HOST_FLAGS = [
    "-O2",
    "-g0",
    "-msse2",
    "-mfpmath=sse",
    "-ffp-contract=off",
    "-malign-data=abi",
    "-fno-strict-aliasing",
    "-fno-math-errno",
    # The board's ABI where i686's default differs (B0; arm-none-eabi-readelf -A, arm-none-eabi-gcc -dM): plain char is
    # unsigned (__CHAR_UNSIGNED__), an enum takes the smallest type that holds it (Tag_ABI_enum_size: small), and
    # 64-bit members align to 8 in structs (Tag_ABI_align_needed: 8-byte). With these every struct has the ARM's size
    # and offsets; calls into libc (varargs, lldiv) are unaffected (B0's ABI probe)
    "-funsigned-char",
    "-fshort-enums",
    "-malign-double",
    "-Werror=implicit-function-declaration",
    "-fno-fp-int-builtin-inexact",  # every math call stays a call into libm: no inline SSE2 floorf
]
# Ubuntu's GCC hardens by default (PIE, the stack protector, fortified string calls) and the board has none of it
OPENCR_FLAGS = ["-m32", "-fno-pie", "-fno-stack-protector", "-U_FORTIFY_SOURCE"]
RTB_WARNINGS = ["-Wall", "-Werror"]
CMSIS_DIR = "board/variants/OpenCR/bsp/opencr/include"
TEXT_SEGMENT = "0x10000000"
EXE = "opencr-rtb"


def split_command(cmd: list[str]) -> tuple[str, list[str], list[str]]:
    """An ARM compile command's source, its flags (ARM-only ones dropped, -o and its object dropped) and its -I dirs"""
    source, flags, includes = cmd[-3], [], []
    if cmd[-2] != "-o":
        sys.exit(f"hostbuild.py: not armbuild.py's command shape: {shlex.join(cmd)}")
    for a in cmd[1:-3]:
        if a in ARM_FLAGS or a.startswith(ARM_FLAG_PREFIXES):
            continue
        if a.startswith("-I"):
            includes.append(a[2:])
        else:
            flags.append(a)
    return source, flags, includes


def board_root(units: list[dict]) -> str:
    """The board package's path in the ARM build's commands, from the CMSIS include every unit names"""
    for u in units:
        for inc in split_command(u["command"])[2]:
            if inc.endswith("/variants/OpenCR/bsp/opencr/include"):
                return inc[: -len("/variants/OpenCR/bsp/opencr/include")]
    sys.exit("hostbuild.py: no unit names the variant's CMSIS directory")


def cmsis_overlay(board: str, rtb: Path, out: Path) -> Path:
    src = Path(board) / CMSIS_DIR.removeprefix("board/")
    dst = out / "cmsis"
    shutil.rmtree(dst, ignore_errors=True)
    dst.mkdir(parents=True)
    for h in sorted(src.glob("*.h")):
        shutil.copy2(h, dst / h.name)
    shutil.copy2(rtb / "port" / "cmsis_gcc.h", dst / "cmsis_gcc.h")
    return dst


def abi_flags(rtb: Path) -> list[str]:
    return [f"-I{rtb / 'abi'}", "-include", str(rtb / "abi" / "stdint.h"), "-include", str(rtb / "abi" / "newlib.h")]


def host_includes(includes: list[str], board: str, cmsis: Path) -> list[str]:
    cmsis_src = str(Path(board) / CMSIS_DIR.removeprefix("board/"))
    return [f"-I{cmsis}" if Path(inc) == Path(cmsis_src) else f"-I{inc}" for inc in includes]


def compiler(source: str) -> str:
    return "g++" if source.endswith(".cpp") else "gcc"


def version(cc: str) -> str:
    return subprocess.run([cc, "--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]


def host_flags_for(source: str, host: list[str]) -> list[str]:
    """C++ has no implicit declarations: g++ refuses the C-only error flag"""
    return [f for f in host if f != "-Werror=implicit-function-declaration"] if source.endswith(".cpp") else host


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", type=Path, required=True)
    ap.add_argument("--rtb", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("-j", type=int, default=8)
    ap.add_argument("--debug-info", action="store_true", help="-g in place of -g0, for layoutparity.py")
    ap.add_argument("--objects-only", action="store_true")
    a = ap.parse_args()
    arm, rtb, out = a.arm.resolve(), a.rtb.resolve(), a.out.resolve()
    (out / "obj").mkdir(parents=True, exist_ok=True)
    host = list(HOST_FLAGS)
    if a.debug_info:
        host[host.index("-g0")] = "-g"
    arm_build = json.loads((arm / "units.json").read_text())
    units = arm_build["units"]
    board = board_root(units)
    cmsis = cmsis_overlay(board, rtb, out)

    rtb_dirs = [f"-I{rtb / d}" for d in fileset.ADDED_DIRS] + [f"-I{(rtb / fileset.COMMON_DIR).resolve()}"]
    jobs, left_out = [], []
    template = cpp_template = None
    for n, u in enumerate(units):
        kind, detail = fileset.disposition(u["source"])
        if kind == "left out":
            left_out.append({"source": u["source"], "why": detail})
            continue
        source, flags, includes = split_command(u["command"])
        if kind == "replaced":
            source = str(rtb / detail)
        if not Path(source).is_file():
            sys.exit(f"hostbuild.py: {source} ({u['source']}) is not where the ARM build's command says")
        obj = out / "obj" / f"{n:03d}-{Path(source).name}.o"
        first = rtb_dirs if kind == "replaced" else []  # RTB's file in ROBOTIS's place sees RTB's headers too
        cmd = ([compiler(source)] + OPENCR_FLAGS + abi_flags(rtb) + flags + host_flags_for(source, host) + first +
               host_includes(includes, board, cmsis) + ["-MD", "-MF", f"{obj}.d", "-c", source, "-o", str(obj)])
        jobs.append({"source": u["source"], "kind": kind, "part": u["part"], "object": str(obj), "command": cmd})
        if template is None and u["part"] == "variant" and source.endswith(".c"):
            template = (flags, includes)
        if cpp_template is None and kind == "kept" and source.endswith(".cpp"):
            cpp_template = (flags, includes, source)
    if template is None or cpp_template is None:
        sys.exit("hostbuild.py: no kept C unit of the variant, or no kept C++ unit, to take RTB's flags from")
    cflags, cincludes, csource = cpp_template
    check, check_obj = rtb / "abi" / "check.cpp", out / "obj" / "abi-check.o"
    jobs.append({"source": f"opencr/abi/check.cpp (as {Path(csource).name})", "kind": "abi check", "part": "check",
                 "object": str(check_obj),
                 "command": ([compiler(csource)] + OPENCR_FLAGS + abi_flags(rtb) + cflags +
                             host_flags_for(csource, host) + host_includes(cincludes, board, cmsis) +
                             ["-c", str(check), "-o", str(check_obj)])})
    flags, includes = template
    for src in fileset.added(rtb):
        name = src.resolve().relative_to(rtb.parent.resolve()).as_posix()[:-2]  # opencr/port/hal, common/rtb_clock
        obj = out / "obj" / "rtb" / f"{name}.o"
        cmd = (["gcc"] + OPENCR_FLAGS + abi_flags(rtb) + [f for f in flags if f != "-w"] + RTB_WARNINGS + host +
               rtb_dirs + host_includes(includes, board, cmsis) + ["-MD", "-MF", f"{obj}.d", "-c", str(src), "-o",
                                                                   str(obj)])
        jobs.append({"source": name, "kind": "added", "part": "rtb", "object": str(obj), "command": cmd})

    def run(job: dict) -> dict:
        Path(job["object"]).parent.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(job["command"], capture_output=True, text=True)
        return {**job, "returncode": r.returncode, "stderr": r.stderr}

    with ThreadPoolExecutor(a.j) as pool:
        results = list(pool.map(run, jobs))
    failed = [r for r in results if r["returncode"]]
    with (out / "compile.log").open("w") as f:
        for r in results:
            if r["stderr"]:
                f.write(f"==== {r['source']} ({r['kind']})\n{r['stderr']}\n")
    report = {
        "units": {k: sum(r["kind"] == k for r in results) for k in ("kept", "replaced", "added")} |
                 {"left out": len(left_out)},
        "left_out": left_out,
        "objects": [{k: r[k] for k in ("source", "kind", "part", "object")} for r in results],
        "failed": [{"source": r["source"], "stderr": r["stderr"][-4000:]} for r in failed],
        "compiler": {cc: version(cc) for cc in ("gcc", "g++")},
        "flags": {"host": host, "opencr": OPENCR_FLAGS, "rtb_warnings": RTB_WARNINGS},
        "arm": {"compiler": arm_build["compiler"], "fused": arm_build["fused"]},
    }
    (out / "report.json").write_text(json.dumps(report, indent=1))
    if failed:
        for r in failed[:12]:
            print(f"---- {r['source']}\n{r['stderr'][-2500:]}", file=sys.stderr)
        sys.exit(f"hostbuild.py: {len(failed)} of {len(results)} compiles failed; {out / 'compile.log'}")
    if a.objects_only:
        print(f"hostbuild.py: {report['units']}")
        return

    # ROBOTIS's link order: the objects, then core.a's members in the archive's order (--whole-archive)
    objects = ([r["object"] for r in results if r["part"] not in ("core", "rtb", "check")] +
               [r["object"] for r in results if r["part"] == "core"] +
               [r["object"] for r in results if r["part"] == "rtb"])
    exe = out / EXE
    link = (["g++", "-m32", "-static", "-no-pie", "-Wl,--gc-sections", f"-Wl,-Ttext-segment={TEXT_SEGMENT}",
             f"-Wl,-Map={exe}.map", "-o", str(exe)] + objects + ["-lm"])
    (out / "link.cmd").write_text(shlex.join(link) + "\n")
    r = subprocess.run(link, capture_output=True, text=True)
    (out / "link.log").write_text(r.stdout + r.stderr)
    if r.returncode:
        sys.exit(f"hostbuild.py: the link failed:\n{r.stderr[-12000:]}")
    print(f"hostbuild.py: {exe}: {os.path.getsize(exe)} bytes; {report['units']}")


if __name__ == "__main__":
    main()
