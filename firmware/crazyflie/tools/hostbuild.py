"""The host build: 2026.08's object set, compiled and linked as a 32-bit native program, from the ARM reference build's own compile commands.

    python3 hostbuild.py --fw FW --rtb RTB --target linux|windows --out OUT --libm LIBNEWLIBM [--build BUILD] [-j 8]
        [--audit] [--debug-info]

FW is Bitcraze's checkout with the ARM build done in BUILD, FW/build unless given (an out-of-tree build's is outside
FW: the launcher deck's, build.sh; its own sources, outside FW, are compiled as they are, as Bitcraze's own are); RTB
is firmware/crazyflie/, and RTB's files shared with
other robots' programs are in firmware/common/ beside it (fileset.COMMON_DIR). For each object of the
ARM link, in link order (objlist.py), the host compiles the same source (or RTB's file in its place, fileset.py) with
the same defines and include paths, except:
- RTB's include/ and port/ come first, and ST's and ARM's header directories leave the path;
- the ARM flags (-mcpu, -mthumb, -mfloat-abi, -mfpu, -mfp16-format, -Os, -Werror, -g3) give way to the host's.
Then it checks that no compile read an ST or CMSIS-Core file (their .d files), makes Kbuild's partial links again
(built-in.o, whose section merging orders the tables), and links with rtb.ld (ELF) or rtb-pe.ld (PE). --audit
compiles only, with -DRTB_AUDIT_REGISTERS: every peripheral register access left in kept code becomes a deprecation
warning naming the register (include/stm32f4xx.h), and the warnings are the report. --debug-info compiles with -g, for
layoutparity.py. --libm is the drone's own libm built for this target (libm.py's libnewlibm.a), linked ahead of the
host C library's, so that every math function the firmware calls is newlib's (D3); libm.py's proof checks it."""

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fileset  # noqa: E402
import objlist  # noqa: E402

ARM_FLAG_PREFIXES = ("-mcpu=", "-mfloat-abi=", "-mfpu=", "-mfp16-format=")
ARM_FLAGS = {"-mthumb", "-Os", "-Werror", "-g3"}
HOST_FLAGS = [
    "-O2",
    "-g0",
    "-msse2",
    "-mfpmath=sse",
    "-ffp-contract=off",
    "-malign-data=abi",
    "-fno-strict-aliasing",
    "-fno-math-errno",
    "-D__fp16=_Float16",
    # The drone's ABI where i686's default differs (B0; arm-none-eabi-readelf -A cf2.elf, arm-none-eabi-gcc -dM): plain
    # char is unsigned (__CHAR_UNSIGNED__), an enum takes the smallest type that holds it (Tag_ABI_enum_size: small),
    # and 64-bit members align to 8 in structs (Tag_ABI_align_needed: 8-byte). With these every struct has the ARM's
    # size and offsets; calls into libc (varargs, lldiv) are unaffected on both hosts (B0's ABI probe)
    "-funsigned-char",
    "-fshort-enums",
    "-malign-double",
    # CMSIS-DSP takes the Cortex-M4's DSP-extension paths, as on the drone (arm_math.h:444 derives it from the ARM
    # compiler's __ARM_FEATURE_DSP), on RTB's C versions of the SIMD intrinsics (include/cmsis_gcc.h)
    "-DARM_MATH_DSP=1",
    "-Werror=implicit-function-declaration",
    # Every math call the drone's code makes stays a call into newlib's libm (D3, libm.py's proof). x86 GCC would
    # otherwise inline floorf (an SSE2 truncation; the ARM calls newlib's sf_floor) and fmodf (an x87 fprem loop; fmod
    # is exact, so this only keeps the call). The one remaining difference, GCC merging sinf(x) and cosf(x) into
    # sincosf on the hosts, lands on newlib's wf_sincos.c, which is those two calls (libm.py HOST_ONLY)
    "-fno-fp-int-builtin-inexact",
    "-fno-builtin-fmodf",
]
TARGETS = {
    "linux": {"cc": "gcc", "flags": ["-m32"], "exe": "cf2-rtb", "script": "rtb.ld",
              "bitcraze": [], "math": [],
              "link": ["-m32", "-static", "-no-pie"], "prefix": ""},
    # MinGW's GCC lays bitfields out as MSVC does unless told not to; the drone's (and Linux's) are GCC's own.
    # "math", for every object: mingw-w64's math.h defines expf and powf inline, as (float)exp and (float)pow, so the
    # calls would never reach newlib's libm (D3, libm/rtb_mingw_math.h, libm.py's proof)
    "windows": {"cc": "i686-w64-mingw32-gcc", "flags": ["-mno-ms-bitfields"], "exe": "cf2-rtb.exe",
                "script": "rtb-pe.ld",
                "bitcraze": ["-I{rtb}/include/win32", "-include", "{rtb}/include/win32/rtb_win32.h"],
                "math": ["-include", "{rtb}/libm/rtb_mingw_math.h"],
                "link": ["-static", "-Wl,--disable-dynamicbase", "-Wl,--large-address-aware",
                         "-Wl,--no-insert-timestamp"], "prefix": "_"},
}


def norm(build: Path, fw: Path, path: str) -> str:
    """A path from a compile command (relative to FW/build) as relative to FW, or '' if outside it."""
    p = (build / path).resolve()
    try:
        return p.relative_to(fw.resolve()).as_posix()
    except ValueError:
        return ""


def common_dir(rtb: Path) -> Path:
    """firmware/common/, RTB's files every robot's program shares."""
    return (rtb / fileset.COMMON_DIR).resolve()


def rtb_includes(rtb: Path) -> list:
    """The include path of RTB's own files, replaced and added: this robot's directories, then the shared one."""
    return [f"-I{rtb / d}" for d in ("include", "port", "bsp", "chips")] + [f"-I{common_dir(rtb)}"]


def host_command(entry: dict, fw: Path, build: Path, rtb: Path, target: dict, out: Path, audit: bool) -> dict:
    args = shlex.split(entry["cmd"])
    src_fw = norm(build, fw, entry["src"])
    kind, detail = fileset.disposition(src_fw)
    if kind == "left out":
        return {"obj": entry["obj"], "src": src_fw, "kind": kind, "why": detail}
    src = str(rtb / detail) if kind == "replaced" else entry["src"]
    flags = []
    skip = False
    for i, a in enumerate(args[1:], start=1):
        if skip:
            skip = False
            continue
        if a in ("-c",) or a == entry["src"]:
            continue
        if a == "-o":
            skip = True
            continue
        if a.startswith("-Wp,-MD,") or a in ARM_FLAGS or a.startswith(ARM_FLAG_PREFIXES):
            continue
        if a.startswith("-I"):
            inc = norm(build, fw, a[2:])
            if any(inc == d or inc.startswith(d + "/") for d in fileset.DROPPED_INCLUDES):
                continue
        flags.append(a)
    if kind == "replaced":
        first = rtb_includes(rtb)
    else:  # Bitcraze's own files: the target's C library differences (include/win32/)
        first = [f"-I{rtb / 'include'}", f"-I{rtb / 'port'}"] + [a.format(rtb=rtb) for a in target["bitcraze"]]
    extra = fileset.RENAMED.get(src_fw, [])
    obj = out / "obj" / entry["obj"]
    cmd = ([target["cc"]] + target["flags"] + first + flags + HOST_FLAGS + extra +
           ["-include", str(rtb / "include" / "rtb_asm.h")] + [a.format(rtb=rtb) for a in target["math"]] +
           ["-MD", "-MF", str(obj) + ".d"] +
           (["-DRTB_AUDIT_REGISTERS", "-fsyntax-only"] if audit else ["-c", "-o", str(obj)]) + [src])
    return {"obj": entry["obj"], "src": src_fw, "kind": kind, "file": src, "out": str(obj), "cmd": cmd}


def rtb_command(rel: str, template: dict, rtb: Path, target: dict, out: Path, audit: bool) -> dict:
    """RTB's added files (`rel` from RTB, or from it into firmware/common/): the first kept object's defines and
    Bitcraze include paths, RTB's directories first."""
    t = template["cmd"]
    flags, i = [], 1
    while i < len(t) - 1:  # the last is the source
        a = t[i]
        if a in ("-o", "-MF", "-include"):
            i += 2
            continue
        if (a not in ("-c", "-MD", "-fsyntax-only", "-DRTB_AUDIT_REGISTERS") and not a.startswith("-I" + str(rtb))
                and not a.startswith("-I" + str(common_dir(rtb)))):
            flags.append(a)
        i += 1
    src = (rtb / rel).resolve()
    name = src.relative_to(rtb.parent).as_posix()[:-2]  # crazyflie/bsp/main, common/rtb_clock
    obj = out / "obj" / "rtb" / (name + ".o")
    cmd = ([t[0]] + rtb_includes(rtb) + flags +
           [a.format(rtb=rtb) for a in target["math"]] + ["-MD", "-MF", str(obj) + ".d"] +
           (["-DRTB_AUDIT_REGISTERS", "-fsyntax-only"] if audit else ["-c", "-o", str(obj)]) + [str(src)])
    return {"obj": f"rtb/{name}.o", "src": rel, "kind": "added", "file": str(src), "out": str(obj), "cmd": cmd}


def compile_one(job: dict, cwd: Path) -> dict:
    Path(job["out"]).parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(job["cmd"], cwd=cwd, capture_output=True, text=True)
    return {**job, "returncode": r.returncode, "stderr": r.stderr}


def st_reads(job: dict, fw: Path, build: Path) -> list:
    d = Path(job["out"] + ".d")
    if not d.exists():
        return []
    text = d.read_text().replace("\\\n", " ")
    _, _, deps = text.partition(":")
    bad = []
    for dep in deps.split():
        rel = norm(build, fw, dep)
        if not rel:
            continue
        if rel in fileset.ST_FILES_ON_PATH or any(rel.startswith(x) for x in fileset.DROPPED_INCLUDES) or \
                any(rel.startswith(x) for x in fileset.LEFT_OUT_DIRS):
            bad.append(rel)
    return bad


def partial_links(build: Path, out: Path, target: dict, results: list) -> list:
    """Kbuild's partial links (objlist.partials), made again from the host objects, left-out members dropped; then the
    top-level ones in the ARM link's order and RTB's added objects after them. Returns the final link's inputs."""
    host = {r["obj"]: r["out"] for r in results if r["kind"] != "added"}
    tops = [a for a in shlex.split(objlist.cmd_of(build, "firmware")) if a.endswith("built-in.o")]
    made: dict = {}
    for top in tops:
        tree: list = []
        objlist.partials(build, top, tree)
        for obj, members in tree:
            ins = [made.get(m) or host.get(m) for m in members]
            ins = [i for i in ins if i]
            if not ins:
                continue
            dst = str(out / "obj" / obj)
            r = subprocess.run([target["cc"]] + target["flags"] + ["-r", "-nostdlib", "-o", dst] + ins, cwd=build,
                               capture_output=True, text=True)
            if r.returncode:
                sys.exit(f"partial link {obj}: {r.stderr[-4000:]}")
            made[obj] = dst
    return [made[t] for t in tops if t in made] + [r["out"] for r in results if r["kind"] == "added"]


def pe_defsyms(results: list, target: dict) -> dict:
    """MinGW's ld for i686 does not resolve a reference from one object to a weak definition in another when no strong
    one exists (binutils 2.41.90 in Ubuntu 24.04; also Debian trixie's and Ubuntu 25.04's, B0), where ELF's ld takes
    the weak definition. GCC emits such a definition as a weak external `_f` whose default is `.weak._f.<x>`; pointing
    `_f` at that default with --defsym gives ELF's result. Also: fileset.PE_UNLINKED, pointed at rtb_unlinked."""
    nm = target["cc"].replace("gcc", "nm")
    out = subprocess.run([nm] + [r["out"] for r in results], capture_output=True, text=True, check=True).stdout
    strong, weak_default, undefined = set(), {}, set()
    for line in out.splitlines():
        f = line.split()
        if len(f) == 2 and f[0] == "U":
            undefined.add(f[1])
        elif len(f) == 3 and f[1] in "TDBRC":
            m = re.match(r"\.weak\.(_\w+?)\.", f[2])
            if m:
                weak_default.setdefault(m.group(1), f[2])
            else:
                strong.add(f[2])
    defs = {sym: d for sym, d in sorted(weak_default.items()) if sym not in strong and sym in undefined}
    for sym in fileset.PE_UNLINKED:
        defs[target["prefix"] + sym] = target["prefix"] + "rtb_unlinked"
    return defs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fw", type=Path, required=True)
    ap.add_argument("--rtb", type=Path, required=True)
    ap.add_argument("--target", choices=TARGETS, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("-j", type=int, default=8)
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--debug-info", action="store_true", help="-g in place of -g0, for layoutparity.py")
    ap.add_argument("--libm", type=Path, help="libm.py's libnewlibm.a for this target (required to link)")
    ap.add_argument("--build", type=Path, help="the ARM build's directory (default FW/build)")
    a = ap.parse_args()
    if not a.audit and not a.libm:
        ap.error("--libm is required to link: the firmware's math is the drone's newlib (libm.py)")
    fw, rtb, out = a.fw.resolve(), a.rtb.resolve(), a.out.resolve()
    build = a.build.resolve() if a.build else fw / "build"
    target = TARGETS[a.target]
    if a.debug_info:
        HOST_FLAGS[HOST_FLAGS.index("-g0")] = "-g"
    out.mkdir(parents=True, exist_ok=True)

    entries: list = []
    for top in shlex.split(objlist.cmd_of(build, "firmware")):
        if top.endswith("built-in.o"):
            objlist.expand(build, top, entries)
    jobs = [host_command(e, fw, build, rtb, target, out, a.audit) for e in entries]
    compiled = [j for j in jobs if j["kind"] != "left out"]
    template = next(j for j in compiled if j["kind"] == "kept")
    added = fileset.ADDED + [f"{fileset.COMMON_DIR}/{rel}" for rel in fileset.COMMON]
    compiled += [rtb_command(rel, template, rtb, target, out, a.audit) for rel in added]

    with ThreadPoolExecutor(max_workers=a.j) as pool:
        results = list(pool.map(lambda j: compile_one(j, build), compiled))
    failed = [r for r in results if r["returncode"] != 0]
    log = out / "compile.log"
    with log.open("w") as f:
        for r in results:
            if r["stderr"]:
                f.write(f"==== {r['obj']} ({r['kind']})\n{r['stderr']}\n")
    report = {
        "target": a.target,
        "objects": {k: sum(1 for j in jobs if j["kind"] == k) for k in ("kept", "replaced", "left out")} |
                   {"added": len(added)},
        "left_out": [{"src": j["src"], "why": j["why"]} for j in jobs if j["kind"] == "left out"],
        "failed": [{"obj": r["obj"], "stderr": r["stderr"][-4000:]} for r in failed],
        "warnings": sum(r["stderr"].count("warning:") for r in results),
    }
    if not failed and not a.audit:
        st = {r["obj"]: st_reads(r, fw, build) for r in results}
        report["st_headers_read"] = {k: v for k, v in st.items() if v}
    if a.audit:
        hits = []
        for r in results:
            for m in re.finditer(r"^(\S+?):(\d+):\d+: warning: [‘'](\w+)[’'] is deprecated"  # GCC's quotes
                                 r".*?\[-Wdeprecated-declarations\]",
                                 r["stderr"], re.M):
                hits.append({"file": norm(build, fw, m.group(1)) or m.group(1), "line": int(m.group(2)),
                             "field": m.group(3), "obj": r["obj"]})
        uniq = sorted({(h["file"], h["line"], h["field"]) for h in hits})
        report["register_accesses"] = [{"file": f, "line": ln, "field": fd} for f, ln, fd in uniq]
    (out / "report.json").write_text(json.dumps(report, indent=1))
    if failed:
        print(f"{len(failed)} of {len(results)} compiles failed; {log}", file=sys.stderr)
        for r in failed[:20]:
            print(f"---- {r['obj']}\n{r['stderr'][-2500:]}", file=sys.stderr)
        sys.exit(1)
    if a.audit:
        print(json.dumps(report["register_accesses"], indent=1))
        return
    if report.get("st_headers_read"):
        print("ST or CMSIS-Core headers read: " + json.dumps(report["st_headers_read"], indent=1), file=sys.stderr)
        sys.exit(1)

    defsyms = pe_defsyms(results, target) if a.target == "windows" else {}
    report["pe_defsym"] = defsyms
    (out / "report.json").write_text(json.dumps(report, indent=1))
    exe = out / target["exe"]
    objs = partial_links(build, out, target, results)
    p = target["prefix"]
    link = ([target["cc"]] + target["link"] + ["-Wl,--gc-sections", f"-Wl,--undefined={p}uxTopUsedPriority",
            f"-Wl,--undefined={p}rtb_vector", f"-Wl,-T,{rtb / target['script']}", f"-Wl,-Map={exe}.map"] +
           [f"-Wl,--defsym,{k}={v}" for k, v in defsyms.items()] + [
            "-o", str(exe)] + objs + [str(a.libm.resolve()), "-lm"])
    (out / "link.cmd").write_text(shlex.join(link) + "\n")
    r = subprocess.run(link, cwd=build, capture_output=True, text=True)
    (out / "link.log").write_text(r.stdout + r.stderr)
    if r.returncode != 0:
        print(r.stderr[-12000:], file=sys.stderr)
        sys.exit(1)
    print(f"{exe}: {os.path.getsize(exe)} bytes; {report['objects']}; {report['warnings']} warnings")


if __name__ == "__main__":
    main()
