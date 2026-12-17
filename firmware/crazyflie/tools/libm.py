"""The drone's own libm in the host programs: newlib's libm
members that Bitcraze's ARM build links, compiled from the same newlib sources for the 32-bit Linux and Windows
programs, and the proof that the programs' math resolves to them.

    python3 libm.py build --map FW/build/cf2.map --newlib NEWLIB --rtb RTB --target linux|windows --out OUT
    python3 libm.py proof --map FW/build/cf2.map --archive OUT/libnewlibm.a --target linux|windows --exe EXE
    python3 libm.py sources OUT [OUT ...]

NEWLIB is the newlib source tree of the version the ARM toolchain ships (Ubuntu's newlib-source package, the same
source package as libnewlib-arm-none-eabi; build.sh checks the versions agree).

build: the ARM link map names the libm.a members the firmware pulls in (the thumb/v7e-m+fp/hard multilib: Cortex-M4F,
hard float). Each member's DWARF names its source file and the flags newlib's build gave it (-O2, and -fno-builtin, or
-fbuiltin -fno-math-errno for libm/common). Each source is compiled again for the host with:
- newlib's own defines and include directories for libm (as its Makefile gives them for arm-none-eabi), and the ARM
  toolchain's newlib.h, the configuration the drone's libm was built with;
- the host programs' x86 and drone-ABI flags (hostbuild.HOST_FLAGS);
- the drone's contraction: newlib's build uses GCC's default, -ffp-contract=fast, and FPv4 fuses (VFMA), so the hosts'
  copy is compiled with FMA3 (-mfma) and contraction on, without x86's tuning that leaves FMA chains unfused. Then the
  same expressions fuse as on the drone, and libmcheck.py's contract test confirms the bits. The firmware's own code
  stays at -ffp-contract=off (hostbuild.py; a declared departure).
The preprocessed code of each source (every line from newlib's libm directory) must equal the ARM compile's, except
for libm/machine/arm/ef_sqrt.c, whose ARM branch is VSQRT and whose other branch is newlib's generic sqrtf (both IEEE's
correctly rounded square root). OUT/libnewlibm.a holds the objects, named as newlib's members, and RTB's host.c
(__errno and the CPU check); OUT/members.json lists them; OUT/newlib-config holds the ARM toolchain's newlib.h.

sources: the files of the newlib tree the builds in OUT read (their dependency files), relative to it, one per line,
with COPYING.NEWLIB: what build.sh puts in source.tar.gz.

proof: after the host link, from its map (EXE.map) and its inputs (link.cmd beside it), that
- the firmware's objects (Kbuild's partial links of Bitcraze's objects, RTB's replacements among them) call no
  function the drone's libm defines other than the ARM link's, except HOST_ONLY's: a call the host compiler makes that
  the ARM compiler does not, which newlib's own member answers with the drone's functions;
- the archive's members pulled into the program are the ARM link's libm members, one for one (and HOST_ONLY's);
- each of those functions is defined in the program by the same newlib member as on the drone, or was removed with
  its member's code by --gc-sections because nothing kept calls it (the drone's link removes fmin so; the ELF host's
  too; the PE host's keeps it).
RTB's own added objects (bsp/, port/, chips/, firmware/common/) are listed, not checked: what they call from the drone's libm resolves
to libnewlibm.a's members like the firmware's calls, anything else to the host's C library.

HOST_ONLY: GCC merges sinf(x) and cosf(x) of the same x into one sincosf(x) call where the target's C library has
sincosf (glibc, MinGW; not newlib on arm-none-eabi), and no -fno-builtin short of turning off sinf's and cosf's own
builtins (which fold constant calls on the drone) stops it. newlib's libm.a has sincosf, in wf_sincos.c, and it is
sinf(x) then cosf(x): the hosts link that member (built like the others, from the drone's libm.a's DWARF), so the
merged call computes the drone's two calls. libmcheck.py tests sincosf beside the others."""

import argparse
import json
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hostbuild  # noqa: E402

ARM = "arm-none-eabi-"
# newlib 4.4's libm compile flags for arm-none-eabi, besides the multilib's and the per-directory ones in each member's
# DWARF: newlib/Makefile.am's AM_CPPFLAGS and libm_a_CPPFLAGS with configure.host's newlib_cflags for arm
# (`make -n` in a newlib build configured as Debian's rules configure it)
NEWLIB_DEFS = ["-DHAVE_CONFIG_H", "-D_LIBC", "-D__NO_SYSCALLS__", "-DHAVE_SYSCONF_PAGESIZE", "-D_HAVE_INIT_FINI"]
# hostbuild.HOST_FLAGS' x86 code generation and the drone's ABI where i686's differs (B0); checked against it below
X86_ABI = ["-msse2", "-mfpmath=sse", "-malign-data=abi", "-funsigned-char", "-fshort-enums", "-malign-double"]
# the drone's contraction, on x86: FMA3, GCC's default contraction, and none of x86 tuning's FMA-chain avoidance
FUSE = ["-mfma", "-ffp-contract=fast", "--param=avoid-fma-max-bits=0"]
ARCHIVE = "libnewlibm.a"
HOST_GLUE = "rtb_newlib_host.o"
SQRT_ARM_ONLY = "newlib/libm/machine/arm/ef_sqrt.c"
MEMBER_LINE = re.compile(r"^(\S+)\(([^()]+)\)$")
# a function the hosts' compiler calls and the drone's does not: newlib's member that defines it, and the drone's libm
# functions that member calls, which are all it computes (the docstring)
HOST_ONLY = {"sincosf": ("libm_a-wf_sincos.o", ("cosf", "sinf"))}


def archive_members(map_path: Path) -> list:
    """The map's "Archive member included to satisfy reference by file (symbol)" section: (archive, member, by,
    symbol) in the link's order"""
    lines = map_path.read_text(errors="replace").splitlines()
    try:
        i = lines.index("Archive member included to satisfy reference by file (symbol)") + 1
    except ValueError:
        sys.exit(f"{map_path}: no archive member section")
    out = []
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        m = MEMBER_LINE.match(line)
        if not m:
            break
        by = lines[i + 1].strip()
        bm = re.match(r"^(.*) \((\S+)\)$", by)
        if not bm:
            sys.exit(f"{map_path}: cannot read {by!r}")
        out.append((m.group(1), m.group(2), bm.group(1), bm.group(2)))
        i += 2
    return out


def arm_libm(map_path: Path) -> tuple:
    """The ARM link's libm.a, its members in link order, and {function: member} for each function the firmware's own
    objects reference"""
    rows = [r for r in archive_members(map_path) if Path(r[0]).name == "libm.a"]
    if not rows:
        sys.exit(f"{map_path}: the ARM link takes nothing from libm.a")
    archives = {r[0] for r in rows}
    if len(archives) != 1:
        sys.exit(f"{map_path}: members from several libm.a: {sorted(archives)}")
    libm = Path(archives.pop()).resolve()
    if libm.parent.parts[-3:] != ("thumb", "v7e-m+fp", "hard"):
        sys.exit(f"{libm}: not the Cortex-M4F hard-float multilib (thumb/v7e-m+fp/hard)")
    members = list(dict.fromkeys(r[1] for r in rows))
    entries = {r[3]: r[1] for r in rows if not MEMBER_LINE.match(r[2])}  # referenced by an object, not a member
    return libm, members, entries


def member_dwarf(libm: Path, member: str, tmp: Path) -> tuple:
    """(the source path relative to newlib's top directory, the ARM compile's flags) from the member's DWARF"""
    obj = tmp / member
    with obj.open("wb") as f:
        subprocess.run([ARM + "ar", "p", str(libm), member], stdout=f, check=True)
    info = subprocess.run([ARM + "readelf", "--debug-dump=info", str(obj)], capture_output=True, text=True,
                          check=True).stdout
    name = re.search(r"DW_AT_name\s*:.*?: (\S+\.c)\s*$", info, re.M)
    prod = re.search(r"DW_AT_producer\s*:.*?: GNU C(\d+) \S+ \S+ (.*)$", info, re.M)
    if not name or not prod:
        sys.exit(f"{libm}({member}): no DW_AT_name or DW_AT_producer")
    src = re.sub(r"^(\.\./)+", "", name.group(1))
    return src, ["-std=gnu" + prod.group(1)] + prod.group(2).split()


def newlib_h_dir(tmp: Path) -> Path:
    """The ARM toolchain's newlib.h and _newlib_version.h (the configuration the drone's libm was built with), copied
    into a directory of their own"""
    r = subprocess.run([ARM + "gcc", "-mcpu=cortex-m4", "-mthumb", "-mfloat-abi=hard", "-mfpu=fpv4-sp-d16", "-E",
                        "-M", "-x", "c", "-"], input="#include <newlib.h>\n", capture_output=True, text=True,
                       check=True).stdout
    deps = r.replace("\\\n", " ").split()
    d = tmp / "newlib-config"
    d.mkdir(exist_ok=True)
    for h in ("newlib.h", "_newlib_version.h"):
        src = [p for p in deps if Path(p).name == h]
        if not src:
            sys.exit(f"the ARM toolchain has no {h}")
        shutil.copy(src[0], d / h)
    return d


def newlib_flags(newlib: Path, config: Path) -> list:
    return (["-isystem", str(config), "-isystem", str(newlib / "newlib/libc/include")] + NEWLIB_DEFS +
            [f"-I{newlib / 'newlib'}", "-idirafter", str(newlib / "include"), f"-I{newlib / 'newlib/libm/common'}"])


def host_includes(cc: str, tmp: Path) -> list:
    """The host compiler's own header directories, and nothing of the host C library's: newlib's headers come first
    (newlib_flags), as on the drone, where the compiler's directories are followed by newlib's installed headers.
    MinGW's GCC wraps its stddef.h, stdarg.h and float.h in an #include_next of mingw-w64's, whose types clash with
    newlib's; empty files after the compiler's directories end those chains, and GCC's own definitions, which follow
    each #include_next, give the types as for any other target."""
    inc = subprocess.run([cc, "-print-file-name=include"], capture_output=True, text=True, check=True).stdout.strip()
    stub = tmp / "include-next-end"
    stub.mkdir(exist_ok=True)
    for h in ("stddef.h", "stdarg.h", "float.h"):
        (stub / h).write_text("/* tools/libm.py: the end of MinGW GCC's #include_next */\n")
    return ["-nostdinc", "-isystem", inc, "-isystem", inc + "-fixed", "-isystem", str(stub)]


def libm_code(cmd: list, newlib: Path) -> list:
    """The preprocessed lines that come from newlib's libm directory (its sources and fdlibm.h, math_config.h)"""
    out = subprocess.run(cmd + ["-E"], capture_output=True, text=True)
    if out.returncode:
        sys.exit(f"{shlex.join(cmd)}:\n{out.stderr[-3000:]}")
    libm = str((newlib / "newlib/libm").resolve())
    keep, lines = False, []
    for line in out.stdout.splitlines():
        m = re.match(r'^# \d+ "([^"]+)"', line)
        if m:
            keep = str(Path(m.group(1)).resolve()).startswith(libm)
            continue
        if keep and line.strip():
            lines.append(" ".join(line.split()))
    return lines


def build(a: argparse.Namespace) -> None:
    newlib, rtb, out = a.newlib.resolve(), a.rtb.resolve(), a.out.resolve()
    target = hostbuild.TARGETS[a.target]
    missing = [f for f in X86_ABI if f not in hostbuild.HOST_FLAGS]
    if missing:
        sys.exit(f"hostbuild.HOST_FLAGS no longer has {missing}: libm.py's X86_ABI must follow it")
    libm, members, entries = arm_libm(a.map)
    (out / "obj").mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="libm-"))
    try:
        config = newlib_h_dir(out)
        includes = host_includes(target["cc"], tmp)
        rows = []
        host_only = {m: fn for fn, (m, _) in HOST_ONLY.items()}
        for member in members + sorted(host_only):
            src, arm_flags = member_dwarf(libm, member, tmp)
            path = newlib / src
            if not path.is_file():
                sys.exit(f"{libm}({member}) was built from {src}, which {newlib} does not have")
            own = [f for f in arm_flags if f.startswith(("-O", "-f", "-std="))]
            arm_cmd = [ARM + "gcc"] + [f for f in arm_flags if f.startswith("-m")] + newlib_flags(newlib, config) + \
                own + [str(path)]
            obj = out / "obj" / member
            cmd = ([target["cc"]] + target["flags"] + X86_ABI + FUSE + newlib_flags(newlib, config) + includes +
                   own + ["-g0", "-MD", "-MF", f"{obj}.d", "-c", "-o", str(obj), str(path)])
            same = libm_code(arm_cmd, newlib) == libm_code(cmd[:cmd.index("-MD")] + [str(path)], newlib)
            if not same and src != SQRT_ARM_ONLY:
                sys.exit(f"{src}: the host compile's preprocessed code differs from the ARM compile's")
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode:
                sys.exit(f"{shlex.join(cmd)}:\n{r.stderr[-3000:]}")
            rows.append({"member": member, "source": src, "arm_flags": arm_flags,
                         "same_code_as_arm": same, "command": cmd,
                         "entries": sorted(f for f, m in entries.items() if m == member),
                         "host_only": [host_only[member]] if member in host_only else []})
        glue = out / "obj" / HOST_GLUE
        cmd = ([target["cc"]] + target["flags"] + ["-O2", "-msse2", "-mfpmath=sse", "-g0",
                                                    f"-I{hostbuild.common_dir(rtb)}", "-c", "-o", str(glue),
                                                    str(rtb / "libm" / "host.c")])
        subprocess.run(cmd, check=True)
    finally:
        shutil.rmtree(tmp)
    ar = target["cc"].replace("gcc", "ar")
    lib = out / ARCHIVE
    lib.unlink(missing_ok=True)
    subprocess.run([ar, "rcsD", str(lib)] + [str(out / "obj" / r["member"]) for r in rows] + [str(glue)],
                   check=True)
    (out / "members.json").write_text(json.dumps({"arm_libm": str(libm), "newlib": str(newlib), "target": a.target,
                                                  "members": rows}, indent=1))
    print(f"{lib}: {len(members)} newlib members from {libm} for {len(entries)} functions "
          f"({', '.join(sorted(entries))}), the host-only {', '.join(sorted(HOST_ONLY))}, and {HOST_GLUE}")


def map_definitions(map_path: Path) -> dict:
    """{symbol: input file} from the map's memory map: each symbol line under the input section that defines it"""
    defs, current = {}, None
    sect = re.compile(r"^ \S+\s+0x[0-9a-f]+\s+0x[0-9a-f]+ (\S.*)$")
    sym = re.compile(r"^\s+0x[0-9a-f]+\s+(\S+)$")
    for line in map_path.read_text(errors="replace").splitlines():
        m = sect.match(line)
        if m:
            current = m.group(1)
            continue
        m = sym.match(line)
        if m and current:
            defs.setdefault(m.group(1), current)
    return defs


def map_discarded_code(map_path: Path) -> set:
    """The input files (as the map names them) with code among the map's "Discarded input sections": what
    --gc-sections removed"""
    lines = map_path.read_text(errors="replace").splitlines()
    try:
        i = lines.index("Discarded input sections") + 1
    except ValueError:
        sys.exit(f"{map_path}: no discarded input section list")
    out, name = set(), None
    one = re.compile(r"^ (\.text\S*)\s+0x[0-9a-f]+\s+0x[0-9a-f]+ (\S.*)$")
    rest = re.compile(r"^\s+0x[0-9a-f]+\s+0x[0-9a-f]+ (\S.*)$")
    for line in lines[i:]:
        if line in ("Memory Configuration", "Linker script and memory map"):
            break
        m = one.match(line)
        if m:
            out.add(m.group(2))
            name = None
            continue
        if re.match(r"^ \.text\S*$", line):  # a long section name: its address, size and file on the next line
            name = line
            continue
        m = rest.match(line)
        if m and name:
            out.add(m.group(1))
        name = None
    return out


def nm_symbols(nm: str, files: list, prefix: str, kinds: str) -> dict:
    """{file or archive member: {symbol}} of the given nm kinds (U for undefined, T etc. for defined), the target's
    C-symbol prefix removed"""
    out = {}
    if not files:
        return out
    for line in subprocess.run([nm, "-A"] + files, capture_output=True, text=True, check=True).stdout.splitlines():
        where, _, rest = line.rpartition(": ") if ": " in line else line.rpartition(":")
        f = rest.split()
        if len(f) >= 2 and f[-2] in kinds and f[-1].startswith(prefix):
            out.setdefault(where, set()).add(f[-1][len(prefix):])
    return out


def resolution(map_path: Path, archive: Path, want: dict) -> dict:
    """{function: "defined" or "removed" (its member's code all discarded by --gc-sections) or what else defines it},
    for {function: member of archive}"""
    defs, gone = map_definitions(map_path), map_discarded_code(map_path)
    gone = {(Path(m.group(1)).resolve(), m.group(2)) for m in map(MEMBER_LINE.match, gone) if m}
    out = {}
    for fn, member in want.items():
        where = defs.get(fn, "")  # ld's maps name C symbols without PE's leading underscore
        m = MEMBER_LINE.match(where)
        if m and Path(m.group(1)).resolve() == archive and m.group(2) == member:
            out[fn] = "defined"
        elif not where and (archive, member) in gone:
            out[fn] = "removed"
        else:
            out[fn] = where or "nothing in the map"
    return out


def proof(a: argparse.Namespace) -> None:
    target = hostbuild.TARGETS[a.target]
    p = target["prefix"]
    exe = a.exe.resolve()
    host_map = Path(f"{exe}.map")
    libm, members, entries = arm_libm(a.map)
    archive = a.archive.resolve()
    nm = target["cc"].replace("gcc", "nm")
    # the link's object inputs: Kbuild's partial links, which hold the firmware's objects, then RTB's added objects
    link = shlex.split((exe.parent / "link.cmd").read_text())
    inputs = [x for x in link if x.endswith(".o")]
    firmware = [x for x in inputs if Path(x).name == "built-in.o"]
    own = [x for x in inputs if x not in firmware]
    if not firmware:
        sys.exit(f"{exe.parent / 'link.cmd'}: no partial links (built-in.o) among the inputs")
    arm_defined = set().union(*nm_symbols(ARM + "nm", [str(libm)], "", "TWDRB").values())
    calls = set().union(*nm_symbols(nm, firmware, p, "U").values()) & arm_defined
    own_calls = set().union(set(), *nm_symbols(nm, own, p, "U").values()) & arm_defined
    host_only = {fn: HOST_ONLY[fn] for fn in sorted(calls) if fn in HOST_ONLY}
    reached = {f for _, fns in host_only.values() for f in fns}  # what the host-only members call in turn
    if not calls - set(host_only) <= set(entries) or not set(entries) - calls <= reached:
        sys.exit(f"{exe}: the firmware's objects call the drone's libm functions {sorted(calls)}, the ARM link "
                 f"{sorted(entries)}: host only {sorted(calls - set(entries))}, ARM only "
                 f"{sorted(set(entries) - calls)}; libm.py's HOST_ONLY allows {sorted(HOST_ONLY)}")
    # each host-only member calls only what HOST_ONLY says (its newlib source), all of them the drone's entries
    member_calls = nm_symbols(nm, [str(archive)], p, "U")
    for fn, (member, fns) in host_only.items():
        got = {s for w, syms in member_calls.items() if w.endswith(":" + member) for s in syms} & arm_defined
        if got != set(fns) or not set(fns) <= set(entries):
            sys.exit(f"{archive.name}({member}) calls {sorted(got)} of the drone's libm, not {list(fns)}, or they "
                     f"are not all the ARM link's")
    # the archive's members in the program: the ARM link's, the glue, and the members of the host-only functions
    # anything calls
    pulled = [r[1] for r in archive_members(host_map) if Path(r[0]).resolve() == archive]
    expect = set(members) | {HOST_GLUE} | {HOST_ONLY[fn][0] for fn in (calls | own_calls) & set(HOST_ONLY)}
    if sorted(pulled) != sorted(expect):
        sys.exit(f"{exe}: the members pulled from {archive.name} are not the ARM link's libm members:\n"
                 f"  host only: {sorted(set(pulled) - expect)}\n"
                 f"  missing: {sorted(expect - set(pulled))}")
    # every one of those functions defined in the program by newlib's member, the drone's for the drone's entries, or
    # removed with that member's code
    want = dict(entries) | {fn: m for fn, (m, _) in host_only.items()}
    host = resolution(host_map, archive, want)
    wrong = {fn: r for fn, r in host.items() if r not in ("defined", "removed")}
    if wrong:
        sys.exit(f"{exe}: " + "; ".join(f"{fn} is defined by {r}, not {archive.name}({want[fn]})"
                                          for fn, r in sorted(wrong.items())))
    drone = resolution(a.map, libm, entries)
    removed = sorted(fn for fn, r in host.items() if r == "removed")
    drone_removed = sorted(fn for fn, r in drone.items() if r == "removed")
    print(f"{exe.name}: {len(entries)} libm functions, each newlib's member as on the drone: " +
          ", ".join(f"{fn} {archive.name}({want[fn]})" for fn in sorted(entries)) +
          ("; host-only calls: " + ", ".join(f"{fn} {archive.name}({m}) (calls {', '.join(fns)})"
                                              for fn, (m, fns) in host_only.items()) if host_only else
           "; no host-only calls") +
          f"; removed by --gc-sections here: {removed or 'none'}, on the drone: {drone_removed or 'none'}"
          f"; RTB's own objects call of the drone's libm: {sorted(own_calls) or 'nothing'}")


def sources(a: argparse.Namespace) -> None:
    files = set()
    for out in a.out:
        out = out.resolve()
        meta = json.loads((out / "members.json").read_text())
        newlib = Path(meta["newlib"]).resolve()
        for r in meta["members"]:
            deps = (out / "obj" / f"{r['member']}.d").read_text().replace("\\\n", " ")
            for dep in deps.partition(":")[2].split():
                path = Path(dep).resolve()
                if newlib in path.parents:
                    files.add(path.relative_to(newlib).as_posix())
        if not (newlib / "COPYING.NEWLIB").is_file():
            sys.exit(f"{newlib}: no COPYING.NEWLIB")
        files.add("COPYING.NEWLIB")
    print("\n".join(sorted(files)))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--map", type=Path, required=True)
    b.add_argument("--newlib", type=Path, required=True)
    b.add_argument("--rtb", type=Path, required=True)
    b.add_argument("--target", choices=hostbuild.TARGETS, required=True)
    b.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("proof")
    p.add_argument("--map", type=Path, required=True)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--target", choices=hostbuild.TARGETS, required=True)
    p.add_argument("--exe", type=Path, required=True)
    s = sub.add_parser("sources")
    s.add_argument("out", type=Path, nargs="+")
    a = ap.parse_args()
    {"build": build, "proof": proof, "sources": sources}[a.cmd](a)


if __name__ == "__main__":
    main()
