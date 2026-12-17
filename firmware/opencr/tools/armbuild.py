"""The ARM reference build of the Burger's firmware, by platform.txt's recipes with ARM's GCC 5-2016-q2: what the Arduino IDE builds and ROBOTIS flashed as burger.opencr 0.2.1.

    python3 armbuild.py --opencr OPENCR --d2a D2A --toolchain GCC5 --out OUT [-j 8]

GCC5 is the unpacked gcc-arm-none-eabi-5_4-2016q2 (its bin/ holds arm-none-eabi-gcc 5.4.1). OUT gets the objects,
core.a, burger.elf, burger.map, burger.bin and units.json (each unit's source, part and compile command). The recipes,
from the board package's platform.txt and boards.txt, are written out here and checked against those files (a change
there stops the build):
    c:    arm-none-eabi-gcc -c -g -O2 -std=gnu11 -mfloat-abi=softfp -mfpu=fpv5-sp-d16 -w -DDEBUG_LEVEL=DEBUG_NONE -MMD
          -ffunction-sections -fdata-sections -nostdlib --param max-inline-insns-single=500 -DBOARD_OpenCR
          -mcpu=cortex-m7 -DF_CPU=216000000L -DARDUINO=... -DARDUINO_OpenCR -DARDUINO_ARCH_OPENCR -mthumb
          -DSTM32F746xx -D__OPENCR__ -I<variant>/<inc1..7> <includes> SRC -o OBJ
    cpp:  the same with g++, -std=gnu++11 and -fno-rtti -fno-exceptions
    S:    arm-none-eabi-gcc -c -g -x assembler-with-cpp -MMD -mcpu=cortex-m7 ... -mthumb ... SRC -o OBJ
    core: arm-none-eabi-ar rcs core.a OBJ, one by one
    link: arm-none-eabi-g++ -Os -Wl,--gc-sections -mcpu=cortex-m7 -T<variant>/bsp/opencr/ldscript/opencr_flash.ld
          -Wl,-Map,burger.map -L<variant>/ld -o burger.elf -LOUT -lm -lgcc -mthumb -Wl,--cref -Wl,--check-sections
          -Wl,--gc-sections -Wl,--unresolved-symbols=report-all -Wl,--warn-common -Wl,--warn-unresolved-symbols
          -Wl,--start-group OBJECTS -Wl,--whole-archive core.a -Wl,--no-whole-archive -Wl,--end-group
    bin:  arm-none-eabi-objcopy -O binary burger.elf burger.bin
The link names no float ABI, so GCC picks its multilib from -mcpu=cortex-m7 -mthumb alone: armv7e-m, the soft-float
libraries (libm.a, libgcc.a), though every object is compiled softfp for the FPU. The map records which.
units.json also records the compiler (its --version line) and the image's fused multiply-adds by function (`fused`:
objdump's vfma, vfms, vfnma and vfnms; GCC contracts a * b + c at -O2 for this FPU, and the host build does not:
a difference, which the firmware's tests pin).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sketch  # noqa: E402

TARGET = ["-mcpu=cortex-m7", "-mthumb"]
COMMON = ["-c", "-g", "-O2", "-mfloat-abi=softfp", "-mfpu=fpv5-sp-d16", "-w", "-MMD", "-ffunction-sections",
          "-fdata-sections", "-nostdlib", "--param", "max-inline-insns-single=500"]
C_FLAGS = ["-std=gnu11"] + COMMON + TARGET + sketch.DEFINES
CPP_FLAGS = ["-std=gnu++11"] + COMMON + ["-fno-rtti", "-fno-exceptions"] + TARGET + sketch.DEFINES
S_FLAGS = ["-c", "-g", "-x", "assembler-with-cpp", "-MMD"] + TARGET + sketch.DEFINES
LINK_FLAGS = ["-Os", "-Wl,--gc-sections", "-mcpu=cortex-m7"]
LINK_TAIL = ["-lm", "-lgcc", "-mthumb", "-Wl,--cref", "-Wl,--check-sections", "-Wl,--gc-sections",
             "-Wl,--unresolved-symbols=report-all", "-Wl,--warn-common", "-Wl,--warn-unresolved-symbols"]
LDSCRIPT = "bsp/opencr/ldscript/opencr_flash.ld"
NAME = "burger"
FUSED = re.compile(r"^\s*[0-9a-f]+:\s.*?\b(vfn?m[as])(\.f32)?\s")  # one fused multiply-add, in objdump -d's lines
FUNCTION = re.compile(r"^[0-9a-f]+ <(.+)>:$")

# The recipe lines this module writes out, as platform.txt and boards.txt hold them at 1.5.2
PLATFORM = {
    "compiler.c.flags": "-c -g -O2 -std=gnu11 -mfloat-abi=softfp -mfpu=fpv5-sp-d16 {compiler.warning_flags} -MMD "
                        "-ffunction-sections -fdata-sections -nostdlib --param max-inline-insns-single=500 "
                        "-DBOARD_{build.variant}",
    "compiler.cpp.flags": "-c -g -O2 -std=gnu++11 -mfloat-abi=softfp -mfpu=fpv5-sp-d16 {compiler.warning_flags} "
                          "-MMD -ffunction-sections -fdata-sections -nostdlib --param max-inline-insns-single=500 "
                          "-fno-rtti -fno-exceptions -DBOARD_{build.variant}",
    "compiler.S.flags": "-c -g -x assembler-with-cpp -MMD",
    "compiler.c.elf.flags": "-Os -Wl,--gc-sections",
    "compiler.warning_flags": "-w -DDEBUG_LEVEL=DEBUG_NONE",
    "compiler.c.elf.extra_flags": '"-L{build.variant.path}/ld"',
    "recipe.c.combine.pattern": '"{compiler.path}{compiler.c.elf.cmd}" {compiler.c.elf.flags} -mcpu={build.mcu} '
                                '"-T{build.variant.path}/{build.ldscript}" "-Wl,-Map,{build.path}/'
                                '{build.project_name}.map" {compiler.c.elf.extra_flags} -o "{build.path}/'
                                '{build.project_name}.elf" "-L{build.path}" -lm -lgcc -mthumb -Wl,--cref '
                                '-Wl,--check-sections -Wl,--gc-sections -Wl,--unresolved-symbols=report-all '
                                '-Wl,--warn-common -Wl,--warn-unresolved-symbols -Wl,--start-group {object_files} '
                                '-Wl,--whole-archive "{build.path}/{archive_file}" -Wl,--no-whole-archive '
                                '{compiler.libraries.ldflags} -Wl,--end-group',
    "compiler.elf2hex.flags": "-O binary",
}
BOARDS = {
    "OpenCR.build.mcu": "cortex-m7",
    "OpenCR.build.f_cpu": "216000000L",
    "OpenCR.build.common_flags": "-mthumb  -DSTM32F746xx -D__OPENCR__",
    "OpenCR.build.ldscript": LDSCRIPT,
    "OpenCR.build.extra_flags": "",
    **{f"OpenCR.build.inc{i + 1}": v for i, v in enumerate(sketch.VARIANT_INCLUDES)},
}


def properties(path: Path) -> dict[str, str]:
    out = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            out[k.strip()] = v.strip()
    return out


def check_recipes(board: Path) -> None:
    """platform.txt and boards.txt say what this module does, or the build stops"""
    for path, want in ((board / "platform.txt", PLATFORM), (board / "boards.txt", BOARDS)):
        have = properties(path)
        same = lambda a, b: a.replace("  ", " ") == b.replace("  ", " ")  # noqa: E731
        wrong = {k: (have.get(k), v) for k, v in want.items() if not same(have.get(k, ""), v)}
        if wrong:
            sys.exit(f"armbuild.py: {path} no longer says what this build does: " +
                     "; ".join(f"{k} is {h!r}, not {w!r}" for k, (h, w) in wrong.items()))


def fused_by_function(objdump: str, elf: Path) -> dict[str, int]:
    """The image's fused multiply-adds, by function (demangled), from its disassembly"""
    out = subprocess.run([objdump, "-d", "-C", str(elf)], capture_output=True, text=True, check=True).stdout
    counts: dict[str, int] = {}
    function = None
    for line in out.splitlines():
        m = FUNCTION.match(line)
        if m:
            function = m.group(1)
        elif function is not None and FUSED.match(line):
            counts[function] = counts.get(function, 0) + 1
    return dict(sorted(counts.items()))


def flags_for(source: Path) -> tuple[str, list[str]]:
    if source.suffix == ".c":
        return "gcc", C_FLAGS
    if source.suffix == ".cpp":
        return "g++", CPP_FLAGS
    return "gcc", S_FLAGS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--opencr", type=Path, required=True)
    ap.add_argument("--d2a", type=Path, required=True)
    ap.add_argument("--toolchain", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("-j", type=int, default=8)
    a = ap.parse_args()
    out = a.out.resolve()
    (out / "obj").mkdir(parents=True, exist_ok=True)
    bin_ = a.toolchain.resolve() / "bin"
    tool = lambda name: str(bin_ / f"arm-none-eabi-{name}")  # noqa: E731
    s = sketch.Sketch(a.opencr, a.d2a)
    check_recipes(s.board)
    libs = s.libraries(tool("g++"), CPP_FLAGS, out)
    units = s.units(libs, out)

    def compile_one(i_unit):
        i, u = i_unit
        cc, flags = flags_for(u.source)
        obj = out / "obj" / f"{i:03d}-{u.source.name}.o"
        cmd = [tool(cc), *flags, *[f"-I{d}" for d in u.includes], str(u.source), "-o", str(obj)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            sys.exit(f"armbuild.py: {' '.join(cmd)}\n{r.stderr[-3000:]}")
        return {"source": s.relative(u.source), "part": u.part, "object": obj.name, "command": cmd}

    with ThreadPoolExecutor(a.j) as pool:
        rows = list(pool.map(compile_one, enumerate(units)))
    core = out / "core.a"
    core.unlink(missing_ok=True)
    for r in rows:
        if r["part"] == "core":
            subprocess.run([tool("ar"), "rcs", str(core), str(out / "obj" / r["object"])], check=True)
    objects = [str(out / "obj" / r["object"]) for r in rows if r["part"] != "core"]
    elf, map_ = out / f"{NAME}.elf", out / f"{NAME}.map"
    link = [tool("g++"), *LINK_FLAGS, f"-T{s.variant / LDSCRIPT}", f"-Wl,-Map,{map_}", f"-L{s.variant / 'ld'}",
            "-o", str(elf), f"-L{out}", *LINK_TAIL, "-Wl,--start-group", *objects, "-Wl,--whole-archive",
            str(core), "-Wl,--no-whole-archive", "-Wl,--end-group"]
    r = subprocess.run(link, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"armbuild.py: the link failed:\n{r.stderr[-4000:]}")
    warnings = sorted(set(re.findall(r"undefined reference to `([^']+)'", r.stderr)))
    subprocess.run([tool("objcopy"), "-O", "binary", str(elf), str(out / f"{NAME}.bin")], check=True)
    version = subprocess.run([tool("gcc"), "--version"], capture_output=True, text=True, check=True).stdout
    fused = fused_by_function(tool("objdump"), elf)
    (out / "units.json").write_text(json.dumps({"libraries": [lib.name for lib in libs], "units": rows,
                                                "link": link, "unresolved": warnings,
                                                "compiler": version.splitlines()[0], "fused": fused}, indent=1))
    size = subprocess.run([tool("size"), "-A", str(elf)], capture_output=True, text=True, check=True).stdout
    print(f"armbuild.py: {len(rows)} units ({sum(r['part'] == 'core' for r in rows)} in core.a), libraries "
          f"{', '.join(lib.name for lib in libs)}; unresolved but unreached: {', '.join(warnings) or 'none'}")
    print(size)


if __name__ == "__main__":
    main()
