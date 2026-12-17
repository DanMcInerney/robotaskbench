"""The ARM reference build's object list, in link order, with each object's compile command, from Kbuild's
per-object `.cmd` files (`build/.firmware.cmd`, `<dir>/.built-in.o.cmd`, `<dir>/.<obj>.o.cmd`).

    python3 objlist.py BUILD_DIR > objects.json

Each entry: {"obj": "src/modules/src/system.o", "src": "../src/modules/src/system.c", "cmd": "arm-none-eabi-gcc ..."}.
Paths are relative to BUILD_DIR, as Kbuild ran there."""

import json
import re
import shlex
import sys
from pathlib import Path


def cmd_of(build: Path, obj: str) -> str:
    p = build / Path(obj).parent / f".{Path(obj).name}.cmd"
    text = p.read_text()
    m = re.search(r"^cmd_(\S+) := (.*)$", text, re.M)
    if not m:
        raise SystemExit(f"{p}: no cmd_ line")
    return m.group(2)


def expand(build: Path, obj: str, out: list) -> None:
    cmd = cmd_of(build, obj)
    args = shlex.split(cmd)
    if "-r" in args:  # a partial link: built-in.o of its members, in order
        i = args.index("-o")
        members = [a for a in args[i + 2:] if a.endswith(".o")]
        for m in members:
            expand(build, m, out)
        return
    if "-c" not in args:  # an empty directory's archive (app_api's, with no members)
        if any(a.endswith(".o") and a != obj for a in args):
            raise SystemExit(f"{obj}: unexpected command {cmd}")
        return
    src = re.search(r"^source_\S+ := (.*)$", (build / Path(obj).parent / f".{Path(obj).name}.cmd").read_text(), re.M)
    out.append({"obj": obj, "src": src.group(1).strip() if src else None, "cmd": cmd})


def partials(build: Path, obj: str, out: list) -> None:
    """Kbuild's partial links under `obj`, children first: (built-in.o, its members in order). The host build makes
    the same ones, because a partial link merges same-named sections (`.param.deck` from every deck driver), and that
    merge sets the order of the parameter and log tables in the final link."""
    args = shlex.split(cmd_of(build, obj))
    if "-r" not in args:
        return
    i = args.index("-o")
    members = [a for a in args[i + 2:] if a.endswith(".o")]
    for m in members:
        partials(build, m, out)
    out.append((obj, members))


def main() -> None:
    build = Path(sys.argv[1])
    top = shlex.split(cmd_of(build, "firmware"))
    out: list = []
    for a in top:
        if a.endswith("built-in.o"):
            expand(build, a, out)
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
