"""Struct, union and enum layouts: the ARM reference build against a host build, from their DWARF (probe B0).

    python3 layoutparity.py ARM_ELF HOST_ELF [--readelf readelf] > layoutparity.json

The host must be built with -g (hostbuild.py --debug-info); the ARM build has -g3. Each type is keyed by its tag
name (`struct param_s`) or by the typedef that names an anonymous one (`GPIO_TypeDef`), and its layout is its size
and, member by member, the name, offset, bit-field position and the member type's size (an enum's: its size and
each enumerator's name and value). A name defined with more
than one layout on one side (a static type in several files) is compared as the set of its layouts. Kept code's own
types should match exactly; ST's types on the ARM side meet RTB's (include/) on the host's, so this also checks RTB's
headers' layouts against ST's wherever kept code uses them. The report lists every mismatch and how many types
matched; names found on one side only are counted, not listed."""

import argparse
import json
import re
import subprocess
import sys
from collections import defaultdict

DIE = re.compile(r"^\s*<(\d+)><([0-9a-f]+)>: Abbrev Number: (\d+)(?: \((\w+)\))?")
ATTR = re.compile(r"^\s*<[0-9a-f]+>\s+(DW_AT_\w+)\s*:\s*(.*)$")
WANT = {"DW_AT_name", "DW_AT_byte_size", "DW_AT_type", "DW_AT_data_member_location", "DW_AT_bit_size",
        "DW_AT_data_bit_offset", "DW_AT_bit_offset", "DW_AT_declaration", "DW_AT_upper_bound", "DW_AT_count",
        "DW_AT_const_value"}
AGGREGATES = {"DW_TAG_structure_type": "struct", "DW_TAG_union_type": "union", "DW_TAG_enumeration_type": "enum"}
QUALIFIERS = {"DW_TAG_typedef", "DW_TAG_const_type", "DW_TAG_volatile_type", "DW_TAG_restrict_type",
              "DW_TAG_atomic_type"}


def value(tag: str, raw: str):
    raw = raw.strip()
    if tag == "DW_AT_name":
        if not raw.startswith("("):
            return raw
        # "(strp) (offset: 0x1f): x" or "(string) x"
        return raw.rsplit(": ", 1)[-1] if ": " in raw else raw.split(") ", 1)[-1]
    if raw.startswith("(") and tag != "DW_AT_type":  # DWARF 5's form, as --wide prints it: "(data1) 8"
        raw = raw.split(") ", 1)[-1]
    if tag == "DW_AT_type":
        m = re.search(r"<0x([0-9a-f]+)>", raw)
        return int(m.group(1), 16) if m else None
    if tag == "DW_AT_data_member_location":
        m = re.search(r"DW_OP_plus_uconst: (\d+)", raw)
        if m:
            return int(m.group(1))
    m = re.match(r"(0x[0-9a-f]+|-?\d+)", raw)
    return int(m.group(1), 0) if m else raw


def dies(elf: str, readelf: str) -> dict:
    """{offset: {"tag", "attrs", "children"}} for the whole .debug_info"""
    out: dict = {}
    stack: list = []
    cur = None
    p = subprocess.Popen([readelf, "--debug-dump=info", "--wide", elf], stdout=subprocess.PIPE, text=True,
                         errors="replace", bufsize=1 << 20)
    for line in p.stdout:
        m = DIE.match(line)
        if m:
            depth, off, abbrev, tag = int(m.group(1)), int(m.group(2), 16), m.group(3), m.group(4)
            if abbrev == "0":  # end of a sibling list
                cur = None
                continue
            cur = {"tag": tag, "attrs": {}, "children": []}
            out[off] = cur
            del stack[depth:]
            if stack:
                out[stack[-1]]["children"].append(off)
            stack.append(off)
            continue
        if cur is not None:
            m = ATTR.match(line)
            if m and m.group(1) in WANT:
                cur["attrs"][m.group(1)] = value(m.group(1), m.group(2))
    if p.wait():
        sys.exit(f"{readelf} failed on {elf}")
    return out


def size_of(d: dict, off, seen=0):
    """The byte size of the type at `off`, through typedefs and qualifiers; arrays from their bounds; None if unknown"""
    if off is None or seen > 32 or off not in d:
        return None
    t = d[off]
    if "DW_AT_byte_size" in t["attrs"]:
        return t["attrs"]["DW_AT_byte_size"]
    if t["tag"] in QUALIFIERS:
        return size_of(d, t["attrs"].get("DW_AT_type"), seen + 1)
    if t["tag"] == "DW_TAG_array_type":
        n = 1
        for c in t["children"]:
            a = d[c]["attrs"]
            if "DW_AT_count" in a and isinstance(a["DW_AT_count"], int):
                n *= a["DW_AT_count"]
            elif "DW_AT_upper_bound" in a and isinstance(a["DW_AT_upper_bound"], int):
                n *= a["DW_AT_upper_bound"] + 1
            else:
                return None
        e = size_of(d, t["attrs"].get("DW_AT_type"), seen + 1)
        return None if e is None else e * n
    return None


def layout(d: dict, off: int) -> tuple:
    t = d[off]
    if t["tag"] == "DW_TAG_enumeration_type":  # its size and its enumerators' values
        return (t["attrs"].get("DW_AT_byte_size"),
                tuple((d[c]["attrs"].get("DW_AT_name"), d[c]["attrs"].get("DW_AT_const_value")) for c in t["children"]))
    members = []
    for c in t["children"]:
        m = d[c]
        if m["tag"] != "DW_TAG_member":
            continue
        a = m["attrs"]
        members.append((a.get("DW_AT_name", ""), a.get("DW_AT_data_member_location", 0), a.get("DW_AT_bit_size"),
                        a.get("DW_AT_data_bit_offset", a.get("DW_AT_bit_offset")),
                        size_of(d, a.get("DW_AT_type"))))
    return (t["attrs"].get("DW_AT_byte_size"), tuple(members))


def layouts(d: dict) -> dict:
    """{key: set of layouts}"""
    named: dict = defaultdict(set)
    for off, t in d.items():
        kind = AGGREGATES.get(t["tag"])
        if kind and "DW_AT_name" in t["attrs"] and not t["attrs"].get("DW_AT_declaration"):
            named[f"{kind} {t['attrs']['DW_AT_name']}"].add(layout(d, off))
        if t["tag"] == "DW_TAG_typedef" and "DW_AT_name" in t["attrs"]:
            target = t["attrs"].get("DW_AT_type")
            if target in d and d[target]["tag"] in AGGREGATES and "DW_AT_name" not in d[target]["attrs"]:
                named[t["attrs"]["DW_AT_name"]].add(layout(d, target))
    return named


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("arm_elf")
    ap.add_argument("host_elf")
    ap.add_argument("--readelf", default="readelf")
    a = ap.parse_args()
    arm, host = layouts(dies(a.arm_elf, a.readelf)), layouts(dies(a.host_elf, a.readelf))
    both = sorted(set(arm) & set(host))
    bad = [{"type": k, "arm": sorted(map(list, arm[k]), key=str), "host": sorted(map(list, host[k]), key=str)}
           for k in both if arm[k] != host[k]]
    json.dump({"compared": len(both), "matched": len(both) - len(bad), "arm_only": len(set(arm) - set(host)),
               "host_only": len(set(host) - set(arm)), "mismatched": bad}, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
