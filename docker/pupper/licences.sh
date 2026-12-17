#!/bin/bash
# The Pupper v3's licence lists, generated mechanically as a record for third-party licence auditing (see NOTICE;
# informational only, does not gate local image builds), of what the image
# carries. Run in docker/pupper.Dockerfile after the build:
#
#   licences.sh RECORDS CHECKOUT...
#
# RECORDS holds base.txt (the base image's packages), added.txt (what the build installed over them) and sources.tsv
# (the packages built from source); each CHECKOUT is a folder of source checkouts (the maker's, the underlay's). Into
# RECORDS/licences:
# - apt.tsv: every installed package, with its licence class (classify.py), the base's and the Pupper's;
# - apt-added.tsv: those the base does not have, which the Pupper adds;
# - workspace.tsv: each package in the checkouts (a package.xml outside colcon's build, install and log folders): its
#   name, whether the image builds it, its package.xml <license> fields, and the first line of the nearest LICENSE
#   file at or above it within its repository, or "none";
# and prints the counts by class. The Foxglove SDK's crates are licences/foxglove-crates.tsv (the Dockerfile's stage
# pupper-foxglove-crates).
set -euo pipefail
records=$1
shift
out=$records/licences
mkdir -p "$out"
classify() { python3 -P "$(dirname "$0")/classify.py"; }  # stdin: packages; out: package, version, class, licence, review

dpkg-query -W -f='${db:Status-Abbrev}${Package}\n' | sed -n 's/^ii *//p' | sort -u > /tmp/lic-installed.txt
classify < /tmp/lic-installed.txt > "$out/apt.tsv"
sort -u "$records/added.txt" | comm -12 - /tmp/lic-installed.txt | classify > "$out/apt-added.tsv"
rm -f /tmp/lic-installed.txt

python3 -P - "$records/sources.tsv" "$@" > "$out/workspace.tsv" <<'EOF'
import os
import re
import sys

built = {line.split("\t")[0] for line in open(sys.argv[1]) if line.strip()}
for checkout in sys.argv[2:]:
    for d, dirs, files in os.walk(checkout):  # in order, and not into .git or what colcon ignores
        dirs[:] = sorted(x for x in dirs if x != ".git" and not os.path.exists(os.path.join(d, x, "COLCON_IGNORE")))
        if "package.xml" not in files:
            continue
        xml = open(os.path.join(d, "package.xml"), encoding="utf-8", errors="replace").read()
        name = re.search(r"<name>\s*(.*?)\s*</name>", xml).group(1)
        lic = ";".join(re.findall(r"<license[^>]*>\s*(.*?)\s*</license>", xml))
        first, up = "none", d
        while True:  # the nearest LICENSE at or above the package, up to its repository's root (where .git is)
            found = sorted(f for f in os.listdir(up) if f.startswith("LICENSE"))
            if found and os.path.isfile(os.path.join(up, found[0])):
                lines = open(os.path.join(up, found[0]), encoding="utf-8", errors="replace").read().splitlines()
                first = next((ln.strip() for ln in lines if ln.strip()), "(empty)")[:80]
                break
            if os.path.exists(os.path.join(up, ".git")) or up in ("/", checkout):
                break
            up = os.path.dirname(up)
        print(f"{name}\t{'built' if name in built else 'source'}\t{lic}\t{first}")
EOF

for t in apt apt-added; do
    f="$out/$t.tsv"
    echo "licences.sh: $t: $(wc -l < "$f") packages; class a $(cut -f3 "$f" | grep -c '^a$' || true)," \
        "b $(cut -f3 "$f" | grep -c '^b$' || true), c $(cut -f3 "$f" | grep -c '^c$' || true)," \
        "d $(cut -f3 "$f" | grep -c '^d$' || true)"
done
echo "licences.sh: workspace: $(wc -l < "$out/workspace.tsv") packages, $(grep -c $'\tbuilt\t' "$out/workspace.tsv")" \
    "built, $(awk -F'\t' '$4 == "none"' "$out/workspace.tsv" | wc -l) with no LICENSE file"
