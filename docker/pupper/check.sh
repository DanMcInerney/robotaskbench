#!/bin/bash
# The Pupper v3's image, checked: the last step of docker/pupper.Dockerfile, run as pi (git's LFS filter writes in the
# checkout) with Jazzy's, the underlay's and the workspace's setup sourced, which fails the build loudly on any of
# these:
# - each checkout is at its pin's commit (docker/pupper/pins.txt) with no tracked file changed, and each package built
#   from it is installed from it, at the version its pin carries, in its own tree (the underlay or the workspace);
# - no package built from source is also a deb (`ros-jazzy-<name>`), installed or among what the build added;
# - every program the launch table names is there but the absent ones; the loader finds every library those programs,
#   the two trees' libraries and plugins, and every plugin registered with pluginlib need; each Python program's
#   entry point imports;
# - nothing in pi's home belongs to another user;
# - the licence lists are there and not empty.
#
#   check.sh RECORDS
set -euo pipefail
PYTHONDONTWRITEBYTECODE=1 python3 -P - "$1" <<'EOF'
import glob
import json
import os
import re
import subprocess
import sys

from ament_index_python.packages import PackageNotFoundError, get_package_prefix

records = sys.argv[1]
WS = "/home/pi/pupperv3-monorepo/ros2_ws"
UNDERLAY = "/opt/rtb/ros2_control/install"
CHECKOUT = {"monorepo": "/home/pi/pupperv3-monorepo", "common": WS + "/src/common/{}",
            "underlay": "/opt/rtb/ros2_control/src/{}"}
TREE = {"monorepo": WS + "/install/{}", "common": WS + "/install/{}", "underlay": UNDERLAY}


def fail(why: str) -> None:
    sys.exit(f"check.sh: {why}")


def run(*cmd: str) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True)


def git(d: str, *args: str) -> str:
    r = run("git", "-c", "safe.directory=*", "--no-optional-locks", "-C", d, *args)
    if r.returncode != 0:
        fail(f"git {' '.join(args)} in {d}: {r.stderr.strip()}")
    return r.stdout


# the checkouts and the packages built from them
pins = {}
for line in open(f"{records}/pins.txt"):
    if line.strip() and not line.startswith("#"):
        name, _, commit, version, where, *packages = line.split()
        pins[name] = commit, version, where, packages
        d = CHECKOUT[where].format(name)
        if (head := git(d, "rev-parse", "HEAD").strip()) != commit:
            fail(f"{d} is at {head}, not {name}'s pin {commit}")
        # A file Git LFS lists without being stored as a pointer (two debs of the monorepo's) shows as changed, here
        # as on the robot; it is unchanged when its bytes are the commit's blob.
        for entry in git(d, "status", "--porcelain", "--untracked-files=no").splitlines():
            path = entry[3:]
            if git(d, "hash-object", "--no-filters", "--", path) != git(d, "rev-parse", f"HEAD:{path}"):
                fail(f"{d}/{path} differs from {name}'s {commit} ({entry[:2]})")
built = {}
for line in open(f"{records}/sources.tsv"):
    pkg, version, repo, commit, folder = line.rstrip("\n").split("\t")
    pin_commit, pin_version, where, packages = pins[repo]
    if commit != pin_commit or pkg not in packages or pin_version not in ("-", version):
        fail(f"{pkg}: {repo} {commit} {version} in sources.tsv, but pins.txt has {pin_commit} {pin_version}")
    try:
        prefix = get_package_prefix(pkg)
    except PackageNotFoundError:
        fail(f"{pkg} is not installed")
    if prefix != TREE[where].format(pkg):
        fail(f"{pkg} is installed in {prefix}, not {TREE[where].format(pkg)}")
    with open(f"{prefix}/share/{pkg}/package.xml", "rb") as a, open(f"{folder}/package.xml", "rb") as b:
        if a.read() != b.read():
            fail(f"{pkg}'s installed package.xml is not its checkout's ({folder})")
    built[pkg] = version
if missing := sorted({p for *_, packages in pins.values() for p in packages} - set(built)):
    fail(f"pins.txt builds {missing}, which sources.tsv lacks")

# no deb of a package built from source, in the image or among what the build added
q = run("dpkg-query", "-W", "-f=${db:Status-Abbrev}${Package}\n")
installed = {ln[3:].strip() for ln in q.stdout.splitlines() if ln.startswith("ii")}
added = set(open(f"{records}/added.txt").read().split())
for pkg in built:
    deb = "ros-jazzy-" + pkg.replace("_", "-")
    if deb in installed or deb in added:
        fail(f"{pkg} is built from source and is also the deb {deb} ({'installed' if deb in installed else 'added'})")


# the table's programs, the trees' libraries and plugins, and every registered plugin: the loader finds all they need
def elf(f: str) -> bool:
    with open(f, "rb") as h:
        return h.read(4) == b"\x7fELF"


elves, scripts = set(), set()
for p in json.load(open(f"{records}/launch/launch.json"))["processes"]:
    exe = p["cmd"][0]
    if exe.startswith("ABSENT:"):
        continue
    if not os.access(exe, os.X_OK):
        fail(f"{p['name']}'s {exe} is not an executable")
    if elf(os.path.realpath(exe)):
        elves.add(os.path.realpath(exe))
        continue
    with open(exe) as h:
        first = h.readline()
    if not first.startswith("#!"):
        fail(f"{exe} is neither ELF nor a script")
    elves.add(os.path.realpath(first[2:].split()[0]))
    scripts.add(exe)
for tree in (UNDERLAY, WS + "/install"):
    for d, _, files in os.walk(tree):  # a symlinked file (--symlink-install) by what it names
        for f in (os.path.realpath(os.path.join(d, n)) for n in files):
            if os.path.isfile(f) and elf(f):
                elves.add(f)
for root in os.environ["AMENT_PREFIX_PATH"].split(":"):
    for res in sorted(glob.glob(f"{root}/share/ament_index/resource_index/*__pluginlib__plugin/*")):
        xml = os.path.join(root, open(res).read().strip())
        for lib in re.findall(r'<library\s+path="([^"]+)"', open(xml).read()):
            found = [c for c in (f"{root}/lib/lib{lib}.so", f"{root}/lib/{lib}.so", f"{root}/lib/{lib}")
                     if os.path.isfile(c)]
            if not found:
                fail(f"{xml} names {lib}, which is not in {root}/lib")
            elves.add(os.path.realpath(found[0]))
for f in sorted(elves):
    r = run("ldd", f)
    if r.returncode != 0 and "not a dynamic executable" not in r.stdout + r.stderr:
        fail(f"ldd {f}: {(r.stdout + r.stderr).strip()}")
    if "not found" in r.stdout:
        fail(f"{f} needs a library the loader cannot find:\n" +
             "\n".join(ln for ln in r.stdout.splitlines() if "not found" in ln))
LOAD = """import importlib.metadata as md, sys
dist, group, name = sys.argv[1].partition("==")[0], sys.argv[2], sys.argv[3]
(ep,) = [e for e in md.distribution(dist).entry_points if e.group == group and e.name == name]
ep.load()"""
for exe in sorted(scripts):  # each Python program's console-script entry point, loaded and not run
    spec = re.search(r"load_entry_point\('([^']*)',\s*'([^']*)',\s*'([^']*)'\)", open(exe).read())
    if not spec:
        fail(f"{exe} is not a console-script wrapper")
    r = run("python3", "-P", "-c", LOAD, *spec.groups())
    if r.returncode != 0:
        fail(f"{exe}'s entry point does not import:\n{r.stderr[-3000:]}")

# pi's home is pi's
r = run("find", "/home/pi", "!", "-user", "pi", "-print", "-quit")
if r.stdout.strip():
    fail(f"{r.stdout.strip()} in pi's home belongs to another user")

for f in ("apt.tsv", "apt-added.tsv", "workspace.tsv", "foxglove-crates.tsv"):
    if not os.path.getsize(f"{records}/licences/{f}"):
        fail(f"the licence list {f} is empty")
print(f"check.sh: {len(pins)} checkouts at their pins, {len(built)} packages built from them, no deb of one;"
      f" {len(elves)} files the loader resolves, {len(scripts)} Python programs import")
EOF
