"""Realistic people and a pet for the robot cameras: Microsoft Rocketbox avatars and animations (MIT licence).

    python -m rtb.blender.people [--force]

- `fetch()` copies the chosen files of the Rocketbox repository, at a pinned commit, into
  `cache_dir("assets", "people", "rocketbox")`, checking each file's git blob hash; files already there are skipped.
- `build_library()` runs one background Blender (bl_people_bake.py) that poses each avatar along its walk cycle and
  bakes every pose into a static mesh. The poses and their (downscaled) textures go into one file,
  `cache_dir("assets", "people")/people-<hash>.blend`, rebuilt only when the characters or the bake script change.
  A new one deletes the older libraries that no bake has touched for OLD_S, never a half-made file or a library's
  information (`_drop_old`): the machine's other checkouts share the folder.
- The cameras draw the poses from the people's visual model, exported from that file (visual.py): each frame shows one
  static pose per mover, chosen from the distance it has walked (rtb/mujoco/visual.py's `Walker`), so no mesh deforms.

Library conventions: feet on z = 0, the character centred on x = y = 0 and facing -y; `stride_m` is the distance one
walk cycle covers at the speed the clip was captured.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path

from ..core import cachefile
from . import HERE, cache_dir, run_script

REPO = "microsoft/Microsoft-Rocketbox"
COMMIT = "0943055db6ec570bcef9f2c8b41c9e5467c808f9"  # master, 2022-10-02; the repository is archived
SOURCE = {"name": "Microsoft Rocketbox", "url": f"https://github.com/{REPO}", "commit": COMMIT, "license": "MIT",
          "copyright": "Copyright (c) 2020 Microsoft",
          "authors": "Microsoft (Rocketbox Studios avatars; Mar Gonzalez-Franco et al., Frontiers in VR 2020)"}
UA = {"User-Agent": "rtb-people (RoboTaskBench; github.com/DanMcInerney/robotaskbench)"}
ANIM = "Animations/all_animations_max_motextr_xy"  # in-place clips: the hips stay over the origin
IDLE_ANIM = "Animations/all_animations_max_motextr_static"

# name: avatar folder (under Assets/), texture prefix, clips, target height (m). Walk and idle clips are per sex.
CHARACTERS = {
    "man_jacket": {"kind": "person", "dir": "Avatars/Adults/Male_Adult_04", "tex": "m006", "sex": "m", "height": 1.80},
    "man_track": {"kind": "person", "dir": "Avatars/Adults/Male_Adult_10", "tex": "m024", "sex": "m", "height": 1.74},
    "woman_shirt": {"kind": "person", "dir": "Avatars/Adults/Female_Adult_01", "tex": "f001", "sex": "f",
                    "height": 1.68},
    "woman_cardigan": {"kind": "person", "dir": "Avatars/Adults/Female_Adult_09", "tex": "f009", "sex": "f",
                       "height": 1.64},
    "beagle": {"kind": "pet", "dir": "Animals/Dog_Beagle_01", "tex": "beagle", "height": 0.36},
}
CLIPS = {"m": {"walk": "m_walk_neutral_01", "idle": "m_idle_neutral_01"},
         "f": {"walk": "f_walk_neutral_01", "idle": "f_idle_neutral_01"}}
PERSON_MAPS = ("body_color", "body_normal", "head_color", "head_normal", "opacity_color")  # specular maps are unused
PET_MAPS = ("color", "bump")
WALK_POSES = 12  # static poses per walk cycle
TEXTURE_PX = 1024  # textures are downscaled to this in the library (the originals are 2048)
OLD_S = 7 * 24 * 3600  # another library is deleted once it is this old, as a world's visual model is (visual.py)


def people_dir(*parts: str) -> Path:
    return cache_dir("assets", "people", *parts)


def source_dir() -> Path:
    return people_dir("rocketbox")


def wanted_files() -> list[str]:
    """Paths under Assets/ of every file the characters need."""
    out = set()
    for c in CHARACTERS.values():
        name = Path(c["dir"]).name
        out.add(f"{c['dir']}/Export/{name}.fbx")
        maps = PERSON_MAPS if c["kind"] == "person" else PET_MAPS
        out.update(f"{c['dir']}/Textures/{c['tex']}_{m}.tga" for m in maps)
        if c["kind"] == "person":
            out.add(f"{ANIM}/{CLIPS[c['sex']]['walk']}.max.fbx")
            out.add(f"{IDLE_ANIM}/{CLIPS[c['sex']]['idle']}.max.fbx")
    return sorted(out)


def _blob_sha(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _get(url: str, tries: int = 4) -> bytes:
    for n in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=180) as r:
                return r.read()
        except Exception:
            if n == tries - 1:
                raise
            time.sleep(2 ** n)
    raise AssertionError("unreachable")


def _complete(d: Path, files: list[str]) -> bool:
    mf = d / "manifest.json"
    if not mf.exists():
        return False
    m = json.loads(mf.read_text(encoding="utf-8"))
    return m.get("commit") == COMMIT and all(
        f in m["files"] and (d / f).exists() and (d / f).stat().st_size == m["files"][f]["size"] for f in files)


def fetch(force: bool = False, log=print) -> Path:
    """Download the files `wanted_files()` names (about 290 MB) unless they are already in the cache."""
    d, files = source_dir(), wanted_files()
    if not force and _complete(d, files):
        return d
    tree = json.loads(_get(f"https://api.github.com/repos/{REPO}/git/trees/{COMMIT}?recursive=1"))
    blobs = {e["path"].removeprefix("Assets/"): e for e in tree["tree"] if e["type"] == "blob"}
    missing = [f for f in files if f not in blobs]
    if missing:
        raise LookupError(f"not in {REPO}@{COMMIT[:8]}: {missing}")
    (d / "manifest.json").unlink(missing_ok=True)  # an interrupted fetch leaves no manifest
    t0, got = time.perf_counter(), 0
    for f in files:
        e, p = blobs[f], d / f
        if not force and p.exists() and p.stat().st_size == e["size"]:
            continue
        data = _get(f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/Assets/{urllib.request.quote(f)}")
        if _blob_sha(data) != e["sha"]:
            raise OSError(f"{f}: git blob hash {_blob_sha(data)} is not {e['sha']}")
        p.parent.mkdir(parents=True, exist_ok=True)
        cachefile.write(p, data)
        got += len(data)
        log(f"  fetched {f} {len(data) / 1e6:.1f} MB")
    manifest = {**SOURCE, "files": {f: {"size": blobs[f]["size"], "git_sha": blobs[f]["sha"],
                                        "url": f"https://github.com/{REPO}/blob/{COMMIT}/Assets/{f}"} for f in files}}
    (d / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    log(f"people fetch: {got / 1e6:.0f} MB in {time.perf_counter() - t0:.0f} s")
    return d


def bake_payload() -> dict:
    src = source_dir()
    chars = {}
    for name, c in CHARACTERS.items():
        stem = Path(c["dir"]).name
        maps = PERSON_MAPS if c["kind"] == "person" else PET_MAPS
        e = {"kind": c["kind"], "height": c["height"], "fbx": str(src / c["dir"] / "Export" / f"{stem}.fbx"),
             "textures": {m: str(src / c["dir"] / "Textures" / f"{c['tex']}_{m}.tga") for m in maps}}
        if c["kind"] == "person":
            e["walk"] = str(src / ANIM / f"{CLIPS[c['sex']]['walk']}.max.fbx")
            e["idle"] = str(src / IDLE_ANIM / f"{CLIPS[c['sex']]['idle']}.max.fbx")
        chars[name] = e
    return {"characters": chars, "walk_poses": WALK_POSES, "texture_px": TEXTURE_PX}


def library_path() -> Path:
    """Where the baked library lives; the name carries a hash of the characters and the bake script."""
    h = hashlib.sha256(json.dumps([CHARACTERS, CLIPS, WALK_POSES, TEXTURE_PX, COMMIT], sort_keys=True).encode()
                       + (HERE / "bl_people_bake.py").read_bytes()).hexdigest()[:10]
    return people_dir() / f"people-{h}.blend"


def build_library(force: bool = False, log=print) -> Path:
    """The baked library (downloading and baking first when needed). Its info is in the .json beside it."""
    out = library_path()
    if out.exists() and not force:
        return out
    fetch(log=log)
    payload = bake_payload()
    tmp = out.with_suffix(f".{os.getpid()}.tmp.blend")  # two renderers may bake at once
    payload["out"] = str(tmp)
    payload["tex_dir"] = str(people_dir("textures"))
    t0 = time.perf_counter()
    info = run_script("bl_people_bake.py", payload, log=people_dir("logs") / "bake.log", timeout=1800)
    info.update({"bake_s": round(time.perf_counter() - t0, 1), "source": SOURCE})
    cachefile.write(out.with_suffix(".json"), json.dumps(info, indent=1).encode("utf-8"))
    cachefile.publish(tmp, out)  # last: the .blend is what says the library is built
    _drop_old(out)
    log(f"people library: {out} ({info['bake_s']:.0f} s)")
    return out


def _drop_old(kept: Path) -> None:
    """Delete the other libraries' .blend files, from older characters or bake scripts, once they are OLD_S old. The
    machine's other checkouts share this folder, and one may be baking its own there (a `.tmp.blend`, never deleted) or
    be on its way to its export. Their information (.json, a few KB) stays: an exported visual model is read with it
    (`library_info`) for as long as its checkout draws people, whether its .blend is there or not."""
    for old in people_dir().glob("people-*.blend"):
        if old != kept and not old.name.endswith(".tmp.blend") and time.time() - old.stat().st_mtime > OLD_S:
            old.unlink(missing_ok=True)


def library_info(path: Path | None = None) -> dict:
    return json.loads((path or library_path()).with_suffix(".json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    import sys

    print(build_library(force="--force" in sys.argv))
