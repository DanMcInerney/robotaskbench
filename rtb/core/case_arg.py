"""How a case is named and passed on: the one owner of what a case argument is.

A case is named by its file's path (`cases/h1-go.yaml`), by a listed case's id (`h1-go`, of cases/shipped.yaml or
cases/versus.yaml, which is its file: rtb/core/pairs.py) or by a chain's text (`house@hall/0: go:kitchen, dock`,
rtb/core/compose.py). A file that is there and a chain's text are never read as an id. The name is parsed once, where
it comes in (the command line, a bench file's `case:`, a function another program calls), into a `CaseArg`, which is then
what is passed on: an id is its file from there on, nothing after that asks again which it was, and nothing makes a
`Path` of a chain's text.

Everything that hands a case to another process hands on its name, not the case: the world container's `python -m rtb.trial`
(rtb/trial/trial.py), a world lane's call (rtb/hosts/realtime/lane.py). A world
image holds this repository at its root, so an in-repo file is named there by its path from the repository's root, a
chain by its text unchanged, and a file outside the repository is mounted read-only under `CONTENT_MOUNT`
(`/rtb-content/<digest>/<filename>`) and named there by that mounted path (`CaseArg.inside`, `CaseArg.docker_mount`).
The code in the image reads the name back (`CaseArg.from_root`) and expands a chain there, from the same world files.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from .compose import chain_id, is_chain
from .pairs import file_of
from .world import REPO

CONTENT_MOUNT = "/rtb-content"  # read-only mount root for external cases/packages inside world containers
# Directories under REPO that are excluded from Docker images (.dockerignore) or populated dynamically after image build:
# cases inside these directories must always be bind-mounted/staged into `/rtb-content/` rather than assumed baked in.
_UNBAKED_IN_REPO: tuple[tuple[str, ...], ...] = (
    ("runs",),
    ("batches",),
    ("research",),
    ("spikes",),
    ("assets",),
    ("cases", "custom"),
)


def path_digest(path: Path) -> str:
    """SHA-256 of a file or of a directory's relative filenames and file contents."""
    if not path.is_dir():
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()
    h = hashlib.sha256(b"directory\0")
    for root, dirs, files in path.walk():
        dirs[:] = sorted(set(dirs) - {".git", "__pycache__", ".pytest_cache", ".ruff_cache"})
        for name in sorted(files):
            child = root / name
            if child.is_file():
                h.update(child.relative_to(path).as_posix().encode("utf-8") + b"\0")
                h.update(bytes.fromhex(path_digest(child)))
    return h.hexdigest()


def _file(named: str | Path, *roots: Path) -> Path:
    """The case file `named`: its path from the first of `roots` that has one (an absolute path is itself), or else,
    for text alone, the file of the listed case of that id."""
    for root in roots:
        if (path := root / named).is_file():
            return path.resolve()
    if isinstance(named, str) and (path := file_of(named)) is not None:
        return path.resolve()
    raise FileNotFoundError(f"no case file {(roots[0] / named).resolve()}" + (
        " (a chain's text is given as text, never as a path)" if "@" in str(named) else
        ", and no case has that id: `rtb tasks` lists them" if re.fullmatch(r"[\w-]+", str(named)) else
        '; a chain says where it starts: WORLD@SPOT[/DEGREES]: BLOCK[:NAME], ..., as "house@hall/0: go:kitchen, dock"'
        if re.match(r"[\w-]+\s*:\s*\w", str(named)) else ""))


@dataclass(frozen=True)
class CaseArg:
    """A case's name: `source` is a chain's text (a `str`) or a file's absolute path (a `Path`), which is what
    `load_case` takes. Made by `of` or `from_root`, never directly."""

    source: str | Path

    @classmethod
    def of(cls, case: CaseArg | str | Path, *, base: Path | None = None) -> CaseArg:
        """The name a caller gives, parsed: a chain's text as it is, a file's path made absolute from `base` (when
        given), this process's directory, or the repository's root (an installed package's tree, rtb/core/root.py:
        `cases/h1-go.yaml` from any folder), or, where none is, the file of the listed case of that id (`h1-go`). A
        name already parsed is itself. A `Path` is always a file's, so a chain's text or an id wrapped in one is
        refused here as the file it is not, instead of being served as some other case later."""
        if isinstance(case, CaseArg):
            return case
        roots = (*([base] if base is not None else ()), Path.cwd(), REPO)
        return cls(case if is_chain(case) else _file(case, *roots))

    @classmethod
    def from_root(cls, named: CaseArg | str | Path, *, base: Path | None = None) -> CaseArg:
        """What `inside` or `host_ref` named, read back at the repository's root (or `base`, e.g. a bench file's own
        folder): a chain's text as it is, a file's path under `base` or the repository's root (an absolute path is
        itself), or a listed case's id."""
        if isinstance(named, CaseArg):
            return named
        roots = (*([base] if base is not None else ()), REPO)
        return cls(named if is_chain(named) else _file(named, *roots))

    @property
    def chain(self) -> str | None:
        """The chain's text, or None for a file."""
        return self.source if isinstance(self.source, str) else None

    @property
    def in_repository(self) -> bool:
        """Whether a world image holds what the name needs: a chain, or a baked-in file of the repository."""
        if self.chain is not None:
            return True
        if not self.source.is_relative_to(REPO):
            return False
        rel = self.source.relative_to(REPO).parts
        return not any(rel[:len(prefix)] == prefix for prefix in _UNBAKED_IN_REPO)

    def digest(self) -> str:
        """Short content hash (16 hex chars) of the file bytes or chain text."""
        data = self.source.encode("utf-8") if isinstance(self.source, str) else self.source.read_bytes()
        return hashlib.sha256(data).hexdigest()[:16]

    def content_digest(self, *, robot: str | None = None) -> str:
        return self.identity(robot=robot)[1]

    def identity(self, *, robot: str | None = None) -> tuple[str, str]:
        """The case ID and input fingerprint from the same resolution, independent of staging paths."""
        from ..robots import found
        from . import yamlfile
        from .case import load_case
        from .categories import _imported_robot_dir
        from .world import _map_file

        case = load_case(self.source)
        world = _map_file(case.world)
        inputs = {"world": path_digest(world)}
        inputs["source"] = (hashlib.sha256(self.source.encode()).hexdigest() if self.chain is not None
                            else path_digest(self.source))
        for spec in case.robots:
            name = robot if robot and spec.role == "solver" and not case.is_multi_robot else spec.name
            package = found().get(name) or _imported_robot_dir(name)
            if package is not None:
                inputs[f"robot:{spec.entity}"] = path_digest(package)

        def add(key: str, value: str | None, base: Path = Path()) -> None:
            if value and (p := base / value).exists():
                inputs[key] = path_digest(p)

        for i, obj in enumerate(case.objects):
            add(f"object:{i}:mesh", obj.mesh_package)
            add(f"object:{i}:asset", obj.asset)
        for i, leg in enumerate(case.legs()):
            add(f"reference:{i}", leg.reference.get("module"))
        add("arena", (case.arena or {}).get("module"))
        place = yamlfile.load(world).get("place") or {}
        add("hdri", place.get("hdri"), world.parent)
        for i, prop in enumerate(place.get("props") or []):
            for field in ("texture_file", "mesh_package", "asset"):
                add(f"prop:{i}:{field}", prop.get(field), world.parent)
        return case.id, hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()

    def relative_deps(self) -> list[tuple[Path, str]]:
        """Relative sibling files/directories referenced inside an external case YAML (`world`, `robot`, `objects`, `reference`)."""
        if self.chain is not None or not self.source.is_file():
            return []
        import yaml

        try:
            raw = yaml.safe_load(self.source.read_text(encoding="utf-8"))
        except Exception:
            return []
        if not isinstance(raw, dict):
            return []
        base = self.source.parent
        candidates: list[str] = []
        w = raw.get("world")
        if isinstance(w, str) and (base / w).is_file():
            candidates.append(w)
            # Also collect relative textures / meshes referenced inside a sibling world YAML
            if w.startswith((".", "/")) or "/" in w or w.endswith((".yaml", ".yml")):
                wpath = Path(w)
                wfull = wpath if wpath.is_absolute() else (base / wpath)
                if wfull.is_file():
                    try:
                        wraw = yaml.safe_load(wfull.read_text(encoding="utf-8"))
                    except Exception:
                        wraw = None
                    if isinstance(wraw, dict) and isinstance(wraw.get("place"), dict):
                        place_raw = wraw["place"]
                        hdri_v = place_raw.get("hdri")
                        if isinstance(hdri_v, str) and not Path(hdri_v).is_absolute():
                            rel_h = (wfull.parent / hdri_v).resolve()
                            if rel_h.exists() and rel_h.is_relative_to(base.resolve()):
                                candidates.append(rel_h.relative_to(base.resolve()).as_posix())
                        for prop in (place_raw.get("props") or []):
                            if not isinstance(prop, dict):
                                continue
                            for pkey in ("texture_file", "mesh_package", "asset"):
                                pv = prop.get(pkey)
                                if isinstance(pv, str) and not Path(pv).is_absolute():
                                    rel_from_case = (wfull.parent / pv).resolve()
                                    if rel_from_case.exists() and rel_from_case.is_relative_to(base.resolve()):
                                        candidates.append(rel_from_case.relative_to(base.resolve()).as_posix())
        for rkey in ("robot", "robots", "roster"):
            rv = raw.get(rkey)
            entries = [rv] if isinstance(rv, dict) else (rv if isinstance(rv, list) else [])
            for e in entries:
                name = e.get("robot" if rkey == "roster" else "name") if isinstance(e, dict) else None
                if isinstance(name, str) and (base / name / "traits.yaml").is_file():
                    candidates.append(name)
        for o in (raw.get("objects") or []):
            if isinstance(o, dict):
                for okey in ("mesh_package", "asset"):
                    if isinstance(o.get(okey), str):
                        candidates.append(o[okey])
        for task in (raw, *(raw.get("tasks") or [])):
            ref = task.get("reference") if isinstance(task, dict) else None
            if isinstance(ref, dict) and ref.get("kind") == "python" and isinstance(ref.get("module"), str):
                if (base / ref["module"]).is_file():
                    candidates.append(ref["module"])
        arena = raw.get("arena")
        if isinstance(arena, dict) and isinstance(arena.get("module"), str) and (base / arena["module"]).is_file():
            candidates.append(arena["module"])

        out: list[tuple[Path, str]] = []
        seen: set[Path] = set()
        for rel in candidates:
            if not rel or Path(rel).is_absolute():
                continue
            cand = (base / rel).resolve()
            if not cand.exists() or cand in seen or not cand.is_relative_to(base.resolve()):
                continue
            seen.add(cand)
            out.append((cand, cand.relative_to(base.resolve()).as_posix()))
        return out

    def mount(self) -> tuple[Path, str] | None:
        """Read-only `(host_path, container_path)` bind mount needed for a world container, or None if in-repo/chain."""
        if self.in_repository:
            return None
        return self.source, f"{CONTENT_MOUNT}/{self.digest()}/{self.source.name}"

    def docker_mount(self) -> list[str]:
        """`docker run` bind-mount arguments (`-v host:target:ro`) for an external case and its local sibling deps."""
        pair = self.mount()
        if pair is None:
            return []
        args = ["-v", f"{pair[0]}:{pair[1]}:ro"]
        root_in = f"{CONTENT_MOUNT}/{self.digest()}"
        for host_dep, rel_posix in self.relative_deps():
            args.extend(["-v", f"{host_dep}:{root_in}/{rel_posix}:ro"])
        return args

    def stage_into(self, content_root: Path) -> str:
        """Copy an external/unbaked case file and its relative sibling deps under `content_root/<digest>/`."""
        if self.in_repository:
            return self.inside()
        import shutil

        bundle_dir = content_root / self.digest()
        bundle_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.source, bundle_dir / self.source.name)
        for host_dep, rel_posix in self.relative_deps():
            dst = bundle_dir / rel_posix
            dst.parent.mkdir(parents=True, exist_ok=True)
            if host_dep.is_dir():
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(host_dep, dst)
            else:
                shutil.copy2(host_dep, dst)
        return self.inside()

    def inside(self) -> str:
        """The case as it is named to a process inside a world container: a chain's text as it is, an in-repo file's
        path from the repository's root, or an external file's read-only mounted path under `CONTENT_MOUNT`."""
        if self.chain is not None:
            return self.chain
        if self.in_repository:
            return self.source.relative_to(REPO).as_posix()
        return self.mount()[1]

    def host_ref(self) -> str:
        """The case as named between host processes: a chain's text, an in-repo relative path, or an external file's
        resolved absolute path."""
        if self.chain is not None:
            return self.chain
        if self.in_repository:
            return self.source.relative_to(REPO).as_posix()
        return str(self.source)

    def label(self) -> str:
        """A short name for the case that a folder can have: a file's name without its ending, a chain's id."""
        return chain_id(self.chain) if self.chain is not None else self.source.stem

    def __str__(self) -> str:
        """As a command line of this machine takes it (rtb/trial/world.py): the chain's text, the file's whole path."""
        return str(self.source)


def resolve_case(case_or_ref: object, *, robot: str | None = None, base: Path | None = None):
    """Load a `Case` from a `Case`, `CaseArg`, YAML path, listed task ID, or chain string, applying optional `robot`."""
    from .case import Case, load_case
    from .pairs import case_for

    if isinstance(case_or_ref, Case):
        c = case_or_ref
    else:
        arg = CaseArg.of(case_or_ref if isinstance(case_or_ref, (CaseArg, Path)) else str(case_or_ref).strip(), base=base)
        c = load_case(arg.source)
    if robot and (c.is_multi_robot or c.robot.name != robot):
        if not c.is_multi_robot:
            return case_for(c, robot)
        return c.with_robot(robot)
    return c
