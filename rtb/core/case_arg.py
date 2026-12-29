"""How a case is named: by its file's path (`cases/h1-go.yaml`), a listed case's id (`h1-go`), or a chain's text
(`house@hall/0: go:kitchen, dock`). `CaseArg` parses the name once, where it comes in; an id is its file from then on.

Another process is handed the name, not the case. A world image has the repository at its root, and reads a file of it
by its path there. A case from outside is mounted read-only, with the files it names, under `CONTENT_MOUNT`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from ..exits import Refused
from . import yamlfile
from .cachefile import path_digest
from .compose import chain_id, is_chain
from .pairs import CUSTOM_CASES, file_of
from .world import REPO

if TYPE_CHECKING:
    from .case import Case

CONTENT_MOUNT = "/rtb-content"  # where the world container has cases from outside
IN_IMAGE = ("rtb", "cases", "worlds", "suites", "third_party", "tests/fixtures", "tests/baselines")  # docker/tree.Dockerfile's


def in_image(path: Path) -> bool:
    """Whether a world image has this file or folder of the repository. All else is mounted, like what lies outside."""
    return any(path.is_relative_to(REPO / part) for part in IN_IMAGE) and not path.is_relative_to(CUSTOM_CASES)


def files_of_world(world: dict) -> Iterator[tuple[dict, str]]:
    """Each place where a world's text can name a file beside it: the mapping that has the name, and its key."""
    place = world.get("place") or {}
    yield place, "hdri"
    for props in (place.get("props"), *(choice.get("props") for choice in (place.get("choices") or {}).values())):
        for prop in props or ():
            yield prop, "texture_file"
            yield prop, "asset"


def files_of_case(case: dict) -> Iterator[tuple[dict, str]]:
    for obj in case.get("objects") or ():
        yield obj, "asset"
    for part in (case, *(case.get("tasks") or ())):
        reference = part.get("reference") if isinstance(part, dict) else None  # a task may be a chain's text
        if isinstance(reference, dict) and reference.get("module"):
            yield reference, "module"


def names_in_case(case: dict) -> Iterator[tuple[dict, str, str]]:
    """Each name in a case that may be a file's or a robot folder's: what has it, its key, and the folder's file."""
    robots = [(r, "name") for r in (case.get("robot"), *(case.get("robots") or ()))]
    robots += [(r, "robot") for r in case.get("roster") or ()]
    for part, key, inside in ((case, "world", ""), *((*robot, "traits.yaml") for robot in robots),
                              *((*file, "") for file in files_of_case(case))):
        if isinstance(part, dict) and isinstance(part.get(key), str):
            yield part, key, inside


def _file(named: str | Path, *roots: Path) -> Path:
    """The case file: `named` from the first of `roots` that has it, else, for text, the listed case of that id."""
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
    """A case's name, as `load_case` takes it: a chain's text (`str`), or a file's absolute path (`Path`)."""

    source: str | Path

    @classmethod
    def of(cls, case: CaseArg | str | Path, *, base: Path | None = None) -> CaseArg:
        """A name as a caller gives it. A path is from `base`, by default this process's folder, or from the
        repository's root. A `Path` is always a file's, never a chain or an id."""
        if isinstance(case, CaseArg):
            return case
        return cls(case if is_chain(case) else _file(case, base or Path.cwd(), REPO))

    @classmethod
    def from_root(cls, named: CaseArg | str | Path, *, base: Path | None = None) -> CaseArg:
        """What `inside` or `host_ref` named, read back: a path is from `base` or the repository's root, whatever this
        process's folder."""
        return cls.of(named, base=base or REPO)

    @property
    def chain(self) -> str | None:
        return self.source if isinstance(self.source, str) else None

    @property
    def in_repository(self) -> bool:
        """Whether a world image has all that the name needs."""
        return self.chain is not None or in_image(self.source)

    def digest(self) -> str:
        data = self.source.encode("utf-8") if isinstance(self.source, str) else self.source.read_bytes()
        return hashlib.sha256(data).hexdigest()[:16]

    def content_digest(self, *, robot: str | None = None) -> str:
        """A hash of all that the case is made of (its world, robots and files), wherever they lie."""
        from ..robots import found
        from .case import load_case
        from ..robots import imported_robot_dir
        from .world import _map_file

        case = load_case(self.source)
        world = _map_file(case.world)
        inputs = {"world": path_digest(world)}
        inputs["source"] = (hashlib.sha256(self.source.encode()).hexdigest() if self.chain is not None
                            else path_digest(self.source))
        for spec in case.robots:
            name = robot if robot and spec.role == "solver" and not case.is_multi_robot else spec.name
            package = found().get(name) or imported_robot_dir(name)
            if package is not None:
                inputs[f"robot:{spec.entity}"] = path_digest(package)

        def add(key: str, value: str | None, base: Path = Path()) -> None:
            if value and (p := base / value).exists():
                inputs[key] = path_digest(p)

        for i, (part, field) in enumerate(files_of_case(case.model_dump(mode="json"))):
            add(f"case:{i}:{field}", part.get(field))
        for i, (part, field) in enumerate(files_of_world(yamlfile.load(world))):
            add(f"world:{i}:{field}", part.get(field), world.parent)
        return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()

    def package(self) -> tuple[str, dict[str, Path]]:
        """A case from outside as one folder, the nearest that holds all its files, so that each name in them still
        works: its own file's path there, and every file by its path."""
        case, files = yamlfile.load(self.source), [self.source]

        def take(owner: Path, name: str | None, inside: str = "") -> bool:
            path = owner / str(name or "")
            if not path.joinpath(inside).is_file():  # RTB's own, by name
                return False
            if Path(name).is_absolute():
                raise Refused(f"{owner.name}: {name} is named by its place on this machine; name it from the file that names it, ./like/this")
            files.append(Path(os.path.normpath(path)))
            return True

        base = self.source.parent
        for part, key, inside in names_in_case(case):
            if take(base, part[key], inside) and key == "world":
                world = files[-1]
                for prop, field in files_of_world(yamlfile.load(world)):
                    take(world.parent, prop.get(field))
        root = Path(os.path.commonpath([f.parent for f in files]))
        return self.source.relative_to(root).as_posix(), {f.relative_to(root).as_posix(): f for f in files}

    def docker_mount(self) -> list[str]:
        if self.in_repository:
            return []
        return [arg for rel, file in self.package()[1].items()
                for arg in ("-v", f"{file}:{CONTENT_MOUNT}/{self.digest()}/{rel}:ro")]

    def inside(self) -> str:
        """Its name to a process in a world container."""
        if self.chain is not None:
            return self.chain
        if self.in_repository:
            return self.source.relative_to(REPO).as_posix()
        return f"{CONTENT_MOUNT}/{self.digest()}/{self.package()[0]}"

    def host_ref(self) -> str:
        """Its name to another process of this machine."""
        if self.chain is not None:
            return self.chain
        if self.in_repository:
            return self.source.relative_to(REPO).as_posix()
        return str(self.source)

    def label(self) -> str:
        return chain_id(self.chain) if self.chain is not None else self.source.stem

    def __str__(self) -> str:
        return str(self.source)


def resolve_case(case: Case | CaseArg | str | Path, *, robot: str | None = None) -> Case:
    """The `Case` of any kind of name, or of a `Case`, with `robot` swapped in."""
    from .case import Case
    from .pairs import case_for

    if isinstance(case, str):
        case = case.strip()
    return case_for(case if isinstance(case, Case) else CaseArg.of(case).source, robot)
