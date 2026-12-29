"""Case files and world maps, each loaded once a process (a map takes about 25 ms), and a task of a person's own."""

import shutil
from functools import cache
from pathlib import Path

import yaml

from rtb.core import yamlfile
from rtb.core.case import Case, load_case
from rtb.core.case_arg import CONTENT_MOUNT, CaseArg
from rtb.core.world import WorldMap

_load_world = WorldMap.load  # kept: a test may patch WorldMap.load to serve these cached maps
ROOT = Path(__file__).resolve().parents[1]


@cache
def world(name: str) -> WorldMap:
    """By the name or path that a case file gives. No test changes a map: `for_seed` copies."""
    return _load_world(name)


@cache
def case(path: Path | str) -> Case:
    """Tests change a case only by `model_copy`."""
    named = yamlfile.load(path)["world"]
    return load_case(path, world(named))


def case_files() -> list[Path]:
    """cases/*.yaml but the manifests."""
    return sorted(p for p in (ROOT / "cases").glob("*.yaml") if "id" in (yamlfile.load(p) or {}))


def desk_task(folder: Path, robot: str = "so101") -> Path:
    """A tabletop task of a person's own in `folder`: the case, the world and the bench file beside it."""
    folder.mkdir(parents=True, exist_ok=True)
    world = yaml.safe_load((ROOT / "suites/standard/worlds/dining_desk.yaml").read_text(encoding="utf-8"))
    case = yaml.safe_load((ROOT / "suites/dexterity/cases/dex-01-block-place-so101.yaml").read_text(encoding="utf-8"))
    case |= {"id": "desk", "world": "./world.yaml", "robot": {**case["robot"], "name": robot}}
    bench = {"name": "desk", "robots": [robot], "trials": [{"case": "./case.yaml", "seeds": [0]}]}
    for name, made in (("world", world), ("case", case), ("bench", bench)):
        (folder / f"{name}.yaml").write_text(yaml.safe_dump(made, sort_keys=False), encoding="utf-8")
    return folder / "case.yaml"


def mounted(arg: CaseArg, content: Path) -> None:
    """The case's files where a world container has them (`CaseArg.docker_mount`), under `content` for `/rtb-content`."""
    for host, inside in (mount.rsplit(":", 2)[:2] for mount in arg.docker_mount()[1::2]):
        to = content / Path(inside).relative_to(CONTENT_MOUNT)
        to.parent.mkdir(parents=True, exist_ok=True)
        (shutil.copytree if Path(host).is_dir() else shutil.copy2)(host, to)


def flat_task(folder: Path, **changes) -> Path:
    """A task of a person's own on the fake engine in `folder`, from the hall to the kitchen: the case, its fields as
    `changes` has them, and its world beside it."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "flat.yaml").write_bytes((ROOT / "tests/fixtures/flat.yaml").read_bytes())
    case = {"id": "my-go", "engine": "fake", "world": "./flat.yaml", "robot": {"name": "point", "spawn": "hall"},
            "say": "Go to the kitchen.", "category": ["go"], "limit_s": 20, "seeds": {"dev": [0]},
            "success": {"inside": {"entity": "robot", "region": "kitchen"}}, **changes}
    (folder / "case.yaml").write_text(yaml.safe_dump(case, sort_keys=False), encoding="utf-8")
    return folder / "case.yaml"
