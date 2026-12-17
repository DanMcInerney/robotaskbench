"""The case files, loaded once per process: every `load_case` builds its world's map, about 25 ms each, and the static
tests read all of the cases several times over. Worlds are shared too: nine maps serve all the cases."""

from functools import cache
from pathlib import Path

import yaml

from rtb.core import yamlfile
from rtb.core.case import Case, load_case
from rtb.core.world import WorldMap

_load_world = WorldMap.load  # kept: a test may patch WorldMap.load to serve these cached maps
ROOT = Path(__file__).resolve().parents[1]


@cache
def world(name: str) -> WorldMap:
    """A world map, loaded once (by the name or path a case file gives). Nothing here changes a map: `for_seed` copies."""
    return _load_world(name)


@cache
def case(path: Path | str) -> Case:
    """A case file's `Case`, loaded and validated once. A Case is never mutated: tests copy it with `model_copy`."""
    named = yamlfile.load(path)["world"]
    return load_case(path, world(named))


def case_files() -> list[Path]:
    """Every case file: cases/*.yaml (the files beside them that are world maps are not cases)."""
    return sorted(p for p in (ROOT / "cases").glob("*.yaml") if "id" in (yamlfile.load(p) or {}))


def camera_off(case_file: Path | str, folder: Path) -> Path:
    """The case of `case_file` with its robot's camera switched off (`camera: false`), written as a file of the same
    name in `folder`, which is made. Since 27 November 2026 every kit has a camera, so a test's robot without one is a
    robot in such a case; a swapped-in robot keeps the option (`Case.with_robot`). A sealed world reads its case from
    its image, which holds the repository's files alone (rtb/core/case_arg.py): a test that seals a camera-free robot
    takes the committed tests/fixtures/c01.yaml instead."""
    data = yamlfile.load(case_file)
    if not isinstance(data.get("robot"), dict):
        raise ValueError(f"{case_file} has no `robot:` mapping to switch the camera off in")
    data["robot"]["options"] = {**data["robot"].get("options", {}), "camera": False}
    path = Path(folder) / Path(case_file).name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path
