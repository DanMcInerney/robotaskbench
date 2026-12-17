"""1:1 Python builder API for RoboTaskBench (`rtb.Bench`, `rtb.Mission`, `rtb.Task`, `rtb.Scene`, `rtb.Arena`, `rtb.Robot`).

Every builder serializes cleanly to/from YAML (`.to_dict()`, `.to_yaml()`, `.save(path)`), exports to portable `.rtb`
bundles (`.export("my.rtb")`), freezes to `bench.lock`, and integrates directly with `rtb.check()` and `rtb.run()`.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from .core.mission import MissionGraph


class Mission(MissionGraph):
    """Composable Mission Graph builder (`then`, `all`, `any`, `when`, `fallback`, `on`, `stage`, invariants)."""

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False)


class Task:
    """1:1 Python builder for an RTB `Case` / task YAML."""

    def __init__(
        self,
        id: str,
        *,
        world: str,
        robot: dict[str, Any] | str = "lekiwi",
        spawn: str | None = None,
        yaw: float = 0.0,
        say: str = "",
        category: list[str] | str = "go",
        success: dict[str, Any] | None = None,
        mission: MissionGraph | dict[str, Any] | None = None,
        engine: str = "mujoco",
        limit_s: float = 180.0,
        seeds: dict[str, list[int]] | None = None,
        objects: list[dict[str, Any]] | None = None,
        movers: list[dict[str, Any]] | None = None,
        reference: dict[str, Any] | None = None,
        perturbations: dict[str, Any] | None = None,
        metrics: list[str] | None = None,
    ):
        if isinstance(robot, str):
            robot_spec: dict[str, Any] = {"name": robot, "spawn": spawn or "hall", "yaw": yaw}
        else:
            robot_spec = copy.deepcopy(robot)
            if spawn is not None:
                robot_spec["spawn"] = spawn
        self._data: dict[str, Any] = {
            "id": id,
            "engine": engine,
            "world": world,
            "robot": robot_spec,
            "say": say,
            "category": [category] if isinstance(category, str) else list(category),
            "limit_s": float(limit_s),
            "seeds": copy.deepcopy(seeds or {"dev": [0, 1], "test": [2, 3]}),
        }
        if mission is not None:
            self._data["mission"] = mission.to_dict() if isinstance(mission, MissionGraph) else copy.deepcopy(mission)
        elif success is not None:
            self._data["success"] = copy.deepcopy(success)
        if objects:
            self._data["objects"] = copy.deepcopy(objects)
        if movers:
            self._data["movers"] = copy.deepcopy(movers)
        if reference:
            self._data["reference"] = copy.deepcopy(reference)
        if perturbations:
            self._data["perturbations"] = copy.deepcopy(perturbations)
        if metrics:
            self._data["metrics"] = list(metrics)

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self._data)

    def to_yaml(self) -> str:
        return yaml.safe_dump(self._data, sort_keys=False)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_yaml(), encoding="utf-8")
        return p

    def load(self):
        from .core.case import Case

        return Case.model_validate(self._data)


class Scene:
    """1:1 Python builder for a custom RTB world/place YAML."""

    def __init__(
        self,
        name: str,
        *,
        spots: dict[str, list[float]] | None = None,
        regions: dict[str, dict[str, Any]] | None = None,
        edges: list[list[str] | tuple[str, str]] | None = None,
        vocabulary: dict[str, Any] | None = None,
        stations: dict[str, Any] | None = None,
    ):
        self._data: dict[str, Any] = {
            "name": name,
            "spots": copy.deepcopy(spots or {}),
            "regions": copy.deepcopy(regions or {}),
            "edges": [list(e) for e in (edges or [])],
        }
        if vocabulary:
            self._data["vocabulary"] = copy.deepcopy(vocabulary)
        if stations:
            self._data["stations"] = copy.deepcopy(stations)

    def add_spot(self, name: str, xyz: list[float] | tuple[float, ...]) -> "Scene":
        self._data["spots"][name] = [float(v) for v in xyz]
        return self

    def add_region(self, name: str, lo: list[float], hi: list[float]) -> "Scene":
        self._data["regions"][name] = {"min": [float(v) for v in lo], "max": [float(v) for v in hi]}
        return self

    def add_edge(self, a: str, b: str) -> "Scene":
        self._data["edges"].append([a, b])
        return self

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self._data)

    def to_yaml(self) -> str:
        return yaml.safe_dump(self._data, sort_keys=False)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_yaml(), encoding="utf-8")
        return p


class Arena:
    """1:1 Python builder for a multi-robot arena package manifest (`arena.yaml`)."""

    def __init__(
        self,
        id: str,
        *,
        world: str,
        template: str | None = None,
        roster: list[dict[str, Any]] | None = None,
        rules: dict[str, Any] | None = None,
        limit_s: float = 240.0,
    ):
        self._data: dict[str, Any] = {
            "kind": "arena",
            "id": id,
            "world": world,
            "limit_s": float(limit_s),
            "roster": copy.deepcopy(roster or []),
            "rules": copy.deepcopy(rules or {}),
        }
        if template:
            self._data["template"] = template

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self._data)

    def to_yaml(self) -> str:
        return yaml.safe_dump(self._data, sort_keys=False)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_yaml(), encoding="utf-8")
        return p


class Robot:
    """1:1 Python builder for a portable robot package manifest (`robot.yaml`)."""

    def __init__(
        self,
        name: str,
        *,
        link_level: str = "l0",
        computer: dict[str, Any] | None = None,
        model: dict[str, Any] | None = None,
    ):
        self._data: dict[str, Any] = {
            "name": name,
            "link": {"level": link_level},
        }
        if computer:
            self._data["computer"] = copy.deepcopy(computer)
        if model:
            self._data["model"] = copy.deepcopy(model)

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self._data)

    def to_yaml(self) -> str:
        return yaml.safe_dump(self._data, sort_keys=False)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_yaml(), encoding="utf-8")
        return p


class Bench:
    """1:1 Python builder for a RoboTaskBench `bench.yaml`."""

    def __init__(
        self,
        name: str,
        *,
        robots: list[str] | None = None,
        trials: list[dict[str, Any]] | None = None,
        solver: dict[str, Any] | str | None = None,
        conditions: dict[str, Any] | None = None,
        pass_mark: float = 1.0,
        budget_usd: float | None = None,
        min_proof_level: str = "unproven",
        perturbations: dict[str, Any] | None = None,
        metrics: list[str] | None = None,
    ):
        self._data: dict[str, Any] = {
            "name": name,
            "robots": list(robots or []),
            "trials": copy.deepcopy(trials or []),
            "pass_mark": float(pass_mark),
        }
        if solver is not None:
            self._data["solver"] = copy.deepcopy(solver)
        if conditions is not None:
            self._data["conditions"] = copy.deepcopy(conditions)
        if budget_usd is not None:
            self._data["budget_usd"] = float(budget_usd)
        if min_proof_level != "unproven":
            self._data["min_proof_level"] = min_proof_level
        if perturbations is not None:
            self._data["perturbations"] = copy.deepcopy(perturbations)
        if metrics:
            self._data["metrics"] = list(metrics)

    def add_case(
        self,
        case: str | Path,
        *,
        seeds: str | list[int] = "dev",
        robots: list[str] | None = None,
        repeats: int = 1,
    ) -> "Bench":
        entry: dict[str, Any] = {"case": str(case), "seeds": seeds}
        if robots is not None:
            entry["robots"] = list(robots)
        if repeats != 1:
            entry["repeats"] = int(repeats)
        self._data["trials"].append(entry)
        return self

    def add_chain(
        self,
        chain: str,
        *,
        seeds: str | list[int] = "dev",
        robots: list[str] | None = None,
        repeats: int = 1,
    ) -> "Bench":
        return self.add_case(chain, seeds=seeds, robots=robots, repeats=repeats)

    def add_chains(
        self,
        count: int,
        *,
        seed: int = 0,
        worlds: list[str] | None = None,
        tasks: int | str | tuple[int, int] = "2-3",
        blocks: list[str] | None = None,
        robots: list[str] | None = None,
    ) -> "Bench":
        chains: dict[str, Any] = {"count": int(count), "seed": int(seed), "tasks": tasks}
        if worlds is not None:
            chains["worlds"] = list(worlds)
        if blocks is not None:
            chains["blocks"] = list(blocks)
        entry: dict[str, Any] = {"chains": chains}
        if robots is not None:
            entry["robots"] = list(robots)
        self._data["trials"].append(entry)
        return self

    def add_match(
        self,
        match: str | Path,
        *,
        seeds: str | list[int] = "dev",
        sides: dict[str, str] | None = None,
        repeats: int = 1,
    ) -> "Bench":
        entry: dict[str, Any] = {"match": str(match), "seeds": seeds}
        if sides is not None:
            entry["sides"] = dict(sides)
        if repeats != 1:
            entry["repeats"] = int(repeats)
        self._data["trials"].append(entry)
        return self

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self._data)

    def to_yaml(self) -> str:
        return yaml.safe_dump(self._data, sort_keys=False)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_yaml(), encoding="utf-8")
        return p

    def export(self, out_rtb: str | Path, *, offline: bool = False) -> dict[str, Any]:
        from .share.bundle import export_bundle

        return export_bundle(self.to_dict(), out_rtb, offline=offline)

    def check(self, **kwargs):
        from .bench.check import check

        return check(self.to_dict(), **kwargs)

    def run(self, **kwargs):
        from .bench.run import run

        return run(self.to_dict(), **kwargs)
