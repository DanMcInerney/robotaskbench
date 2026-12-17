"""Unified N-robot Roster & solver topologies (`per_robot`, `per_team`, `fleet`) for RoboTaskBench.

Every trial is an N-robot roster (N >= 1):
- N = 1 lone trial (`entity="robot"`)
- N = 2 symmetric versus match (`entities=("a", "b")`)
- N >= 1 heterogeneous multi-robot arena or cooperative team (`entities=("drone_1", "drone_2", "rover", "arm")`)

Topologies control how solver boxes map to roster entities:
- `per_robot`: one isolated solver box per non-scripted entity
- `per_team`: one solver box per team controlling all teammates in that team
- `fleet`: one solver box controlling every non-scripted entity in the world (e.g. 10 Crazyflies = 2 containers total)
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Topology = Literal["per_robot", "per_team", "fleet"]
Role = Literal["solver", "house", "scripted", "human", "idle"]


class RosterEntry(BaseModel):
    """One robot participant in an N-robot roster."""

    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]*$")
    robot: str
    team: str | None = None
    role: Role = "solver"
    spawn: str
    offset: tuple[float, float] = (0.0, 0.0)
    yaw: float = 0.0
    mount: str | None = None
    attachments: list[str] = Field(default_factory=list)
    options: dict[str, Any] = Field(default_factory=dict)
    script: dict[str, Any] | None = None
    success: dict[str, Any] | None = None
    reference: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_role(self):
        if self.role == "scripted" and self.script is None:
            raise ValueError(f"roster entry {self.id!r}: scripted role requires `script`")
        if self.role != "scripted" and self.script is not None:
            raise ValueError(f"roster entry {self.id!r}: non-scripted role takes no `script`")
        return self

    def effective_team(self) -> str:
        return self.team or self.id

    def to_robot_spec_dict(self) -> dict[str, Any]:
        opts = dict(self.options)
        if self.attachments:
            existing = list(opts.get("attach") or [])
            for a in self.attachments:
                if a not in existing:
                    existing.append(a)
            opts["attach"] = existing
        out: dict[str, Any] = {
            "name": self.robot,
            "spawn": self.mount or self.spawn,
            "offset": self.offset,
            "yaw": self.yaw,
            "options": opts,
            "entity": self.id,
            "role": "scripted" if self.role == "scripted" else "solver",
        }
        if self.script is not None:
            out["script"] = dict(self.script)
        return out


class Roster(BaseModel):
    """Unified N-robot roster with topology and team grouping."""

    model_config = ConfigDict(extra="forbid")
    entries: list[RosterEntry] = Field(min_length=1)
    topology: Topology = "per_robot"

    @model_validator(mode="after")
    def _unique_ids(self):
        ids = [e.id for e in self.entries]
        if len(set(ids)) != len(ids):
            raise ValueError(f"roster: entity ids must be unique, got {ids}")
        return self

    @property
    def active_entries(self) -> list[RosterEntry]:
        """All non-scripted participants driven by solvers, house agents, humans, or idle."""
        return [e for e in self.entries if e.role != "scripted"]

    @property
    def entity_ids(self) -> tuple[str, ...]:
        return tuple(e.id for e in self.active_entries)

    @property
    def kits(self) -> dict[str, str]:
        return {e.id: e.robot for e in self.entries}

    @property
    def is_heterogeneous(self) -> bool:
        return len({e.robot for e in self.entries}) > 1

    def teams(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for e in self.active_entries:
            out.setdefault(e.effective_team(), []).append(e.id)
        return out

    def solver_groups(self) -> dict[str, list[str]]:
        """Map each solver box identifier to the entity IDs it controls under `self.topology`."""
        solvers = [e for e in self.entries if e.role == "solver"]
        if not solvers:
            return {}
        if self.topology == "fleet":
            return {"fleet": [e.id for e in solvers]}
        if self.topology == "per_team":
            groups: dict[str, list[str]] = {}
            for e in solvers:
                groups.setdefault(e.effective_team(), []).append(e.id)
            return groups
        return {e.id: [e.id] for e in solvers}

    def container_budget(self, *, realtime_kits: frozenset[str] = frozenset()) -> dict[str, int]:
        """Estimate total Docker containers required (`world` + `solver_boxes` + `robot_containers`)."""
        boxes = len(self.solver_groups())
        rt_robots = sum(1 for e in self.entries if e.robot in realtime_kits)
        return {
            "world": 1,
            "solver_boxes": boxes,
            "robot_containers": rt_robots,
            "total": 1 + boxes + rt_robots,
        }

    @classmethod
    def from_case(cls, case) -> "Roster":
        """Project any RTB `Case` (lone N=1, two-sided match, or N-robot roster) into a `Roster`."""
        if getattr(case, "roster", None):
            return cls(entries=list(case.roster), topology=getattr(case, "topology", "per_robot"))
        entries = [
            RosterEntry(
                id=r.entity,
                robot=r.name,
                team=r.entity,
                role="scripted" if r.role == "scripted" else "solver",
                spawn=r.spawn,
                offset=r.offset,
                yaw=r.yaw,
                attachments=list(r.options.get("attach") or []),
                options=dict(r.options),
                script=dict(r.script) if r.script is not None else None,
            )
            for r in case.robots
        ]
        return cls(entries=entries, topology=getattr(case, "topology", "per_robot"))
