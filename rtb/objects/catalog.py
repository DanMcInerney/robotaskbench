"""Lazy content-addressed object catalog with affordance tags (Phase 5.2).

Combines built-in zero-download articulated & primitive objects with content-addressed metadata entries
for Poly Haven (CC0) and Google Scanned Objects (CC-BY-4.0). Remote entries resolve strictly against
local `$RTB_CACHE/catalog/<sha256>/` unless an explicit local file is provided — zero surprise network
downloads during runs or tests.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class CatalogEntry(BaseModel):
    """One discoverable object in the RTB object catalog."""

    model_config = ConfigDict(extra="forbid")
    id: str
    kind: str
    source: Literal["builtin", "polyhaven_cc0", "gso_ccby4", "local"] = "builtin"
    license: str = "CC0-1.0"
    size: tuple[float, float, float] = (0.1, 0.1, 0.1)
    mass: float = 0.25
    affordances: list[str] = Field(default_factory=list)
    joints: list[str] = Field(default_factory=list)
    sha256: str = ""
    remote_url: str | None = None
    local_path: str | None = None
    color: tuple[float, float, float, float] = (0.7, 0.7, 0.7, 1.0)


BUILTIN_ENTRIES: tuple[CatalogEntry, ...] = (
    CatalogEntry(
        id="drawer_cabinet",
        kind="drawer_cabinet",
        source="builtin",
        size=(0.44, 0.52, 0.62),
        mass=8.0,
        affordances=["openable", "container", "surface", "pushable"],
        joints=["drawer"],
        color=(0.56, 0.43, 0.30, 1.0),
    ),
    CatalogEntry(
        id="lidded_bin",
        kind="lidded_bin",
        source="builtin",
        size=(0.34, 0.34, 0.42),
        mass=2.2,
        affordances=["openable", "container"],
        joints=["lid"],
        color=(0.32, 0.36, 0.40, 1.0),
    ),
    CatalogEntry(
        id="hinged_door",
        kind="hinged_door",
        source="builtin",
        size=(0.05, 0.90, 2.05),
        mass=12.0,
        affordances=["openable", "pushable"],
        joints=["hinge"],
        color=(0.62, 0.47, 0.32, 1.0),
    ),
    CatalogEntry(
        id="push_button",
        kind="push_button",
        source="builtin",
        size=(0.14, 0.14, 0.12),
        mass=0.5,
        affordances=["pressable"],
        joints=["press"],
        color=(0.86, 0.18, 0.16, 1.0),
    ),
    CatalogEntry(
        id="lever_switch",
        kind="lever_switch",
        source="builtin",
        size=(0.14, 0.14, 0.28),
        mass=0.6,
        affordances=["openable", "pushable"],
        joints=["lever"],
        color=(0.90, 0.58, 0.12, 1.0),
    ),
    CatalogEntry(
        id="red_block",
        kind="box",
        source="builtin",
        size=(0.042, 0.042, 0.042),
        mass=0.05,
        affordances=["graspable", "pushable"],
        color=(0.85, 0.18, 0.16, 1.0),
    ),
    CatalogEntry(
        id="green_tin",
        kind="cylinder",
        source="builtin",
        size=(0.048, 0.048, 0.068),
        mass=0.08,
        affordances=["graspable", "pushable"],
        color=(0.18, 0.65, 0.32, 1.0),
    ),
    CatalogEntry(
        id="blue_mug",
        kind="cup",
        source="builtin",
        size=(0.075, 0.075, 0.092),
        mass=0.14,
        affordances=["graspable", "container"],
        color=(0.18, 0.42, 0.78, 1.0),
    ),
    CatalogEntry(
        id="polyhaven_oak_desk",
        kind="surface",
        source="polyhaven_cc0",
        license="CC0-1.0",
        size=(1.20, 0.72, 0.75),
        mass=25.0,
        affordances=["surface"],
        sha256="cc0-polyhaven-oak-desk",
    ),
    CatalogEntry(
        id="gso_ceramic_mug",
        kind="mesh",
        source="gso_ccby4",
        license="CC-BY-4.0",
        size=(0.085, 0.085, 0.095),
        mass=0.22,
        affordances=["graspable", "container"],
        sha256="ccby4-gso-ceramic-mug",
    ),
)


class ObjectCatalog:
    """Query and resolve content-addressed object entries by ID, affordance, or SHA256."""

    def __init__(self, cache_dir: str | Path | None = None):
        base = Path(cache_dir) if cache_dir is not None else Path(
            os.environ.get("RTB_CACHE") or (Path.home() / ".cache" / "rtb")
        )
        self.cache_dir = base / "catalog"
        self._entries: dict[str, CatalogEntry] = {e.id: e for e in BUILTIN_ENTRIES}

    def register(self, entry: CatalogEntry) -> None:
        self._entries[entry.id] = entry

    def get(self, item_id: str) -> CatalogEntry:
        if item_id not in self._entries:
            raise KeyError(f"unknown catalog object {item_id!r}; available: {sorted(self._entries)}")
        return self._entries[item_id]

    def list(self, *, affordance: str | None = None, source: str | None = None) -> list[CatalogEntry]:
        items = list(self._entries.values())
        if affordance:
            items = [e for e in items if affordance in e.affordances]
        if source:
            items = [e for e in items if e.source == source]
        return sorted(items, key=lambda e: e.id)

    def resolve_cached(self, item_id: str) -> Path | None:
        """Return verified local path if cached/local, or None for procedural built-ins; raise if remote uncached."""
        entry = self.get(item_id)
        if entry.source == "builtin":
            return None
        if entry.local_path:
            p = Path(entry.local_path)
            if not p.exists():
                raise FileNotFoundError(f"local catalog asset {item_id!r} missing at {p}")
            return p
        cached = self.cache_dir / entry.sha256
        if cached.exists():
            return cached
        raise FileNotFoundError(
            f"remote catalog asset {item_id!r} ({entry.source}, license={entry.license}) is not cached at {cached}; "
            "lazy external downloads require explicit opt-in or local staging"
        )

    def stage_file(self, item_id: str, src: str | Path) -> Path:
        """Content-address a local asset file into `$RTB_CACHE/catalog/<sha256>/` and register its SHA256."""
        src_path = Path(src).resolve()
        digest = hashlib.sha256(src_path.read_bytes()).hexdigest()
        dest_dir = self.cache_dir / digest
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / src_path.name
        dest.write_bytes(src_path.read_bytes())
        if item_id in self._entries:
            cur = self._entries[item_id]
            self._entries[item_id] = cur.model_copy(update={"sha256": digest, "local_path": str(dest)})
        else:
            self._entries[item_id] = CatalogEntry(
                id=item_id, kind="mesh", source="local", sha256=digest, local_path=str(dest)
            )
        return dest


def default_catalog(cache_dir: str | Path | None = None) -> ObjectCatalog:
    return ObjectCatalog(cache_dir=cache_dir)
