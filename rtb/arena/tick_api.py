"""Privileged World Tick API (`WorldContext` + `ArenaRule`) for multi-robot games & cooperative arenas (Phase 3.4).

Arena rules receive privileged read-only world state each control tick (`on_tick(ctx, state, dt)`) and maintain
scores, full N-place podiums, events, and termination decisions. Custom games take ~20 lines of Python by subclassing
`ArenaRule` and pointing `arena: {kind: python, module: ./my_game.py, class: MyRule}`.
"""

from __future__ import annotations

import importlib.util
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..core.checks import State
from ..core.world import WorldMap


class WorldContext:
    """Privileged world view handed to an `ArenaRule` on reset and on every control tick."""

    def __init__(
        self,
        *,
        case,
        world: WorldMap,
        seed: int,
        entities: tuple[str, ...],
        teams: dict[str, list[str]],
        radio=None,
        limit_s: float = 0.0,
    ):
        self.case = case
        self.world = world
        self.seed = int(seed)
        self.entities = tuple(entities)
        self.teams = {t: list(members) for t, members in teams.items()}
        self.entity_team = {e: t for t, members in self.teams.items() for e in members}
        self.radio = radio
        self.limit_s = float(limit_s)
        self.t: float = 0.0
        self.dt: float = 0.05
        self.state: State | None = None
        self.events: list[dict[str, Any]] = []

    def emit_event(self, kind: str, **data: Any) -> dict[str, Any]:
        evt = {"t": round(float(self.t), 4), "event": kind, **data}
        self.events.append(evt)
        return evt

    def spot(self, name_or_xy: str | list[float] | tuple[float, ...]) -> np.ndarray:
        if isinstance(name_or_xy, str):
            return np.asarray(self.world.spot(name_or_xy), dtype=float)
        arr = np.asarray(name_or_xy, dtype=float)
        if arr.shape[0] == 2:
            return np.array([arr[0], arr[1], 0.0], dtype=float)
        return arr[:3].astype(float)

    def pos(self, entity: str) -> np.ndarray:
        assert self.state is not None
        return np.asarray(self.state.pos[entity], dtype=float)

    def distance(self, a: str | np.ndarray, b: str | np.ndarray, *, xy: bool = True) -> float:
        pa = self.pos(a) if isinstance(a, str) else np.asarray(a, dtype=float)
        pb = self.pos(b) if isinstance(b, str) else np.asarray(b, dtype=float)
        diff = (pb[:2] - pa[:2]) if xy else (pb[:3] - pa[:3])
        return float(np.linalg.norm(diff))

    def inside(self, entity: str, region: str) -> bool:
        assert self.state is not None
        if entity not in self.state.pos:
            return False
        reg = self.world.regions[region]
        p = np.asarray(self.state.pos[entity], dtype=float)
        return bool(reg.contains(p))

    def touching(self, a: str, b: str) -> bool:
        assert self.state is not None
        return bool(self.state.touching(a, b))

    def fallen(self, entity: str) -> bool:
        assert self.state is not None
        return bool(self.state.robot(entity, "fallen", False))


@dataclass(frozen=True)
class _RuleActive:
    """Arena rule has not yet reached a terminal decision."""


@dataclass(frozen=True)
class _RuleDecided:
    """Terminal arena rule decision (`winner` and decision timestamp `decided_t`)."""

    winner: str | None
    decided_t: float


class ArenaRule(ABC):
    """Base class for built-in and custom Python arena rules."""

    template: str = "custom"
    # A survival or fixed-duration win can only be earned at the buzzer.
    full_credit_at_limit = False

    def __init__(self, params: dict[str, Any] | None = None):
        self.params = dict(params or {})
        self._state: _RuleActive | _RuleDecided = _RuleActive()

    def on_reset(self, ctx: WorldContext) -> None:
        """Called once before tick 0 after the plant resets."""

    @abstractmethod
    def on_tick(self, ctx: WorldContext, state: State, dt: float) -> None:
        """Called once per control step with the latest privileged `State`."""

    def on_limit(self, ctx: WorldContext) -> None:
        """Called once when the episode reaches `limit_s` without terminating early."""

    @abstractmethod
    def scores(self) -> dict[str, float]:
        """Current numeric score per participant (entity or team)."""

    def podium(self) -> list[str]:
        """Full 1st..Nth ranking of participants (higher score wins; deterministic tie-break by name)."""
        sc = self.scores()
        return [k for k, _ in sorted(sc.items(), key=lambda kv: (-float(kv[1]), kv[0]))]

    def winner(self) -> str | None:
        """Winning participant/team ID, `'draw'` on a tie, or `None` while undecided."""
        return self._state.winner if isinstance(self._state, _RuleDecided) else None

    def winning_time(self, ctx: WorldContext) -> float:
        """When the winner finished. Some games keep running to place the other entrants."""
        return self._state.decided_t if isinstance(self._state, _RuleDecided) else ctx.t

    def done(self) -> bool:
        """True once the arena rule has reached a terminal outcome."""
        return isinstance(self._state, _RuleDecided)

    def finish(self, winner: str | None, t: float) -> None:
        """Mark this arena rule decided at simulation time `t` (terminal: subsequent calls are ignored)."""
        if isinstance(self._state, _RuleActive):
            self._state = _RuleDecided(winner=winner, decided_t=round(float(t), 4))

    def details(self) -> dict[str, Any]:
        """Optional template-specific telemetry included in `summary()`."""
        return {}

    def summary(self) -> dict[str, Any]:
        decided_t = self._state.decided_t if isinstance(self._state, _RuleDecided) else None
        return {
            "template": self.template,
            "done": self.done(),
            "winner": self.winner(),
            "decided_t": decided_t,
            "podium": self.podium(),
            "scores": {k: round(float(v), 4) for k, v in self.scores().items()},
            "details": self.details(),
        }


def load_arena_rule(spec: dict[str, Any], *, base_dir: Path | None = None) -> ArenaRule:
    """Instantiate either a built-in arena template (`template: ...`) or a custom Python `ArenaRule`
    (`kind: python, module: ./game.py, class: MyGame`)."""
    if not isinstance(spec, dict):
        raise ValueError(f"arena spec must be a mapping, got {spec!r}")
    if spec.get("kind") == "python" or "module" in spec:
        module_ref = spec.get("module")
        if not module_ref:
            raise ValueError("custom Python arena rule requires `module`")
        path = Path(str(module_ref))
        if not path.is_absolute() and base_dir is not None:
            path = (base_dir / path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"arena rule module not found: {path}")
        mod_name = f"_rtb_arena_{path.stem}_{abs(hash(str(path)))}"
        mspec = importlib.util.spec_from_file_location(mod_name, path)
        if mspec is None or mspec.loader is None:
            raise ImportError(f"cannot import arena rule from {path}")
        mod = importlib.util.module_from_spec(mspec)
        sys.modules[mod_name] = mod
        mspec.loader.exec_module(mod)
        cls_name = spec.get("class") or spec.get("cls")
        if cls_name:
            rule_cls = getattr(mod, cls_name)
        else:
            candidates = [
                v for v in vars(mod).values()
                if isinstance(v, type) and issubclass(v, ArenaRule) and v is not ArenaRule
            ]
            if len(candidates) != 1:
                raise ValueError(f"{path}: specify `class` (found {len(candidates)} ArenaRule subclasses)")
            rule_cls = candidates[0]
        params = {k: v for k, v in spec.items() if k not in ("kind", "module", "class", "cls")}
        return rule_cls(params)

    template = spec.get("template")
    if not template:
        raise ValueError(f"arena spec requires `template` or `kind: python`: got {sorted(spec)}")
    from .templates import make_template

    params = {k: v for k, v in spec.items() if k != "template"}
    return make_template(str(template), params)
