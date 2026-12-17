"""Signal Temporal Logic (STL) robustness extraction & 20 Hz predicate tracing (`rtb/core/checks/stl.py`).

Every check leaf and combinator computes a signed continuous margin `rho(t) in R` (`>= 0` when holding, `< 0` when
failing). `STLTracker` records 20 Hz snapshots for `world/predicates.jsonl` and produces the compact `stl` diagnostic
summary in `Referee.result()` (powering `rtb autopsy` and authoring diagnostics) without ever altering binary pass/fail
truth or graded scores.
"""

from __future__ import annotations

from typing import Any

from .leaves import (
    Check,
    _After,
    _Aligned,
    _AtRest,
    _Fired,
    _Hit,
    _JointState,
    _Loaded,
    _MotorsStopped,
    _OnPad,
    _Parked,
    _Upright,
)
from .reach import _Contact, _Held, _Inside, _Near, _OnTop, _Relative, _Separation
from .state import State
from .trackers import _Answered, _Covered, _Follows, _InView


def describe_leaf(check: Check) -> str:
    """Concise human-readable identifier for one check leaf."""
    if isinstance(check, _Inside):
        return f"inside({check.entity},{check.name})"
    if isinstance(check, _Near):
        return f"near({check.a},{check.b}<={check.d:g})"
    if isinstance(check, _Separation):
        return f"separation({check.a},{check.b}>={check.min_d:g})"
    if isinstance(check, _Relative):
        parts = []
        if check.min_m is not None:
            parts.append(f">={check.min_m:g}")
        if check.max_m is not None:
            parts.append(f"<={check.max_m:g}")
        return f"relative({check.a}-{check.b}.{check.axis_name}{','.join(parts)})"
    if isinstance(check, _Contact):
        return f"contact({check.a},{check.b})"
    if isinstance(check, _Held):
        return f"held({check.by},{check.entity})"
    if isinstance(check, _OnTop):
        return f"on_top({check.entity},{check.base})"
    if isinstance(check, _Parked):
        return f"parked({check.entity})"
    if isinstance(check, _AtRest):
        return f"at_rest({check.entity}<{check.speed:g})"
    if isinstance(check, _MotorsStopped):
        return f"motors_stopped({check.entity})"
    if isinstance(check, _Upright):
        return f"upright({check.entity}<={check.max_deg:g}deg)"
    if isinstance(check, _Aligned):
        tgt = check.with_entity if check.with_entity is not None else f"{check.yaw_deg:g}deg"
        return f"aligned({check.entity}~{tgt}+/-{check.tol_deg:g}deg)"
    if isinstance(check, _JointState):
        return f"joint_state({check.entity}.{check.joint})"
    if isinstance(check, _Covered):
        return f"covered({check.tracker.label}>={check.fraction:g})"
    if isinstance(check, _InView):
        return f"in_view({check.entity})"
    if isinstance(check, _Follows):
        return f"follows({check.a},{check.b})"
    if isinstance(check, _Answered):
        return "answered"
    if isinstance(check, _Hit):
        return f"hit({check.shooter}->{check.target})"
    if isinstance(check, _Loaded):
        return f"loaded({check.entity})"
    if isinstance(check, _Fired):
        return f"fired({check.entity})"
    if isinstance(check, _OnPad):
        return f"on_pad({check.entity})"
    if isinstance(check, _After):
        return f"after({check.seconds:g}s)"
    return type(check).__name__.lstrip("_").lower()


def _collect_leaves(check: Check, out: list[Check]) -> None:
    parts = getattr(check, "parts", None)
    if parts is not None:
        for p in parts:
            _collect_leaves(p, out)
        return
    part = getattr(check, "part", None)
    if part is not None:
        _collect_leaves(part, out)
        return
    out.append(check)


def leaf_margins(check: Check, s: State) -> dict[str, float]:
    """Return `{leaf_label: rounded_margin}` for every leaf in `check` at state `s`."""
    leaves: list[Check] = []
    _collect_leaves(check, leaves)
    counts: dict[str, int] = {}
    out: dict[str, float] = {}
    for leaf in leaves:
        base = describe_leaf(leaf)
        counts[base] = counts.get(base, 0) + 1
        key = base if counts[base] == 1 else f"{base}#{counts[base]}"
        try:
            m = float(leaf.margin(s))
        except (KeyError, ValueError, TypeError):
            m = -1.0
        out[key] = round(m, 4)
    return out


class STLTracker:
    """Samples root and per-leaf STL margins at up to `hz` Hz (default 20 Hz) for `world/predicates.jsonl`."""

    def __init__(self, root: Check, *, hz: float = 20.0):
        self.root = root
        self.period_s = 1.0 / max(float(hz), 1e-6)
        self._last_t: float | None = None
        self._last_state: State | None = None
        self.rows: list[dict[str, Any]] = []
        self.min_rho: float | None = None
        self.max_rho: float | None = None
        self.final_rho: float | None = None
        self.worst_leaf: dict[str, Any] | None = None

    def _record_state(self, s: State) -> None:
        try:
            rho = round(float(self.root.margin(s)), 4)
        except (KeyError, ValueError, TypeError):
            rho = -1.0
        self.final_rho = rho
        self.min_rho = rho if self.min_rho is None else min(self.min_rho, rho)
        self.max_rho = rho if self.max_rho is None else max(self.max_rho, rho)
        self._last_t = s.t
        leaves = leaf_margins(self.root, s)
        self.rows.append({"t": round(s.t, 3), "rho": rho, "leaves": leaves})
        if leaves:
            w_name, w_val = min(leaves.items(), key=lambda kv: kv[1])
            if self.worst_leaf is None or w_val < self.worst_leaf["margin"]:
                self.worst_leaf = {"name": w_name, "margin": w_val, "t": round(s.t, 3)}

    def update(self, s: State) -> None:
        self._last_state = s
        if self._last_t is not None and s.t - self._last_t < self.period_s - 1e-6:
            return
        self._record_state(s)

    def summary(self) -> dict[str, Any] | None:
        if self._last_state is not None and (self._last_t is None or self._last_state.t > self._last_t + 1e-6):
            self._record_state(self._last_state)
        if self.final_rho is None:
            return None
        return {
            "final": self.final_rho,
            "min": self.min_rho,
            "max": self.max_rho,
            **({"worst_leaf": self.worst_leaf} if self.worst_leaf is not None else {}),
        }
