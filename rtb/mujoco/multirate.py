"""Heterogeneous multi-rate MuJoCo stepping & deterministic `<option>` reconciliation (Phase 3.2).

When an N-robot roster mixes kits with different native control timesteps (for example, a 1 ms Crazyflie alongside a
5 ms LeKiwi and a 5 ms SO-101, or a 2 ms TurtleBot3 with a 5 ms LeKiwi), this module:

1. Computes the exact integer-microsecond greatest common divisor timestep `dt_base = gcd(dt_1, ..., dt_N)` and integer
   step dividers `dividers[entity] = dt_entity // dt_base`.
2. Deterministically reconciles conflicting `<option>` fields across all attached kits (`timestep = dt_base`, strictest
   integrator/cone, `max` solver/noslip/CCD iterations and `impratio`, `min` positive tolerances).
3. Leaves homogeneous single-robot and same-kit match scenes completely untouched (`is_multirate == False`, every
   divider == 1) so existing baselines stay bit-identical.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Any

import mujoco

from .assets import OPTION_FIELDS

_MIN_DT_US = 100  # floor at 0.1 ms (10 kHz) if an unusual custom kit has non-harmonious prime microsecond dt


@dataclass(frozen=True)
class MultiRateSchedule:
    """Base physics step and per-entity integer step dividers for a compiled MuJoCo scene."""

    dt_base_s: float
    dividers: dict[str, int]
    entity_dts: dict[str, float]

    @property
    def is_multirate(self) -> bool:
        """True when at least one entity steps on an integer divider > 1 of the base physics step."""
        return any(d > 1 for d in self.dividers.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "dt_base_s": self.dt_base_s,
            "dividers": dict(self.dividers),
            "entity_dts": dict(self.entity_dts),
            "is_multirate": self.is_multirate,
        }


def compute_multirate(entity_dts: dict[str, float]) -> MultiRateSchedule:
    """Compute exact integer-microsecond GCD timestep and per-entity dividers from `{entity: native_dt_s}`."""
    if not entity_dts:
        raise ValueError("compute_multirate requires at least one entity timestep")
    us_map: dict[str, int] = {}
    for entity, dt in entity_dts.items():
        if dt <= 0:
            raise ValueError(f"entity {entity!r}: timestep must be positive, got {dt}")
        us = int(round(float(dt) * 1_000_000))
        if us <= 0:
            raise ValueError(f"entity {entity!r}: timestep too small ({dt} s)")
        us_map[entity] = us

    unique_us = set(us_map.values())
    if len(unique_us) == 1:
        dt_s = float(next(iter(entity_dts.values())))
        return MultiRateSchedule(
            dt_base_s=dt_s,
            dividers={e: 1 for e in entity_dts},
            entity_dts={e: float(dt) for e, dt in entity_dts.items()},
        )

    base_us = math.gcd(*us_map.values())
    if base_us < _MIN_DT_US:
        # Fallback for unusual coprime timesteps: step at the smallest power-of-10 microsecond >= _MIN_DT_US
        base_us = _MIN_DT_US
    dividers = {e: max(1, int(round(us / base_us))) for e, us in us_map.items()}
    return MultiRateSchedule(
        dt_base_s=base_us / 1_000_000.0,
        dividers=dividers,
        entity_dts={e: float(dt) for e, dt in entity_dts.items()},
    )


def snapshot_option(spec: mujoco.MjSpec) -> dict[str, Any]:
    """Capture all MuJoCo `<option>` fields from `spec` into a plain dict."""
    snap: dict[str, Any] = {}
    for name in OPTION_FIELDS:
        val = getattr(spec.option, name)
        if hasattr(val, "copy"):
            val = val.copy()
        snap[name] = val
    return snap


def _options_equal(a: dict[str, Any], b: dict[str, Any]) -> bool:
    for name in OPTION_FIELDS:
        va, vb = a[name], b[name]
        if hasattr(va, "__len__") and not isinstance(va, (str, bytes)):
            if list(va) != list(vb):
                return False
        elif va != vb:
            return False
    return True


def reconcile_options(spec: mujoco.MjSpec, snapshots: list[dict[str, Any]], dt_base_s: float) -> None:
    """Deterministically reconcile `<option>` across multiple heterogeneous kits onto `spec`."""
    if not snapshots:
        return
    if len(snapshots) == 1 or all(_options_equal(snapshots[0], s) for s in snapshots[1:]):
        spec.option.timestep = dt_base_s
        return

    o = spec.option
    o.timestep = float(dt_base_s)

    # Integrator priority: IMPLICITFAST (3) / IMPLICIT (2) handle stiff damped servos stably alongside fast flyers;
    # otherwise RK4 (1) > EULER (0).
    integrators = [int(s["integrator"]) for s in snapshots]
    if int(mujoco.mjtIntegrator.mjINT_IMPLICITFAST) in integrators:
        o.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    elif int(mujoco.mjtIntegrator.mjINT_IMPLICIT) in integrators:
        o.integrator = mujoco.mjtIntegrator.mjINT_IMPLICIT
    elif int(mujoco.mjtIntegrator.mjINT_RK4) in integrators:
        o.integrator = mujoco.mjtIntegrator.mjINT_RK4
    else:
        o.integrator = mujoco.mjtIntegrator.mjINT_EULER

    # Elliptic friction cone whenever any kit requires grasp fidelity.
    cones = [int(s["cone"]) for s in snapshots]
    if int(mujoco.mjtCone.mjCONE_ELLIPTIC) in cones:
        o.cone = mujoco.mjtCone.mjCONE_ELLIPTIC

    # Take the strictest / highest solver effort across kits.
    o.iterations = max(int(s["iterations"]) for s in snapshots)
    o.ls_iterations = max(int(s["ls_iterations"]) for s in snapshots)
    o.noslip_iterations = max(int(s["noslip_iterations"]) for s in snapshots)
    o.ccd_iterations = max(int(s["ccd_iterations"]) for s in snapshots)
    o.impratio = max(float(s["impratio"]) for s in snapshots)

    pos_tols = [float(s["tolerance"]) for s in snapshots if float(s["tolerance"]) > 0]
    if pos_tols:
        o.tolerance = min(pos_tols)
    pos_ls = [float(s["ls_tolerance"]) for s in snapshots if float(s["ls_tolerance"]) > 0]
    if pos_ls:
        o.ls_tolerance = min(pos_ls)
    pos_ns = [float(s["noslip_tolerance"]) for s in snapshots if float(s["noslip_tolerance"]) > 0]
    if pos_ns:
        o.noslip_tolerance = min(pos_ns)

    # Union enableflags; intersect disableflags so no kit loses a feature it relies on.
    en = 0
    dis = int(snapshots[0]["disableflags"])
    for s in snapshots:
        en |= int(s["enableflags"])
        dis &= int(s["disableflags"])
    o.enableflags = en
    o.disableflags = dis


@functools.lru_cache(maxsize=64)
def _cached_kit_dt(kit_name: str, physics: str, options_key: str) -> float:
    from .robots import adapter_for

    import json
    opts = json.loads(options_key)
    probe = mujoco.MjSpec()
    adapter = adapter_for(kit_name, opts)
    adapter.physics = physics
    adapter.build(probe, "probe/", (0.0, 0.0, 0.0), 0.0)
    return float(probe.option.timestep)


def schedule_for_robots(robots: list[tuple[str, str, str, dict[str, Any]]]) -> MultiRateSchedule:
    """Compute the `MultiRateSchedule` for `[(entity, kit_name, physics, options), ...]` (used on `.mjb` cache hits)."""
    import json

    entity_dts: dict[str, float] = {}
    for entity, kit_name, physics, opts in robots:
        # Strip instance-only options that never affect timestep; keep attachment/physics options
        safe_opts = {k: v for k, v in (opts or {}).items() if k in ("attach", "fit", "deck")}
        key = json.dumps(safe_opts, sort_keys=True)
        entity_dts[entity] = _cached_kit_dt(kit_name, physics, key)
    return compute_multirate(entity_dts)
