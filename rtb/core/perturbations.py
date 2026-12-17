"""Orthogonal physics & sensor perturbations for RoboTaskBench (`perturbations:` in Case or Bench YAML).

Perturbations are sampled deterministically per seed from `rng_stream(seed, "perturbations")` and applied on top of a
fresh per-episode `MjModel` copy (never mutating cached compiled models). Realized perturbation values are recorded in
the episode result (`result["perturbations"]`) for full reproducibility and analysis.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .rng import rng_stream

ScalarOrRange = float | tuple[float, float]


def _validate_range(v: Any, *, name: str, lo_min: float | None = None) -> float | tuple[float, float]:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        f = float(v)
        if lo_min is not None and f < lo_min:
            raise ValueError(f"{name}: must be >= {lo_min}, got {f}")
        return f
    if isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
        a, b = float(v[0]), float(v[1])
        if a > b:
            raise ValueError(f"{name}: range [{a}, {b}] has min > max")
        if lo_min is not None and a < lo_min:
            raise ValueError(f"{name}: range min {a} must be >= {lo_min}")
        return (a, b)
    raise ValueError(f"{name}: expected a number or [min, max] range; got {v!r}")


def _draw_scalar(val: ScalarOrRange, rng) -> float:
    if isinstance(val, tuple):
        lo, hi = val
        return float(lo if lo == hi else rng.uniform(lo, hi))
    return float(val)


@dataclass(frozen=True)
class RealizedPerturbations:
    """Concrete per-seed perturbation values applied to one episode."""

    mass_scale: float = 1.0
    friction_scale: float = 1.0
    wind_mps: tuple[float, float, float] = (0.0, 0.0, 0.0)
    light_scale: float = 1.0
    latency_ms: float = 0.0
    sensor_dropout: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "mass_scale": round(self.mass_scale, 4),
            "friction_scale": round(self.friction_scale, 4),
            "wind_mps": [round(v, 4) for v in self.wind_mps],
            "light_scale": round(self.light_scale, 4),
            "latency_ms": round(self.latency_ms, 2),
            "sensor_dropout": round(self.sensor_dropout, 4),
        }


class Perturbations(BaseModel):
    """Orthogonal domain-randomization perturbations (mass, friction, wind, lighting, latency, sensor dropout)."""

    model_config = ConfigDict(extra="forbid")
    mass_scale: ScalarOrRange = 1.0
    friction_scale: ScalarOrRange = 1.0
    # Either scalar horizontal speed (along +x), [min_speed, max_speed] horizontal random-angle wind, or [wx, wy, wz].
    wind_mps: float | tuple[float, float] | tuple[float, float, float] = 0.0
    light_scale: ScalarOrRange = 1.0
    latency_ms: ScalarOrRange = 0.0
    sensor_dropout: float = Field(default=0.0, ge=0.0, le=1.0)

    @field_validator("mass_scale", "friction_scale", "light_scale", mode="before")
    @classmethod
    def _positive_scale(cls, v, info):
        return _validate_range(v, name=info.field_name, lo_min=0.05)

    @field_validator("latency_ms", mode="before")
    @classmethod
    def _nonneg_latency(cls, v, info):
        return _validate_range(v, name=info.field_name, lo_min=0.0)

    @field_validator("wind_mps", mode="before")
    @classmethod
    def _wind(cls, v):
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
        if isinstance(v, (list, tuple)) and len(v) in (2, 3) and all(
            isinstance(x, (int, float)) and not isinstance(x, bool) for x in v
        ):
            nums = tuple(float(x) for x in v)
            if len(nums) == 2 and nums[0] > nums[1]:
                raise ValueError(f"wind_mps: range {list(nums)} has min > max")
            return nums
        raise ValueError(f"wind_mps: expected scalar, [min, max] speed, or [wx, wy, wz]; got {v!r}")

    @property
    def active(self) -> bool:
        """Whether any perturbation differs from the neutral unperturbed physics/sensor defaults."""
        if self.mass_scale != 1.0 or self.friction_scale != 1.0 or self.light_scale != 1.0:
            return True
        if self.latency_ms != 0.0 or self.sensor_dropout > 0.0:
            return True
        if isinstance(self.wind_mps, tuple):
            return any(abs(v) > 1e-12 for v in self.wind_mps)
        return abs(float(self.wind_mps)) > 1e-12

    def sample(self, seed: int) -> RealizedPerturbations:
        """Deterministically sample concrete per-seed perturbation values."""
        rng = rng_stream(seed, "perturbations")
        mass = _draw_scalar(self.mass_scale, rng)
        friction = _draw_scalar(self.friction_scale, rng)
        light = _draw_scalar(self.light_scale, rng)
        latency = _draw_scalar(self.latency_ms, rng)
        if isinstance(self.wind_mps, tuple):
            if len(self.wind_mps) == 3:
                wind = (float(self.wind_mps[0]), float(self.wind_mps[1]), float(self.wind_mps[2]))
            else:
                speed = _draw_scalar(self.wind_mps, rng)
                angle = float(rng.uniform(0.0, math.tau))
                wind = (speed * math.cos(angle), speed * math.sin(angle), 0.0)
        else:
            wind = (float(self.wind_mps), 0.0, 0.0)
        return RealizedPerturbations(
            mass_scale=mass,
            friction_scale=friction,
            wind_mps=wind,
            light_scale=light,
            latency_ms=latency,
            sensor_dropout=float(self.sensor_dropout),
        )
