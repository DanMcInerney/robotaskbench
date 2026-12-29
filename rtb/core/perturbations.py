"""Changes of the physics that a case asks for (`perturbations:`)."""

from __future__ import annotations

import math
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .rng import rng_stream

Scale = Annotated[float, Field(ge=0.05)]


class Perturbations(BaseModel):
    """Each is a number, or a range [min, max] that the seed draws from. The result says what was drawn."""

    model_config = ConfigDict(extra="forbid")
    mass_scale: Scale | tuple[Scale, Scale] = 1.0
    friction_scale: Scale | tuple[Scale, Scale] = 1.0
    # a speed along +x, a range of speeds in a horizontal direction that the seed draws, or [wx, wy, wz]
    wind_mps: float | tuple[float, float] | tuple[float, float, float] = 0.0

    @field_validator("*")
    @classmethod
    def _in_order(cls, given):
        if isinstance(given, tuple) and len(given) == 2 and given[0] > given[1]:
            raise ValueError(f"range {list(given)} has min > max")
        return given

    def picked(self, seed: int) -> "Perturbations":
        """These on one seed: two numbers and a wind of three. The order of the draws is part of the seed."""
        rng = rng_stream(seed, "perturbations")

        def draw(given) -> float:
            return given if isinstance(given, float) else float(rng.uniform(*given)) if given[0] < given[1] else given[0]

        mass, friction, wind = draw(self.mass_scale), draw(self.friction_scale), self.wind_mps
        if isinstance(wind, float):
            wind = (wind, 0.0, 0.0)
        elif len(wind) == 2:
            speed, angle = draw(wind), float(rng.uniform(0.0, math.tau))
            wind = (speed * math.cos(angle), speed * math.sin(angle), 0.0)
        return self.model_copy(update={"mass_scale": mass, "friction_scale": friction, "wind_mps": wind})
