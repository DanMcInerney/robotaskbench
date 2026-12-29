"""Where a robot reckons it is, and the errors in that."""

from __future__ import annotations

import math

import numpy as np


class MotionError:
    """The errors of a product's own motion estimate, for a kit that makes its estimate from the true motion. They are
    drawn once an episode, since noise at each update averages away and a real estimate drifts.

    `scale_sd` is along the body, `cross_sd` across it and `turn_scale_sd` in turning. The heading's bias, `bias_sd`
    (rad/s), wanders by `bias_walk` (rad/s per root second). `noise` (a fraction of an update's distance) and
    `turn_noise` (rad per root second) are white. A product's numbers are assumed unless its sheet cites them."""

    def __init__(self, rng: np.random.Generator, *, scale_sd: float, cross_sd: float | None = None,
                 turn_scale_sd: float = 0.0, bias_sd: float = 0.0, bias_walk: float = 0.0, noise: float = 0.0,
                 turn_noise: float = 0.0):
        n = rng.standard_normal(4)
        self.rng = rng
        self.kx = 1.0 + scale_sd * float(n[0])
        self.ky = 1.0 + (scale_sd if cross_sd is None else cross_sd) * float(n[1])
        self.kturn = 1.0 + turn_scale_sd * float(n[2])
        self.bias = bias_sd * float(n[3])
        self.bias_walk, self.noise, self.turn_noise = bias_walk, noise, turn_noise

    def apply(self, dx: float, dy: float, dyaw: float, dt: float, surface: float = 1.0) -> tuple[float, float, float]:
        """What the estimate sees of one update's true motion, in the body's frame. `surface` scales the distance
        errors."""
        n = self.rng.standard_normal(4)
        self.bias += self.bias_walk * math.sqrt(dt) * float(n[0])
        kx = 1.0 + (self.kx - 1.0) * surface + self.noise * surface * float(n[1])
        ky = 1.0 + (self.ky - 1.0) * surface + self.noise * surface * float(n[2])
        dyaw_est = dyaw * self.kturn + self.bias * dt + self.turn_noise * math.sqrt(dt) * float(n[3])
        return dx * kx, dy * ky, dyaw_est


class DeadReckoning:
    """Where a robot reckons it is from the motion it measured, in the frame it started in. Its errors add up."""

    def __init__(self) -> None:
        self.x = self.y = self.yaw = 0.0

    def add(self, dx: float, dy: float, dyaw: float) -> None:
        """One update's motion in the body's frame, along the heading halfway through it. The turn is taken the short
        way round, so two compass headings may be subtracted for it."""
        dyaw = math.remainder(dyaw, math.tau)
        c, s = math.cos(self.yaw + 0.5 * dyaw), math.sin(self.yaw + 0.5 * dyaw)
        self.x += c * dx - s * dy
        self.y += s * dx + c * dy
        self.yaw = math.remainder(self.yaw + dyaw, math.tau)
