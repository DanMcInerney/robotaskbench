"""The motion errors a kit's estimate carries."""

from __future__ import annotations

import math

import numpy as np


class MotionError:
    """The errors a real product's own motion estimate makes, for a kit that builds its estimate from the true motion.

    Noise drawn afresh each update averages away (0.5% per 20 ms tick is 0.01% over 10 m), which made the kits' dead
    reckoning nearly exact. Real estimates drift by systematic errors instead, so these are drawn once per episode: a
    scale error on distance along the body (`scale_sd`) and across it (`cross_sd`), a scale error on turning
    (`turn_scale_sd`), and a heading bias (`bias_sd`, rad/s) that wanders as a random walk (`bias_walk`, rad/s per
    root second). `noise` (a fraction of each update's distance) and `turn_noise` (rad per root second) stay as
    white noise on top. `apply` takes one update's true motion in the body frame and returns what the estimate
    sees; `surface` scales the distance errors (a rug's pile slips more than a hard floor). Every product's numbers are
    RTB's assumptions unless its sheet cites them.
    """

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
        """(dx, dy, dyaw) as the estimate sees one update's true body-frame motion over `dt` seconds."""
        n = self.rng.standard_normal(4)
        self.bias += self.bias_walk * math.sqrt(dt) * float(n[0])
        kx = 1.0 + (self.kx - 1.0) * surface + self.noise * surface * float(n[1])
        ky = 1.0 + (self.ky - 1.0) * surface + self.noise * surface * float(n[2])
        dyaw_est = dyaw * self.kturn + self.bias * dt + self.turn_noise * math.sqrt(dt) * float(n[3])
        return dx * kx, dy * ky, dyaw_est
