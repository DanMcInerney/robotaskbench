"""One physics step for robots whose kits have different ones, such as a 2 ms TurtleBot3 with a 5 ms LeKiwi: the
greatest common divisor of theirs, each robot's controls running every so many of it, and one `<option>` from all of
theirs, the strictest of each. Robots of one kit keep their own, bit for bit.
"""

from __future__ import annotations

import math

import mujoco

_MIN_DT_US = 100  # the shortest step: kits whose steps share no divisor get this one
_INTEGRATORS = [mujoco.mjtIntegrator.mjINT_IMPLICITFAST, mujoco.mjtIntegrator.mjINT_IMPLICIT,
                mujoco.mjtIntegrator.mjINT_RK4, mujoco.mjtIntegrator.mjINT_EULER]  # the first that any kit has: the
# implicit ones hold stiff damped servos beside fast flyers
_LARGEST = ("cone", "iterations", "ls_iterations", "noslip_iterations", "ccd_iterations", "impratio")  # elliptic is 1
_SMALLEST = ("tolerance", "ls_tolerance", "noslip_tolerance")  # but 0, which is none
_FLAGS = ("enableflags", "disableflags")


def common_step(steps_s: list[float]) -> tuple[float, list[int]]:
    """The physics step, and how many of it each robot's own is."""
    if len(set(steps_s)) == 1:
        return steps_s[0], [1] * len(steps_s)
    us = [round(s * 1e6) for s in steps_s]
    base = max(math.gcd(*us), _MIN_DT_US)
    return base / 1e6, [max(1, round(n / base)) for n in us]


def options_of(spec: mujoco.MjSpec) -> dict:
    return {name: getattr(spec.option, name) for name in ("integrator", *_LARGEST, *_SMALLEST, *_FLAGS)}


def reconcile(spec: mujoco.MjSpec, kits: list[dict]) -> None:
    """Gives `spec` the strictest of the kits' `options_of`."""
    o = spec.option
    o.integrator = next(i for i in _INTEGRATORS if any(kit["integrator"] == i for kit in kits))
    for name in _LARGEST:
        setattr(o, name, max(kit[name] for kit in kits))
    for name in _SMALLEST:
        if some := [kit[name] for kit in kits if kit[name] > 0]:
            setattr(o, name, min(some))
    o.enableflags, o.disableflags = 0, kits[0]["disableflags"]  # a feature that any kit has on is on
    for kit in kits:
        o.enableflags |= kit["enableflags"]
        o.disableflags &= kit["disableflags"]
