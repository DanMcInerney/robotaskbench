"""What happened in the world and when: the result's `events`, for measuring how soon a body answers. No check reads it,
it moves no score, and the agent never sees it.

It logs only what the task's own checks name, each as `{"t", "event", "entity", ...}`:
- a mover: `set_off`, `stopped`, and `turned` with its new `heading_deg` (counter-clockwise from the map's x axis) and
  `by_deg` (left positive), read over stretches of CHORD_M, so timed up to one stretch late;
- what the robot is to keep in view, and whoever it follows: `seen`, and `left_view` once no camera has seen it for
  LOST_S, timed when it was last seen;
- a `follows` check's band: `in_band`, and `left_band` in the same way;
- an object that is set going: `released`.
"""

from __future__ import annotations

import math

import numpy as np

from .checks.state import State
from .checks.trackers import SightTracker

MOVING_MPS = 0.05  # a pet's slow walk is 0.2
TURN_DEG = 30.0
CHORD_M = 0.15
LOST_S = 0.5  # out of view or of the band for this long
VIEW_M = 15.0  # how far at least the cameras look for whoever is followed: a person there is 50 pixels tall


class _Kept:
    """A fact that comes and goes. It is lost only once it has failed for LOST_S, at the time it last held."""

    def __init__(self):
        self.held = False
        self.last_t: float | None = None

    def update(self, t: float, holds: bool) -> tuple[str, float] | None:
        """("got", t) as it comes to hold, ("lost", when it last held) once it is lost."""
        if holds:
            got, self.held, self.last_t = not self.held, True, t
            return ("got", t) if got else None
        if self.held and t - self.last_t >= LOST_S - 1e-9:
            self.held = False
            return ("lost", self.last_t)
        return None


class Events:
    def __init__(self, movers: list[str], released: list[str], ctx: dict):
        """`released`: the objects that are set going. `ctx`: the referee's shared check state, which gets a sight
        tracker for whoever is followed, so that the engine traces the lines of sight to them."""
        self.rows: list[dict] = []
        self.follows = [(t.a, t.b, t.lo, t.hi) for t in ctx.get("follow", {}).values()]
        for _, b, _, _ in self.follows:
            if not any(t.entity == b for t in ctx.get("sight", {}).values()):
                far = max([VIEW_M] + [t.look_m for t in ctx["follow"].values() if t.b == b and t.look_m is not None])
                ctx.setdefault("sight", {})[(b, far, None)] = SightTracker(b, far)
        self.sight = {}  # each entity's tracker that looks farthest
        for tracker in ctx.get("sight", {}).values():
            if tracker.camera is None and not getattr(tracker, "full", False):
                if tracker.entity not in self.sight or tracker.max_m > self.sight[tracker.entity].max_m:
                    self.sight[tracker.entity] = tracker
        for tracker in ctx.get("sight", {}).values():
            if tracker.camera is None and tracker.entity not in self.sight:
                self.sight[tracker.entity] = tracker
        self.movers, self.released = list(movers), {name: False for name in released}
        self.last: dict[str, tuple[float, np.ndarray]] = {}
        self.moving: dict[str, bool] = {}
        self.heading: dict[str, float | None] = {}  # in radians; None: it has just set off
        self.anchor: dict[str, tuple[float, np.ndarray]] = {}  # where and when its current stretch began
        self.seen = {entity: _Kept() for entity in self.sight}
        self.band = {key: _Kept() for key in self.follows}
        self.t: float | None = None

    def _add(self, t: float, event: str, entity: str, **more) -> None:
        self.rows.append({"t": round(float(t), 3), "event": event, "entity": entity, **more})

    def update(self, s: State) -> None:
        if self.t is not None and s.t <= self.t:
            return
        self.t = s.t
        for name in self.movers:
            if name in s.pos:
                self._mover(name, s)
        for entity, tracker in self.sight.items():
            tracker.update(s)
            change = self.seen[entity].update(s.t, tracker.last_seen == s.t)
            if change is not None:
                self._add(change[1], "seen" if change[0] == "got" else "left_view", entity)
        for key in self.follows:
            a, b, lo, hi = key
            if a in s.pos and b in s.pos:
                change = self.band[key].update(s.t, lo <= s.gap(a, b) <= hi)
                if change is not None:
                    self._add(change[1], "in_band" if change[0] == "got" else "left_band", b, of=a)
        for name, done in self.released.items():
            if not done and name in s.pos and s.extra.get("objects", {}).get(name, {}).get("released_t") is not None:
                self.released[name] = True
                self._add(s.extra["objects"][name]["released_t"], "released", name)

    def _mover(self, name: str, s: State) -> None:
        p = np.asarray(s.pos[name], dtype=float)[:2]
        last, self.last[name] = self.last.get(name), (s.t, p.copy())
        if last is None or s.t <= last[0]:
            return
        step = p - last[1]
        moving = float(np.linalg.norm(step)) / (s.t - last[0]) > MOVING_MPS
        if moving != self.moving.get(name, False):
            self.moving[name] = moving
            if not moving:
                self._add(last[0], "stopped", name)
                return
            self.heading[name], self.anchor[name] = None, last
            self._add(last[0], "set_off", name)
        if not moving:
            return
        t0, p0 = self.anchor[name]
        chord = p - p0
        if float(np.linalg.norm(chord)) < CHORD_M:
            return
        heading, was = math.atan2(chord[1], chord[0]), self.heading[name]
        self.heading[name], self.anchor[name] = heading, (s.t, p.copy())
        if was is None:
            return  # the first stretch only gives the way it is on
        by = (heading - was + math.pi) % (2 * math.pi) - math.pi
        if abs(by) >= math.radians(TURN_DEG) - 1e-9:
            self._add(t0, "turned", name, heading_deg=round(math.degrees(heading), 1), by_deg=round(math.degrees(by), 1))

    def result(self) -> list[dict]:
        return sorted(self.rows, key=lambda row: row["t"])
