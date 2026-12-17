"""What happened in the world and when, from the truth alone: the result's `events`.

A measurement, as the result's `motion` is: no check reads it, and it moves no verdict and no score. It is for whoever
measures how long a body took to answer what the world did (reaction-time analysis): the time from an event here
to the body's first fitting move, read from the run's poses. A case whose difficulty is the delay between seeing and
acting is read by it. The agent never sees it: it is in the result, with the rest of the truth.

The referee feeds it every tick (`Events.update`), whatever is being evaluated, and it logs for what the task's own
checks name and nothing else, so a case that names no mover and sets nothing going has no events:

- **a mover a check names** (the person followed, the thing sought, whoever crosses the way): `set_off` when it starts
  to move and `stopped` when it stands, moving being faster than MOVING_MPS between two ticks (a crossing begins at
  its mover's `set_off`); and `turned` when its way has turned TURN_DEG or more from the way it was on, with the new
  heading (`heading_deg`, counter-clockwise from the map's x axis) and how far it turned (`by_deg`, left positive).
  Its way is read over stretches of CHORD_M, not tick by tick, so a centimetre's wobble is no turn, and a turn is
  timed at the start of the first stretch on the new way: up to one stretch's walking late (0.15 s at 1 m/s, 0.75 s
  for a dog at 0.2). A mover that steps aside for the robot (up to 0.6 m off its line, rtb/actors/yielding.py) has
  turned its way as far as the truth goes, and is logged so.
- **what the task has the robot keep in view** (an `in_view` check's entity, and whoever a `follows` names, looked for
  as far as VIEW_M): `seen` when one of the robot's cameras first sees it, `left_view` when none has for LOST_S (at the
  time it was last seen, so a blink is no event), and `seen` again. A robot with no camera has neither.
- **a `follows` check's band:** `in_band` when the robot comes into the band of the one it follows, `left_band` when it
  has been out of it for LOST_S (at the time it left), `in_band` when it is back.
- **an object that is set going** (`ObjectSpec.velocity`): `released`, when the engine says it was.

Each event is `{"t", "event", "entity"}` with its own further keys, in the order they happened.
"""

from __future__ import annotations

import math

import numpy as np

from .checks.state import State
from .checks.trackers import SightTracker

MOVING_MPS = 0.05  # a mover moves when faster than this between two ticks (a pet's slow walk is 0.2)
TURN_DEG = 30.0  # its way has turned when its heading is this far from the one it was on
CHORD_M = 0.15  # a mover's way is read over stretches this long
LOST_S = 0.5  # out of view, or out of the band, once it has been for this long
VIEW_M = 15.0  # how far the cameras are asked to look for whoever is followed (a person there is 50 pixels tall)


class _Kept:
    """A fact that holds or does not, read each tick, with its last change debounced: it is lost only once it has
    failed for LOST_S, at the time it last held."""

    def __init__(self):
        self.held = False
        self.last_t: float | None = None  # when it last held

    def update(self, t: float, holds: bool) -> tuple[str, float] | None:
        """("got", t) the tick it comes to hold, ("lost", when it last held) once it has failed for LOST_S."""
        if holds:
            got, self.held, self.last_t = not self.held, True, t
            return ("got", t) if got else None
        if self.held and t - self.last_t >= LOST_S - 1e-9:
            self.held = False
            return ("lost", self.last_t)
        return None


class Events:
    def __init__(self, movers: list[str], released: list[str], ctx: dict):
        """`movers`: the case's movers the task's checks name; `released`: its objects that are set going; `ctx`: the
        referee's shared check state, whose follow and sight trackers say what is followed and looked for. Whoever is
        followed is looked for too, by a sight tracker put in `ctx` here, so the engine traces the lines of sight to
        them (`Referee.sighted`)."""
        self.rows: list[dict] = []
        self.follows = [(t.a, t.b, t.lo, t.hi) for t in ctx.get("follow", {}).values()]
        for _, b, _, _ in self.follows:
            if not any(t.entity == b for t in ctx.get("sight", {}).values()):
                ctx.setdefault("sight", {})[(b, VIEW_M, None)] = SightTracker(b, VIEW_M)
        self.sight = {}  # per entity, the tracker that looks farthest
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
        self.heading: dict[str, float | None] = {}  # the way each mover is on (radians); None: just set off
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
            return  # the first stretch after it set off: the way it is on
        by = (heading - was + math.pi) % (2 * math.pi) - math.pi
        if abs(by) >= math.radians(TURN_DEG) - 1e-9:
            self._add(t0, "turned", name, heading_deg=round(math.degrees(heading), 1), by_deg=round(math.degrees(by), 1))

    def result(self) -> list[dict]:
        return sorted(self.rows, key=lambda row: row["t"])
