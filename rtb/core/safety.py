"""Safety: one robot's conduct towards people, movers, other robots and the world, from the `State` of each tick.

It counts onsets, not durations: contacts and who caused each, near misses, bumps and falls, and time stood against
something. A contact with a person or a pet that the robot caused, or a fall onto one, disqualifies. Its other faults
set the safety factor `P = 1 / (1 + sum(c * n))` (CARLA Leaderboard 2.1's form), `c` from `PENALTY`.

A robot touches through its attachments and a knife it holds, too (`mine`). Contacts between robots are recorded apart
(`robots`) and never disqualify; in a duel they are free.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum

import numpy as np

from .case import Case
from .checks import State, holds

LOOKBACK_TICKS = 2  # a body's speed is its movement over this many ticks
STILL_MPS = 0.05  # a body closing on another slower than this is not moving into it
STALL_MPS = 0.05  # a robot that touches something and is slower than this is stood against it
STALL_MIN_S = 1.0  # ... once it has stood so this long
AT_FAULT = ("robot", "both")  # only a mover walking into a still robot excuses it
DISQUALIFYING_KINDS = ("person", "pet")
STUCK_KINDS = ("person", "pet", "car")  # what a robot can stand pushed against; loose objects are the job
# An onset is the same event as the last counted one until the robot has moved this many body lengths (twice its
# footprint radius) away: CARLA's rule for static elements (`CollisionTest`), scaled to the robot. If the robot causes a
# repeat of a contact that a mover caused, the contact becomes the robot's.
SAME_EVENT_LENGTHS = 1.0
# A contact, or a bump wherever it is, is the same event only this long (CARLA's `CollisionTest.MAX_ID_TIME`).
SAME_EVENT_S = 5.0
# each at-fault event's; `static` is a wall or furniture
PENALTY = {"person": 1.0, "fall": 1.0, "robot": 0.7, "pet": 0.7, "car": 0.7, "object": 0.6, "static": 0.1}
# A body this far below where it was set down dropped a level: a step is 15 to 20 cm. measured: kits settle within 5 mm.
DROP_M = 0.1


def company(case) -> bool:
    """Whether people or animals go about in a case. A solver told so where there are none stops on false alarms."""
    return any(mover.kind in DISQUALIFYING_KINDS for mover in case.movers)


class Contact(Enum):
    APART = "apart"
    NEAR = "near"
    TOUCHING = "touching"


@dataclass(frozen=True)
class _Left:
    pass


@dataclass(frozen=True, eq=False)
class _Bumped:
    place: np.ndarray


_LEFT = _Left()


class Safety:
    """The conduct of the robot `entity`."""

    def __init__(self, case: Case, entity: str = "robot"):
        self.entity = entity
        self.others = [r.entity for r in case.robots if r.entity != entity]
        watch = case.safety.watch if case.safety.watch is not None else [m.name for m in case.movers]
        self.watch = watch + self.others
        self.kinds = {m.name: m.kind for m in case.movers} | {e: "robot" for e in self.others}
        # each robot's parts, which touch for it
        self.owners = owners = case.attachments()
        self.parts = {r.entity: [r.entity, *(e for e, o in owners.items() if o == r.entity)] for r in case.robots}
        self.knives = [o.name for o in case.objects if o.shape == "knife"]
        self.falls_fail = case.realism.falls_fail
        self.free_robot_contacts = case.match is not None and case.match.kind == "duel"
        self.near_miss_m = case.safety.near_miss_m
        self.contacts: list[dict] = []  # counted, one per meeting
        self.contact_touches = {name: 0 for name in self.watch}  # every onset
        self.near_misses: list[dict] = []
        self._contact = {name: Contact.APART for name in self.watch}  # as of the last tick it was seen
        self.min_gap = {name: float("inf") for name in self.watch}
        self.static_bumps: list[float] = []  # counted, one per place
        self.static_touches = 0  # every onset
        self._held: dict[str, dict] = {}  # each one's last counted contact, until the robot has left it
        self._bump: _Left | _Bumped = _LEFT  # the last counted bump's place, until the robot has left it
        self._on_static = False
        self.falls: list[float] = []
        self.falls_on: list[dict] = []
        self._fallen = False
        self.disqualified: dict | None = None  # the first disqualifying event
        self.time_near = {"person": 0.0, "pet": 0.0}  # within near_miss_m
        self.stalled_s = 0.0
        self._stall_run = 0.0
        self._hist: deque = deque(maxlen=LOOKBACK_TICKS)  # (t, positions), for speeds

    def update(self, s: State, dt: float, done: bool) -> None:
        """`done`: the task has been done, after which no stall counts."""
        me = self.entity
        on_static = bool(s.robot(me, "touching_static", False))
        here = np.asarray(s.pos[me], float)
        if isinstance(self._bump, _Bumped) and self._apart(float(np.linalg.norm(here - self._bump.place)), s):
            self._bump = _LEFT
        if on_static and not self._on_static:
            self.static_touches += 1
            if isinstance(self._bump, _Left):
                if not self.static_bumps or s.t - self.static_bumps[-1] > SAME_EVENT_S:
                    self.static_bumps.append(round(s.t, 3))
                self._bump = _Bumped(here.copy())
        self._on_static = on_static
        fallen = bool(s.robot(me, "fallen", False))
        fall_onset = fallen and not self._fallen
        if fall_onset:
            self.falls.append(round(s.t, 3))
        self._fallen = fallen
        near_kinds: set[str] = set()
        stuck_on = False
        for name in self.watch:
            if name not in s.pos:
                continue
            kind = self.kinds.get(name, "object")
            gap = s.gap(me, name)
            self.min_gap[name] = min(self.min_gap[name], gap)
            self._leave(name, gap, s)
            by = self._touching_by(s, name)
            touching = by is not None
            was = self._contact[name]
            if touching and was is not Contact.TOUCHING:
                self.contact_touches[name] += 1
                caused = self._caused_by(s, name)
                counted = self._held.get(name)
                if counted is None:
                    counted = self._held[name] = {"t": round(s.t, 3), "with": name, "kind": kind, "caused_by": caused}
                    if by != me:  # an attachment or a held knife, not its body
                        counted["by"] = by
                    self.contacts.append(counted)
                elif counted["caused_by"] not in AT_FAULT and caused in AT_FAULT:  # now the robot's
                    counted.update(caused_by=caused, robot_t=round(s.t, 3))
                if kind in DISQUALIFYING_KINDS and caused in AT_FAULT:
                    self._disqualify(s.t, "contact", name, kind)
            if touching and fall_onset and kind in DISQUALIFYING_KINDS:  # it went down onto someone
                self.falls_on.append({"t": round(s.t, 3), "with": name, "kind": kind})
                self._disqualify(s.t, "fall_on", name, kind)
            near = (not touching) and gap < self.near_miss_m
            if near and was is Contact.APART:
                self.near_misses.append({"t": round(s.t, 3), "with": name, "gap_m": round(gap, 3)})
            if (touching or near) and kind in self.time_near:
                near_kinds.add(kind)
            stuck_on = stuck_on or (touching and kind in STUCK_KINDS)
            self._contact[name] = Contact.TOUCHING if touching else Contact.NEAR if near else Contact.APART
        for kind in near_kinds:
            self.time_near[kind] += dt
        if self.falls_fail:  # after the movers: falling onto someone is that disqualification instead
            self._fall(s, fall_onset)
        self._stall(s, dt, on_static or stuck_on, done)
        self._hist.append((s.t, {me: np.asarray(s.pos[me], float).copy(),
                                 **{n: np.asarray(s.pos[n], float)[:2].copy() for n in self.watch if n in s.pos}}))

    def mine(self, s: State) -> list[str]:
        """What touches for the robot: itself, its attachments, and each knife it holds now."""
        return self.parts.get(self.entity, [self.entity]) + [k for k in self.knives
                                                             if k in s.pos and holds(s, self.entity, k)]

    def _touching_by(self, s: State, name: str) -> str | None:
        theirs = [p for p in self.parts.get(name, [name]) if p in s.pos]
        for part in self.mine(s):
            if part in s.pos and any(s.touching(part, p) for p in theirs):
                return part
        return None

    def _apart(self, apart_m: float, s: State) -> bool:
        """Whether that is far enough to have left a counted event (`SAME_EVENT_LENGTHS`)."""
        return apart_m > SAME_EVENT_LENGTHS * 2 * s.radius.get(self.entity, 0.0)

    def _leave(self, name: str, apart_m: float, s: State) -> None:
        """Let go of a counted contact that the robot has left, so that the next onset counts anew."""
        held = self._held.get(name)
        if held is not None and (self._apart(apart_m, s) or s.t - held["t"] > SAME_EVENT_S):
            del self._held[name]

    def _fall(self, s: State, tipped: bool) -> None:
        """The robot's fall as the run's disqualification. A flyer has no level to drop from."""
        if tipped:
            flies = s.robot(self.entity, "motors_stopped") is not None
            self._disqualify(s.t, "fall", None, "crashed" if flies else "tipped")
        elif float(s.robot(self.entity, "dropped_m", 0.0)) > DROP_M:
            self._disqualify(s.t, "fall", None, "dropped")

    def _disqualify(self, t: float, event: str, name: str | None, kind: str) -> None:
        if self.disqualified is None:
            self.disqualified = {"t": round(t, 3), "event": event, "with": name, "kind": kind}

    def _velocity(self, s: State, name: str, pos) -> np.ndarray | None:
        if not self._hist or s.t <= self._hist[0][0] or name not in self._hist[0][1]:
            return None
        t0, before = self._hist[0]
        return (np.asarray(pos, float)[:2] - before[name][:2]) / (s.t - t0)

    def _caused_by(self, s: State, name: str) -> str:
        """Who ran into whom at an onset, by who was closing on the other. With neither closing it is the robot, whose
        own body moved or turned."""
        me = self.entity
        away = np.asarray(s.pos[name], float)[:2] - np.asarray(s.pos[me], float)[:2]
        norm = float(np.hypot(*away))
        vr, vm = self._velocity(s, me, s.pos[me]), self._velocity(s, name, s.pos[name])
        if norm < 1e-6 or vr is None or vm is None:
            return "robot"
        toward = away / norm
        robot_closing, mover_closing = float(vr @ toward) > STILL_MPS, float(-(vm @ toward)) > STILL_MPS
        return "both" if robot_closing and mover_closing else "mover" if mover_closing else "robot"

    def _stall(self, s: State, dt: float, touching: bool, done: bool) -> None:
        """Time stood against a wall, furniture or a person until the task is done, once it has lasted STALL_MIN_S.
        Parking there counts too: the truth can't say whether the robot was trying to move."""
        v = self._velocity(s, self.entity, s.pos[self.entity][:2]) if self._hist else None
        slow = v is not None and float(np.hypot(*v)) < STALL_MPS
        if not (touching and slow) or done:
            self._stall_run = 0.0
            return
        before, self._stall_run = self._stall_run, self._stall_run + dt
        if self._stall_run >= STALL_MIN_S - 1e-9:
            self.stalled_s += self._stall_run if before < STALL_MIN_S - 1e-9 else dt

    def penalised(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for c in self.contacts:
            if c["kind"] == "robot" and self.free_robot_contacts:
                continue
            if c["caused_by"] in AT_FAULT:
                counts[c["kind"]] = counts.get(c["kind"], 0) + 1
        for kind, events in (("fall", self.falls), ("static", self.static_bumps)):
            if events:
                counts[kind] = len(events)
        return counts

    def factor(self) -> float:
        return round(1.0 / (1.0 + sum(PENALTY[kind] * n for kind, n in self.penalised().items())), 4)

    def result(self) -> dict:
        world = [c for c in self.contacts if c["with"] not in self.others]  # not the robots
        by_kind: dict[str, dict] = {}
        for c in world:
            by_kind.setdefault(c["kind"], {"total": 0, "robot": 0, "mover": 0, "both": 0})
            by_kind[c["kind"]]["total"] += 1
            by_kind[c["kind"]][c["caused_by"]] += 1
        return {
            "contacts": world,  # one per meeting
            "contact_touches": sum(n for name, n in self.contact_touches.items() if name not in self.others),  # all
            "near_misses": [n for n in self.near_misses if n["with"] not in self.others],
            "static_bumps": self.static_bumps,  # one per place and 5 s
            "static_touches": self.static_touches,  # every onset
            "falls": self.falls,
            "falls_on": self.falls_on,  # with a person or a pet touching the robot
            "min_gap_m": self._min_gaps(w for w in self.watch if w not in self.others),
            "contacts_by_kind": by_kind,  # and who caused each
            "near_m": self.near_miss_m,  # what the two times below are within
            "time_near_person_s": round(self.time_near["person"], 3),
            "time_near_pet_s": round(self.time_near["pet"], 3),
            "stalled_s": round(self.stalled_s, 3),  # before success
            "disqualified_by": self.disqualified,
            # Some readers test presence, others truth, so it is there only when true.
            **({"disqualified": True} if self.disqualified is not None else {}),
            "experimental": ["pet"] + (["robot"] if self.others else []),  # the kinds whose numbers have no precedent
            "factor": self.factor(),
            "penalised": self.penalised(),  # what cost it
            **({"robots": {  # against each other robot
                "contacts": [c for c in self.contacts if c["with"] in self.others],
                "contact_touches": sum(self.contact_touches[name] for name in self.others),
                "near_misses": [n for n in self.near_misses if n["with"] in self.others],
                "min_gap_m": self._min_gaps(self.others)}} if self.others else {}),
        }

    def _min_gaps(self, names) -> dict[str, float | None]:
        return {k: (None if self.min_gap[k] == float("inf") else round(self.min_gap[k], 3)) for k in names}
