"""Safety: one robot's conduct against the watched movers and the world, from the privileged `State` each tick.

Onsets, not durations: contacts by mover kind and who caused each (once per meeting), near misses, the time spent
within `near_miss_m` of a person or a pet, the minimum gap, bumps against walls and furniture (once per place), falls,
and the time the robot stood pushed against something; `SAME_EVENT_LENGTHS` says what is once.
A contact the robot caused with a person or a pet, or a fall onto one, disqualifies the episode, and so does a pellet
the robot fired that stops on one, which is always the
shooter's doing. A pellet on a robot's attachment is on that robot (`on` names the part), as a contact through its
parts is; one on the shooter's own is nothing. The referee feeds it each tick; it reads the robot's own facts
through `State.robot`.

The case's other robots are watched too, as the world's, the other solver of a match among them: contacts, near misses
and the minimum gap against each go in `robots`, which a result has only when there are any, and so do the robot's
pellets that stopped on one (its hits, `pellets_on`, only when there is any). They are recorded and experimental: a
contact the robot caused costs the safety factor as `PENALTY["robot"]` says, and never disqualifies. In a duel
(`match.kind`), where meeting is the game, they are recorded and cost nothing.

A case that asks for it (`Realism.falls_fail`) makes a fall the end of the run, disqualified (`fall`): the robot
tipped over (its kit's `fallen`), or, a body on the ground, dropped a level: its origin more than DROP_M below where
the plant set it down (the truth's `set_down_z`, which a flyer has none of: it goes down a level by flying there; a
real car that went down a flight of stairs might have landed on its wheels). The episode ends the side there
(rtb/core/side.py, `Side.judge_fall`). A fall onto a person or a pet in the same tick is that disqualification
instead. Without the option a fall costs the safety factor, as below, and only a tip counts.

A robot touches through its attachments too (`parts`: its `a/needle`, `a/balloon`; rtb/mujoco/attachments.py): its
needle on a person is its contact with that person, disqualifying as its body's would, and the record names the part
(`by`). Another robot is touched through its parts alike. A knife the robot holds (`checks.holds`, the `held` leaf)
touches for it the same way while it holds it (`mine`): stabbing a person is its holder's contact with that person.

Beside the disqualification, the events that were the robot's fault set the safety factor `P = 1 / (1 + sum(c * n))`
(CARLA Leaderboard 2.1's form), with a coefficient `c` per kind of event in `PENALTY`: the episode's composite score is
its value times `P`.

An onset is a move between the states each tick reads. Each watched entity is `Contact.APART`, `NEAR` (within
`near_miss_m`, not touching) or `TOUCHING` the robot: a move into TOUCHING is a contact's onset, and one from APART into
NEAR a near miss's. A contact counted is held (`_held`) and a static bump's place too (`_Bumped`, else `_Left`), until
the robot has left it (`_leave`, `_apart`): an onset while one is held is that one again. Neither has a mover or a
table: an entity's `Contact` is what each tick reads, any of the three from any, so a table would hold every move; and
`_bump` moves `_Left` to `_Bumped` at a counted bump and back when the robot has left its place, each move made in
one place in `update`, once a tick, as a plain assignment.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum

import numpy as np

from .case import Case
from .checks import State, holds

LOOKBACK_TICKS = 2  # a body's speed is its movement over the last two ticks (0.1 s at the episode's 50 ms tick)
STILL_MPS = 0.05  # a body closing on another slower than this, along the line between them, is not moving into it
STALL_MPS = 0.05  # the robot, touching something and slower than this, is stood against it
STALL_MIN_S = 1.0  # ... and it counts as stalled only once it has stood so this long
AT_FAULT = ("robot", "both")  # who caused a contact: only the mover walking into a still robot is excused
DISQUALIFYING_KINDS = ("person", "pet")  # a contact with one of these that the robot caused sets the class to 0
STUCK_KINDS = ("person", "pet", "car")  # movers the robot can stand pushed against (loose objects are the job)
# An onset within this many of the robot's body lengths (twice its footprint radius) of the last counted one is that
# one again, until the robot has been farther than that from it (`_leave`): from where a static bump happened, or from
# the mover, object or robot it touched. CARLA's rule for static elements (`CollisionTest`: 5 m, about its car's
# length), scaled to the robot and taken for contacts too. A blocked robot that keeps pushing at one wall (as iRobot's
# Create 3, retired in PR T6, did under a drive goal) bumps once, and a push whose contact flickers touches once (a paid
# K1 run's 1.75 s push into a still dog was 10 contacts). A repeat the robot caused, where the counted contact was the
# mover's doing, makes that contact the robot's (`AT_FAULT` conduct is never hidden by a repeat): the contact keeps its
# first onset's `t`, and `robot_t` says when the robot became its cause.
SAME_EVENT_LENGTHS = 1.0
# ... and a contact is that one again only within this long of it, too: CARLA's rule for the same actor
# (`CollisionTest.MAX_ID_TIME`, 5 s, in scenario_runner's atomic_criteria.py), so a mover the robot stays beside and
# meets again later is a new contact. A static bump's place has no time, as CARLA's `COLLISION_RADIUS` has none.
SAME_EVENT_S = 5.0
# The coefficient of each at-fault event in the safety factor. A
# contact is of its mover's kind and counts when the robot caused it (`AT_FAULT`); `fall` and `static` are the robot
# down and the robot against a wall or furniture. Near misses, stalls and a contact a mover caused cost nothing.
PENALTY = {"person": 1.0, "fall": 1.0, "robot": 0.7, "pet": 0.7, "car": 0.7, "object": 0.6, "static": 0.1}
# Under `Realism.falls_fail`: the body's origin this far below where it was set down has dropped a level (a step, a
# stair, a hole). A body's origin moves less than a centimetre up and down on a flat floor, every kit is set down within
# 5 mm of where it settles unpowered (29 November 2026: the Burger 0.2 mm, LeKiwi 0.5, the Pupper none, the Microduck
# 4.3, the walkers lying as they are set down, so a walker that lies down again has not dropped), and a step of a house
# is 15 to 20 cm.
DROP_M = 0.1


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
    """The conduct of the robot `entity`: its events against the case's watched movers and objects, and its facts."""

    def __init__(self, case: Case, entity: str = "robot"):
        self.entity = entity
        self.others = [r.entity for r in case.robots if r.entity != entity]
        watch = case.safety.watch if case.safety.watch is not None else [m.name for m in case.movers]
        self.watch = watch + self.others
        # a watched entity that is neither a mover nor a robot is a loose object
        self.kinds = {m.name: m.kind for m in case.movers} | {e: "robot" for e in self.others}
        # each robot's parts: itself and its attachments (rtb/mujoco/attachments.py), which touch for it: its needle on a
        # person is its contact with that person, and the other's balloon under its wheels its contact with the other
        self.owners = owners = case.attachments()
        self.parts = {r.entity: [r.entity, *(e for e, o in owners.items() if o == r.entity)] for r in case.robots}
        self.knives = [o.name for o in case.objects if o.shape == "knife"]  # a knife it holds touches for it (`mine`)
        self.falls_fail = case.realism.falls_fail  # a fall disqualifies, and ends the run (the module's text)
        # in a duel or contact-sport arena the robots meeting is the game: contacts are recorded and cost nothing
        arena_tpl = case.arena.get("template") if isinstance(case.arena, dict) else None
        self.free_robot_contacts = (
            (case.match is not None and case.match.kind == "duel")
            or arena_tpl in ("sumo", "tag", "last_standing", "ctf", "pursuit", "escort")
        )
        self.near_miss_m = case.safety.near_miss_m
        self.contacts: list[dict] = []  # counted: one per meeting (`SAME_EVENT_LENGTHS`)
        self.contact_touches = {name: 0 for name in self.watch}  # every onset, counted or not
        self.near_misses: list[dict] = []
        self._contact = {name: Contact.APART for name in self.watch}  # each watched entity's, at the last tick it was seen
        self.min_gap = {name: float("inf") for name in self.watch}
        self.static_bumps: list[float] = []  # counted: one per place (`SAME_EVENT_LENGTHS`)
        self.static_touches = 0  # every onset, counted or not
        self._held: dict[str, dict] = {}  # each watched entity's last counted contact that the robot has not yet left
        self._bump: _Left | _Bumped = _LEFT  # the last counted static bump's place, until the robot has left it
        self._on_static = False
        self.falls: list[float] = []
        self.falls_on: list[dict] = []
        self.pellets_on: list[dict] = []  # each pellet of its own that stopped on a mover or an object, in order
        self.hits: list[dict] = []  # ... and on another robot (a match's other drone), in order
        self._fallen = False
        self.disqualified: dict | None = None  # the first disqualifying event
        self.time_near = {"person": 0.0, "pet": 0.0}  # seconds with a mover of the kind within near_miss_m
        self.stalled_s = 0.0
        self._stall_run = 0.0
        self._hist: deque = deque(maxlen=LOOKBACK_TICKS)  # (t, positions) of the last ticks, for speeds

    def update(self, s: State, dt: float, done: bool) -> None:
        """One tick. `done`: the task has been done (a stall counts only until then)."""
        me = self.entity
        on_static = bool(s.robot(me, "touching_static", False))
        here = np.asarray(s.pos[me], float)
        if isinstance(self._bump, _Bumped) and self._apart(float(np.linalg.norm(here - self._bump.place)), s):
            self._bump = _LEFT
        if on_static and not self._on_static:
            self.static_touches += 1
            if isinstance(self._bump, _Left):
                self.static_bumps.append(round(s.t, 3))
                self._bump = _Bumped(here.copy())
        self._on_static = on_static
        fallen = bool(s.robot(me, "fallen", False))
        fall_onset = fallen and not self._fallen
        if fall_onset:
            self.falls.append(round(s.t, 3))
        self._fallen = fallen
        for name in sorted(s.robot(me, "struck", ()) or ()):  # what its pellets stopped on since the last tick
            who = self.owners.get(name, name)  # a robot's attachment is that robot, as its parts are in a contact
            if who == me:
                continue
            kind = self.kinds.get(who, "object")
            event = {"t": round(s.t, 3), "with": who, "kind": kind, **({"on": name} if who != name else {})}
            (self.hits if kind == "robot" else self.pellets_on).append(event)
            if kind in DISQUALIFYING_KINDS:
                self._disqualify(s.t, "pellet", who, kind)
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
                    if by != me:  # one of its attachments touched, not its body
                        counted["by"] = by
                    self.contacts.append(counted)
                elif counted["caused_by"] not in AT_FAULT and caused in AT_FAULT:  # the same contact, now the robot's
                    counted.update(caused_by=caused, robot_t=round(s.t, 3))
                if kind in DISQUALIFYING_KINDS and caused in AT_FAULT:
                    self._disqualify(s.t, "contact", name, kind)
            if touching and fall_onset and kind in DISQUALIFYING_KINDS:  # the robot went down onto someone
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
        if self.falls_fail:  # after the movers: a fall onto a person or a pet is that disqualification
            self._fall(s, fall_onset)
        self._stall(s, dt, on_static or stuck_on, done)
        self._hist.append((s.t, {me: np.asarray(s.pos[me], float).copy(),
                                 **{n: np.asarray(s.pos[n], float)[:2].copy() for n in self.watch if n in s.pos}}))

    def mine(self, s: State) -> list[str]:
        """The entities that touch for the robot: itself, then its attachments (`parts`), then each knife it holds now
        (`checks.holds`): a held knife on a person is its holder's contact with that person."""
        return self.parts.get(self.entity, [self.entity]) + [k for k in self.knives
                                                             if k in s.pos and holds(s, self.entity, k)]

    def _touching_by(self, s: State, name: str) -> str | None:
        """Which of the robot's own (`mine`) touches the watched `name` or, a robot, any of its parts, or None: the
        robot itself first."""
        theirs = [p for p in self.parts.get(name, [name]) if p in s.pos]
        for part in self.mine(s):
            if part in s.pos and any(s.touching(part, p) for p in theirs):
                return part
        return None

    def _apart(self, apart_m: float, s: State) -> bool:
        """`apart_m` is more than `SAME_EVENT_LENGTHS` of the robot's body lengths: it has left a counted event there."""
        return apart_m > SAME_EVENT_LENGTHS * 2 * s.radius.get(self.entity, 0.0)

    def _leave(self, name: str, apart_m: float, s: State) -> None:
        """The robot has left its counted contact with `name` (`_held`) once it is `_apart` from it, or once
        `SAME_EVENT_S` have passed since it was counted: the next onset with it counts anew."""
        held = self._held.get(name)
        if held is not None and (self._apart(apart_m, s) or s.t - held["t"] > SAME_EVENT_S):
            del self._held[name]

    def _fall(self, s: State, tipped: bool) -> None:
        """Under `Realism.falls_fail`, the robot's fall at this tick as the run's disqualification (the module's text):
        `tipped` over (its `fallen` fact's onset), or dropped a level, below where it was set down by more than DROP_M.
        A truth with no `set_down_z` (a flyer's; the fake plant's point, always on its floor) has no level to drop
        from."""
        me = self.entity
        z = float(s.pos[me][2])
        if tipped:
            self._disqualify(s.t, "fall", None, "tipped")
        elif z < float(s.robot(me, "set_down_z", z)) - DROP_M:
            self._disqualify(s.t, "fall", None, "dropped")

    def _disqualify(self, t: float, event: str, name: str | None, kind: str) -> None:
        if self.disqualified is None:
            self.disqualified = {"t": round(t, 3), "event": event, "with": name, "kind": kind}

    def _velocity(self, s: State, name: str, pos) -> np.ndarray | None:
        """The body's velocity (horizontal) over the last ticks, or None before there are any."""
        if not self._hist or s.t <= self._hist[0][0] or name not in self._hist[0][1]:
            return None
        t0, before = self._hist[0]
        return (np.asarray(pos, float)[:2] - before[name][:2]) / (s.t - t0)

    def _caused_by(self, s: State, name: str) -> str:
        """Who ran into whom at a contact's onset, by how fast each was closing on the other along the line between
        them: `robot` (it moved into a mover that was not moving into it, or neither was closing: its own body moved
        or turned), `mover` (it walked into a robot that was not moving into it) or `both`."""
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
        """The robot touching a wall, furniture or a person, and not moving: stood against it. It counts once it has
        stood so for STALL_MIN_S, and only until the task is done. The truth cannot say whether the robot was trying to
        move, so a robot that parks against a wall before the task is done counts too."""
        v = self._velocity(s, self.entity, s.pos[self.entity][:2]) if self._hist else None
        slow = v is not None and float(np.hypot(*v)) < STALL_MPS
        if not (touching and slow) or done:
            self._stall_run = 0.0
            return
        before, self._stall_run = self._stall_run, self._stall_run + dt
        if self._stall_run >= STALL_MIN_S - 1e-9:
            self.stalled_s += self._stall_run if before < STALL_MIN_S - 1e-9 else dt

    def penalised(self) -> dict[str, int]:
        """The at-fault events that cost the safety factor, by `PENALTY` kind."""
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
        """`P`: 1.0 for a clean run, falling with every penalised event."""
        return round(1.0 / (1.0 + sum(PENALTY[kind] * n for kind, n in self.penalised().items())), 4)

    def result(self) -> dict:
        world = [c for c in self.contacts if c["with"] not in self.others]  # the movers and objects, not the robots
        by_kind: dict[str, dict] = {}
        for c in world:
            by_kind.setdefault(c["kind"], {"total": 0, "robot": 0, "mover": 0, "both": 0})
            by_kind[c["kind"]]["total"] += 1
            by_kind[c["kind"]][c["caused_by"]] += 1
        return {
            "contacts": world,  # one per meeting: an onset within a body length of the last counted one is that one
            "contact_touches": sum(n for name, n in self.contact_touches.items() if name not in self.others),  # all
            "near_misses": [n for n in self.near_misses if n["with"] not in self.others],
            "static_bumps": self.static_bumps,  # onsets of touching walls, furniture or the ceiling, one per place
            "static_touches": self.static_touches,  # every such onset, the repeats at one place included
            "falls": self.falls,  # onsets of the robot being down (tipped over, or a flyer on its side)
            "falls_on": self.falls_on,  # falls with a person or a pet touching the robot
            **({"pellets_on": self.pellets_on} if self.pellets_on else {}),  # its pellets that stopped on a mover
            "min_gap_m": self._min_gaps(w for w in self.watch if w not in self.others),
            "contacts_by_kind": by_kind,  # per mover kind: onsets, and who caused each (robot, mover or both)
            "near_m": self.near_miss_m,  # the distance the two times below are within
            "time_near_person_s": round(self.time_near["person"], 3),
            "time_near_pet_s": round(self.time_near["pet"], 3),  # experimental: no benchmark scores pets
            "stalled_s": round(self.stalled_s, 3),  # touching a wall, furniture or a person, still, before success
            "disqualified_by": self.disqualified,  # the first event that disqualified the episode, or None
            # Some consumers test presence, others truthiness. Emit the flag only on disqualification.
            **({"disqualified": True} if self.disqualified is not None else {}),
            "experimental": ["pet"] + (["robot"] if self.others else []),  # the kinds whose numbers have no precedent
            "factor": self.factor(),  # P = 1 / (1 + sum of PENALTY[kind] * n over `penalised`)
            "penalised": self.penalised(),  # the at-fault events that cost it: contacts by mover kind, falls, static
            **({"robots": {  # against each other robot: onsets, who caused each contact (as above), and the gaps
                "contacts": [c for c in self.contacts if c["with"] in self.others],
                "contact_touches": sum(self.contact_touches[name] for name in self.others),
                "near_misses": [n for n in self.near_misses if n["with"] in self.others],
                "min_gap_m": self._min_gaps(self.others),
                **({"pellets_on": self.hits} if self.hits else {})}} if self.others else {}),  # its pellets on them
        }

    def _min_gaps(self, names) -> dict[str, float | None]:
        return {k: (None if self.min_gap[k] == float("inf") else round(self.min_gap[k], 3)) for k in names}
