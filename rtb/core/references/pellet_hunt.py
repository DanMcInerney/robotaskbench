"""The pellet hunt's reference: the house's
hunter, flying the hunt's stages on the truth, as the other references do, through the kit's pilot. (The balloon
duel's is `hunt`, rtb/core/references/hunt.py.)

It flies to the nearer supply pad in a straight line at its cruise height, lands on it and waits until the pad has
loaded it (its fact `rounds`, rtb/mujoco/supply.py). Then it goes for the other drone (`target`): to a point FIRE_M
short of it on the line between them, facing it. A target on the ground (below LOW_M) is shot from the ground: the
hunter lands there, where its level barrel, 2.5 cm up, meets the target's hit sphere, 0.07 m about a body 1.25 cm up,
almost dead centre. A target in the air is shot from a hover at its height, AIR_FIRE_M from it, and met halfway: the
hunter flies to its own half of that gap about the two drones' midpoint, so two hunters closing on each other stop
together, where chasing the point short of where the other was left the one that replanned last still flying, and the
side the start favoured won each seed (the reference against itself, before this: a, a, a). Before a ground shot
the hunter turns, hovering, until it faces the target within YAW_OK (the pilot's own arrival allows 0.1 rad, 12 cm
off at FIRE_M), and it fires only when its barrel's line passes within AIM_M of the target's centre, the BB's drop
counted (`on_line`); a ground shot that does not line up is flown again. After a shot it waits REFIRE_S; a hit ends
the match, a miss is tried again, and an empty magazine sends it back to a pad. It replans whenever the target has
moved MOVED_M from where it aimed.

Its phases: START, TO_PAD (flying to the pad), LANDING (on it, until loaded; START again if it stands
15 s unserved), then APPROACH (to the shooting point), TURN (square to the target), GROUND_AIM (landed) or AIR_AIM
(hovering), FIRED (REFIRE_S, then the same aim again, or START when the magazine is empty). From APPROACH on, an empty
magazine is START (but while FIRED), and a target moved or an aim not lined up within RETRY_S is APPROACH again. Each
phase's RETRY_S counts from its entry, but AIR_AIM's, which counts from TURN's (`KEEPS_SINCE`). START, TO_PAD and
LANDING are `Stock`'s, held in `Stocking`; the rest are `Hunt`'s, held in `Hunting`, which holds where the target was
when the shooting point was planned and whether it is shot from the ground. `_to` makes every move, against `_NEXT`.

Case block: reference: {kind: pellet_hunt, pads: [<object>, ...], target: <robot entity>, z: <cruise height>}
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass

import numpy as np

from ...moves import no_move
from ..agents import Agent

FIRE_M = 1.2  # a ground shot's range
AIR_FIRE_M = 1.5  # an air shot's
LOW_M = 0.15  # a target whose body is below this is on the ground
AIM_M = 0.04  # the barrel's line within this of the target's centre (its hit sphere is 0.0685 m)
YAW_OK = 0.01  # rad: how square it faces the target before a ground shot's landing
K_YAW = 1.5  # 1/s: its fine turn's rate per radian
REFIRE_S = 0.6  # after a shot, before the next look
MOVED_M = 0.5  # the target has moved this far from where it was aimed at: aim again
RETRY_S = 6.0  # an aim that has not lined up by then is flown again
BB_SPEED = 42.0  # m/s: about the muzzle speed (crazyflie.launcher.MUZZLE_SPEED, less a fast burst's chill)
MUZZLE = (0.020, 0.0, 0.012)  # the barrel's mouth in the body frame (crazyflie.plant.MUZZLE)
G = 9.81
FIRE = {"verb": "set_param", "name": "launcher.fire", "value": 1}


def unknown_pellet_hunt_names(case, world) -> list[str]:
    """What a pellet hunt block names that the case lacks: its pads (the case's objects) and its target (a robot)."""
    ref = case.reference
    objects = {o.name for o in case.objects}
    missing = [f"reference pad {p}" for p in ref.get("pads", []) if p not in objects]
    if not ref.get("pads"):
        missing.append("reference pads (give at least one)")
    if ref.get("target") not in {r.entity for r in case.robots}:
        missing.append(f"reference target {ref.get('target')} (a robot)")
    return missing


def on_line(me: np.ndarray, yaw: float, target: np.ndarray, aim_m: float = AIM_M) -> bool:
    """Whether a BB fired now, level along the heading `yaw` from the mouth of a drone at `me`, passes within `aim_m`
    of `target`'s centre, ahead of it, its drop on the way counted."""
    c, s = math.cos(yaw), math.sin(yaw)
    mouth = np.asarray(me, float) + np.array([c * MUZZLE[0], s * MUZZLE[0], MUZZLE[2]])
    d = np.asarray(target, float) - mouth
    along = c * d[0] + s * d[1]
    if along <= 0.2:
        return False
    lateral = -s * d[0] + c * d[1]
    drop = 0.5 * G * (along / BB_SPEED) ** 2
    return math.hypot(lateral, d[2] + drop) < aim_m


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class Stock(enum.Enum):
    """The pellet hunter's phases on its way to rounds, held in `Stocking` (the module's text)."""

    START = enum.auto()
    TO_PAD = enum.auto()
    LANDING = enum.auto()


class Hunt(enum.Enum):
    """The pellet hunter's phases with rounds, held in `Hunting` (the module's text)."""

    APPROACH = enum.auto()
    TURN = enum.auto()
    GROUND_AIM = enum.auto()
    AIR_AIM = enum.auto()
    FIRED = enum.auto()


_S, _H = Stock, Hunt
_NEXT: dict[Stock | Hunt, frozenset[Stock | Hunt]] = {
    _S.START: frozenset({_S.TO_PAD}),
    _S.TO_PAD: frozenset({_S.LANDING}),
    _S.LANDING: frozenset({_H.APPROACH, _S.START}),
    _H.APPROACH: frozenset({_H.TURN, _H.APPROACH, _S.START}),
    _H.TURN: frozenset({_H.GROUND_AIM, _H.AIR_AIM, _H.APPROACH, _S.START}),
    _H.GROUND_AIM: frozenset({_H.FIRED, _H.APPROACH, _S.START}),
    _H.AIR_AIM: frozenset({_H.FIRED, _H.APPROACH, _S.START}),
    _H.FIRED: frozenset({_H.GROUND_AIM, _H.AIR_AIM, _H.APPROACH, _S.START}),
}
# The moves that keep the time the phase before was entered, where every other move takes its own: TURN to AIR_AIM,
# so an air aim's RETRY_S counts from the start of the turn before it. It looks unintended (a long turn leaves the aim
# no time to fire), and it is kept as main behaves. With it emptied, cv-hunt's dev seeds 0 to 2 gave the same command
# logs as main and tests/test_versus_hunt.py and test_versus_launcher.py passed; its test seeds were not run, and no
# test compares the versus baselines. Kept as-is for deterministic reproducibility.
KEEPS_SINCE = frozenset({(_H.TURN, _H.AIR_AIM)})


@dataclass(frozen=True)
class Stocking:
    """START, TO_PAD or LANDING, entered at `since` (`PelletHuntReference`)."""

    phase: Stock
    since: float


@dataclass(frozen=True, eq=False)
class Hunting:
    """APPROACH, TURN, GROUND_AIM, AIR_AIM or FIRED, entered at `since`, for a shooting point planned when the target
    was at `aimed_at`, a shot from the ground if `ground`, else from the air (`PelletHuntReference`)."""

    phase: Hunt
    since: float
    aimed_at: np.ndarray
    ground: bool


class PelletHuntReference(Agent):
    """The house's hunter (see the module's text), on the side `entity`."""

    name = "reference"
    privileged = True

    def __init__(self, entity: str = "robot"):
        self.entity = entity

    def reset(self, case, world, obs):
        ref = case.reference
        if ref.get("kind") != "pellet_hunt":
            raise ValueError(f"PelletHuntReference cannot run reference kind {ref.get('kind')!r}")
        self.pads, self.target = list(ref["pads"]), ref["target"]
        self.z = float(ref.get("z", 0.6))
        self.state: Stocking | Hunting = Stocking(_S.START, 0.0)

    def act(self, obs, truth=None):
        t = float(obs["t"])
        me = np.asarray(truth.pos[self.entity], float)
        yaw = float(truth.robot(self.entity, "yaw", 0.0))
        rounds = int(truth.robot(self.entity, "rounds", 0) or 0)
        other = np.asarray(truth.pos[self.target], float)
        stopped = bool(truth.robot(self.entity, "motors_stopped", False))
        state = self.state
        phase = state.phase
        if phase is _S.START:
            pad = min(self.pads, key=lambda p: float(np.hypot(*(truth.pos[p][:2] - me[:2]))))
            p = truth.pos[pad]
            return self._to(_S.TO_PAD, t, [{"verb": "move_to_point", "x": float(p[0]), "y": float(p[1]), "z": self.z}])
        if phase is _S.TO_PAD:
            return self._to(_S.LANDING, t, [{"verb": "land"}]) if obs.get("arrived") else []
        if phase is _S.LANDING:
            if rounds > 0:
                return self._plan(t, me, other)
            if stopped and t - state.since > 15.0:  # down, but not served: off the pad
                return self._to(_S.START, t, [])
            return []
        assert isinstance(state, Hunting)
        if rounds == 0 and phase is not _H.FIRED:  # spent: back to a pad
            return self._to(_S.START, t, [])
        if float(np.linalg.norm(other - state.aimed_at)) > MOVED_M:
            return self._plan(t, me, other)
        if phase is _H.APPROACH:
            if obs.get("arrived"):
                self._to(_H.TURN, t, [])
            return []
        if phase is _H.TURN:  # square to the target, hovering, before the shot
            err = _wrap(math.atan2(other[1] - me[1], other[0] - me[0]) - yaw)
            if abs(err) < YAW_OK:
                return self._to(_H.GROUND_AIM, t, [{"verb": "land"}]) if state.ground else self._to(_H.AIR_AIM, t, [])
            if t - state.since > RETRY_S:
                return self._plan(t, me, other)
            return [{"verb": "move_by_speed", "vx": 0.0, "vy": 0.0, "vz": 0.0,
                     "yaw_rate": float(np.clip(K_YAW * err, -0.5, 0.5)), "ttl_s": 0.2}]
        if phase is _H.GROUND_AIM or phase is _H.AIR_AIM:
            ready = stopped if phase is _H.GROUND_AIM else True
            if ready and on_line(me, yaw, other):
                return self._to(_H.FIRED, t, [FIRE])
            if t - state.since > RETRY_S:
                return self._plan(t, me, other)
            if phase is _H.AIR_AIM:
                err = _wrap(math.atan2(other[1] - me[1], other[0] - me[0]) - yaw)
                vz = float(np.clip(other[2] - me[2], -0.3, 0.3))
                return [{"verb": "move_by_speed", "vx": 0.0, "vy": 0.0, "vz": vz,
                         "yaw_rate": float(np.clip(K_YAW * err, -0.5, 0.5)), "ttl_s": 0.2}]
            return []
        # FIRED
        if t - state.since < REFIRE_S:
            return []
        if rounds == 0:
            return self._to(_S.START, t, [])
        return self._to(_H.GROUND_AIM if state.ground else _H.AIR_AIM, t, [])  # the aim it fired from, again

    def _to(self, phase: Stock | Hunt, t: float, cmds: list[dict],
            aim: tuple[np.ndarray, bool] | None = None) -> list[dict]:
        """Into `phase` at `t`, sending `cmds`; a planned shooting point's `aim` (where the target was, and whether
        from the ground) comes with APPROACH, and the other hunting phases keep the one they have."""
        was = self.state
        if phase not in _NEXT[was.phase]:
            raise no_move(type(self).__name__, was.phase, phase)
        since = was.since if (was.phase, phase) in KEEPS_SINCE else t
        if isinstance(phase, Stock):
            self.state = Stocking(phase, since)
        elif aim is not None:
            self.state = Hunting(phase, since, *aim)
        else:
            assert isinstance(was, Hunting)
            self.state = Hunting(phase, since, was.aimed_at, was.ground)
        return cmds

    def _plan(self, t: float, me: np.ndarray, other: np.ndarray) -> list[dict]:
        """To the shooting point: FIRE_M (AIR_FIRE_M) short of the target on the line from it to here, facing it, at
        the cruise height for a ground shot (it lands there) or the target's own for an air shot."""
        ground = bool(other[2] < LOW_M)
        d = me[:2] - other[:2]
        n = float(np.hypot(*d))
        away = d / n if n > 1e-6 else np.array([1.0, 0.0])
        if ground:  # a target that stays: right up to it
            spot = other[:2] + away * FIRE_M
        else:  # one in the air, coming too: meet it halfway, so neither chases where the other was
            spot = (me[:2] + other[:2]) / 2 + away * (AIR_FIRE_M / 2)
        z = self.z if ground else max(0.3, float(other[2]))
        heading = math.atan2(-away[1], -away[0])
        return self._to(_H.APPROACH, t, [{"verb": "move_to_point", "x": float(spot[0]), "y": float(spot[1]), "z": z,
                                          "yaw": heading}], aim=(other.copy(), ground))
