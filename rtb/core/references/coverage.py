"""The coverage reference: sweeps a region in lanes, keeping clear of what the layout puts at the robot's height.

`CoverageReference` is a `RouteReference` that drives the graph to the region and sweeps it.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from ...moves import no_move
from .. import categories
from ..footprints import Footprints, obstacle_polygons
from .route import Leg, RouteReference

# On a real clock the reference runs on the world's thread, which waits for it, and so do the robot's answers. Cut and
# ordered all at once at `via`, the house's lanes took 1 to 4 s, and the Microduck's world ran 2.3 to 4.7 s late; cut
# and ordered 4 ms a tick, the Burger's first act still took 19 to 24 ms where `via` is its spawn, with 2 ms to spare
# before an answer is late (rtb/robots/turtlebot3/realtime.py, wait_ms; 6 November 2026). So the lanes are cut at
# `reset`, before the episode's first step, and ordered from `via` a question to the footprints a tick (a way, or one
# k's detours).
ASKS = 1  # the order's questions a tick
AHEAD = 2  # waypoints the path holds before a tick's own (`RouteReference._step`), which passes one at the most
ORDER_MARGIN_M = 1e-6  # how far `_ordering`'s quick distance may be from `np.linalg.norm`'s, at the most
BLOCK_KEYS = {"kind", "region", "via", "lane_m", "clear_m", "top_m", "sweep", "flight", "hold_max_s", "look_m"}
FLIGHT_KEYS = {"z", "lane_m", "clear_m"}


def unknown_coverage_names(case, world) -> list[str]:
    """What a coverage `reference` block names that the world lacks (its region and its `via` spot), and any key it has that
    the reference doesn't read: a misspelt `lane_m` would take its default, unnoticed."""
    ref = case.reference
    missing = [] if ref.get("region") in world.regions else [f"reference region {ref.get('region')}"]
    if ref.get("via") not in world.spots:
        missing.append(f"reference via spot {ref.get('via')}")
    missing += [f"reference key {key}" for key in set(ref) - BLOCK_KEYS]
    return missing + [f"reference flight key {key}" for key in set(ref.get("flight") or ()) - FLIGHT_KEYS]


@dataclass(frozen=True)
class ToVia:
    """On the route to `via` (`CoverageReference`)."""


@dataclass(frozen=True)
class Ordering:
    """Sweeping, the lanes' pieces still being put in order onto the path by `order` (`CoverageReference._ordering`)."""

    order: Iterator


@dataclass(frozen=True)
class Ordered:
    """Sweeping, every piece on the path (`CoverageReference`)."""


_STAGE_NEXT: dict[type, frozenset[type]] = {ToVia: frozenset({Ordering}), Ordering: frozenset({Ordered}),
                                             Ordered: frozenset()}


class CoverageReference(RouteReference):
    """Cleans a region: walks the graph to `via`, then sweeps the region in lanes `lane_m` apart along its long side,
    skipping the parts of each lane that come within the robot's radius plus `clear_m` of anything solid at the
    robot's height (the layout's obstacles), and visiting the lane pieces nearest first.

    The lanes are cut into pieces at `reset`, for the kit's footprint radius (at `via` again, for a robot of another
    radius in the truth), and ordered from `via` on, `ASKS` questions to the footprints a tick, the first piece all at
    `via`, and the next all at once only if the robot would otherwise reach the path's end. That changes only when the
    work is done: the waypoints, and each tick's commands, are those of cutting and ordering them all at `via`. The
    questions are asked in arrays (`Footprints.clear_each`, `free_each`), with `clear`'s and `free`'s answers.

    Its `stage` goes `ToVia`, on the route to `via`, then `Ordering`, sweeping the lanes while their pieces are put in
    order onto the path, then `Ordered`, sweeping with every piece on it. The route's `leg` is DONE at `via`, UNSENT
    again for the lanes, and DONE at their end.

    A flyer sweeps with the block's `flight` in place of its floor values: it flies the lanes at `z`, `lane_m` apart (its
    swath is wider), and keeps `clear_m` from the footprint of anything from the floor up to its height, since its
    height sensors would read the top of a piece of furniture as the floor.

    Case block: reference: {kind: coverage, region: <region>, via: <spot>, lane_m: 0.22, clear_m: 0.06, top_m: 0.15,
                            sweep: long | x | y,   (the direction lanes run; default the region's long side)
                            flight: {z: 1.2, lane_m: 0.54, clear_m: 0.2}}   (needed when a body of the case flies)
    """

    @classmethod
    def prepare(cls, case, world):
        """The layout's footprints (footprints.py's, once a process), before the episode's first step."""
        obstacle_polygons(case, world)

    def reset(self, case, world, obs):
        ref = dict(case.reference)
        self.lane_m = float(ref.get("lane_m", 0.22))
        self.sweep_clear, self.top_m = float(ref.get("clear_m", 0.06)), float(ref.get("top_m", 0.15))
        cruise = {}
        self.flies = "base.flight" in categories.declared(case.robot.name)
        if self.flies:
            fly = ref["flight"]
            self.lane_m, self.sweep_clear = float(fly["lane_m"]), float(fly["clear_m"])
            self.top_m = float(fly["z"]) + self.sweep_clear
            cruise = {"z": fly["z"]}
        self.sweep = ref.get("sweep", "long")
        self.case, self.world = case, world
        self.region = world.region(ref["region"])
        route = {"kind": "route", "goal": ref["via"], **cruise,
                 **{k: ref[k] for k in ("hold_max_s", "look_m") if k in ref}}
        super().reset(case.model_copy(update={"reference": route}), world, obs)
        self._polys = self._obstacles()
        self._cut_radius, self._pieces = None, None
        radius = categories.footprint_radius(case.robot.name)
        if radius is not None:
            self._cut(radius)  # before the episode's first step: no tick waits for it
        self.stage: ToVia | Ordering | Ordered = ToVia()

    @property
    def swept(self) -> bool:
        """Whether it has reached `via` and is sweeping the lanes."""
        return not isinstance(self.stage, ToVia)

    def act(self, obs, truth=None):
        if isinstance(self.stage, ToVia) and not self.path:  # at the via spot: the lanes, in order from where it stands
            radius = truth.radius.get("robot", 0.2) if truth is not None else 0.2
            polys, keep, pieces = self._cut(radius)
            here = truth.pos["robot"][:2].copy() if truth is not None else np.asarray(obs["pose"][:2], float)
            self.held_s, self.path = 0.0, []
            self._to(Leg.UNSENT)
            self._to_stage(Ordering(self._ordering(list(pieces), here, polys, keep)))
        if isinstance(self.stage, Ordering):
            self._extend(self.stage.order)
        return super().act(obs, truth)

    def _to_stage(self, stage: Ordering | Ordered) -> None:
        if type(stage) not in _STAGE_NEXT[type(self.stage)]:
            raise no_move(f"{type(self).__name__}.stage", self.stage, stage)
        self.stage = stage

    def _finish(self):
        """The end of a route: at the via spot, a hold before the lanes; at the lanes' end, a flyer lands where it is
        (hovering on, it drifts into whatever is near), any other body holds."""
        return [{"verb": "land"}] if self.flies and self.swept else super()._finish()

    def _obstacles(self) -> Footprints:
        """Footprints of what the robot could hit near the region."""
        lo, hi = np.array(self.region.min[:2], float), np.array(self.region.max[:2], float)
        reach = 3.0  # only obstacles near the region matter: the sweep never leaves it by more than a detour
        return Footprints([q for q in obstacle_polygons(self.case, self.world, z_range=(0.02, self.top_m))
                           if (q.min(0) <= hi + reach).all() and (q.max(0) >= lo - reach).all()])

    def _way(self, p, q, polys: Footprints, keep):
        """Waypoints from p to q: straight if that is clear, else through the first clear detour point, else None;
        returned by a generator that yields after each question it asks the footprints (the straight way, then each
        k's three detours)."""
        straight = polys.clear_each(p, q, keep)[0]
        yield
        if straight:
            return []
        d = (q - p) / (np.linalg.norm(q - p) + 1e-9)
        n = np.array([-d[1], d[0]])
        bases = np.array([p, q, (p + q) / 2])
        for k in (1, -1, 2, -2, 3, -3, 4, -4):
            m = bases + n * k * self.lane_m
            clear = np.flatnonzero(polys.clear_each(np.concatenate([[p] * 3, m]), np.concatenate([m, [q] * 3]), keep)
                                   .reshape(2, 3).all(0))  # p to m, and m to q
            yield
            if len(clear):
                return [m[clear[0]]]
        return None

    def _cut(self, radius):
        """(footprints, keep, the lanes' pieces) for a robot of `radius`, cut again only for another radius."""
        if radius != self._cut_radius:
            self._cut_radius, self._pieces = radius, self._cutting(radius)
        return self._pieces

    def _cutting(self, radius):
        """The lanes cut into the pieces clear of the obstacles: (footprints, keep, pieces): keep, the distance the
        robot's centre keeps from them; each piece, its two ends."""
        polys, keep = self._polys, radius + self.sweep_clear
        lo, hi = np.array(self.region.min[:2], float), np.array(self.region.max[:2], float)
        long_x = (hi - lo)[0] >= (hi - lo)[1] if self.sweep == "long" else self.sweep == "x"
        a, b = (0, 1) if long_x else (1, 0)  # sweep along axis a, step across axis b
        inset = min(radius, (hi - lo)[b] / 2 - 1e-3)
        offsets = np.arange(lo[b] + inset, hi[b] - inset + 1e-6, self.lane_m)
        pieces = []
        for c in offsets:
            ts = np.arange(lo[a] + inset, hi[a] - inset + 1e-6, 0.02)
            pts = [np.array([t, c]) if long_x else np.array([c, t]) for t in ts]
            free = polys.free_each(np.array(pts), keep).tolist()
            start = None
            for i, f in enumerate(free + [False]):
                if f and start is None:
                    start = i
                elif not f and start is not None:
                    if i - 1 - start >= 5:  # at least 10 cm long
                        pieces.append((pts[start], pts[i - 1]))
                    start = None
        return polys, keep, pieces

    def _extend(self, order: Iterator):
        """The order onto the path, `ASKS` of its questions a tick, and all it takes while the path holds fewer than
        `AHEAD` waypoints, so the robot never reaches the path's end before the order's: at `via`, and if the robot
        outruns the order. What was sent stays sent: the route's `leg` is of `path[0]`, which this leaves as it is."""
        asked = 0
        while len(self.path) < AHEAD or asked < ASKS:
            try:
                piece = next(order)
            except StopIteration:
                self._to_stage(Ordered())
                return
            if piece is None:  # a question asked
                asked += 1
                continue
            self.path += piece

    def _ordering(self, pieces, here, polys, keep):
        """The pieces in order, each the waypoints to it and along it, yielding None after each question asked of the
        footprints (`_way`): of the pieces left, the end nearest where the last one ended that the robot can reach
        without touching anything (a detour costs 0.5 m more), the first of equals in the pieces' order; when none can
        be, what is left is skipped. A cost is never less than its end's distance, so the ends are tried nearest first
        (by a quick distance, `ORDER_MARGIN_M` from the true one at the most), until the best is nearer."""
        ends = np.array([e for piece in pieces for e in piece], float).reshape(-1, 2)  # piece i's at 2i and 2i + 1
        while pieces:
            rough = np.hypot(*(ends - here).T)
            best = None  # (cost, place, piece, first, last, detour)
            for k in np.argsort(rough, kind="stable").tolist():
                if best is not None and rough[k] > best[0] + ORDER_MARGIN_M:
                    break
                i = k // 2
                first, last = pieces[i] if k % 2 == 0 else pieces[i][::-1]
                d = np.linalg.norm(first - here)
                if best is not None and d > best[0]:  # no nearer: no cheaper
                    continue
                via = yield from self._way(here, first, polys, keep)
                if via is not None and (best is None or (d + 0.5 * len(via), k) < best[:2]):
                    best = (d + 0.5 * len(via), k, i, first, last, via)
            if best is None:
                return
            _, _, i, first, last, via = best
            pieces.pop(i)
            ends = np.delete(ends, (2 * i, 2 * i + 1), 0)
            yield [np.array([*m, np.nan]) for m in via] + [np.array([*first, np.nan]), np.array([*last, np.nan])]
            here = last
