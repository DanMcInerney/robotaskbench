"""Twelve built-in data-driven multi-robot arena game templates (Phase 3.4).

Every template is a pure `ArenaRule` subclass driven solely by YAML/dict parameters on `Case.arena`:
1. `race`            — ordered checkpoints & laps, full N-place finish/progress podium
2. `relay`           — team handoff across ordered robot legs
3. `tag`             — chaser(s) tag targets by proximity/contact
4. `ctf`             — steal opponent flag & return to own base to capture
5. `sumo`            — ring push-out elimination; last standing inside wins
6. `koth`            — King of the Hill dwell scoring
7. `escort`          — escort VIP to destination vs interceptors
8. `pursuit`         — pursuer(s) catch evader(s) before limit vs evader survival
9. `shared_carry`    — cooperative multi-robot payload transport to goal
10. `cooperative_all`— team completes all declarative RTB check goals together
11. `last_standing`  — survival / fall / out-of-bounds elimination
12. `score_at_limit` — timed scoring over zones & collectibles; highest score wins
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..core.checks import State, compile_check
from .tick_api import ArenaRule, WorldContext


def _at_target(ctx: WorldContext, entity: str, target: Any, radius_m: float) -> bool:
    if isinstance(target, str) and target in ctx.world.regions:
        return ctx.inside(entity, target)
    pt = ctx.spot(target)
    return ctx.distance(entity, pt, xy=True) <= radius_m


def _dist_to_target(ctx: WorldContext, entity: str, target: Any) -> float:
    if isinstance(target, str) and target in ctx.world.regions:
        reg = ctx.world.regions[target]
        center = 0.5 * (np.asarray(reg.lo()[:2], dtype=float) + np.asarray(reg.hi()[:2], dtype=float))
        return ctx.distance(entity, center, xy=True)
    return ctx.distance(entity, ctx.spot(target), xy=True)


def _unique_top(scores: dict[str, float]) -> str:
    if not scores:
        return "draw"
    best_val = max(scores.values())
    winners = sorted(k for k, v in scores.items() if abs(v - best_val) <= 1e-6)
    return winners[0] if len(winners) == 1 else "draw"


# --------------------------------------------------------------------------- 1. race
class RaceRule(ArenaRule):
    """Ordered checkpoint race (`checkpoints`, `radius_m`, `laps`, `finish_all`)."""

    template = "race"

    def winning_time(self, ctx: WorldContext) -> float:
        finish = self.finish_t.get(self.winner())
        return ctx.t if finish is None else finish

    def on_reset(self, ctx: WorldContext) -> None:
        cps = list(self.params.get("checkpoints") or [])
        if not cps:
            raise ValueError("race arena requires non-empty `checkpoints`")
        self.laps = max(1, int(self.params.get("laps", 1)))
        self.checkpoints = cps * self.laps
        self.radius_m = float(self.params.get("radius_m", 0.6))
        self.finish_all = bool(self.params.get("finish_all", False))
        self.idx: dict[str, int] = {e: 0 for e in ctx.entities}
        self.finish_t: dict[str, float | None] = {e: None for e in ctx.entities}
        self._last_dist: dict[str, float] = {e: 0.0 for e in ctx.entities}

    def on_tick(self, ctx: WorldContext, state: State, dt: float) -> None:
        total = len(self.checkpoints)
        for e in ctx.entities:
            if self.finish_t[e] is not None:
                continue
            cur = self.idx[e]
            target = self.checkpoints[cur]
            self._last_dist[e] = _dist_to_target(ctx, e, target)
            if _at_target(ctx, e, target, self.radius_m):
                self.idx[e] = cur + 1
                ctx.emit_event("checkpoint", entity=e, checkpoint=cur, target=target)
                if self.idx[e] >= total:
                    self.finish_t[e] = round(float(ctx.t), 4)
                    ctx.emit_event("finish", entity=e, finish_t=self.finish_t[e])
        finished = [e for e, ft in self.finish_t.items() if ft is not None]
        if (self.finish_all and len(finished) == len(ctx.entities)) or (not self.finish_all and finished):
            first_t = min(self.finish_t[e] for e in finished)  # type: ignore[arg-type]
            firsts = sorted(e for e in finished if self.finish_t[e] == first_t)
            self.finish(firsts[0] if len(firsts) == 1 else "draw", ctx.t)

    def on_limit(self, ctx: WorldContext) -> None:
        if not self.done():
            self.finish(_unique_top(self.scores()), ctx.t)

    def scores(self) -> dict[str, float]:
        total = max(1, len(self.checkpoints))
        out: dict[str, float] = {}
        for e, i in self.idx.items():
            ft = self.finish_t[e]
            if ft is not None:
                # Finished racers always outrank unfinished; faster finish -> higher score
                out[e] = float(total) + 1000.0 / (1.0 + ft)
            else:
                out[e] = float(i) + 1.0 / (1.0 + self._last_dist.get(e, 1e3))
        return out

    def details(self) -> dict[str, Any]:
        return {"checkpoints_passed": dict(self.idx), "finish_t": dict(self.finish_t)}


# --------------------------------------------------------------------------- 2. relay
class RelayRule(ArenaRule):
    """Team handoff across ordered stages (`stages: [{team, entity, target, radius_m, handoff_m}]`)."""

    template = "relay"

    def on_reset(self, ctx: WorldContext) -> None:
        raw = list(self.params.get("stages") or [])
        if not raw:
            raise ValueError("relay arena requires non-empty `stages`")
        self.radius_m = float(self.params.get("radius_m", 0.6))
        self.handoff_m = float(self.params.get("handoff_m", 1.0))
        self.by_team: dict[str, list[dict[str, Any]]] = {}
        for st in raw:
            team = str(st.get("team") or ctx.entity_team.get(st["entity"], "team"))
            self.by_team.setdefault(team, []).append(st)
        self.stage_idx: dict[str, int] = {t: 0 for t in self.by_team}
        self.finish_t: dict[str, float | None] = {t: None for t in self.by_team}

    def on_tick(self, ctx: WorldContext, state: State, dt: float) -> None:
        for team, stages in self.by_team.items():
            if self.finish_t[team] is not None:
                continue
            i = self.stage_idx[team]
            st = stages[i]
            ent = st["entity"]
            rad = float(st.get("radius_m", self.radius_m))
            reached = _at_target(ctx, ent, st["target"], rad)
            if reached:
                if i + 1 < len(stages):
                    nxt_ent = stages[i + 1]["entity"]
                    hdist = float(st.get("handoff_m", self.handoff_m))
                    if ent == nxt_ent or ctx.distance(ent, nxt_ent, xy=True) <= hdist:
                        self.stage_idx[team] = i + 1
                        ctx.emit_event("handoff", team=team, from_entity=ent, to_entity=nxt_ent, stage=i)
                else:
                    self.stage_idx[team] = len(stages)
                    self.finish_t[team] = round(float(ctx.t), 4)
                    ctx.emit_event("relay_finish", team=team, finish_t=self.finish_t[team])
        done_teams = [t for t, ft in self.finish_t.items() if ft is not None]
        if done_teams:
            best = min(self.finish_t[t] for t in done_teams)  # type: ignore[arg-type]
            winners = sorted(t for t in done_teams if self.finish_t[t] == best)
            self.finish(winners[0] if len(winners) == 1 else "draw", ctx.t)

    def on_limit(self, ctx: WorldContext) -> None:
        if not self.done():
            self.finish(_unique_top(self.scores()), ctx.t)

    def scores(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for team, stages in self.by_team.items():
            ft = self.finish_t[team]
            out[team] = (len(stages) + 1000.0 / (1.0 + ft)) if ft is not None else float(self.stage_idx[team])
        return out

    def details(self) -> dict[str, Any]:
        return {"stage_idx": dict(self.stage_idx), "finish_t": dict(self.finish_t)}


# --------------------------------------------------------------------------- 3. tag
class TagRule(ArenaRule):
    """Chaser(s) tag targets by proximity or contact (`chasers`, `tag_m`, `mode: freeze|score`)."""

    template = "tag"
    full_credit_at_limit = True

    def on_reset(self, ctx: WorldContext) -> None:
        self.chasers = set(self.params.get("chasers") or [ctx.entities[0]])
        self.targets = [e for e in ctx.entities if e not in self.chasers]
        self.tag_m = float(self.params.get("tag_m", 0.55))
        self.tagged: set[str] = set()
        self.tag_counts: dict[str, int] = {e: 0 for e in ctx.entities}
        self.survival: dict[str, float] = {e: 0.0 for e in ctx.entities}

    def on_tick(self, ctx: WorldContext, state: State, dt: float) -> None:
        for e in self.targets:
            if e not in self.tagged:
                self.survival[e] += dt
        for c in sorted(self.chasers):
            for tgt in self.targets:
                if tgt in self.tagged:
                    continue
                if ctx.touching(c, tgt) or ctx.distance(c, tgt, xy=True) <= self.tag_m:
                    self.tagged.add(tgt)
                    self.tag_counts[c] += 1
                    ctx.emit_event("tagged", chaser=c, target=tgt)
        if self.targets and len(self.tagged) == len(self.targets):
            top = sorted(self.chasers, key=lambda c: (-self.tag_counts[c], c))[0]
            self.finish(top, ctx.t)

    def on_limit(self, ctx: WorldContext) -> None:
        if not self.done():
            survivors = [e for e in self.targets if e not in self.tagged]
            if survivors:
                self.finish(survivors[0] if len(survivors) == 1 else "draw", ctx.t)
            else:
                self.finish(_unique_top(self.scores()), ctx.t)

    def scores(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for e in self.tag_counts:
            if e in self.chasers:
                out[e] = float(self.tag_counts[e]) * 100.0
            else:
                out[e] = self.survival[e]
        return out

    def details(self) -> dict[str, Any]:
        return {"tagged": sorted(self.tagged), "tag_counts": dict(self.tag_counts)}


# --------------------------------------------------------------------------- 4. ctf
class CTFRule(ArenaRule):
    """Capture the Flag (`flags: {team: spot}`, `bases: {team: region_or_spot}`, `capture_m`, `score_to_win`)."""

    template = "ctf"

    def on_reset(self, ctx: WorldContext) -> None:
        self.flag_home: dict[str, np.ndarray] = {
            t: ctx.spot(sp) for t, sp in (self.params.get("flags") or {}).items()
        }
        self.bases: dict[str, Any] = dict(self.params.get("bases") or {})
        if len(self.flag_home) < 2:
            raise ValueError("ctf arena requires at least 2 entries in `flags`")
        self.capture_m = float(self.params.get("capture_m", 0.6))
        self.tag_m = float(self.params.get("tag_m", 0.5))
        self.score_to_win = int(self.params.get("score_to_win", 1))
        self.carrier: dict[str, str | None] = {t: None for t in self.flag_home}
        self.captures: dict[str, float] = {t: 0.0 for t in self.flag_home}

    def on_tick(self, ctx: WorldContext, state: State, dt: float) -> None:
        # 1. Pick up opponent flag
        for flag_team, home in self.flag_home.items():
            if self.carrier[flag_team] is None:
                for e in ctx.entities:
                    if ctx.entity_team.get(e) == flag_team:
                        continue
                    if ctx.distance(e, home, xy=True) <= self.capture_m:
                        self.carrier[flag_team] = e
                        ctx.emit_event("flag_pickup", flag_team=flag_team, carrier=e)
                        break

        # 2. Tag carrier to return flag
        for flag_team, carrier in list(self.carrier.items()):
            if carrier is None:
                continue
            for defender in ctx.teams.get(flag_team, ()):
                if ctx.touching(defender, carrier) or ctx.distance(defender, carrier, xy=True) <= self.tag_m:
                    self.carrier[flag_team] = None
                    ctx.emit_event("flag_return", flag_team=flag_team, defender=defender, carrier=carrier)
                    break

        # 3. Deliver enemy flag to own base
        for flag_team, carrier in list(self.carrier.items()):
            if carrier is None:
                continue
            carrier_team = ctx.entity_team.get(carrier)
            if carrier_team and carrier_team in self.bases:
                if _at_target(ctx, carrier, self.bases[carrier_team], self.capture_m):
                    self.captures[carrier_team] = self.captures.get(carrier_team, 0.0) + 1.0
                    self.carrier[flag_team] = None
                    ctx.emit_event("flag_capture", team=carrier_team, carrier=carrier, flag_team=flag_team)
                    if self.captures[carrier_team] >= self.score_to_win:
                        self.finish(carrier_team, ctx.t)

    def on_limit(self, ctx: WorldContext) -> None:
        if not self.done():
            self.finish(_unique_top(self.captures), ctx.t)

    def scores(self) -> dict[str, float]:
        return dict(self.captures)

    def details(self) -> dict[str, Any]:
        return {"carriers": dict(self.carrier), "captures": dict(self.captures)}


# --------------------------------------------------------------------------- 5. sumo
class SumoRule(ArenaRule):
    """Ring push-out arena (`ring_center`, `ring_radius_m` or `ring_region`); last inside ring wins."""

    template = "sumo"

    def on_reset(self, ctx: WorldContext) -> None:
        self.ring_region = self.params.get("ring_region")
        self.ring_center = ctx.spot(self.params["ring_center"]) if "ring_center" in self.params else None
        self.ring_radius_m = float(self.params.get("ring_radius_m", 1.5))
        if self.ring_region is None and self.ring_center is None:
            raise ValueError("sumo arena requires `ring_region` or `ring_center`")
        self.out_at: dict[str, float | None] = {e: None for e in ctx.entities}
        self.alive_s: dict[str, float] = {e: 0.0 for e in ctx.entities}

    def _in_ring(self, ctx: WorldContext, entity: str) -> bool:
        if self.ring_region is not None:
            return ctx.inside(entity, self.ring_region)
        assert self.ring_center is not None
        return ctx.distance(entity, self.ring_center, xy=True) <= self.ring_radius_m

    def on_tick(self, ctx: WorldContext, state: State, dt: float) -> None:
        for e in ctx.entities:
            if self.out_at[e] is not None:
                continue
            if not self._in_ring(ctx, e) or ctx.fallen(e):
                self.out_at[e] = round(float(ctx.t), 4)
                ctx.emit_event("ring_out", entity=e)
            else:
                self.alive_s[e] += dt
        remaining = [e for e, t_out in self.out_at.items() if t_out is None]
        if len(remaining) <= 1 and len(ctx.entities) > 1:
            self.finish(remaining[0] if len(remaining) == 1 else "draw", ctx.t)

    def on_limit(self, ctx: WorldContext) -> None:
        if not self.done():
            self.finish(_unique_top(self.scores()), ctx.t)

    def scores(self) -> dict[str, float]:
        # Active participants always outrank eliminated ones
        return {
            e: (1000.0 + self.alive_s[e]) if self.out_at[e] is None else self.alive_s[e]
            for e in self.alive_s
        }

    def details(self) -> dict[str, Any]:
        return {"out_at": dict(self.out_at)}


# --------------------------------------------------------------------------- 6. koth
class KothRule(ArenaRule):
    """King of the Hill (`hill_region` or `hill_spot` + `hill_radius_m`, `score_to_win`, `contested_scores`)."""

    template = "koth"

    def on_reset(self, ctx: WorldContext) -> None:
        self.hill_region = self.params.get("hill_region")
        self.hill_spot = ctx.spot(self.params["hill_spot"]) if "hill_spot" in self.params else None
        self.hill_radius_m = float(self.params.get("hill_radius_m", 1.0))
        if self.hill_region is None and self.hill_spot is None:
            raise ValueError("koth arena requires `hill_region` or `hill_spot`")
        self.score_to_win = float(self.params.get("score_to_win", 10.0))
        self.contested_scores = bool(self.params.get("contested_scores", False))
        self.dwell: dict[str, float] = {e: 0.0 for e in ctx.entities}

    def _on_hill(self, ctx: WorldContext, entity: str) -> bool:
        if self.hill_region is not None:
            return ctx.inside(entity, self.hill_region)
        assert self.hill_spot is not None
        return ctx.distance(entity, self.hill_spot, xy=True) <= self.hill_radius_m

    def on_tick(self, ctx: WorldContext, state: State, dt: float) -> None:
        occupants = [e for e in ctx.entities if self._on_hill(ctx, e)]
        if len(occupants) == 1 or (self.contested_scores and occupants):
            for e in occupants:
                self.dwell[e] += dt
        winners = sorted(e for e, sc in self.dwell.items() if sc >= self.score_to_win - 1e-9)
        if winners:
            self.finish(winners[0] if len(winners) == 1 else "draw", ctx.t)

    def on_limit(self, ctx: WorldContext) -> None:
        if not self.done():
            self.finish(_unique_top(self.dwell), ctx.t)

    def scores(self) -> dict[str, float]:
        return dict(self.dwell)


# --------------------------------------------------------------------------- 7. escort
class EscortRule(ArenaRule):
    """VIP escort (`vip`, `goal`, `radius_m`, `interceptors`, `intercept_m`, `escort_team`, `interceptor_team`)."""

    template = "escort"

    def on_reset(self, ctx: WorldContext) -> None:
        self.vip = str(self.params.get("vip") or ctx.entities[0])
        self.goal = self.params["goal"]
        self.radius_m = float(self.params.get("radius_m", 0.6))
        self.interceptors = list(self.params.get("interceptors") or [e for e in ctx.entities if e != self.vip])
        self.intercept_m = float(self.params.get("intercept_m", 0.5))
        self.escort_team = str(self.params.get("escort_team") or ctx.entity_team.get(self.vip, "escort"))
        self.interceptor_team = str(self.params.get("interceptor_team") or "interceptors")
        self._scores: dict[str, float] = {self.escort_team: 0.0, self.interceptor_team: 0.0}

    def on_tick(self, ctx: WorldContext, state: State, dt: float) -> None:
        for ic in self.interceptors:
            if ctx.touching(ic, self.vip) or ctx.distance(ic, self.vip, xy=True) <= self.intercept_m:
                self._scores[self.interceptor_team] = 1.0
                ctx.emit_event("vip_intercepted", interceptor=ic, vip=self.vip)
                self.finish(self.interceptor_team, ctx.t)
                return
        if _at_target(ctx, self.vip, self.goal, self.radius_m):
            self._scores[self.escort_team] = 1.0
            ctx.emit_event("vip_arrived", vip=self.vip, goal=self.goal)
            self.finish(self.escort_team, ctx.t)

    def on_limit(self, ctx: WorldContext) -> None:
        if not self.done():
            self._scores[self.interceptor_team] = 1.0
            self.finish(self.interceptor_team, ctx.t)

    def scores(self) -> dict[str, float]:
        return dict(self._scores)


# --------------------------------------------------------------------------- 8. pursuit
class PursuitRule(ArenaRule):
    """Pursuer catches evader before `limit_s` (`pursuers`, `evaders`, `catch_m`)."""

    template = "pursuit"
    full_credit_at_limit = True

    def on_reset(self, ctx: WorldContext) -> None:
        self.pursuers = list(self.params.get("pursuers") or [ctx.entities[0]])
        self.evaders = list(self.params.get("evaders") or [e for e in ctx.entities if e not in self.pursuers])
        self.catch_m = float(self.params.get("catch_m", 0.55))
        self.caught: set[str] = set()
        self.survival_s: float = 0.0

    def on_tick(self, ctx: WorldContext, state: State, dt: float) -> None:
        self.survival_s += dt
        for p in self.pursuers:
            for ev in self.evaders:
                if ev in self.caught:
                    continue
                if ctx.touching(p, ev) or ctx.distance(p, ev, xy=True) <= self.catch_m:
                    self.caught.add(ev)
                    ctx.emit_event("caught", pursuer=p, evader=ev)
        if self.evaders and len(self.caught) == len(self.evaders):
            self.finish(self.pursuers[0] if len(self.pursuers) == 1 else "pursuers", ctx.t)

    def on_limit(self, ctx: WorldContext) -> None:
        if not self.done():
            self.finish(self.evaders[0] if len(self.evaders) == 1 else "evaders", ctx.t)

    def scores(self) -> dict[str, float]:
        p_key = self.pursuers[0] if len(self.pursuers) == 1 else "pursuers"
        e_key = self.evaders[0] if len(self.evaders) == 1 else "evaders"
        caught_all = bool(self.evaders) and len(self.caught) == len(self.evaders)
        return {
            p_key: 1.0 if caught_all else len(self.caught) / max(1, len(self.evaders)),
            e_key: 0.0 if caught_all else 1.0,
        }


# --------------------------------------------------------------------------- 9. shared_carry
class SharedCarryRule(ArenaRule):
    """Cooperative multi-robot carry (`carriers`, `payload`, `goal`, `min_carriers`, `max_carrier_dist_m`, `radius_m`)."""

    template = "shared_carry"

    def on_reset(self, ctx: WorldContext) -> None:
        self.carriers = list(self.params.get("carriers") or ctx.entities)
        self.payload = str(self.params.get("payload") or "")
        self.goal = self.params["goal"]
        self.min_carriers = int(self.params.get("min_carriers", min(2, len(self.carriers))))
        self.max_carrier_dist_m = float(self.params.get("max_carrier_dist_m", 1.2))
        self.radius_m = float(self.params.get("radius_m", 0.6))
        self.team_name = str(self.params.get("team") or "team")
        self.coop_ticks = 0
        self.delivered = False

    def on_tick(self, ctx: WorldContext, state: State, dt: float) -> None:
        if self.payload and self.payload in state.pos:
            ref_pos = ctx.pos(self.payload)
            near_carriers = [c for c in self.carriers if ctx.distance(c, ref_pos, xy=True) <= self.max_carrier_dist_m]
            at_goal = _at_target(ctx, self.payload, self.goal, self.radius_m)
        else:
            # Virtual shared load carried at centroid of carriers when pairwise close
            pts = [ctx.pos(c)[:2] for c in self.carriers]
            centroid = np.mean(pts, axis=0)
            near_carriers = [c for c in self.carriers if float(np.linalg.norm(ctx.pos(c)[:2] - centroid)) <= self.max_carrier_dist_m]
            target_pt = ctx.spot(self.goal)[:2] if not (isinstance(self.goal, str) and self.goal in ctx.world.regions) else None
            if target_pt is not None:
                at_goal = float(np.linalg.norm(centroid - target_pt)) <= self.radius_m
            else:
                at_goal = all(ctx.inside(c, self.goal) for c in near_carriers)

        if len(near_carriers) >= self.min_carriers:
            self.coop_ticks += 1
            if at_goal:
                self.delivered = True
                ctx.emit_event("shared_delivered", carriers=near_carriers, goal=self.goal)
                self.finish(self.team_name, ctx.t)

    def scores(self) -> dict[str, float]:
        return {self.team_name: 1.0 if self.delivered else min(0.9, self.coop_ticks * 0.01)}

    def details(self) -> dict[str, Any]:
        return {"coop_ticks": self.coop_ticks, "delivered": self.delivered}


# --------------------------------------------------------------------------- 10. cooperative_all
class CooperativeAllRule(ArenaRule):
    """Cooperative team succeeds once every goal check in `goals` holds (`latch: true`, optional `require_radio`)."""

    template = "cooperative_all"

    def on_reset(self, ctx: WorldContext) -> None:
        raw_goals = list(self.params.get("goals") or [])
        if not raw_goals:
            raise ValueError("cooperative_all arena requires non-empty `goals`")
        self.latch = bool(self.params.get("latch", True))
        self.require_radio = bool(self.params.get("require_radio", False))
        self.team_name = str(self.params.get("team") or "team")
        self.checks = [compile_check(g, ctx.world) for g in raw_goals]
        self.goal_done_t: list[float | None] = [None] * len(self.checks)

    def on_tick(self, ctx: WorldContext, state: State, dt: float) -> None:
        all_now = True
        for i, chk in enumerate(self.checks):
            if self.latch and self.goal_done_t[i] is not None:
                continue
            ok = bool(chk(state))
            if ok:
                if self.goal_done_t[i] is None:
                    self.goal_done_t[i] = round(float(ctx.t), 4)
                    ctx.emit_event("goal_done", index=i)
            else:
                if not self.latch:
                    self.goal_done_t[i] = None
                all_now = False
        radio_ok = True
        if self.require_radio:
            radio_ok = ctx.radio is not None and ctx.radio.summary().get("delivered", 0) > 0
        if all_now and all(t is not None for t in self.goal_done_t) and radio_ok:
            self.finish(self.team_name, ctx.t)

    def scores(self) -> dict[str, float]:
        done_n = sum(1 for t in self.goal_done_t if t is not None)
        return {self.team_name: done_n / max(1, len(self.checks))}

    def details(self) -> dict[str, Any]:
        return {"goal_done_t": list(self.goal_done_t)}


# --------------------------------------------------------------------------- 11. last_standing
class LastStandingRule(ArenaRule):
    """Elimination survival arena (`eliminate_on_fall`, `bounds_region`, `eliminate_on_touch`)."""

    template = "last_standing"

    def on_reset(self, ctx: WorldContext) -> None:
        self.eliminate_on_fall = bool(self.params.get("eliminate_on_fall", True))
        self.bounds_region = self.params.get("bounds_region")
        self.eliminate_on_touch = bool(self.params.get("eliminate_on_touch", False))
        self.eliminated_at: dict[str, float | None] = {e: None for e in ctx.entities}
        self.alive_s: dict[str, float] = {e: 0.0 for e in ctx.entities}

    def on_tick(self, ctx: WorldContext, state: State, dt: float) -> None:
        newly_out: list[tuple[str, str]] = []
        for e in ctx.entities:
            if self.eliminated_at[e] is not None:
                continue
            if self.eliminate_on_fall and ctx.fallen(e):
                newly_out.append((e, "fallen"))
            elif self.bounds_region is not None and not ctx.inside(e, self.bounds_region):
                newly_out.append((e, "out_of_bounds"))
            elif self.eliminate_on_touch and any(ctx.touching(e, o) for o in ctx.entities if o != e):
                newly_out.append((e, "contact"))
            else:
                self.alive_s[e] += dt
        for e, why in newly_out:
            self.eliminated_at[e] = round(float(ctx.t), 4)
            ctx.emit_event("eliminated", entity=e, reason=why)
        alive = [e for e, t_out in self.eliminated_at.items() if t_out is None]
        if len(alive) <= 1 and len(ctx.entities) > 1:
            self.finish(alive[0] if len(alive) == 1 else "draw", ctx.t)

    def on_limit(self, ctx: WorldContext) -> None:
        if not self.done():
            self.finish(_unique_top(self.scores()), ctx.t)

    def scores(self) -> dict[str, float]:
        return {
            e: (1000.0 + self.alive_s[e]) if self.eliminated_at[e] is None else self.alive_s[e]
            for e in self.alive_s
        }

    def details(self) -> dict[str, Any]:
        return {"eliminated_at": dict(self.eliminated_at)}


# --------------------------------------------------------------------------- 12. score_at_limit
class ScoreAtLimitRule(ArenaRule):
    """Timed scoring arena (`zones`: [{region|spot, radius_m, points_per_s}], `collectibles`: [{spot, points, radius_m}])."""

    template = "score_at_limit"
    full_credit_at_limit = True

    def on_reset(self, ctx: WorldContext) -> None:
        self.zones = list(self.params.get("zones") or [])
        self.collectibles = [
            {
                "id": c.get("id", f"c{i}"),
                "spot": ctx.spot(c["spot"]),
                "points": float(c.get("points", 1.0)),
                "radius_m": float(c.get("radius_m", 0.5)),
                "taken": False,
            }
            for i, c in enumerate(self.params.get("collectibles") or [])
        ]
        self.pts: dict[str, float] = {e: 0.0 for e in ctx.entities}

    def on_tick(self, ctx: WorldContext, state: State, dt: float) -> None:
        for z in self.zones:
            rate = float(z.get("points_per_s", 1.0))
            target = z.get("region") if "region" in z else z["spot"]
            rad = float(z.get("radius_m", 1.0))
            for e in ctx.entities:
                if _at_target(ctx, e, target, rad):
                    self.pts[e] += rate * dt
        for c in self.collectibles:
            if c["taken"]:
                continue
            for e in ctx.entities:
                if ctx.distance(e, c["spot"], xy=True) <= c["radius_m"]:
                    c["taken"] = True
                    self.pts[e] += c["points"]
                    ctx.emit_event("collected", entity=e, collectible=c["id"], points=c["points"])
                    break

    def on_limit(self, ctx: WorldContext) -> None:
        if not self.done():
            self.finish(_unique_top(self.pts), ctx.t)

    def scores(self) -> dict[str, float]:
        return dict(self.pts)


TEMPLATES: dict[str, type[ArenaRule]] = {
    "race": RaceRule,
    "relay": RelayRule,
    "tag": TagRule,
    "ctf": CTFRule,
    "sumo": SumoRule,
    "koth": KothRule,
    "escort": EscortRule,
    "pursuit": PursuitRule,
    "shared_carry": SharedCarryRule,
    "cooperative_all": CooperativeAllRule,
    "last_standing": LastStandingRule,
    "score_at_limit": ScoreAtLimitRule,
}


def make_template(name: str, params: dict[str, Any] | None = None) -> ArenaRule:
    """Instantiate one of the 12 built-in data-driven arena game templates by name."""
    if name not in TEMPLATES:
        raise ValueError(f"unknown arena template {name!r}; available: {sorted(TEMPLATES)}")
    return TEMPLATES[name](params)
