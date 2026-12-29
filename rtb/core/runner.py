"""Run one episode with agents in this process, or a case's gates, against any plant.

A case's gates: the reference succeeds on every dev seed, doing nothing succeeds on none, and no goal holds already when
its task is given. A match's gates are `GATE_PAIRINGS`.
"""

from __future__ import annotations

import math
import time
from enum import Enum
from pathlib import Path
from collections.abc import Callable, Mapping

from ..record.inputs import write_trial
from .agents import AGENTS, Agent, RandomAgent, Reference, ReplayAgent
from .case import SIDES, Case
from .episode import Driver, Episode, drive
from .plant import Plant
from .usage import Usage
from .voids import void_of
from .world import REPO

RUNS_DIR = REPO / "runs"
VOID_TRIES = 3  # runs of an episode that must count, before giving up


class RunVoid(RuntimeError):
    """Runs a machine voided (rtb/core/voids.py). Nothing may judge one as if it counted. `counted`: what the runs
    beside them that did count returned."""

    def __init__(self, voids: list[dict], counted: list | tuple = ()):
        self.voids, self.counted = voids, list(counted)
        said = "; ".join(f"{v.get('case')} {v.get('robot')} seed {v.get('seed')}: {v['failure']} at {v.get('t_s', 0):g} s, "
                         f"{v['why']}" for v in voids)
        beside = f"; {len(self.counted)} made beside them counted" if self.counted else ""
        super().__init__(f"{len(voids)} void run{'s' if len(voids) > 1 else ''} ({said}){beside}")


def refuse_void(result: dict) -> dict:
    """`result`, or `RunVoid` when it is void."""
    gate = (result.get("plant") or {}).get("gate") or {}
    void = void_of(result)
    if void:
        raise RunVoid([{**void, "worst": gate.get("worst"), "case": result.get("case"), "robot": result.get("robot"),
                        "seed": result.get("seed")}])
    return result


def until_counted(run: Callable[[], dict], voids: list[dict] | None = None) -> dict:
    """`run()`'s first result that counts, in at most VOID_TRIES. `voids`, if given, gathers every void on the way."""
    voids = [] if voids is None else voids
    for _ in range(VOID_TRIES):
        try:
            return run()
        except RunVoid as e:
            voids += e.voids
    raise RunVoid(list(voids))


class InProcess(Driver):
    """A scripted agent on the side `entity`."""

    def __init__(self, agent: Agent, stop_on_success: bool, entity: str = "robot"):
        self.agent, self.stop_on_success, self.entity = agent, stop_on_success, entity
        self.closes = agent.closes

    def seen(self, ep: Episode) -> dict:
        return self.side(ep).obs

    def act(self, ep: Episode):
        return self.agent.act(self.seen(ep), ep.truth() if self.agent.privileged else None) or []

    def done(self, ep: Episode) -> bool:
        return self.agent.closes and self.agent.done  # the world then runs on, uncommanded, as the claim is checked

    def task(self, ep: Episode) -> None:
        side = self.side(ep)
        self.agent.give(side.legs[side.leg], ep.world, side.obs)

    def stop(self, ep: Episode) -> bool:
        side = self.side(ep)
        return self.stop_on_success and side.last_task and side.referee.done and not self.agent.closes


class RecordedDriver(Driver):
    """Replay on the world's tick, even where the sensor link was late or dropped a packet."""

    def __init__(self, agent: ReplayAgent, expected: dict, entity: str = "robot", *, until: float | None = None):
        self.agent, self.entity, self.until = agent, entity, until
        self.closed = expected.get("client_closed_t")
        self.closes = "client_closed_t" in expected or any(
            task.get("success_basis") in ("claim", "limit") for task in expected.get("tasks") or ()
        )

    def act(self, ep: Episode):
        return self.agent.act({"t": ep.t})

    def done(self, ep: Episode) -> bool:
        return self.closed is not None and ep.t >= self.closed - 1e-9

    def stop(self, ep: Episode) -> bool:
        if self.until is not None:
            return ep.t >= self.until - 1e-9
        side = self.side(ep)
        return not ep.case.is_multi_robot and not self.closes and side.last_task and side.referee.done


# `paced`: at a share of the reference's full pace
HOUSE_LEVELS = {"idle": "do-nothing", "reference": "reference", "paced": "paced-reference"}


def local_agent(spec: str, *, house: str) -> Agent:
    from ..exits import Refused

    name = spec.strip().lower()
    if name == "house":
        name = house
    elif name.startswith("house:"):
        name = name.removeprefix("house:")
    if name in ("still", "noop"):
        name = "do-nothing"
    key = HOUSE_LEVELS.get(name, name)
    if key not in AGENTS:
        raise Refused(f"unsupported in-process solver {spec!r}, choose still, auto, reference or paced")
    return AGENTS[key]()


def run_episode(
    plant: Plant,
    case: Case,
    seed: int,
    agent: Agent,
    *,
    clock: str = "fast",
    control_dt: float = 0.05,
    out_dir: Path | None = None,
    stop_on_success: bool = True,
    counted: bool = False,
) -> dict:
    """One lone solver's episode. With `counted`, a void run raises `RunVoid` once its files are saved.
    `stop_on_success` ends a scripted agent's run at its first success."""
    result = run_roster(plant, case, seed, {case.solver_entities[0]: agent}, clock=clock, control_dt=control_dt, out_dir=out_dir,
                        stop_on_success=stop_on_success)
    if counted:
        refuse_void(result)
    return result


def reference_run(make_plant: Callable[[], Plant], case: Case, seed: int, *, keep: Path | None = None,
                  clock: str = "fast") -> dict:
    """The reference's run on one seed, or `RunVoid`. With `keep`, the plant's own record is left there either way."""
    plant = make_plant()
    try:
        try:
            return run_episode(plant, case, seed, Reference(), counted=True, clock=clock)
        finally:
            if keep is not None:
                plant.save(keep)
    finally:
        plant.close()


def run_match(plant: Plant, case: Case, seed: int, a: Agent, b: Agent, *, clock: str = "fast",
              control_dt: float = 0.05, out_dir: Path | None = None) -> dict:
    return run_roster(plant, case, seed, {"a": a, "b": b}, clock=clock, control_dt=control_dt, out_dir=out_dir)


def looks_for(agents: Mapping[str, Agent], views: Mapping[str, Case]) -> dict[str, float]:
    """What the agents look for, each with the farthest any of them looks (m)."""
    looks: dict[str, float] = {}
    for entity, agent in agents.items():
        for target, max_m in agent.looks_for(views[entity]).items():
            looks[target] = max(looks.get(target, 0.0), max_m)
    return looks


def seated(ep: Episode, view: Case, agent: Agent, *, stop_on_success: bool,
           driver: type[InProcess] = InProcess) -> InProcess:
    """The agent at its side of the episode, through its robot's pilot where it has one."""
    from ..kits.pilot import piloted

    agent, side = piloted(view, agent, ep.plant), ep.sides[view.robot.entity]
    agent.reset(view, ep.world, side.obs)
    return driver(agent, stop_on_success, side.entity)


def run_roster(plant: Plant, case: Case, seed: int, agents: dict[str, Agent], *, clock: str = "fast",
               control_dt: float = 0.05, out_dir: Path | None = None, stop_on_success: bool = False,
               driver: type[InProcess] = InProcess, run: dict | None = None,
               also: Callable[[], dict] = dict) -> dict:
    """The one way an episode runs in this process, each side driven by its agent (`agents`, by entity). `also` adds to
    the result once it is over; `run` is what the `trial.json` in `out_dir` names. A client on a side's wire may drive
    it instead: the world is then paced to the wall clock."""
    from ..kits.wire import relayed

    entities = case.solver_entities
    if missing := [e for e in entities if e not in agents]:
        raise ValueError(f"{case.id}: no agent for {missing}")
    if out_dir is not None:  # this process owns the trial
        write_trial(out_dir, case, seed, {r.entity: r.name for r in case.robots}, {e: agents[e].name for e in entities},
                    run=run)
    if plant.engine != "fake":
        case = relayed(case)
    views = dict(zip(entities, case.sides(), strict=True))
    ep = Episode(plant, case, seed, clock=clock, control_dt=control_dt, usage=Usage.scripted(),
                 looks_for=looks_for(agents, views),
                 out_dir=out_dir, label="-vs-".join(agents[e].name for e in entities[:4]))
    try:
        links = plant.links  # each side's wire, by entity
        if links:  # each simulated ms then has its moment on the wall clock
            plant.pace(lambda s: ep.pacer.sync(s, lead_s=control_dt))
        drivers = []
        for entity, view in views.items():
            drivers.append(seated(ep, view, agents[entity], stop_on_success=stop_on_success, driver=driver))
            ep.sides[entity].commands_logged = entity not in links or links[entity].logs_commands
        drive(ep, *drivers)
        result = {**ep.result(*(d.agent.name for d in drivers)), **also()}
        ep.save(result, out_dir)
    finally:
        ep.close()
    return result


def episode_dir(case: Case, seed: int, agent: str) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    return RUNS_DIR / case.id / case.kit / f"{agent}-seed{seed}-{stamp}"


# How a gate judges a pairing: each match's outcome, or all of them together (`favours_no_side`).
class GateRule(Enum):
    IS = "is"
    IS_NOT = "is not"
    TOGETHER = "together"


GATE_PAIRINGS = {
    ("reference", "idle"): ("reference_beats_idle", GateRule.IS, "a"),
    ("idle", "reference"): ("reference_beats_idle", GateRule.IS, "b"),
    ("idle", "idle"): ("idle_never_wins", GateRule.IS, "draw"),
    ("random", "idle"): ("random_never_beats_idle", GateRule.IS_NOT, "a"),
    ("idle", "random"): ("random_never_beats_idle", GateRule.IS_NOT, "b"),
    ("reference", "reference"): ("reference_favours_no_side", GateRule.TOGETHER, None),
}
MIRROR = ("reference", "reference")
MIRROR_SEEDS = 12
MIRROR_ALPHA = 0.05  # two-sided


def gate_holds(pairing: tuple[str, str], outcome: str) -> bool:
    _, how, want = GATE_PAIRINGS[pairing]
    if how is GateRule.TOGETHER:
        raise ValueError(f"{pairing}'s gate judges its outcomes together (`favours_no_side`), not one match")
    return (outcome == want) == (how is GateRule.IS)


def favours_no_side(outcomes: list[str]) -> dict:
    """Whether the reference favours a side against itself, with its figures: a two-sided exact binomial test at
    `MIRROR_ALPHA`. Under `least_decided()` decided matches no split can fail, and the gate shows nothing."""
    a, b = outcomes.count("a"), outcomes.count("b")
    n = a + b
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(a, b) + 1)) / 2 ** n) if n else 1.0
    holds, can_fail = p >= MIRROR_ALPHA, n >= least_decided()
    split = f"{a} to {b} of {n} decided ({len(outcomes) - n} drawn), p = {p:.3g}"
    says = (f"{split}: silent, too few decided to show anything (under {least_decided()} no split is significant at "
            f"{MIRROR_ALPHA:g})" if not can_fail else
            f"{split}: {'favours no side' if holds else 'favours ' + ('a' if a > b else 'b')}")
    return {"holds": holds, "decided": n, "a": a, "b": b, "draws": len(outcomes) - n, "p": round(p, 4),
            "can_fail": can_fail, "says": says}


def least_decided() -> int:
    """The fewest decided matches whose split can be significant: n to 0 has p = 2 / 2^n."""
    return next(n for n in range(1, 64) if 2 / 2 ** n < MIRROR_ALPHA)


def mirror_seeds(case: Case) -> list[int]:
    """The dev seeds, then seeds past every other, which no agent ever plays: MIRROR_SEEDS in all."""
    past = max(case.seeds.dev + case.seeds.test) + 1
    return case.seeds.dev + list(range(past, past + MIRROR_SEEDS - len(case.seeds.dev)))


def exchange_starts(case: Case) -> Case:
    """`case` with its two solvers' starts exchanged, each keeping its goal and side."""
    start = {r.entity: {"spawn": r.spawn, "offset": r.offset, "yaw": r.yaw} for r in case.robots if r.entity in SIDES}
    return case.model_copy(update={"robots": [
        r.model_copy(update=start["b" if r.entity == "a" else "a"]) if r.entity in start else r for r in case.robots]})


# What the mirror pairing can be played again with exchanged: whose edge it is, if the winner moves with it (`edge_of`).
EXCHANGES = {"starts": "the start", "streams": "the noise"}


def edge_of(plain: dict, exchanged: dict[str, dict]) -> str | None:
    """Whose edge a significant split shows: what was exchanged, if the winner moves with it; or the side, if it wins
    through every exchange, as by the order in which a tick serves them. None if neither."""
    if plain["holds"]:
        return None
    favoured = plain["a"] > plain["b"]
    moved = [what for what, s in exchanged.items() if not s["holds"] and (s["a"] > s["b"]) != favoured]
    if moved:
        return " and ".join(EXCHANGES[what] for what in moved)
    stayed = exchanged and all(not s["holds"] for s in exchanged.values())
    return "the side" if stayed else None


def gate_match(make_plant: Callable[..., Plant], case: Case, seed: int, pairing: tuple[str, str], *,
               save: bool = True, counted: bool = False, exchanged: str | None = None,
               out_dir: Path | None = None) -> dict:
    """One match of a pairing on `seed`, with `exchanged`, one of `EXCHANGES`, if given."""
    if exchanged not in (None, *EXCHANGES):
        raise ValueError(f"exchange one of {list(EXCHANGES)}, not {exchanged!r}")
    plant = make_plant(**({"streams_exchanged": True} if exchanged == "streams" else {}))
    try:
        if exchanged == "streams" and not plant.streams_exchanged:
            raise ValueError(f"the {plant.engine} plant has no noise stream per robot to exchange")
        on_a, on_b = (RandomAgent(plant, seed=seed) if level == "random" else AGENTS[HOUSE_LEVELS[level]]()
                      for level in pairing)
        label = "-vs-".join(pairing) + (f"-{exchanged}-exchanged" if exchanged else "")
        out = out_dir or (episode_dir(case, seed, label) if save else None)
        played = exchange_starts(case) if exchanged == "starts" else case
        r = run_match(plant, played, seed, on_a, on_b, out_dir=out)
    finally:
        plant.close()
    if counted:
        refuse_void(r)
    return {**gate_row(pairing, seed, r), **({"exchanged": exchanged} if exchanged else {})}


def gate_row(pairing: tuple[str, str], seed: int, record: dict) -> dict:
    worst = {e: {**(r.get("plant") or {})["gate"]["worst"],
                 **({"control_ms": r["plant"]["control_ms"]} if "control_ms" in r["plant"] else {})}
             for e, r in record["sides"].items() if "gate" in (r.get("plant") or {})}
    return {"a": pairing[0], "b": pairing[1], "seed": seed,
            **{k: record[k] for k in ("outcome", "decided_by", "decided_t")}, **({"worst": worst} if worst else {})}


def match_gates(make_plant: Callable[..., Plant], case: Case, *, save: bool = True,
                play: Callable[[int, tuple[str, str], str | None], dict] | None = None,
                recorded: list[dict] | None = None, exchange: tuple[str, ...] = (),
                on_row: Callable[[dict], None] | None = None, mirrored: list[int] | None = None) -> dict:
    """A match's gates, played in process, or by `play(seed, pairing, exchanged)` where a match needs a stack of its
    own. Those are slow, so `play` takes only the dev seeds for the mirror pairing, and `recorded` adds its matches from
    the baselines. `exchange` plays the mirror seeds again with each of `EXCHANGES`. `on_row` is given each match as it
    ends. `mirrored`: the mirror pairing's seeds, in place of `mirror_seeds`."""
    seeds = mirrored or (mirror_seeds(case) if play is None else case.seeds.dev)
    played_by = play or (lambda seed, pairing, exchanged: until_counted(
        lambda: gate_match(make_plant, case, seed, pairing, save=save, counted=True, exchanged=exchanged)))

    def told(seed, pairing, exchanged):
        row = played_by(seed, pairing, exchanged)
        if on_row is not None:
            on_row(row)
        return row

    rows = [told(seed, pairing, None) for seed in case.seeds.dev for pairing in GATE_PAIRINGS if pairing != MIRROR]
    rows += [told(seed, MIRROR, None) for seed in seeds] + list(recorded or [])
    rows += [told(seed, MIRROR, what) for what in exchange for seed in seeds]
    gates: dict[str, bool] = {}
    for pairing, (gate, how, _) in GATE_PAIRINGS.items():
        if how is not GateRule.TOGETHER:
            played = [r["outcome"] for r in rows if (r["a"], r["b"]) == pairing]
            gates[gate] = gates.get(gate, True) and all(gate_holds(pairing, o) for o in played)
    plain = favours_no_side([r["outcome"] for r in rows if (r["a"], r["b"]) == MIRROR and "exchanged" not in r])
    mirror = {"played": seeds, "recorded": [r["seed"] for r in recorded or []], **plain}
    if exchange:
        swapped = {what: favours_no_side([r["outcome"] for r in rows if r.get("exchanged") == what])
                   for what in exchange}
        edge = edge_of(plain, swapped)
        mirror |= {"exchanged": swapped, "edge": edge, "says": plain["says"] + (f"; the edge is {edge}'s" if edge
                                                                                 else "")}
    gates["reference_favours_no_side"] = plain["holds"]
    return {"case": case.id, "robot": case.kit, **gates, "gates_pass": all(gates.values()), "mirror": mirror,
            "matches": rows}


LONE_GATES = ("reference", "do-nothing")


def run_gates(make_plant: Callable[..., Plant], case: Case, *, save: bool = True, **of_a_match) -> dict:
    """A case's gates. A void run is run again, VOID_TRIES in all, and then nothing is judged (`RunVoid`)."""
    if case.match is not None:
        return match_gates(make_plant, case, save=save, **of_a_match)

    def run(agent: str, seed: int) -> dict:
        plant = make_plant()
        try:
            out = episode_dir(case, seed, agent) if save else None
            return run_episode(plant, case, seed, AGENTS[agent](), out_dir=out, counted=True)
        finally:
            plant.close()

    return lone_gates(case, [until_counted(lambda: run(agent, seed))
                             for agent in LONE_GATES for seed in case.seeds.dev])


def held_when_given(rows: list[dict]) -> list[str]:
    """Where a task's goal already held as it was given: standing still does it, so its case fails its gates."""
    found = []
    for r in rows:
        tasks = r.get("tasks") or [r]
        for i, task in enumerate(tasks):
            if task.get("held_when_given") and all(before.get("success") for before in tasks[:i]):
                found.append(f"seed {r['seed']}, task {task.get('task', i + 1)}")
    return found


def lone_gates(case: Case, rows: list[dict]) -> dict:
    """A lone solver's gates, from its episodes' results."""
    ref = [r for r in rows if r["agent"] == "reference"]
    idle = [r for r in rows if r["agent"] == "do-nothing"]
    ok_ref = bool(ref) and all(r["success"] for r in ref)
    ok_idle = bool(idle) and not any(r["success"] for r in idle)
    held = held_when_given(ref)
    return {
        "case": case.id,
        "robot": case.robot.name,
        "reference_passes_all": ok_ref,
        "do_nothing_fails_all": ok_idle,
        "no_goal_held_when_given": not held,
        "held_when_given": held,
        "gates_pass": ok_ref and ok_idle and not held,
        "episodes": [
            {k: r[k] for k in ("agent", "seed", "success", "time_to_success_s", "safety", "clock", "tasks") if k in r}
            for r in rows
        ],
    }
