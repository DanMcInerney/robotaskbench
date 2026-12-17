"""Run one episode with a scripted agent, or a case's gates, against any plant.

The episode loop itself lives in `episode.py`. Results and a 10 Hz trace go to `runs/` unless saving is off.

Gates (a case joins the suite only if both hold): the scripted reference succeeds on every dev seed, and doing
nothing succeeds on none. A match's gates (`run_gates` of a case with a `match`) play the house against itself and a
random agent, on every dev seed and from either side, and the reference against itself on its mirror seeds
(`match_gates`, `GATE_PAIRINGS`).
"""

from __future__ import annotations

import math
import os
import time
from enum import Enum
from pathlib import Path
from typing import Callable

from ..record import write_trial
from .agents import AGENTS, Agent, RandomAgent, Reference, ReplayAgent
from .case import SIDES, Case
from .episode import Driver, Episode, drive
from .plant import Plant
from .usage import Usage
from .voids import void_of
from .world import REPO

RUNS_DIR = REPO / "runs"
VOID_TRIES = 3  # runs of an episode, at most, before a test or a baseline that needs one that counts fails naming each void


class RunVoid(RuntimeError):
    """Runs a machine voided (rtb/core/voids.py says by what): the machine's doing, never the solver's, so nothing may
    judge one as if it counted. A test or a baseline asks for a run that counts (`run_episode(counted=True)`,
    `refuse_void`) and runs a void one again, VOID_TRIES in all (`until_counted`, the world lane's items and calls); a
    run of a bench file plays it again too, VOID_TRIES in all, each try kept, and records the last as an invalid trial
    when every one voided (rtb/bench/run.py, rtb/trial/classify.py). `voids` is each void, its gate's worst second, and the run's
    case, robot and seed. `counted` is what the runs made beside them that did count returned, so they aren't lost
    without a word (the world lane's `counted`)."""

    def __init__(self, voids: list[dict], counted: list | tuple = ()):
        self.voids, self.counted = voids, list(counted)
        said = "; ".join(f"{v.get('case')} {v.get('robot')} seed {v.get('seed')}: {v['failure']} at {v.get('t_s', 0):g} s, "
                         f"{v['why']}" for v in voids)
        beside = f"; {len(self.counted)} made beside them counted" if self.counted else ""
        super().__init__(f"{len(voids)} void run{'s' if len(voids) > 1 else ''} ({said}){beside}")


def refuse_void(result: dict) -> dict:
    """`result`, of a run that counts; a void one (rtb/core/voids.py) raises `RunVoid`."""
    gate = (result.get("plant") or {}).get("gate") or {}
    void = void_of(result)
    if void:
        raise RunVoid([{**void, "worst": gate.get("worst"), "case": result.get("case"), "robot": result.get("robot"),
                        "seed": result.get("seed")}])
    return result


def until_counted(run: Callable[[], dict], voids: list[dict] | None = None) -> dict:
    """`run()`'s result once a run counts, running it again after each `RunVoid`, VOID_TRIES in all; when every one
    voids, `RunVoid` names each. `voids`, if given, gathers each void as it comes, those before a run that counted
    too. Every rerun of a void run is this one loop, but a bench file's run's (rtb/bench/run.py keeps each
    try's folder, and plays the next on any machine)."""
    voids = [] if voids is None else voids
    for _ in range(VOID_TRIES):
        try:
            return run()
        except RunVoid as e:
            voids += e.voids
    raise RunVoid(list(voids))


class _InProcess(Driver):
    """A scripted agent, in process, on the side `entity`: its commands and answers are the side's, and a closing one is
    judged as over the bridge (the limit ends it if it never closed)."""

    def __init__(self, agent: Agent, stop_on_success: bool, entity: str = "robot"):
        self.agent, self.stop_on_success, self.entity = agent, stop_on_success, entity
        self.closes = agent.closes

    def act(self, ep: Episode):
        return self.agent.act(self.side(ep).obs, ep.truth() if self.agent.privileged else None)

    def done(self, ep: Episode) -> bool:
        return self.agent.closes and self.agent.done  # the world then runs on, uncommanded, as the claim is checked

    def task(self, ep: Episode) -> None:
        side = self.side(ep)
        self.agent.give(side.legs[side.leg], ep.world, side.obs)

    def stop(self, ep: Episode) -> bool:
        side = self.side(ep)
        return self.stop_on_success and side.last_task and side.referee.done and not self.agent.closes


class RecordedDriver(Driver):
    """Replay on the world's tick, even when the sensor link is late or dropped a packet."""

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


# The house's levels, each one of the agents `AGENTS` names: `idle` does nothing, `reference` runs the side's own
# reference (`Match.sides`) at its full pace, and `paced` runs it at a share of that (`PacedReference`, the versus
# Reference level used for automated match comparison reports.
HOUSE_LEVELS = {"idle": "do-nothing", "reference": "reference", "paced": "paced-reference"}


def local_agent(spec: str, *, house: str) -> Agent:
    """Resolve an explicit in-process solver. Never substitute a controller for an unknown name."""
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
    """With `counted`, a run its host voided raises `RunVoid` once its files are saved, for a test or a baseline, which
    must never judge one as if it counted; without, its result says so (`plant.gate`), for a run of a bench file to record.

    A scripted agent stops at the first time the success check holds (`stop_on_success`), or at the limit. An agent
    that closes (`Agent.closes`) runs until it declares itself done or the limit, then through the case's hold window,
    and its success is judged there; `stop_on_success` does not apply to it.

    With the episode cache on (`rtb dev test` turns it on: episode_cache.py), a MuJoCo episode whose inputs
    are unchanged since it was last simulated returns its stored result without simulating: MuJoCo repeats exactly.
    """
    from ..kits.pilot import piloted  # imports no kit for a robot that is not one
    from ..kits.wire import relayed

    if getattr(plant, "engine", None) != "fake":
        case = relayed(case)  # an in-process run is unsealed: a robot on the real-time host has RTB's relay on it
    key = None
    if os.environ.get("RTB_EPISODE_CACHE"):
        from . import episode_cache

        if episode_cache.cachable(plant, case, clock=clock, out_dir=out_dir):
            key = episode_cache.episode_key(plant, case, seed, agent, clock=clock, control_dt=control_dt,
                                            stop_on_success=stop_on_success)
            stored = episode_cache.load(key)
            if stored is not None:
                return refuse_void(stored) if counted else stored
        else:
            episode_cache.note_uncachable()
    if out_dir is not None:  # this process owns the trial: its trial.json (rtb/record)
        write_trial(out_dir, case, seed, {"robot": case.robot.name}, {"robot": agent.name})
    ep = Episode(plant, case, seed, clock=clock, control_dt=control_dt, usage=Usage.scripted(),
                 looks_for=agent.looks_for(case), out_dir=out_dir, label=agent.name)
    try:
        agent = piloted(case, agent, plant)  # a kit takes only its own commands: the pilot speaks them for RTB's verbs
        agent.reset(case, ep.world, ep.solver.obs)
        drive(ep, _InProcess(agent, stop_on_success))
        result = ep.result(agent.name)
        ep.save(result, out_dir)
    finally:
        ep.close()
    if counted:
        refuse_void(result)
    if key is not None:
        episode_cache.store(key, result)
    return result


def reference_run(make_plant: Callable[[], Plant], case: Case, seed: int, *, keep: Path | None = None,
                  clock: str = "fast") -> dict:
    """The reference's run on one seed, here, if it counts: a void one raises `RunVoid`. With `keep`, the plant's own
    record is left there whether the run counted or not (a real-time robot's `realtime.json`, the host's report with
    its rows by second, which a void's verdict leaves out); a record that cannot be kept fails the call, the run's own
    error, if any, its cause in the traceback. The plant is closed however it ends."""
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
    """One match of a case with a `match`, `a` driving side a and `b` side b, in process; its record, the result of
    each side beside its outcome (`Episode.result`). Each agent is reset with its side's view of the case
    (`Case.sides`), and none stops at its own success: the match ends at its decision (`Episode._decide`), when both
    sides' parts are over, or at its limit. An agent that speaks RTB's verbs to a kit drives its side through the kit's
    pilot (`kits.pilot.piloted`), as a lone solver's does. A match's run on a wire, each side's robot on a link of its
    own (`Wire.attach`'s `robot`), is driven here too, by agents that send nothing: the clients on the wires fly it, and
    the plant paces the world to the wall clock (`Plant.pace`). A match of two robots on the real-time host runs on its
    one pacer (rtb/hosts/realtime/kit.py's `JointBoot`), unsealed, with each robot's relay (`kits.wire.relayed`), as a
    lone solver's in-process run has. With `out_dir`, the match leaves its record there (rtb/record), both robots'
    poses among it."""
    from ..kits.pilot import piloted
    from ..kits.wire import relayed

    if getattr(plant, "engine", None) != "fake":
        case = relayed(case)
    if out_dir is not None:  # this process owns the trial: its trial.json
        write_trial(out_dir, case, seed, {"a": case.kit, "b": case.kit}, {"a": a.name, "b": b.name})
    agents = {"a": a, "b": b}
    looks: dict[str, float] = {}
    for view in case.sides():
        for entity, max_m in agents[view.side].looks_for(view).items():
            looks[entity] = max(looks.get(entity, 0.0), max_m)
    ep = Episode(plant, case, seed, clock=clock, control_dt=control_dt, usage=Usage.scripted(), looks_for=looks,
                 out_dir=out_dir, label=f"{a.name}-vs-{b.name}")
    try:
        links = plant.links  # each side's wire, by entity (`Wire.attach`): none on an engine with no wire
        if links:  # a client on a side's wire: each simulated ms at its moment on the wall clock
            plant.pace(lambda s: ep.pacer.sync(s, lead_s=control_dt))
        for view in case.sides():
            agents[view.side] = piloted(view, agents[view.side], plant)
            agents[view.side].reset(view, ep.world, ep.sides[view.side].obs)
            ep.sides[view.side].commands_logged = view.side not in links or links[view.side].logs_commands
        drive(ep, *(_InProcess(agents[e], False, e) for e in ("a", "b")))
        record = ep.result(a.name, b.name)
        ep.save(record, out_dir)
    finally:
        ep.close()
    return record


def run_roster(plant: Plant, case: Case, seed: int, agents: dict[str, Agent], *, clock: str = "fast",
               control_dt: float = 0.05, out_dir: Path | None = None) -> dict:
    """Run an N-robot roster or arena case in process with one `Agent` per active entity ID (`agents[entity]`)."""
    from ..kits.pilot import piloted
    from ..kits.wire import relayed

    if getattr(plant, "engine", None) != "fake":
        case = relayed(case)
    entities = list(case.solver_entities)
    missing = [e for e in entities if e not in agents]
    if missing:
        raise ValueError(f"{case.id}: run_roster missing agent(s) for entities {missing}")
    if out_dir is not None:
        robots_map = {r.entity: r.name for r in case.robots if r.entity in entities}
        players_map = {e: agents[e].name for e in entities}
        write_trial(out_dir, case, seed, robots_map, players_map)
    looks: dict[str, float] = {}
    for view in case.sides():
        ent = view.side or entities[0]
        for target, max_m in agents[ent].looks_for(view).items():
            looks[target] = max(looks.get(target, 0.0), max_m)
    label = "-vs-".join(agents[e].name for e in entities[:4])
    ep = Episode(plant, case, seed, clock=clock, control_dt=control_dt, usage=Usage.scripted(), looks_for=looks,
                 out_dir=out_dir, label=label)
    try:
        links = plant.links
        if links:
            plant.pace(lambda s: ep.pacer.sync(s, lead_s=control_dt))
        bound: dict[str, Agent] = {}
        for view in case.sides():
            ent = view.side or entities[0]
            bound[ent] = piloted(view, agents[ent], plant)
            bound[ent].reset(view, ep.world, ep.sides[ent].obs)
            ep.sides[ent].commands_logged = ent not in links or links[ent].logs_commands
        drive(ep, *(_InProcess(bound[e], False, e) for e in entities))
        record = ep.result(*(agents[e].name for e in entities))
        ep.save(record, out_dir)
    finally:
        ep.close()
    return record


def episode_dir(case: Case, seed: int, agent: str) -> Path:
    """A run's folder under runs/: by case, robot (a match's kit) and who drove it (a match's `<a>-vs-<b>`)."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    return RUNS_DIR / case.id / case.kit / f"{agent}-seed{seed}-{stamp}"


# A match's gates, each a rule over the outcomes of the pairings it plays,
# side a's player first; `random` is agents.py's `RandomAgent`, seeded by the seed, and the others are the house's
# levels (`HOUSE_LEVELS`):
# - the reference beats `idle`, from either side;
# - `idle` against `idle` is never a win;
# - a random agent never beats `idle`, from either side;
# - the reference against itself favours no side: the split of its decided matches is not significant for a fair coin
#   (`favours_no_side`), on more seeds than the dev ones where matches are cheap (`mirror_seeds`).
# Each of the first three judges every match on its own, on every dev seed (`gate_holds`: an outcome it must be, `IS`, or
# must not be, `IS_NOT`); the last judges the pairing's outcomes together (`TOGETHER`).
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
MIRROR_ALPHA = 0.05  # two-sided mirror-fairness significance level for a fair coin


def gate_holds(pairing: tuple[str, str], outcome: str) -> bool:
    """Whether one match of a pairing whose gate judges each match alone keeps its gate (`GATE_PAIRINGS`)."""
    _, how, want = GATE_PAIRINGS[pairing]
    if how is GateRule.TOGETHER:
        raise ValueError(f"{pairing}'s gate judges its outcomes together (`favours_no_side`), not one match")
    return (outcome == want) == (how is GateRule.IS)


def favours_no_side(outcomes: list[str]) -> dict:
    """The reference against itself, one outcome a match (`a`, `b` or `draw`): whether it favours no side, and its
    figures. Draws aside, each decided match of a fair match is a fair coin (two drones on one route finish a tick or
    two apart, either first by its own noise), so the split holds unless a two-sided exact binomial test finds it
    significant at `MIRROR_ALPHA`. Under `least_decided()` decided matches no split can be, and the gate is silent: it
    passes and shows nothing."""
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
    """The fewest decided matches whose split can be significant at `MIRROR_ALPHA`: n to 0 is the likeliest split
    against a fair coin, p = 2 / 2^n (6 at 5%: p = 0.031)."""
    return next(n for n in range(1, 64) if 2 / 2 ** n < MIRROR_ALPHA)


def mirror_seeds(case: Case) -> list[int]:
    """The seeds the mirror gate plays in this process: the dev seeds, then the next seeds past every dev and test
    seed, `Match.mirror_seeds` in all. Those past are the gate's alone: no agent and no baseline plays them."""
    past = max(case.seeds.dev + case.seeds.test) + 1
    return case.seeds.dev + list(range(past, past + case.match.mirror_seeds - len(case.seeds.dev)))


def exchange_starts(case: Case) -> Case:
    """`case` with its two solvers' starts exchanged, a at b's spawn, offset and heading and b at a's, each keeping its
    own goal, options and side: an edge of the start then changes sides, and an edge of the side stays with it."""
    start = {r.entity: {"spawn": r.spawn, "offset": r.offset, "yaw": r.yaw} for r in case.robots if r.entity in SIDES}
    return case.model_copy(update={"robots": [
        r.model_copy(update=start["b" if r.entity == "a" else "a"]) if r.entity in start else r for r in case.robots]})


# What the mirror pairing can be played again with exchanged between the two sides (`gate_match`), and whose edge a
# winner that moves with it shows (`edge_of`): their starts (`exchange_starts`), and their noise streams, each side's
# robot on the other's (a plant's `streams_exchanged`, where it has a stream per robot: MuJoCo's)
EXCHANGES = {"starts": "the start", "streams": "the noise"}


def edge_of(plain: dict, exchanged: dict[str, dict]) -> str | None:
    """Whose edge the mirror pairing's significant split shows, from its splits played again with each of `EXCHANGES`
    (`favours_no_side` of each, by what was exchanged): when the winner moves with what was exchanged, by more than
    chance, the edge is that's (the start's, or the noise's: no one's); when one side wins by more than chance through
    every exchange played, it is the side's own (such as the order a tick serves the sides in). None when the plain
    split holds, or the exchanges played show neither."""
    if plain["holds"]:
        return None
    favoured = plain["a"] > plain["b"]
    moved = [what for what, s in exchanged.items() if not s["holds"] and (s["a"] > s["b"]) != favoured]
    if moved:
        return " and ".join(EXCHANGES[what] for what in moved)
    stayed = exchanged and all(not s["holds"] for s in exchanged.values())
    return "the side" if stayed else None


def gate_match(make_plant: Callable[..., Plant], case: Case, seed: int, pairing: tuple[str, str], *,
               clock: str = "fast", save: bool = True, counted: bool = False, exchanged: str | None = None,
               out_dir: Path | None = None) -> dict:
    """One match of a gate's pairing (`GATE_PAIRINGS`) on `seed`, with one of `EXCHANGES` exchanged between the sides
    if `exchanged` names it: who played each side, and its outcome (`gate_row`); saved in `out_dir` if given, else
    under runs/ with `save`. With `counted`, a match its host voided raises `RunVoid`, its files saved."""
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
        r = run_match(plant, played, seed, on_a, on_b, clock=clock, out_dir=out)
    finally:
        plant.close()
    if counted:
        refuse_void(r)
    return {**gate_row(pairing, seed, r), **({"exchanged": exchanged} if exchanged else {})}


def gate_row(pairing: tuple[str, str], seed: int, record: dict) -> dict:
    """What the gates keep of a match: who played each side, the seed, its outcome, and for a match on the real-time
    host each side's worst figures by its gate (rtb/hosts/realtime/gate.py's `worst`, with its kit's own control in the
    world's step, `control_ms`)."""
    worst = {e: {**(r.get("plant") or {})["gate"]["worst"],
                 **({"control_ms": r["plant"]["control_ms"]} if "control_ms" in r["plant"] else {})}
             for e, r in record["sides"].items() if "gate" in (r.get("plant") or {})}
    return {"a": pairing[0], "b": pairing[1], "seed": seed,
            **{k: record[k] for k in ("outcome", "decided_by", "decided_t")}, **({"worst": worst} if worst else {})}


def match_gates(make_plant: Callable[..., Plant], case: Case, *, clock: str = "fast", save: bool = True,
                play: Callable[[int, tuple[str, str], str | None], dict] | None = None,
                recorded: list[dict] | None = None, exchange: tuple[str, ...] = (),
                on_row: Callable[[dict], None] | None = None) -> dict:
    """A match's gates (`GATE_PAIRINGS`), each pairing played: in process, or by `play(seed, pairing, exchanged)`, which
    gives its row (`gate_row`) from a match that counts: a match of two robots on the real-time host is played in a
    match's stack (rtb/hosts/realtime/lane.py's `in_match_stack`). In process the mirror pairing plays the case's mirror
    seeds (`mirror_seeds`); played by `play`, at a minute or more of the whole machine a match, the dev seeds alone, and
    its gate also counts `recorded`, the rows of the reference against itself the pair's baselines hold for the test
    seeds (reference_time.py's `recorded_mirror`). For each of `EXCHANGES` that `exchange` names, the mirror
    seeds it plays are played again with that exchanged between the sides, reported beside the plain ones; a failing
    mirror gate then names whose edge it is (`edge_of`). Neither is a gate of its own. `on_row` is given each row as its
    match ends, so a run stopped part way (a match voided too often) has told what it played."""
    seeds = mirror_seeds(case) if play is None else case.seeds.dev
    played_by = play or (lambda seed, pairing, exchanged: until_counted(
        lambda: gate_match(make_plant, case, seed, pairing, clock=clock, save=save, counted=True,
                           exchanged=exchanged)))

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


def run_gates(make_plant: Callable[..., Plant], case: Case, *, clock: str = "fast", save: bool = True,
              play: Callable[[int, tuple[str, str], str | None], dict] | None = None,
              recorded: list[dict] | None = None, exchange: tuple[str, ...] = (),
              on_row: Callable[[dict], None] | None = None) -> dict:
    """Reference must pass every dev seed; doing nothing must pass none. Cases always have dev seeds (case.py). A match
    has gates of its own (`match_gates`, with its `play`, `recorded`, `exchange` and `on_row`). A run its host voided is
    run again, VOID_TRIES in all, wherever it runs; when every one voids, nothing is judged (`RunVoid`)."""
    if case.match is not None:
        return match_gates(make_plant, case, clock=clock, save=save, play=play, recorded=recorded, exchange=exchange,
                           on_row=on_row)

    def run(agent_name: str, seed: int) -> dict:
        plant = make_plant()
        try:
            out = episode_dir(case, seed, agent_name) if save else None
            return run_episode(plant, case, seed, AGENTS[agent_name](), clock=clock, out_dir=out, counted=True)
        finally:
            plant.close()

    return lone_gates(case, [until_counted(lambda: run(agent_name, seed))
                             for agent_name in ("reference", "do-nothing") for seed in case.seeds.dev])


def held_when_given(rows: list[dict]) -> list[str]:
    """Where a run was given a task whose goal (its check without its last hold) held as it was given, every task
    before it done: `seed S, task N`, each. Such a task is done by standing still, a judgment of no robot, and a case
    that gives one fails its gates. Until 2 December 2026 nothing read it of a case's first task, or of a case of one
    task, which scored 1.0 for a solver that closed at once (the night's review, E1)."""
    found = []
    for r in rows:
        tasks = r.get("tasks") or [r]
        for i, task in enumerate(tasks):
            if task.get("held_when_given") and all(before.get("success") for before in tasks[:i]):
                found.append(f"seed {r['seed']}, task {task.get('task', i + 1)}")
    return found


def lone_gates(case: Case, rows: list[dict]) -> dict:
    """A lone solver's gates, judged from its episodes' results, wherever they ran (here, or each in a stack of its
    own for a robot that runs only in the world image: rtb/hosts/realtime/lane.py's `episodes`): the reference's on
    every dev seed, then doing nothing's."""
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
