"""The bench file: which robots, tasks and seeds a run plays, and who plays them.

    name: house-errands
    robots: [turtlebot3, lekiwi]                  # each lone entry runs on every one, unless it names its own
    trials:
      - case: "house@hall/0: go:kitchen, find:red_toy, dock"     # a chain's text, a listed case's id, or a file
        seeds: [0, 1, 2]                          # or `dev` (the default) or `test`: the case's own seeds
      - chains: {count: 50, seed: 7}              # drawn fresh from the worlds' vocabularies, fair for the robots
      - case: h1-find
        repeats: 2                                # each seed twice
      - match: hv-balloon                         # two players in one world, on the kit its file names
        sides: {a: solver, b: house}              # each `solver` or `house[:LEVEL]`; both orders are played
    solver:                                       # or given on the command line; `house[:LEVEL]` is RTB's own
      image: my-solver
      secrets: [ANTHROPIC_API_KEY]                # or a login of this machine's lent to its box: logins: [codex]
    conditions: {cameras: false, limit_s: 120}    # no cameras, 120 s per assignment or shared match
    pass_mark: 0.8                                # the share of the lone trials that must succeed
    budget_usd: 5.0                               # no new trial once the solvers have reported spending this much

A mission's file, a listed case's id or a chain's text is a bench of one trial, at seed 0 (`alone`). A robot that cannot
attempt a case is N/A there: planned, said and never run. A trial's id is its folder in the run's.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from ..core import compose, yamlfile
from ..core.case import SIDES, Case, load_case
from ..core.case_arg import CaseArg
from ..core.chains import TASKS, sample
from ..core.pairs import case_for, file_of, na_result, tasks_range
from ..exits import Refused
from ..exits import said as in_words

SOLVER, HOUSE = "solver", "house"  # a player's words in a file
REFERENCE = "reference"  # the house's level when none is said


class Chains(BaseModel):
    """Fair chains to draw, the same ones on every machine. `tasks`: 2, or the fewest and the most, as "2-3"."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    count: int = Field(ge=1)
    seed: int = 0
    worlds: list[str] | None = None
    tasks: tuple[int, int] = TASKS
    blocks: list[str] | None = None

    @field_validator("tasks", mode="before")
    @classmethod
    def _range(cls, tasks):
        return tasks_range(tasks)

    def draw(self, robots: list[str]) -> list[str]:
        return sample(self.count, seed=self.seed, worlds=self.worlds, robots=robots, tasks=self.tasks,
                      blocks=self.blocks, sealed=True)


class Entry(BaseModel):
    """One entry of `trials`: its one source (`case`, `chains` or `match`), and how it is played."""

    model_config = ConfigDict(extra="forbid")
    case: str | None = None
    chains: Chains | None = None
    match: str | None = None
    robots: list[str] | None = None
    seeds: Literal["dev", "test"] | list[int] = "dev"
    repeats: int = Field(default=1, ge=1)
    sides: dict[str, str] | None = None

    @model_validator(mode="after")
    def _one_source(self):
        if sum(source is not None for source in (self.case, self.chains, self.match)) != 1:
            raise ValueError("a trial entry gives `case:` (a chain's text, a listed case's id or a file), `chains:` "
                             "(drawn: {count: N, seed: S}) or `match:` (a versus case), one of the three")
        if self.match is None and self.sides is not None:
            raise ValueError("`sides` are a match's: this entry is no `match:`")
        if self.match is not None and self.robots is not None:
            raise ValueError(f"match {self.match} is played by two of the kit its file names: give it no `robots`")
        if isinstance(self.seeds, list) and (not self.seeds or len(set(self.seeds)) != len(self.seeds)):
            raise ValueError(f"`seeds` is `dev`, `test` or a list of different seeds, not {self.seeds}")
        _each_robot_once(self.robots)
        return self


def _each_robot_once(robots: list[str] | None) -> list[str] | None:
    """A robot named twice would plan one trial twice under one id."""
    if robots is not None and len(set(robots)) != len(robots):
        raise ValueError(f"`robots` names each robot once, not {robots}")
    return robots


class Conditions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    cameras: bool | None = None
    limit_s: float | None = Field(default=None, gt=0, allow_inf_nan=False, strict=True,
                                  description="Seconds per assignment, shared by all sides in a match or team.")
    time_scale: float | None = Field(default=None, gt=0, allow_inf_nan=False, strict=True,
                                     description="Multiplier for each assignment or shared match budget.")

    @model_validator(mode="after")
    def one_clock(self) -> "Conditions":
        if self.limit_s is not None and self.time_scale is not None:
            raise ValueError("choose either limit_s or time_scale")
        return self


class Bench(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    robots: list[str] = []
    trials: list[Entry] = Field(min_length=1)
    solver: dict | str | None = None
    conditions: Conditions = Conditions()
    pass_mark: float = Field(default=1.0, ge=0, le=1)
    budget_usd: float | None = Field(default=None, gt=0)
    min_proof_level: Literal["unproven", "solver", "demonstration", "reference"] = "unproven"
    source: str = Field(default="", exclude=True)  # the file's bytes, for its hash; empty for a body given whole
    path: str = Field(default="", exclude=True)  # for the report

    @field_validator("robots")
    @classmethod
    def _robots(cls, robots):
        return _each_robot_once(robots)

    @field_validator("solver")
    @classmethod
    def _solver(cls, solver):
        """Checked as a run checks it, but for the secrets and logins, which are the run's and its machines'."""
        if isinstance(solver, dict):
            from ..box.solver import Solver

            name = solver.get("name") or solver.get("image") or "solver"
            try:
                Solver.of({"name": name, **solver}, here=False)
            except ValueError as e:
                raise ValueError(str(e).removeprefix(f"solver {name}: ")) from None
        elif isinstance(solver, str) and solver.partition(":")[0] != HOUSE:
            from ..box import presets

            presets.resolve(solver, here=False)
        return solver

    @cached_property
    def hash(self) -> str:
        """Of the file's bytes, or of the body's JSON: an override is another benchmark."""
        # Unset limits are left out, so that they change no hash.
        omit = {"conditions": {k for k in ("limit_s", "time_scale") if getattr(self.conditions, k) is None}}
        text = self.source or json.dumps(self.model_dump(mode="json", exclude=omit), sort_keys=True)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def load(path: str | Path) -> Bench:
    """The bench file at `path`, or the one mission it names: a file, a suite's name or a shared one (`gh:`, `hf:`,
    `https://`, `.rtb`)."""
    from ..share import fetched, is_shared
    from .suites import resolve_suite_bench

    given = path
    if is_shared(given):
        path = fetched(str(given))
    else:
        path = resolve_suite_bench(path) or Path(path)
    try:
        body = yamlfile.load(path)  # first: it names the file where it isn't UTF-8
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        if isinstance(given, str) and (compose.is_chain(given) or file_of(given) is not None):
            return alone(CaseArg.of(given))
        raise Refused(f"no bench file or mission {path}: {e.strerror or e}") from None
    except ValueError as e:
        raise Refused(str(e)) from None
    if isinstance(body, dict) and "world" in body and "trials" not in body:
        return alone(CaseArg.of(path))
    return of(body, source=text, said=str(path), path=str(path))


def alone(arg: CaseArg) -> Bench:
    """The bench of one mission: one trial, at seed 0."""
    try:
        case = load_case(arg.source)
    except (ValueError, OSError) as e:
        raise Refused(f"{arg.source}: {e}") from None
    file = arg.source if arg.chain is None else None
    entry = {"case" if case.match is None else "match": arg.host_ref(), "seeds": [0]}
    return of({"name": re.sub(r"[^A-Za-z0-9_.-]+", "-", case.id).strip("-._") or "mission", "trials": [entry]},
              source=file.read_text(encoding="utf-8") if file else "", said=str(arg.source), path=str(file or ""))


def of(body: dict | Bench, *, source: str = "", said: str = "the bench file", path: str = "") -> Bench:
    if isinstance(body, Bench):
        return body
    if not isinstance(body, dict):
        raise Refused(f"{said} is not a mapping of name, robots, trials and the rest")
    try:
        return Bench.model_validate({**body, "source": source, "path": path})
    except ValidationError as e:
        raise Refused(f"{said}: {in_words(e)}") from None


def requested(file: str | Path | dict | Bench, limit_s: float | None, time_scale: float | None = None, *,
              robot: str | None = None, seed: int | None = None) -> Bench:
    """The bench of `file` with an explicit limit, and one mission's robot and seed."""
    bench = load(file) if isinstance(file, (str, Path)) else of(file)
    body = bench.model_dump()
    if limit_s is not None or time_scale is not None:
        body["conditions"].update(limit_s=limit_s, time_scale=time_scale)
    if robot is not None or seed is not None:
        if len(bench.trials) != 1 or bench.trials[0].chains is not None:
            raise Refused(f"a robot or a seed is chosen for one mission, and {bench.name} lists its own: name one of its missions")
        body["trials"][0].update({"robots": [robot]} if robot is not None else {}, **({"seeds": [seed]} if seed is not None else {}))
    effective = of(body, path=bench.path)
    return bench if (effective.conditions, effective.trials) == (bench.conditions, bench.trials) else effective


@dataclass(frozen=True)
class Planned:
    """One trial the file comes to. `entry`: its place in the file, from 1. `case`: a path from the repository's root,
    or a chain's text. `players`: who plays each side (`solver` or `house:LEVEL`); a lone trial's one side is `robot`.
    `na`: why its robot cannot attempt it."""

    id: str
    entry: int
    case: str
    label: str
    robot: str
    seed: int
    repeat: int
    players: tuple[tuple[str, str], ...]
    na: tuple[str, ...] = ()
    roster: tuple[str, ...] = ()  # the robots, in entity order: `robot` is then only a label
    worker_limitation: str | None = None
    roster_match: bool = False  # each robot has a goal of its own
    scripted: tuple[str, ...] = ()  # robots the world controls
    limit_s: float | None = None  # the episode's, with the judging windows between
    task_limits_s: tuple[float, ...] = ()
    limit_override_s: float | None = None  # only an explicit override is sent to the world
    time_scale: float | None = None

    @property
    def match(self) -> bool:
        return self.roster_match or (not self.roster and self.players[0][0] != "robot")

    @property
    def is_multi_robot(self) -> bool:
        return bool(self.roster) or self.match

    @property
    def kits(self) -> tuple[str, ...]:
        """The robots to set up for this world, its scripted ones too."""
        return (self.roster or (self.robot,)) + self.scripted

    @property
    def kind(self) -> tuple[str, str, tuple[str, ...]]:
        """What two trials share when room for one is room for the other."""
        return self.case, self.robot, tuple(player for _, player in self.players)

    def said(self) -> dict:
        """As JSON keeps it, without what does not apply to it."""
        told = {k: list(v) if isinstance(v, tuple) else v for k, v in vars(self).items()
                if v is not None and v is not False and v != ()}
        return {**told, "players": dict(self.players)}


def player(text: str) -> str:
    from ..core.runner import HOUSE_LEVELS

    if text == SOLVER:
        return SOLVER
    word, _, level = text.partition(":")
    if word == HOUSE and (level or REFERENCE) in HOUSE_LEVELS:
        return f"{HOUSE}:{level or REFERENCE}"
    raise ValueError(f"a player is `{SOLVER}`, `{HOUSE}` or `{HOUSE}:LEVEL` with a level of {sorted(HOUSE_LEVELS)}, "
                     f"not {text!r}")


def plan(bench: Bench, *, solver: str | None = None) -> list[Planned]:
    """Every trial `bench` comes to, in the file's order. `solver`: the house's level that plays in the solver's place."""
    if solver is None:
        own = isinstance(bench.solver, str) and bench.solver.partition(":")[0] == HOUSE
        solver = player(bench.solver).removeprefix(f"{HOUSE}:") if own else SOLVER
    planned: list[Planned] = []
    for n, entry in enumerate(bench.trials, 1):
        said = entry.case or entry.match or f"chains {entry.chains.count} from seed {entry.chains.seed}"
        try:
            robots = _robots(bench, entry)
            if entry.chains is None:
                base = Path(bench.path).resolve().parent if bench.path else None
                cases = [CaseArg.from_root(entry.case or entry.match, base=base)]
            elif robots:
                cases = [CaseArg.of(text) for text in entry.chains.draw(robots)]
            else:
                raise ValueError("chains are drawn for robots: give `robots`, the file's or the entry's")
            for arg in cases:
                planned += _trials(n, entry, arg, robots, bench, solver)
        except (ValueError, OSError) as e:
            raise Refused(f"trial entry {n} ({said}): {e}") from None
    return planned


def only_case(bench: Bench) -> tuple[CaseArg, str | None, int]:
    """The case of a bench that has one, for quick mode, and the first robot and seed it is given."""
    entry = bench.trials[0]
    if len(bench.trials) > 1 or entry.chains is not None:
        raise Refused(f"quick mode plays one case, and {bench.name} has more: give it one of them")
    base = Path(bench.path).resolve().parent if bench.path else None
    arg = CaseArg.from_root(entry.case or entry.match, base=base)
    seeds = entry.seeds if isinstance(entry.seeds, list) else getattr(load_case(arg.source).seeds, entry.seeds)
    return arg, next(iter(_robots(bench, entry)), None), seeds[0]


def _robots(bench: Bench, entry: Entry) -> list[str]:
    """The entry's robots, else the file's: kits by name, and imported packages by their folders, from the file's."""
    from ..core.categories import robots as known
    from ..robots import is_imported_robot, is_kit

    out = []
    for robot in entry.robots or bench.robots:
        package = Path(bench.path).resolve().parent / robot
        if bench.path and (package / "traits.yaml").is_file():
            robot = str(package.resolve())
        if not (robot in known() and is_kit(robot)) and not is_imported_robot(robot):
            raise ValueError(f"no robot {robot!r}: the robots are {', '.join(r for r in known() if is_kit(r))} "
                             "(or a path to an imported robot package dir with traits.yaml)")
        out.append(robot)
    return out


def _timing(case: Case, conditions: Conditions) -> dict:
    case = case.with_limit(conditions.limit_s, time_scale=conditions.time_scale)
    if case.is_multi_robot:
        total, limits = case.limit_s, (case.limit_s,)
    else:
        timed = case.timed()
        total, limits = timed.limit(), tuple(timed.limits())
    return dict(limit_s=total, task_limits_s=limits,
                limit_override_s=conditions.limit_s, time_scale=conditions.time_scale)


def _ways(entry: Entry, case: Case, robots: list[str]) -> list[list[tuple[Case, str, dict[str, str], str, str]]]:
    """Every way the entry fills the case's seats: the case for its robot, the robot, who plays each side, and what its
    trials' ids say of it before and after the seed. Ways in one list are played by turns at each seed."""
    if case.match is not None:
        sides = {"a": SOLVER, "b": HOUSE, **(entry.sides or {})}
        if sorted(sides) != sorted(SIDES):
            raise ValueError(f"a match's sides are {list(SIDES)}, each `{SOLVER}` or `{HOUSE}[:LEVEL]`: not {sorted(sides)}")
        a, b = player(sides["a"]), player(sides["b"])
        if a == b:
            return [[(case, case.kit, {"a": a, "b": b}, "", "")]]
        return [[(case, case.kit, {"a": x, "b": y}, "", f"-{x}-vs-{y}".replace(":", "-")) for x, y in ((a, b), (b, a))]]
    if case.is_multi_robot:
        names = "+".join(view.robot.name for view in case.sides())
        return [[(case, names, {view.robot.entity: SOLVER for view in case.sides()}, "-team", "")]]
    return [[(case_for(case, robot), robot, {"robot": SOLVER}, f"-{Path(robot).name}", "")] for robot in robots or [case.kit]]


def _trials(n: int, entry: Entry, arg: CaseArg, robots: list[str], bench: Bench, solver: str) -> list[Planned]:
    case = load_case(arg.source)
    seeds = getattr(case.seeds, entry.seeds) if isinstance(entry.seeds, str) else entry.seeds
    if not seeds:
        raise ValueError(f"{case.id} has no {entry.seeds} seeds")
    if case.match is not None and entry.match is None:
        raise ValueError(f"{case.id} is a match of two: give it as `match:`")
    if case.match is None and entry.match is not None:
        raise ValueError(f"{case.id} has one solver: give it as `case:`")
    roster = tuple(view.robot.name for view in case.sides()) if case.is_multi_robot and case.match is None else ()
    if roster and entry.robots is not None:
        raise ValueError(f"{case.id} is a team's, whose robots its file names: give it no `robots`")
    label, out = arg.label(), []
    same = dict(entry=n, case=arg.host_ref(), label=label, roster=roster, scripted=tuple(r.name for r in case.scripted),
                roster_match=bool(roster) and not case.cooperative)
    for ways in _ways(entry, case, robots):
        filled = []
        for body, robot, players, who, order in ways:
            _proven(arg, case, robot, bench.min_proof_level)
            _house_can(body, players, solver)
            na = na_result(body if case.match is None else body.sides()[0], body.kit, 0, sealed=True)
            filled.append((who, order, dict(
                robot=robot, players=tuple(players.items()), na=tuple(na["reasons"]) if na else (),
                worker_limitation=_limitation(body, players, solver), **_timing(body, bench.conditions))))
        out += [Planned(id=f"{n}-{label}{who}-seed{seed}{order}" + (f"-rep{repeat}" if repeat else ""),
                        seed=seed, repeat=repeat, **same, **own)
                for seed in seeds for repeat in range(entry.repeats) for who, order, own in filled]
    return out


def _proven(arg: CaseArg, case: Case, robot: str, wanted: str) -> None:
    from ..core.proofs import meets_proof_level, proof_level_of

    if wanted != "unproven" and not meets_proof_level(actual := proof_level_of(arg.source, robot), wanted):
        raise ValueError(f"{case.id} ({robot}) has proof level {actual!r}, below bench min_proof_level {wanted!r}")


def _level(player_: str, solver: str) -> str:
    """The house's level that plays, or `solver` where the solver does."""
    return solver if player_ == SOLVER else player_.removeprefix(f"{HOUSE}:")


def _house_can(case: Case, players: dict[str, str], solver: str) -> None:
    """Refuses the house a mission without a `reference` to follow."""
    for view in case.sides() if case.is_multi_robot else [case]:
        level = _level(players[view.side or view.robot.entity], solver)
        if level not in (SOLVER, "idle") and not all(leg.reference for leg in view.legs()):
            raise ValueError(f"the house can't play {case.id}, which has no `reference` for it to follow: give it a solver, "
                             f"or `--solver {HOUSE}:idle` to see it with nobody playing")


def _limitation(case: Case, players: dict[str, str], solver: str) -> str | None:
    if case.roster is None and not case.scripted:
        return None
    from ..trial.trial import refusal

    return refusal(case, {side: _level(who, solver) for side, who in players.items()})
