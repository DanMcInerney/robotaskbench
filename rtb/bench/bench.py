"""The bench file: one file that says which robots, tasks and seeds a run plays, and who plays them.
A benchmark is such a file, published.

    name: house-errands
    robots: [turtlebot3, lekiwi]                  # each lone trial entry runs on every one, unless it names its own
    trials:
      - case: "house@hall/0: go:kitchen, find:red_toy, dock"     # a chain's text, a listed case's id, or a file
        seeds: [0, 1, 2]                          # or `dev` (the default) or `test`: the case's own seeds
      - chains: {count: 50, seed: 7}              # chains drawn fresh from the worlds' vocabularies, fair for the robots
      - case: h1-find
        robots: [lekiwi]                          # this entry's robots in place of the file's
        repeats: 2                                # each seed twice
      - match: hv-balloon                         # two players in one world, on the kit its file names
        sides: {a: solver, b: house}              # each `solver` or `house[:LEVEL]`; both orders are played
    solver:                                       # may be given on the command line instead
      image: my-solver
      secrets: [ANTHROPIC_API_KEY]               # or a login of this machine's lent to its box: logins: [codex]
    conditions: {cameras: false, limit_s: 120}    # no cameras, 120 s per assignment or shared match
    pass_mark: 0.8                                # the share of the lone trials that must succeed
    budget_usd: 5.0                               # no new trial once the solvers have reported spending this much

**The solver** is the file's `solver`, or the one the command line names in its place: an image and a command, with
what its box has (rtb/box/solver.py's fields), or `house`, the house at its reference level (`house:LEVEL` for
another: rtb/core/runner.py's `HOUSE_LEVELS`), which plays every trial with no box and spends nothing.

**What a file comes to** (`plan`): a lone entry's case on each of its robots, each seed, each repeat; drawn chains each
a case of its own, drawn fair for the entry's robots on their own links; a match on each seed in both orders of its
sides, once where both are the same player. A pair that cannot attempt its case (rtb/core/pairs.py's `attempt`) is
N/A: planned, said, and never run. Every trial has an id, which is its folder in the run's: its entry's place in the
file, its case, its robot and seed (`3-h1-find-lekiwi-seed2`), and a repeat's or a match order's ending.

**Its hash** (`Bench.hash`) identifies the published file's bytes. With an override the run identifies the
effective bench body instead, so a custom deadline cannot claim the published file's hash.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from ..core import compose, yamlfile
from ..core.case import SIDES, Case, load_case
from ..core.case_arg import CaseArg
from ..core.chains import TASKS, sample
from ..core.metrics import validate_metric_names
from ..core.perturbations import Perturbations
from ..core.pairs import case_for, file_of, na_result, tasks_range
from ..exits import Refused

SOLVER, HOUSE = "solver", "house"  # a player's words in a file: the run's solver, or the house
REFERENCE = "reference"  # the house's level when none is said


class Chains(BaseModel):
    """Fair chains to draw (rtb/core/chains.py's `sample`, whose arguments these are): `count` of them from `seed`, in
    `worlds` (every world with a block the robots are known to do, unless given), each of `tasks` tasks (2 is exactly
    that many; "2-3", or a pair, the fewest and the most), of `blocks` (every one unless given). The same draw is the
    same chains on every machine."""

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
        """The chains' texts, each fair for every one of `robots` on its product's own link."""
        return sample(self.count, seed=self.seed, worlds=self.worlds, robots=robots, tasks=self.tasks,
                      blocks=self.blocks, sealed=True)


class Entry(BaseModel):
    """One entry of `trials`: a source (`case`, `chains` or `match`), its robots, seeds and repeats, and a match's
    sides."""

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
    """A robot named twice would plan one trial twice under one id, played once and counted twice."""
    if robots is not None and len(set(robots)) != len(robots):
        raise ValueError(f"`robots` names each robot once, not {robots}")
    return robots


class Conditions(BaseModel):
    """What holds for every trial of the file: `cameras: false` draws no robot's camera in any trial; otherwise each
    robot's camera is as its case gives it."""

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
    """A bench file's body, checked (the module's text)."""

    model_config = ConfigDict(extra="forbid")
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    robots: list[str] = []
    trials: list[Entry] = Field(min_length=1)
    solver: dict | str | None = None
    solvers: dict[str, dict | str] | None = None
    conditions: Conditions = Conditions()
    pass_mark: float = Field(default=1.0, ge=0, le=1)
    budget_usd: float | None = Field(default=None, gt=0)
    min_proof_level: Literal["unproven", "solver", "demonstration", "reference"] = "unproven"
    perturbations: Perturbations | None = None
    metrics: list[str] = []
    source: str = Field(default="", exclude=True)  # the file's bytes as read, for its hash: none for a body given whole
    path: str = Field(default="", exclude=True)  # the file it was read from, for the report: none for a body

    @field_validator("robots")
    @classmethod
    def _robots(cls, robots):
        return _each_robot_once(robots)

    @field_validator("metrics")
    @classmethod
    def _metrics(cls, v):
        return validate_metric_names(v) if v else []

    @field_validator("solver")
    @classmethod
    def _solver(cls, solver):
        """A solver's fields, checked as a run checks them, but for its secrets and logins, which are a run's
        environment's and its machines'."""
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

    @field_validator("solvers")
    @classmethod
    def _solvers(cls, solvers):
        if solvers is None:
            return None
        if not solvers:
            raise ValueError("`solvers` must name at least one solver when given")
        for sname, spec in solvers.items():
            cls._solver(spec)
        return solvers

    @cached_property
    def hash(self) -> str:
        """The file's: sha256 of its bytes, or of the body's JSON where it came from no file."""
        # Preserve hashes of in-memory benchmarks written before limit overrides.
        omit = {"conditions": {k for k in ("limit_s", "time_scale") if getattr(self.conditions, k) is None}}
        text = self.source or json.dumps(self.model_dump(mode="json", exclude=omit), sort_keys=True)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def load(path: str | Path) -> Bench:
    """The bench file at `path` (local YAML, `.rtb` bundle, or pinned `gh:`/`hf:`/`https://` ref), checked;
    `rtb.Refused` names what is wrong with it, and where it names a case (a chain's text, a listed case's id) says
    where a case goes."""
    from ..share.refs import is_bundle_path, is_remote_ref, resolve_bench_source

    given = path
    if is_remote_ref(given) or is_bundle_path(given):
        path = resolve_bench_source(given)
    else:
        path = Path(path)
    try:
        body = yamlfile.load(path)  # first: it names the file where it isn't UTF-8
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        case = isinstance(given, str) and (compose.is_chain(given) or file_of(given) is not None)
        raise Refused(f"no bench file {path}: {e.strerror or e}" + (
            "; that names a case, which a bench file gives as an entry's `case:` (`trials: [{case: ...}]`), and "
            "`rtb dev play` and `rtb dev gates` take as it is" if case else "")) from None
    except ValueError as e:  # not YAML, where and why
        raise Refused(str(e)) from None
    return of(body, source=text, said=str(path), path=str(path))


def of(body: dict | Bench, *, source: str = "", said: str = "the bench file", path: str = "") -> Bench:
    """A bench file's body, checked as `load` checks the file."""
    if isinstance(body, Bench):
        return body
    if not isinstance(body, dict):
        raise Refused(f"{said} is not a mapping of name, robots, trials and the rest")
    try:
        return Bench.model_validate({**body, "source": source, "path": path})
    except ValidationError as e:
        raise Refused(f"{said}: {_said(e)}") from None


def requested(file: str | Path | dict | Bench, limit_s: float | None, time_scale: float | None = None) -> Bench:
    """Apply an explicit CLI or Python limit without changing the source file or its relative paths."""
    bench = load(file) if isinstance(file, (str, Path)) else of(file)
    if limit_s is None and time_scale is None:
        return bench
    body = bench.model_dump()
    body["conditions"].update(limit_s=limit_s, time_scale=time_scale)
    effective = of(body, path=bench.path)
    return bench if effective.conditions == bench.conditions else effective


def _said(error: ValidationError) -> str:
    from ..exits import said

    return said(error)


# --------------------------------------------------------------------------------------------------- its trials
@dataclass(frozen=True)
class Planned:
    """One trial the file comes to: `id`, its folder in the run's; `entry`, its entry's place in the file (from 1);
    `case`, as a machine is told it (a file named from the repository's root, or a chain's text); `label`, its short
    name; `robot` (a match's kit); `seed`, `repeat`; `players`, each side and who plays it (`solver` or
    `house:LEVEL`; a lone trial's one side is `robot`); `na`, why its robot cannot attempt it, for one that is N/A."""

    id: str
    entry: int
    case: str
    label: str
    robot: str
    seed: int
    repeat: int
    players: tuple[tuple[str, str], ...]
    na: tuple[str, ...] = ()
    roster: tuple[str, ...] = ()  # actual robot kits, in entity order. The combined name is only a label.
    worker_limitation: str | None = None
    roster_match: bool = False  # independent goals or an arena
    scripted: tuple[str, ...] = ()  # robot kits the world controls
    arena_teams: tuple[tuple[str, tuple[str, ...]], ...] = ()  # team id and member entities
    limit_s: float | None = None  # episode budget, including intervening judging windows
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
        """The kits to provision for this world, including its scripted robots."""
        return (self.roster or (self.robot,)) + self.scripted

    @property
    def kind(self) -> tuple[str, str, tuple[str, ...]]:
        """What two trials share when room for one is room for the other: the case, the robot and who plays."""
        return self.case, self.robot, tuple(player for _, player in self.players)

    def said(self) -> dict:
        return {"id": self.id, "entry": self.entry, "case": self.case, "label": self.label, "robot": self.robot,
                "seed": self.seed, "repeat": self.repeat, "players": dict(self.players),
                **({"limit_s": self.limit_s, "task_limits_s": list(self.task_limits_s)} if self.limit_s is not None else {}),
                **({"limit_override_s": self.limit_override_s} if self.limit_override_s is not None else {}),
                **({"time_scale": self.time_scale} if self.time_scale is not None else {}),
                **({"roster": list(self.roster)} if self.roster else {}),
                **({"worker_limitation": self.worker_limitation} if self.worker_limitation else {}),
                **({"roster_match": True} if self.roster_match else {}),
                **({"scripted": list(self.scripted)} if self.scripted else {}),
                **({"arena_teams": {t: list(ids) for t, ids in self.arena_teams}} if self.arena_teams else {}),
                **({"na": list(self.na)} if self.na else {})}

    @classmethod
    def of(cls, said: dict) -> Planned:
        return cls(said["id"], said["entry"], said["case"], said["label"], said["robot"], said["seed"],
                   said["repeat"], tuple(said["players"].items()), tuple(said.get("na", ())), tuple(said.get("roster", ())),
                   said.get("worker_limitation"), said.get("roster_match", False), tuple(said.get("scripted", ())),
                   tuple((t, tuple(ids)) for t, ids in said.get("arena_teams", {}).items()),
                   said.get("limit_s"), tuple(said.get("task_limits_s", ())), said.get("limit_override_s"),
                   said.get("time_scale"))


def player(text: str) -> str:
    """A side's player as a file says it, in full: `solver`, or `house:LEVEL` (`house` alone: its reference)."""
    from ..core.runner import HOUSE_LEVELS

    if text == SOLVER:
        return SOLVER
    word, _, level = text.partition(":")
    if word == HOUSE and (level or REFERENCE) in HOUSE_LEVELS:
        return f"{HOUSE}:{level or REFERENCE}"
    raise ValueError(f"a player is `{SOLVER}`, `{HOUSE}` or `{HOUSE}:LEVEL` with a level of {sorted(HOUSE_LEVELS)}, "
                     f"not {text!r}")


def plan(bench: Bench, *, solver: str | None = None) -> list[Planned]:
    """Every trial `bench` comes to (the module's text), in the file's order; `rtb.Refused` names an entry that is
    wrong: a case that is none, a robot RTB has not, a case with none of the seeds asked for, a match given as a case
    or a case as a match. A listed seed may be any number."""
    from ..core.categories import is_imported_robot, robots as known
    from ..kits import is_kit

    if solver is None:
        solver = (player(bench.solver).removeprefix("house:")
                  if isinstance(bench.solver, str) and bench.solver.partition(":")[0] == HOUSE else SOLVER)
    planned: list[Planned] = []
    base = Path(bench.path).resolve().parent if bench.path else None
    for n, entry in enumerate(bench.trials, 1):
        said = entry.case or entry.match or f"chains {entry.chains.count} from seed {entry.chains.seed}"
        try:
            raw_robots = entry.robots or bench.robots or None
            its_robots: list[str] | None = None
            if raw_robots:
                its_robots = []
                for robot in raw_robots:
                    resolved = robot
                    if base is not None and not Path(robot).is_absolute():
                        cand = (base / robot).resolve()
                        if (cand / "traits.yaml").is_file():
                            resolved = str(cand)
                    if (resolved in known() and is_kit(resolved)) or is_imported_robot(resolved):
                        its_robots.append(resolved)
                    else:
                        raise ValueError(
                            f"no robot {robot!r}: the robots are {', '.join(r for r in known() if is_kit(r))} "
                            "(or a path to an imported robot package dir with traits.yaml)"
                        )
            if entry.chains is not None:
                if not its_robots:
                    raise ValueError("chains are drawn for robots: give `robots`, the file's or the entry's")
                cases = [CaseArg.of(text) for text in entry.chains.draw(its_robots)]
            else:
                cases = [CaseArg.from_root(entry.case or entry.match, base=base)]
            for arg in cases:
                planned += _trials(n, entry, arg, its_robots, min_proof_level=bench.min_proof_level, solver=solver,
                                   conditions=bench.conditions)
        except (ValueError, OSError) as e:
            raise Refused(f"trial entry {n} ({said}): {e}") from None
    return planned


def _timing(case: Case, conditions: Conditions) -> dict:
    """Use the same robot-specific clock as the episode, once for all seeds and repeats."""
    case = case.with_limit(conditions.limit_s, time_scale=conditions.time_scale)
    if case.is_multi_robot:
        total, limits = case.limit_s, (case.limit_s,)
    else:
        timed = case.timed()
        total, limits = timed.limit(), tuple(timed.limits())
    return dict(limit_s=total, task_limits_s=limits,
                limit_override_s=conditions.limit_s, time_scale=conditions.time_scale)


def _trials(n: int, entry: Entry, arg: CaseArg, its_robots: list[str] | None, *,
            min_proof_level: str = "unproven", solver: str = SOLVER,
            conditions: Conditions = Conditions()) -> list[Planned]:
    case = load_case(arg.source)
    name = arg.host_ref()  # as a host process resolves it: repo-relative path, chain text, or external absolute path
    label = arg.label()
    seeds = getattr(case.seeds, entry.seeds) if isinstance(entry.seeds, str) else entry.seeds
    if not seeds:
        raise ValueError(f"{case.id} has no {entry.seeds} seeds")

    def require_proof(robot: str) -> None:
        if min_proof_level == "unproven":
            return
        from ..packages.catalog import proof_level_of
        from ..packages.schema import meets_proof_level

        actual = proof_level_of(arg.source, robot)
        if not meets_proof_level(actual, min_proof_level):
            raise ValueError(f"{case.id} ({robot}) has proof level {actual!r}, below bench min_proof_level "
                             f"{min_proof_level!r}")

    if entry.match is not None:
        require_proof(case.kit)
        return _matches(n, entry, case, name, label, seeds, solver, conditions)
    if case.match is not None:
        raise ValueError(f"{case.id} is a match of two: give it as `match:`")
    scripted = tuple(spec.name for spec in case.scripted)
    if case.is_multi_robot:
        # Scripts are driven by the world and never assigned a player.
        sides = case.sides()
        players = tuple((view.robot.entity, SOLVER) for view in sides)
        roster = tuple(view.robot.name for view in sides)
        teams = case.to_roster().teams() if case.arena is not None else {}
        arena_teams = tuple((t, tuple(ids)) for t, ids in teams.items() if ids != [t])
        robot_label = "+".join(roster)
        require_proof(robot_label)
        limitation = _limitation(case, players, solver)
        timing = _timing(case, conditions)
        out = []
        for seed in seeds:
            na = na_result(case, case.kit, seed, sealed=True)
            for repeat in range(entry.repeats):
                out.append(Planned(f"{n}-{label}-team-seed{seed}" + (f"-rep{repeat}" if repeat else ""), n, name,
                                   label, robot_label, seed, repeat, players, tuple(na["reasons"]) if na else (), roster,
                                   limitation, roster_match=not case.cooperative, scripted=scripted,
                                   arena_teams=arena_teams, **timing))
        return out
    out = []
    for robot in its_robots or [case.kit]:
        body = case_for(case, robot)
        require_proof(robot)
        players = (("robot", SOLVER),)
        limitation = _limitation(body, players, solver)
        timing = _timing(body, conditions)
        robot_slug = Path(robot).name if ("/" in robot or "\\" in robot) else robot
        for seed in seeds:
            na = na_result(body, robot, seed, sealed=True)
            for repeat in range(entry.repeats):
                out.append(Planned(f"{n}-{label}-{robot_slug}-seed{seed}" + (f"-rep{repeat}" if repeat else ""), n, name,
                                   label, robot, seed, repeat, players, tuple(na["reasons"]) if na else (),
                                   worker_limitation=limitation, scripted=scripted, **timing))
    return out


def _limitation(case: Case, players: tuple[tuple[str, str], ...], solver: str) -> str | None:
    """Ask the launcher whether it can host every robot required by a roster or a script."""
    if case.roster is None and not case.scripted:
        return None
    from ..trial.trial import refusal

    return refusal(case, {side: solver if word == SOLVER else word.removeprefix("house:") for side, word in players})


def _matches(n: int, entry: Entry, case: Case, name: str, label: str, seeds: list[int], solver: str,
             conditions: Conditions) -> list[Planned]:
    if case.match is None:
        raise ValueError(f"{case.id} has one solver: give it as `case:`")
    sides = {**{"a": SOLVER, "b": HOUSE}, **(entry.sides or {})}
    if sorted(sides) != sorted(SIDES):
        raise ValueError(f"a match's sides are {list(SIDES)}, each `{SOLVER}` or `{HOUSE}[:LEVEL]`: not {sorted(sides)}")
    one = {side: player(text) for side, text in sides.items()}
    orders = [one] if one["a"] == one["b"] else [one, {"a": one["b"], "b": one["a"]}]
    timing = _timing(case, conditions)
    scripted = tuple(spec.name for spec in case.scripted)
    out = []
    for seed in seeds:
        na = na_result(case.sides()[0], case.kit, seed, sealed=True)
        for repeat in range(entry.repeats):
            for players in orders:
                end = f"-{_short(players['a'])}-vs-{_short(players['b'])}" if len(orders) > 1 else ""
                out.append(Planned(f"{n}-{label}-seed{seed}{end}" + (f"-rep{repeat}" if repeat else ""), n, name,
                                   label, case.kit, seed, repeat, tuple(players.items()),
                                   tuple(na["reasons"]) if na else (),
                                   worker_limitation=_limitation(case, tuple(players.items()), solver), scripted=scripted,
                                   **timing))
    return out


def _short(player_: str) -> str:
    return player_.replace(":", "-")
