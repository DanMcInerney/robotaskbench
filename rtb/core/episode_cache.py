"""A cache of MuJoCo episodes' results, keyed by everything a result depends on.

MuJoCo repeats exactly (tests/test_cases.py relies on it: every reference run matches its baseline to the step), so
an episode whose inputs have not changed gives the same result. `rtb dev test` reuses it instead of simulating again;
the test's own assertions still run on it. The key hashes:
- **the run:** the case as run (after any robot swap or test edit, `Case.model_dump_json()`), the seed, the limit and
  the reference time that the committed baselines give it, the agent (its class, its settings (public attributes), and
  the source file that defines it), the plant's class, and run_episode's settings;
- **the code:** every rtb module the episode can import, found by reading imports (including those inside
  functions) from the runner, the plant, the agent's module and the module of each robot the case holds (the solver
  and any scripted robot). Every other robot is left out, so editing one robot or kit re-runs only the episodes that
  hold it. Rendering and watching code, and a run's (rtb/bench), are left out too: a cached run never renders, and
  what plays it never changes what it does;
- **the onboard firmware:** for a firmware in the loop (the Crazyflie's), its build's key and its program's hash
  (`firmware_identity`);
- **the data:** the world's map, the shared asset catalog and collision shapes in worlds/, every vendored file in
  third_party/, and the versions of Python, MuJoCo, NumPy, ONNX Runtime and mujoco-menagerie (which pins the
  Menagerie models; a kit pins its own assets' commit in its source).

Never cached: real-time runs, a robot's on the real-time host (its wire declares `REALTIME`: its run is on the wall's
clock, so it doesn't repeat, and its maker's programs are in its robot's image, which no key holds), runs that render,
save files (`out_dir`), and engines other than MuJoCo.

Modes, from the environment (`rtb dev test` sets them; rtb/testing/suite.py):
- RTB_EPISODE_CACHE: the cache directory; unset, the cache is off;
- RTB_EPISODE_CACHE_MODE: `use` (read, and store what it simulates: `rtb dev test` and `--merge`) or `refresh` (simulate
  everything and store it: `rtb dev test --full`);
- RTB_EPISODE_CACHE_STATS: a directory where each process writes its counts when it exits;
- RTB_EPISODE_RUN: a directory for this run's own results (a fresh one for each `rtb dev test`, set by the suite). In
  `refresh` mode every episode a run simulates is also stored there, and a later test that needs the same episode reuses
  that result instead of simulating it again: refresh means "nothing from an earlier run", not "twice in this one".
  `use` mode needs no such store (the cache serves it), and it is read only in `refresh` mode, so it can never hand
  back a result an earlier run made: the suite wipes it before each run, and nothing else writes to it.
"""

from __future__ import annotations

import ast
import atexit
import hashlib
import inspect
import json
import os
import platform
import sys
from importlib import metadata
from pathlib import Path

from .reference_time import reference_time
from .world import REPO, WORLDS_DIR

# never imported by a run that does not draw pictures, or (rtb.record) never changing what a run does, only what it keeps,
# or (rtb.bench, which `rtb`'s own __init__ names) what plays the trials, or (direct_dev) dev-only adapters never cached
LEFT_OUT = (
    "rtb.blender",
    "rtb.record",
    "rtb.bench",
    "rtb.render",
    "rtb.mujoco.stills",
    "rtb.mujoco.robots.direct_dev",
    "rtb.mujoco.fast_camera",
    "rtb.mujoco.place_camera",
)
ENTRIES = ("rtb.core.runner",)

_file_hashes: dict[tuple[str, int, int], str] = {}
_closures: dict[tuple[tuple[str, ...], tuple[str, ...]], tuple[str, ...]] = {}
_stats = {"hits": 0, "reused": 0, "stored": 0, "uncachable": 0}


def hits() -> int:
    """Episodes read from an earlier run by this process."""
    return _stats["hits"]


# ---------------------------------------------------------------- settings


def mode() -> str | None:
    """`use`, `refresh`, or None when the cache is off."""
    if not os.environ.get("RTB_EPISODE_CACHE"):
        return None
    m = os.environ.get("RTB_EPISODE_CACHE_MODE", "use")
    if m not in ("use", "refresh"):
        raise ValueError(f"RTB_EPISODE_CACHE_MODE must be use or refresh, not {m!r}")
    return m


def cache_dir() -> Path:
    return Path(os.environ["RTB_EPISODE_CACHE"])


def cachable(plant, case, *, clock: str, out_dir) -> bool:
    from ..kits.wire import realtime

    return (getattr(plant, "engine", None) == "mujoco" and clock == "fast" and out_dir is None
            and not getattr(plant, "render", False) and getattr(plant, "record_dir", None) is None
            and not getattr(plant, "_direct_dev", False)
            and case.engine == "mujoco" and not any(realtime(r.name) is not None for r in case.robots))


# ---------------------------------------------------------------- the key


def robot_module(name: str) -> str | None:
    """The module of a kit; None for the fake plant's point, which has none."""
    from ..kits import is_kit

    return f"rtb.robots.{name}.kit" if is_kit(name) else None


def _module_path(mod: str) -> Path | None:
    parts = mod.split(".")
    base = REPO.joinpath(*parts)
    for p in (base.with_suffix(".py"), base / "__init__.py"):
        if p.exists():
            return p
    return None


def _imports(mod: str, path: Path) -> set[str]:
    """rtb modules a module imports anywhere in its source, and the packages they live in."""
    is_pkg = path.name == "__init__.py"
    package = mod if is_pkg else mod.rpartition(".")[0]
    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")
                base = base[:len(base) - (node.level - 1)] if node.level > 1 else base
                full = ".".join(base + ([node.module] if node.module else []))
            else:
                full = node.module or ""
            names = [full] + [f"{full}.{a.name}" for a in node.names]
        for n in names:
            if n == "rtb" or n.startswith("rtb."):
                out.add(n)
    found = set()
    for n in out:
        parts = n.split(".")
        for k in range(1, len(parts) + 1):  # the module, and every package above it (their __init__ runs)
            sub = ".".join(parts[:k])
            if _module_path(sub) is not None:
                found.add(sub)
    return found


def _walk(starts, skip: set[str]) -> set[str]:
    seen, todo = set(), list(starts)
    while todo:
        m = todo.pop()
        if m in seen or m in skip or any(m == p or m.startswith(p + ".") for p in LEFT_OUT):
            continue
        path = _module_path(m)
        if path is None:
            continue
        seen.add(m)
        todo += sorted(_imports(m, path) - seen)
    return seen


def _closure(entries: tuple[str, ...], robots: tuple[str, ...]) -> tuple[str, ...]:
    """The shared code reached from the entries with every robot module left out, plus everything the case's own
    robots' modules reach."""
    key = (entries, robots)
    if key not in _closures:
        every = {robot_module(k) for k in _kits()}
        reached = _walk(entries, every)
        for mine in filter(None, map(robot_module, robots)):
            # the robots it imports itself count; the rest, reached only through the package's __init__, do not
            own = _imports(mine, _module_path(mine))
            reached |= _walk([mine], every - own - {mine})
        _closures[key] = tuple(sorted(reached))
    return _closures[key]


def _kits() -> tuple[str, ...]:
    from ..kits import KITS

    return KITS


def _hash_file(path: Path) -> str:
    st = path.stat()
    k = (str(path), st.st_mtime_ns, st.st_size)
    if k not in _file_hashes:
        _file_hashes[k] = hashlib.sha256(path.read_bytes()).hexdigest()
    return _file_hashes[k]


def _world_files(world: str) -> list[Path]:
    """The case's world map, and everything else in worlds/ but the other worlds' maps."""
    own = Path(world)
    if own.suffix not in (".yaml", ".yml"):
        own = WORLDS_DIR / f"{world}.yaml"
    elif not own.is_absolute() and not own.exists():
        own = REPO / own
    files = [own.resolve()]
    for p in sorted(WORLDS_DIR.rglob("*")):
        if p.is_file() and not (p.parent == WORLDS_DIR and p.suffix == ".yaml" and p.name != "assets.yaml"):
            files.append(p.resolve())
    return files


def _versions() -> dict:
    out = {"python": sys.version, "platform": platform.platform()}
    for dist in ("mujoco", "numpy", "onnxruntime", "mujoco-menagerie", "pydantic", "networkx"):
        try:
            out[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            out[dist] = None
    return out


def _agent_spec(agent) -> dict:
    cls = type(agent)
    try:
        src = Path(inspect.getsourcefile(cls)).resolve()
    except (TypeError, OSError):
        src = None
    return {"class": f"{cls.__module__}.{cls.__qualname__}",
            # a leading underscore marks what an agent holds without its being a setting (a random agent's plant)
            "settings": json.dumps({k: v for k, v in vars(agent).items() if not k.startswith("_")}, sort_keys=True,
                                   default=repr),
            "source": _hash_file(src) if src is not None and src.exists() else None,
            "module": cls.__module__}


def _programs(case) -> dict:
    """The onboard firmware of the case's robots, in the loop (`firmware_identity`: its build's key and its program's
    hash)."""
    from ..kits import is_kit, kit_module

    kits = sorted({kit_module(r.name).Kit for r in case.robots if is_kit(r.name)}, key=lambda k: k.__module__)
    out: dict = {}
    for k in kits:
        out.update(k.firmware_identity())
    return out


def episode_key(plant, case, seed: int, agent, *, clock: str, control_dt: float, stop_on_success: bool) -> str:
    agent_spec = _agent_spec(agent)
    entries = ENTRIES + (type(plant).__module__,)
    if agent_spec["module"].startswith("rtb."):
        entries += (agent_spec["module"],)
    code = {m: _hash_file(_module_path(m)) for m in _closure(entries, tuple(sorted({r.name for r in case.robots})))}
    third = {str(p.relative_to(REPO)): _hash_file(p) for p in sorted((REPO / "third_party").rglob("*")) if p.is_file()}
    data = {str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p): _hash_file(p)
            for p in _world_files(case.world)}
    # the limits and the reference time come from the committed baselines, which the case file does not hold: each
    # task's limit, since two lists of them with one sum are two episodes
    limits = [case.limits(), reference_time(case, seed)]
    record = {"case": json.loads(case.model_dump_json()), "seed": seed, "limits": limits,
              "agent": agent_spec,
              "plant": f"{type(plant).__module__}.{type(plant).__qualname__}",
              "run": {"clock": clock, "control_dt": control_dt, "stop_on_success": stop_on_success},
              "code": code, "programs": _programs(case), "third_party": third, "worlds": data,
              "versions": _versions()}
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- the store


def _path(key: str) -> Path:
    return cache_dir() / key[:2] / f"{key}.json"


def _run_path(key: str) -> Path | None:
    run = os.environ.get("RTB_EPISODE_RUN")
    return Path(run) / f"{key}.json" if run else None


def _read(p: Path | None) -> dict | None:
    if p is None or not p.exists():
        return None
    try:
        rec = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None  # a half-written or damaged record: simulate again
    return rec["result"] if isinstance(rec, dict) and rec.keys() == {"result"} and isinstance(rec["result"], dict) else None


def load(key: str) -> dict | None:
    """A stored result: from the cache in `use` mode; in `refresh` mode only from this run's own results."""
    m = mode()
    if m == "use":
        result = _read(_path(key))
        if result is not None:
            _stats["hits"] += 1
        return result
    result = _read(_run_path(key)) if m == "refresh" else None
    if result is not None:
        _stats["reused"] += 1
    return result


def _write(p: Path, result: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"result": result}), encoding="utf-8")
    os.replace(tmp, p)  # atomic: two workers storing the same episode leave one whole record


def store(key: str, result: dict) -> None:
    _write(_path(key), result)
    if mode() == "refresh" and (run := _run_path(key)) is not None:
        _write(run, result)
    _stats["stored"] += 1


def note_uncachable() -> None:
    _stats["uncachable"] += 1


def _write_stats() -> None:
    out = os.environ.get("RTB_EPISODE_CACHE_STATS")
    if not out or not any(_stats.values()):
        return
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / f"{os.getpid()}.json").write_text(json.dumps(_stats), encoding="utf-8")


atexit.register(_write_stats)
