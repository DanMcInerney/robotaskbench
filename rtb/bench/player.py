"""Who plays a run: the solver its file or the command line names."""

from __future__ import annotations

from . import bench as B


def solver_of(given, bench: B.Bench, *, dev: bool = False):
    """The boxed `Solver`, or the house's level, or None where the file names none. `given` replaces the file's: a
    built-in (`claude-code`, `codex`), a local path with `dev`, a solver's fields, an image's name or `house[:LEVEL]`.
    It is refused where that would drop what the file's names."""
    from ..box import presets
    from ..box.solver import Solver
    from ..core.runner import HOUSE_LEVELS

    if given is not None and isinstance(bench.solver, dict) and (left := _left_out(given, bench.solver)):
        raise ValueError(f"a solver given in the file's solver's place replaces it whole, and would leave out its "
                         f"{' and '.join(left)}: name the image in the file's `solver:` instead, or give its secrets "
                         "and logins again (`--secret`, `--login`)")
    given = bench.solver if given is None else given
    if given is None or isinstance(given, Solver):
        return given
    if isinstance(given, dict):
        if "preset" in given or given.get("dev"):
            resolved = presets.resolve(given.get("preset") or given.get("image") or "",
                                       secrets=given.get("secrets") or (), logins=given.get("logins") or (),
                                       env=given.get("env"), share=given.get("share"),
                                       dev=bool(given.get("dev") or dev))
            if resolved is not None:
                return resolved
        return Solver.of({"name": given.get("name") or given.get("image") or "solver", **given})
    if not isinstance(given, str):
        raise ValueError(f"a solver is its fields, `claude-code`, `codex`, a `--dev` path, an image's name or "
                         f"`house[:LEVEL]`, not {given!r}")
    word, _, level = given.partition(":")
    if word == B.HOUSE:
        if dev:
            raise ValueError("--dev mounts a local solver folder or script, not the house")
        if (level or B.REFERENCE) not in HOUSE_LEVELS:
            raise ValueError(f"the house has no level {level!r}: its levels are {sorted(HOUSE_LEVELS)}")
        return level or B.REFERENCE
    return presets.resolve(given, dev=dev) or Solver.of({"name": given, "image": given})


def _left_out(given, files: dict) -> list[str]:
    """The file's secrets, logins and env that `given` does not name: without them the agent would run with no key or
    cap."""
    if not isinstance(given, (str, dict)) or isinstance(given, str) and given.partition(":")[0] == B.HOUSE:
        return []
    again = given if isinstance(given, dict) else {}
    left = [f"{key} {missing}" for key in ("secrets", "logins")
            if (missing := [name for name in files.get(key) or () if name not in (again.get(key) or ())])]
    if files.get("env") and not again.get("env"):
        left.append(f"env {sorted(files['env'])}")
    return left


def name_of(solver) -> str:
    if solver is None:
        return B.HOUSE
    return f"{B.HOUSE}:{solver}" if isinstance(solver, str) else solver.name
