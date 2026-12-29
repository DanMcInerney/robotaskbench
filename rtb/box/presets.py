"""Solvers with no image to build: `claude-code`, `codex`, and a local folder (`--dev`). Each becomes an ordinary
`Solver` on RTB's own box image."""

from __future__ import annotations

import os
from pathlib import Path

from . import login
from .solver import Solver

SOLVER_MOUNT = "/opt/solver"
DEV_ENTRYPOINTS = (
    ("solve.sh", ("sh",)),
    ("solve.py", ("python3",)),
    ("main.py", ("python3",)),
    ("run.sh", ("sh",)),
)

# The examples' own scripts, run without their images
_EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
CLAUDE_CODE_SCRIPT = (_EXAMPLES / "claude-code" / "solve.sh").read_text(encoding="utf-8")
CODEX_SCRIPT = (_EXAMPLES / "codex" / "solve.sh").read_text(encoding="utf-8")

PRESET_NAMES = ("claude-code", "codex")


def is_local_path(spec: str) -> bool:
    if not isinstance(spec, str):
        return False
    return spec.startswith(("./", "../", "/", "~/")) or spec in (".", "..")


def resolve(spec: str, *, secrets: list[str] = (), logins: list[str] = (), env: dict[str, str] | None = None,
            share: dict | None = None, dev: bool = False, here: bool = True) -> Solver | None:
    """The `Solver` that `spec` names, or None: it is then an image's name."""
    extra_env = dict(env or {})
    extra_share = dict(share or {})
    given_secrets = list(secrets)
    given_logins = list(logins)

    if dev:
        return _dev_solver(spec, given_secrets, given_logins, extra_env, extra_share, here=here)
    if spec == "claude-code":
        return _claude_code(given_secrets, given_logins, extra_env, extra_share, here=here)
    if spec == "codex":
        return _codex(given_secrets, given_logins, extra_env, extra_share, here=here)
    if spec.startswith("policy://"):
        raise ValueError(f"solver {spec!r}: a policy server plays only `--clock step_locked`. In a real-time trial a "
                         "program in the box drives the robot, and may ask your server (`reach: [host:PORT]`)")
    if is_local_path(spec):
        raise ValueError(f"solver {spec!r} looks like a local path: pass `--dev` to live bind-mount it unsealed "
                         "(zero docker build), or build a Docker image for sealed runs")
    return None


def _claude_code(secrets: list[str], logins: list[str], env: dict[str, str], share: dict, *, here: bool) -> Solver:
    if not secrets and not logins:
        if os.environ.get("ANTHROPIC_API_KEY"):
            secrets = ["ANTHROPIC_API_KEY"]
        elif login.KINDS["claude-code"].here().is_file():
            logins = ["claude-code"]
        elif here:
            raise ValueError("solver claude-code: set ANTHROPIC_API_KEY in this shell, or sign in with `claude` "
                             f"(no {login.KINDS['claude-code'].here()})")
    for key in ("MODEL", "EFFORT", "MAX_USD"):
        if key not in env and os.environ.get(key):
            env[key] = os.environ[key]
    return Solver.of({"name": "claude-code", "image": None, "command": ["sh", "-c", CLAUDE_CODE_SCRIPT],
                      "secrets": secrets, "logins": logins, "env": env, "share": share}, here=here)


def _codex(secrets: list[str], logins: list[str], env: dict[str, str], share: dict, *, here: bool) -> Solver:
    if not secrets and not logins:
        if login.KINDS["codex"].here().is_file():
            logins = ["codex"]
        elif os.environ.get("OPENAI_API_KEY"):
            secrets = ["OPENAI_API_KEY"]
        elif here:
            raise ValueError("solver codex: sign in with `codex login` "
                             f"(no {login.KINDS['codex'].here()}) or set OPENAI_API_KEY in this shell")
    for key in ("MODEL", "EFFORT"):
        if key not in env and os.environ.get(key):
            env[key] = os.environ[key]
    return Solver.of({"name": "codex", "image": None, "command": ["sh", "-c", CODEX_SCRIPT],
                      "secrets": secrets, "logins": logins, "env": env, "share": share}, here=here)


def _dev_solver(spec: str, secrets: list[str], logins: list[str], env: dict[str, str], share: dict,
                *, here: bool) -> Solver:
    path = Path(spec).expanduser().resolve()
    if here and not path.exists():
        raise ValueError(f"dev solver path does not exist: {path}")
    if path.is_file():
        mount_dir = path.parent
        inside = f"{SOLVER_MOUNT}/{path.name}"
        if path.suffix == ".py":
            cmd = ["python3", inside]
        elif path.suffix == ".sh":
            cmd = ["sh", inside]
        else:
            cmd = [inside]
        name = f"dev:{path.stem}"
    else:
        mount_dir = path
        cmd = []
        if path.is_dir():
            for filename, runner in DEV_ENTRYPOINTS:
                if (path / filename).is_file():
                    cmd = [*runner, f"{SOLVER_MOUNT}/{filename}"]
                    break
        if here and not cmd:
            expected = ", ".join(name for name, _ in DEV_ENTRYPOINTS)
            raise ValueError(f"dev solver folder {path} has no entrypoint ({expected}): add one, or point "
                             "--solver directly at a script file")
        cmd = cmd or ["sh", f"{SOLVER_MOUNT}/solve.sh"]
        name = f"dev:{path.name}"
    env.setdefault("SOLVER_DIR", SOLVER_MOUNT)
    return Solver.of({"name": name, "image": None, "command": cmd, "secrets": secrets, "logins": logins,
                      "env": env, "share": share, "mount": str(mount_dir), "unsealed": True}, here=here)
