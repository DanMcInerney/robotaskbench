"""A solver's logins: a coding agent's own account on this machine (its login file, `KINDS`), lent to its box.

- **Lent.** Before any clock starts, the box's user gets a copy, mode 600. This machine's file is mounted nowhere.
- **Given back.** An agent's refresh spends the login it began from. So the box's copy is read back as the run ends, and
  once more when nothing runs in the box (Codex leaves a program running), and replaces this machine's file if only the
  box's changed.
- **Kept out.** Every string of a login long enough to be a token is replaced in all that the trial keeps.
- **Not checked:** that a login given back is of the same account. A solver could leave another there; its owner then
  signs in again."""

from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import tarfile
import threading
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from ..hosts import machine
from ..hosts.room import NoAnswer

STEP_S = 30.0
TOKEN_CHARS = 16  # a login's string this long or longer is scrubbed
MOST_BYTES = 1 << 20  # of a login read back: one is a few kilobytes
ARCHIVE_BYTES = 64 * 1024  # what `docker cp`'s archive holds beside the file


@dataclass(frozen=True)
class Kind:
    """A login an agent keeps in its home, `folder`: `variable`, if it has one, moves that home on this machine. `apart`
    is where this machine keeps the one it lends, if not there."""

    name: str
    variable: str
    folder: str
    file: str
    apart: str = ""

    def here(self) -> Path:
        moved = os.environ.get(self.variable)
        return (Path(moved) if moved else Path.home() / (self.apart or self.folder)) / self.file


KINDS = {kind.name: kind for kind in (Kind("codex", "CODEX_HOME", ".codex", "auth.json"),
                                       Kind("claude-code", "CLAUDE_CONFIG_DIR", ".claude", ".credentials.json"),
                                       # Apart: a desktop has its login in the keyring, and deletes one in its folder
                                       Kind("antigravity", "", ".gemini/antigravity-cli",
                                            "antigravity-oauth-token-unified", apart=".gemini/antigravity-rtb"))}


def lock_path() -> Path:
    from ..core.paths import cache_dir

    return cache_dir("locks") / "logins.lock"


def check(names: list[str], here: bool) -> None:
    if unknown := [name for name in names if name not in KINDS]:
        raise ValueError(f"no login {', '.join(map(repr, unknown))}: the logins are {', '.join(KINDS)}")
    if len(set(names)) != len(names):
        raise ValueError(f"logins {names}: each once")
    if here and (missing := [name for name in names if not KINDS[name].here().is_file()]):
        raise ValueError("not signed in on this machine: "
                         + ", ".join(f"{name} (no {KINDS[name].here()})" for name in missing))


@dataclass
class Lent:
    """What a box was lent: each login's path in it and its bytes (`given`), each differing copy read back since
    (`back`), and this machine's file as the last give-back left it (`held`)."""

    box: str
    given: dict[str, tuple[str, bytes]] = field(default_factory=dict)
    back: dict[str, list[bytes]] = field(default_factory=dict)
    held: dict[str, bytes] = field(default_factory=dict)

    def words(self) -> list[str]:
        """The tokens lent, and those that took their place in a copy read back, the longest first, so that none is left
        half replaced. Nothing else of a copy: a solver could blank any text of its own record by writing it there."""
        found: set[str] = set()
        for name, (_, data) in self.given.items():
            lent = _strings(data)
            found.update(lent.values())
            for copy in self.back.get(name, ()):
                found.update(s for at, s in _strings(copy).items() if at in lent and s != lent[at])
        return sorted(found, key=len, reverse=True)


def _strings(data: bytes) -> dict[tuple, str]:
    """A login's strings of TOKEN_CHARS or more, by their place: in its JSON, or by line where it isn't JSON."""
    text = data.decode("utf-8", "replace")
    try:
        tree = json.loads(text)
    except ValueError:
        return {("line", n): line.strip() for n, line in enumerate(text.splitlines())
                if len(line.strip()) >= TOKEN_CHARS}
    found, todo = {}, [((), tree)]
    while todo:
        at, node = todo.pop()
        if isinstance(node, dict):
            todo.extend(((*at, key), value) for key, value in node.items())
        elif isinstance(node, list):
            todo.extend(((*at, n), value) for n, value in enumerate(node))
        elif isinstance(node, str) and len(node) >= TOKEN_CHARS:
            found[at] = node
    return found


def _docker(*args: str, data: bytes | None = None) -> bytes:
    try:
        done = subprocess.run(["docker", *args], input=data, capture_output=True, timeout=STEP_S,
                              **machine.host().apart())
    except subprocess.TimeoutExpired:
        raise NoAnswer(f"docker {args[0]} did not answer in {STEP_S:g} s, for a box's login") from None
    if done.returncode != 0:
        raise RuntimeError(f"docker {args[0]}: {done.stderr.decode('utf-8', 'replace').strip()}")
    return done.stdout


def _user(box: str) -> tuple[int, int, PurePosixPath]:
    said = _docker("exec", box, "sh", "-c", 'printf "%s %s %s" "$(id -u)" "$(id -g)" "$HOME"').decode().split()
    if len(said) != 3 or said[2] in ("", "/"):
        raise RuntimeError(f"the box's user has no home of its own to sign in from: {' '.join(said)!r}")
    return int(said[0]), int(said[1]), PurePosixPath(said[2])


def token_expiry(data: bytes) -> float | None:
    """When a login's access token expires (epoch seconds), if its file says so: Claude Code writes the time beside the
    token, in milliseconds, and Codex's token is a JWT that holds it."""
    try:
        tree = json.loads(data)
        if "claudeAiOauth" in tree:
            return float(tree["claudeAiOauth"]["expiresAt"]) / 1000
        body = tree["tokens"]["access_token"].split(".")[1]
        return float(json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))["exp"])
    except (AttributeError, LookupError, OverflowError, TypeError, ValueError):  # a solver may have written anything
        return None


def lend(names: list[str], box: str) -> Lent:
    """Put a copy of each of this machine's logins `names` in the home of the box's user."""
    lent = Lent(box)
    if not names:
        return lent
    uid, gid, home = _user(box)
    # Under the lock, so that no give-back writes them meanwhile
    snapshots: dict[str, bytes] = {}
    with machine.file_lock(lock_path()):
        for name in names:
            snapshots[name] = KINDS[name].here().read_bytes()
    packed = io.BytesIO()
    with tarfile.open(fileobj=packed, mode="w") as tar:
        for name in names:
            kind = KINDS[name]
            data = snapshots[name]
            inside = home / kind.folder / kind.file
            # Each folder below the home too: Docker makes one that isn't named, and makes it root's
            folders = [at for at in reversed(inside.parents) if home in at.parents]
            for path, mode, body in (*((at, 0o700, None) for at in folders), (inside, 0o600, data)):
                entry = tarfile.TarInfo(str(path.relative_to("/")))
                entry.uid, entry.gid, entry.mode = uid, gid, mode
                if body is None:
                    entry.type = tarfile.DIRTYPE
                    tar.addfile(entry)
                else:
                    entry.size = len(body)
                    tar.addfile(entry, io.BytesIO(body))
            lent.given[name] = (str(inside), data)
    _docker("cp", "-a", "-", f"{box}:/", data=packed.getvalue())  # -a: the archive's owners
    return lent


def _read_back(box: str, inside: str) -> bytes | None:
    """The box's copy of a login now; None where it is gone or is no plain file. One over MOST_BYTES is refused and read
    no further: a solver may have filled it with gigabytes."""
    most = MOST_BYTES + ARCHIVE_BYTES
    with subprocess.Popen(["docker", "cp", f"{box}:{inside}", "-"], stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, **machine.host().apart()) as reading:
        late = threading.Event()

        def stop() -> None:
            late.set()
            reading.kill()

        timer = threading.Timer(STEP_S, stop)
        timer.start()
        try:
            packed = reading.stdout.read(most + 1)
        finally:
            timer.cancel()
        if len(packed) > most:
            reading.kill()
            raise RuntimeError(f"its copy in the box is over {MOST_BYTES} bytes, which no login is")
        if late.is_set():
            raise RuntimeError(f"docker cp did not answer in {STEP_S:g} s")
        if reading.wait() != 0:
            return None
    with tarfile.open(fileobj=io.BytesIO(packed), mode="r") as tar:
        member = next((m for m in tar.getmembers() if m.isfile()), None)
        got = tar.extractfile(member) if member is not None else None
        return got.read() if got is not None else None


def give_back(lent: Lent) -> list[str]:
    """Give back each login that the box changed and this machine did not. Returns notes for the run's record."""
    notes = []
    for name, (inside, given) in lent.given.items():
        try:
            notes.extend(_give_back(name, inside, given, lent))
        except (OSError, RuntimeError, tarfile.TarError, subprocess.TimeoutExpired) as e:
            notes.append(f"the box's {name} login could not be read back or given back: {e}")
    return notes


def _give_back(name: str, inside: str, given: bytes, lent: Lent) -> list[str]:
    """Give one back, if it changed since it was last read and this machine's is as last lent or given back."""
    now = _read_back(lent.box, inside)
    if now is None or now == (lent.back.get(name) or [given])[-1]:
        return []
    lent.back.setdefault(name, []).append(now)  # so that its tokens are scrubbed too
    here = KINDS[name].here()
    with machine.file_lock(lock_path()):
        try:
            mine = here.read_bytes()
        except OSError:
            mine = None
        both_changed = mine != lent.held.get(name, given)
        if both_changed:  # the one that expires later is the last refreshed
            expires, ours = token_expiry(now), None if mine is None else token_expiry(mine)
            if not (expires and ours and expires > ours):
                return [f"the box refreshed its {name} login while this machine's changed too: this machine's is kept"]
        beside = here.with_name(f"{here.name}.rtb-{os.getpid()}")
        fd = os.open(beside, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(now)
            f.flush()
            os.fsync(f.fileno())
        os.replace(beside, here)
        lent.held[name] = now
    newer = " (newer expiry)" if both_changed else ""
    return [f"the box refreshed its {name} login{newer}: given back to this machine"]
