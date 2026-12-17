"""A solver's logins: an agent's own account on this machine, lent to its box for its run (rtb/box/solver.py).

A coding agent that signs in with its maker's account keeps a login file in its home: Codex's `auth.json` (`codex
login`, a ChatGPT plan's) and Claude Code's `.credentials.json` (`claude`, signed in). A solver names the logins its
command needs (`logins: [codex]`), and its trial gives its box's user a copy of this machine's file as it starts the
box, before any clock (rtb/trial/trial.py's `_start_box`), at the same place in its own home (`KINDS`), and nothing
else of the home it came from: no session, history, setting or memory of another run's or of the owner's. The copy
goes in as an archive, owned by the box's user, mode 600: this machine's file is mounted nowhere, and its own owner and
mode stay as they are. A Docker that does not answer in its time (`STEP_S`) is the machine's (`NoAnswer`): the trial
never started, and is played again. Until 2 December 2026 the lend came at the solver's launch, on its clock, and a
lend that failed left a trial invalid and never played again, its world run to its limit with no one playing.

**Given back.** An agent may refresh its login as it runs, and a refresh spends the login it began from. So when the
run ends the box's copy is read back, and where it changed and this machine's file did not, it takes this machine's
place, whole, by a rename beside it. It is read back once more when the trial is over and nothing runs in the box,
since a program the agent left running may refresh it after its run (Codex leaves one), and given back again where it
changed since. Where both changed, this machine's is kept, and the run's record says so; a copy that is no plain
file, or is larger than any login (`MOST_BYTES`), is given back to no one. One lock (`lock_path`) holds every
give-back on the machine, of every RTB process.

**Kept out.** The record keeps the logins' names alone, as it does a secret's. Each string of a login long enough to be
a token (`TOKEN_CHARS`), as lent, and each that took the place of one of those in a copy read back, is replaced in
what the solver printed and in anything else the trial keeps, as a secret's value is (rtb/box/scrub.py). A box's
home is not its `/work`, so nothing of it is kept after the trial.

**Not checked:** that a copy given back is a login of the same account as the one lent. A solver could leave another
account's login, or a file that is no login, in the box, and this machine would take it (the review of 2 December
2026); its owner signs in again then.

A solver whose login is not on the machine that runs it is refused there before anything starts, by name; a run's
other machines each lend their own (rtb/bench/machine.py).
"""

from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import tarfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from ..hosts import machine
from ..hosts.room import NoAnswer

STEP_S = 30.0  # a box's `docker exec` or `docker cp` for a login
TOKEN_CHARS = 16  # a string of a login's this long or longer is scrubbed from what the solver printed
MOST_BYTES = 1 << 20  # a login read back from its box past this is refused: one is a few kilobytes
ARCHIVE_BYTES = 64 * 1024  # what `docker cp`'s archive holds beside the file: its headers, padding and end


@dataclass(frozen=True)
class Kind:
    """A login an agent keeps in its home: its `name` in a solver's `logins`, the variable that moves that home on
    this machine, the home's `folder` under a user's home where none moves it, and the login's `file` in it."""

    name: str
    variable: str
    folder: str
    file: str

    def here(self) -> Path:
        """This machine's login file."""
        moved = os.environ.get(self.variable)
        return (Path(moved) if moved else Path.home() / self.folder) / self.file


KINDS = {kind.name: kind for kind in (Kind("codex", "CODEX_HOME", ".codex", "auth.json"),
                                       Kind("claude-code", "CLAUDE_CONFIG_DIR", ".claude", ".credentials.json"))}


def lock_path() -> Path:
    """The file whose lock holds a give-back (the module's text): in RTB's cache, beside its other locks."""
    from ..core.paths import cache_dir

    return cache_dir("locks") / "logins.lock"


def check(names: list[str], here: bool) -> None:
    """Raise, by name, for a login RTB doesn't know, or (`here`) one this machine hasn't signed in with."""
    if unknown := [name for name in names if name not in KINDS]:
        raise ValueError(f"no login {', '.join(map(repr, unknown))}: the logins are {', '.join(KINDS)}")
    if len(set(names)) != len(names):
        raise ValueError(f"logins {names}: each once")
    if here and (missing := [name for name in names if not KINDS[name].here().is_file()]):
        raise ValueError("not signed in on this machine: "
                         + ", ".join(f"{name} (no {KINDS[name].here()})" for name in missing))


@dataclass
class Lent:
    """What a box was lent for a run: its container, each login's path in it and the bytes it was given, each copy of
    a login read back that differed from the one before (`give_back`), in order, and this machine's file as the last
    give-back left it (`held`), where one was given back."""

    box: str
    given: dict[str, tuple[str, bytes]] = field(default_factory=dict)
    back: dict[str, list[bytes]] = field(default_factory=dict)
    held: dict[str, bytes] = field(default_factory=dict)

    def words(self) -> list[str]:
        """Each string of the logins long enough to be a token: as lent, and of each copy read back, each that took
        the place of one the lent copy holds (a token the box refreshed), the longest first (so none is left half
        replaced). Nothing else the box wrote there: until 2 December 2026 every string of it counted, so a solver
        could blank any text of its own record by writing it into its login, and a megabyte of them took minutes."""
        found: set[str] = set()
        for name, (_, data) in self.given.items():
            lent = _strings(data)
            found.update(lent.values())
            for copy in self.back.get(name, ()):
                found.update(s for at, s in _strings(copy).items() if at in lent and s != lent[at])
        return sorted(found, key=len, reverse=True)


def _strings(data: bytes) -> dict[tuple, str]:
    """A login's strings of TOKEN_CHARS or more, by their place in it: its JSON's, every one at any depth (by the keys
    and indexes to it), or its lines (by number) where it isn't JSON."""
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
    """The box's user, as its solver's command runs as it (the image's own): its uid, gid and home."""
    said = _docker("exec", box, "sh", "-c", 'printf "%s %s %s" "$(id -u)" "$(id -g)" "$HOME"').decode().split()
    if len(said) != 3 or said[2] in ("", "/"):
        raise RuntimeError(f"the box's user has no home of its own to sign in from: {' '.join(said)!r}")
    return int(said[0]), int(said[1]), PurePosixPath(said[2])


def _jwt_exp(token: str) -> float | None:
    """Decode the `exp` claim (epoch seconds) of an unverified JWT string, or None."""
    parts = token.split(".")
    if len(parts) != 3 or not parts[1]:
        return None
    try:
        pad = "=" * (-len(parts[1]) % 4)
        payload = json.loads(base64.urlsafe_b64decode(parts[1] + pad).decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None
    exp = payload.get("exp") if isinstance(payload, dict) else None
    return float(exp) if isinstance(exp, (int, float)) and not isinstance(exp, bool) and exp > 0 else None


def token_expiry(data: bytes) -> float | None:
    """Best-effort expiry timestamp (epoch seconds) extracted from an OAuth login file (JWT `exp` or
    `expires_at` / `expiresAt` fields), or None if no recognizable expiry is present."""
    try:
        tree = json.loads(data.decode("utf-8", "replace"))
    except ValueError:
        return None
    best: float | None = None
    todo = [tree]
    while todo:
        node = todo.pop()
        if isinstance(node, dict):
            for key, val in node.items():
                low = str(key).lower()
                if low in ("expires_at", "expiresat", "exp") and isinstance(val, (int, float)) and not isinstance(val, bool):
                    ts = float(val)
                    if ts > 1e12:  # epoch milliseconds (e.g. Claude Code `claudeAiOauth.expiresAt`)
                        ts /= 1000.0
                    if ts > 0 and (best is None or ts > best):
                        best = ts
                elif isinstance(val, str) and val.count(".") == 2 and len(val) >= 32:
                    exp = _jwt_exp(val)
                    if exp is not None and (best is None or exp > best):
                        best = exp
                elif isinstance(val, (dict, list)):
                    todo.append(val)
        elif isinstance(node, list):
            todo.extend(item for item in node if isinstance(item, (dict, list)))
    return best


def needs_refresh_soon(names: list[str], margin_s: float = 300.0, *, now: float | None = None) -> list[str]:
    """Return login names on this machine whose access token expires within `margin_s` seconds."""
    ts = time.time() if now is None else float(now)
    soon: list[str] = []
    for name in names:
        kind = KINDS.get(name)
        if kind is None:
            continue
        try:
            data = kind.here().read_bytes()
        except OSError:
            continue
        exp = token_expiry(data)
        if exp is not None and exp - ts <= margin_s:
            soon.append(name)
    return soon


def lend(names: list[str], box: str) -> Lent:
    """A copy of each of this machine's logins `names`, put in the box's user's home (the module's text)."""
    lent = Lent(box)
    if not names:
        return lent
    uid, gid, home = _user(box)
    # Read host login snapshots under the shared lock so concurrent `give_back` writes never race `lend`.
    snapshots: dict[str, bytes] = {}
    with machine.file_lock(lock_path()):
        for name in names:
            snapshots[name] = KINDS[name].here().read_bytes()
    packed = io.BytesIO()
    with tarfile.open(fileobj=packed, mode="w") as tar:
        for name in names:
            kind = KINDS[name]
            folder = (home / kind.folder).relative_to("/")
            data = snapshots[name]
            for path, mode, body in ((folder, 0o700, None), (folder / kind.file, 0o600, data)):
                entry = tarfile.TarInfo(path.as_posix())
                entry.uid, entry.gid, entry.mode = uid, gid, mode
                if body is None:
                    entry.type = tarfile.DIRTYPE
                    tar.addfile(entry)
                else:
                    entry.size = len(body)
                    tar.addfile(entry, io.BytesIO(body))
            lent.given[name] = (f"/{folder / kind.file}", data)
    _docker("cp", "-a", "-", f"{box}:/", data=packed.getvalue())  # -a: the archive's owners, the box's user's
    return lent


def _read_back(box: str, inside: str) -> bytes | None:
    """The box's copy of a login now; None where it is gone (or the box is), or is no plain file (a link, a folder).
    One over MOST_BYTES is refused, and read no further: a solver, or a program it left running, may fill the file,
    and its disk holds gigabytes."""
    most = MOST_BYTES + ARCHIVE_BYTES
    with subprocess.Popen(["docker", "cp", f"{box}:{inside}", "-"], stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, **machine.host().apart()) as reading:
        late = threading.Event()

        def stop() -> None:
            late.set()
            reading.kill()

        timer = threading.Timer(STEP_S, stop)  # a Docker that does not answer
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
    """After the run: each login the box changed, given back to this machine where this machine's is as it was lent
    (the module's text). Notes for the run's record of what was given back, and of what was not."""
    notes = []
    for name, (inside, given) in lent.given.items():
        try:
            notes.extend(_give_back(name, inside, given, lent))
        except (OSError, RuntimeError, tarfile.TarError, subprocess.TimeoutExpired) as e:
            notes.append(f"the box's {name} login could not be read back or given back: {e}")
    return notes


def _give_back(name: str, inside: str, given: bytes, lent: Lent) -> list[str]:
    """The box's copy given back where it changed since it was last read (a trial reads it as its solver's run ends,
    and again once nothing runs in the box: rtb/trial/trial.py), and this machine's is as the box was lent it or as
    the last give-back left it. Until 2 December 2026 a second read compared it with the copy lent, and kept this
    machine's whenever the first had given one back."""
    now = _read_back(lent.box, inside)
    if now is None or now == (lent.back.get(name) or [given])[-1]:
        return []
    lent.back.setdefault(name, []).append(now)  # its tokens are scrubbed from what the trial keeps (`Lent.words`)
    here = KINDS[name].here()
    with machine.file_lock(lock_path()):
        try:
            mine = here.read_bytes()
        except OSError:
            mine = None
        newer_expiry = False
        if mine != lent.held.get(name, given):
            now_exp = token_expiry(now)
            mine_exp = token_expiry(mine) if mine is not None else None
            if now_exp is not None and mine_exp is not None and now_exp > mine_exp:
                newer_expiry = True
            else:
                return [f"the box refreshed its {name} login while this machine's changed too: this machine's is kept"]
        beside = here.with_name(f"{here.name}.rtb-{os.getpid()}")
        fd = os.open(beside, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(now)
            f.flush()
            os.fsync(f.fileno())
        os.replace(beside, here)
        lent.held[name] = now
    if newer_expiry:
        return [f"the box refreshed its {name} login (newer expiry): given back to this machine"]
    return [f"the box refreshed its {name} login: given back to this machine"]
