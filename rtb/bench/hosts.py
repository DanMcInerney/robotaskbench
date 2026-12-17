"""The machines a run starts: this one, and others over SSH.

    rtb run bench.yaml                                          # this machine alone
    rtb run bench.yaml --on here --on lab-a:robotics/rtb        # this machine and lab-a, from its checkout there
    RTB_HOSTS="here lab-a:robotics/rtb lab-b:robotics/rtb" rtb run bench.yaml

**A host** is `here`, this machine, which plays in the run's own process; or an SSH destination (a name of its
config, or user@address) that SSH reaches with no prompt, and its RTB checkout there, relative to the login's home or
absolute (`NAME:CHECKOUT`). The hosts are named once (`hosts_from`): each `--on`; or with none, RTB_HOSTS, which is
such names between spaces or commas, or the path of a file with one a line (`#` starts a comment); or with that unset
the file `rtb/hosts` in the login's configuration folder (XDG_CONFIG_HOME, `~/.config`), written the same. None at
all is this machine alone.

**Another host takes trials as any machine does** (rtb/bench/machine.py): the run starts `rtb join` there, in its
checkout, in its login shell (so what its ~/.profile sets is set), through SSH's forward of the run's socket to a
socket of the host's own (`Ssh.join`: `ssh -R`): so a host needs SSH, Docker, its checkout and nothing open to the
run's machine. The checkout must hold this tree's code (its fingerprint, which `rtb join` says and the run checks),
since the world's image does not hold Docker's client, which a trial's owner runs. `rtb join` there is given the run's
RTB_SEAL_TAG and RTB_REGISTRY (`FORWARDED`), so its images and its keeper are named as the run's are and base/solver
images are pulled by content digest from GHCR or the local fleet registry (loopback-tunneled over SSH with zero
daemon configuration changes). A host of another architecture is refused by name where a single-arch local image
would be pushed. What a host's `rtb join` says goes to `machines/<host>.log` in the run's folder.
"""

from __future__ import annotations

import hashlib
import os
import random
import re
import secrets
import shlex
import subprocess
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

HOSTS_ENV = "RTB_HOSTS"  # the hosts, where no --on names any (`hosts_from`)
PARTIAL_FLEET_ENV = "RTB_ALLOW_PARTIAL_FLEET"  # if truthy, skip unreachable remote hosts when healthy hosts remain
HERE = "here"  # this machine, as a host
TAIL_CHARS = 2000  # of a host's error output, in a refusal
# The run's own settings a host's `rtb join` is given where this process has them: the suffix on its images' and its
# keeper's names, and the registry bases/solvers pull from
FORWARDED = ("RTB_SEAL_TAG", "RTB_REGISTRY", "RTB_RECONNECT_S")
SSH_OPTIONS = ("-o", "BatchMode=yes",  # no prompt: a host SSH cannot reach without one is a lost host
               "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4")
TUNNEL_PORT_BASE = 35000  # remote loopback port band for per-run / per-pull SSH fleet-registry tunnels
TUNNEL_PORT_SPAN = 10000
_TRANSIENT_SSH = (
    "connection reset", "timed out", "temporarily unavailable", "broken pipe",
    "kex_exchange", "ssh_exchange_identification", "connection closed by remote host",
    "tls handshake timeout", "unexpected eof",
)


def _remote_tunnel_port(seed: str | None = None) -> int:
    """Pick a remote loopback listen port in `[35000, 44999]` so concurrent `rtb run` invocations and stale tunnels
    from interrupted runs do not collide on fixed port 5000. Docker allows HTTP pulls on any `127.0.0.1:<port>`."""
    if seed is None:
        return TUNNEL_PORT_BASE + secrets.randbelow(TUNNEL_PORT_SPAN)
    return TUNNEL_PORT_BASE + (int(hashlib.sha256(seed.encode("utf-8")).hexdigest()[:8], 16) % TUNNEL_PORT_SPAN)


def _replace_loopback_port(ref: str, port: int) -> str:
    """Replace the loopback port in `127.0.0.1:PORT[/...]` or `localhost:PORT[/...]` with `127.0.0.1:<port>`."""
    head, sep, rest = ref.partition("/")
    host, colon, _old = head.rpartition(":")
    if not colon or host not in ("127.0.0.1", "localhost"):
        return ref
    return f"127.0.0.1:{port}{sep}{rest}"


@dataclass(frozen=True)
class Host:
    """`here`, or an SSH destination and its RTB checkout (relative to the login's home, or absolute)."""

    name: str
    checkout: str = ""

    @classmethod
    def parse(cls, text: str) -> Host:
        if text == HERE:
            return cls(HERE)
        name, sep, checkout = text.partition(":")
        if not sep or not name or not checkout or name.startswith("-"):  # a name SSH would read as its option
            raise ValueError(f"a host is `{HERE}`, or NAME:CHECKOUT, an SSH destination and its RTB checkout, not "
                             f"{text!r}")
        return cls(name, checkout.removeprefix("~/"))

    @property
    def here(self) -> bool:
        return self.name == HERE


def saved_hosts() -> Path:
    """The file a login's hosts are saved in: `rtb/hosts` in its configuration folder."""
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "rtb" / "hosts"


def hosts_from(named: Sequence[str] | None, env: str | None = None) -> list[Host]:
    """The run's hosts (the module's text): each of `named` (`--on`), or with `named` None or empty what RTB_HOSTS
    says (`env` in its place), or with RTB_HOSTS unset the saved list where there is one. None at all is this
    machine alone. A host named twice is refused."""
    if named:
        hosts = [Host.parse(text) for text in named]
    else:
        said = os.environ.get(HOSTS_ENV) if env is None else env
        if said is None:
            said = str(saved_hosts()) if saved_hosts().is_file() else ""
        said = said.strip()
        if said and said != HERE and (":" not in said or Path(said).expanduser().is_file()):  # a file's path
            try:
                lines = Path(said).expanduser().read_text(encoding="utf-8").splitlines()
            except OSError as e:
                raise ValueError(f"{HOSTS_ENV} names no host (`{HERE}` or NAME:CHECKOUT) and no file that can be "
                                 f"read: {e}") from None
            said = " ".join(line.partition("#")[0] for line in lines)
        hosts = [Host.parse(text) for text in re.split(r"[\s,]+", said.strip()) if text]
    if len({host.name for host in hosts}) != len(hosts):
        raise ValueError(f"a host is named once: {', '.join(host.name for host in hosts)}")
    return hosts or [Host(HERE)]


def image_ids(images: Sequence[str]) -> dict[str, str | None]:
    """Each of `images` by its ID on this machine: None for one it does not hold."""
    out = {}
    for image in sorted(set(images)):
        try:
            got = subprocess.run(["docker", "image", "inspect", "-f", "{{.Id}}", image], capture_output=True,
                                 text=True, timeout=60)
        except (FileNotFoundError, subprocess.TimeoutExpired):  # no Docker that answers: it holds none
            out[image] = None
            continue
        out[image] = got.stdout.strip() if got.returncode == 0 else None
    return out


def arch() -> str:
    """This machine's architecture, as Docker names it (rtb/install/images.py)."""
    from ..install import images

    return images.arch()


class Ssh:
    """The hosts' channel: what the run asks a host, the images it sends one, and the `rtb join` it starts there."""

    def ask(self, host: Host, images: Sequence[str]) -> dict:
        """The host's architecture and the ID of each of `images` it holds (None: not held): its Docker's answer."""
        line = " ; ".join(["docker version -f '{{.Server.Arch}}'",
                           *(f"docker image inspect -f '{{{{.Id}}}}' {shlex.quote(image)} 2>/dev/null || echo -"
                             for image in images)])
        said = subprocess.run(["ssh", *SSH_OPTIONS, host.name, line], capture_output=True, text=True, timeout=120)
        lines = said.stdout.split("\n")
        if said.returncode not in (0, 1) or not lines[0].strip():
            raise ValueError(f"host {host.name} did not say what Docker holds there (exit {said.returncode}): "
                             f"{said.stderr[-TAIL_CHARS:].strip()}")
        ids = [line.strip() for line in lines[1:1 + len(images)]]
        return {"arch": lines[0].strip(), "images": {image: (id_ if id_ not in ("", "-") else None)
                                                    for image, id_ in zip(images, ids)}}

    def pull(self, host: Host, image: str, remote_ref: str, *, tunnel_port: int | None = None) -> str | None:
        """Pull `remote_ref` (a digest-pinned registry reference `<registry>/<repo>@sha256:...`) on `host` and tag it
        as `image`. When `tunnel_port` is set, forwards a fresh remote loopback port over SSH to this machine's local
        fleet registry so concurrent or interrupted runs never collide on port 5000 (with zero Docker daemon config
        edits). Returns None on success, else an error message."""
        pull_ref = remote_ref
        tunnel: list[str] = []
        if tunnel_port:
            rport = tunnel_port if "@sha256:" in image else _remote_tunnel_port()
            pull_ref = _replace_loopback_port(remote_ref, rport)
            tunnel = ["-o", "ExitOnForwardFailure=yes", "-R", f"127.0.0.1:{rport}:127.0.0.1:{tunnel_port}"]
        tag_step = "" if ("@sha256:" in image or pull_ref == image) else f" && docker tag {shlex.quote(pull_ref)} {shlex.quote(image)}"
        cmd = f"docker pull -q {shlex.quote(pull_ref)}{tag_step}"
        done = subprocess.run(["ssh", *SSH_OPTIONS, *tunnel, host.name, cmd], capture_output=True, text=True)
        if done.returncode != 0:
            return f"docker pull {pull_ref} failed on {host.name}: {((done.stderr or '') + (done.stdout or ''))[-TAIL_CHARS:].strip()}"
        return None

    def join(self, host: Host, address: Path, run_id: str, log: Path) -> subprocess.Popen:
        """`rtb join` started on `host`, in its checkout and its login shell, at a socket of its own that SSH forwards
        to the run's `address` (removed there when it ends); what it says, in `log`. In a session of its own, so the
        run's terminal's Ctrl-C reaches it only as the run tells it. If a local loopback fleet registry is active,
        forwards it on a per-run remote loopback port over the same SSH connection and exports `RTB_REGISTRY`."""
        from ..install import images as _images

        there = f"/tmp/rtb-join-{run_id}.sock"
        forwarded = {name: os.environ[name] for name in FORWARDED if os.environ.get(name)}
        reg = forwarded.get("RTB_REGISTRY") or _images.local_registry()
        tunnel: list[str] = []
        if port := _images.loopback_port(reg):
            rport = _remote_tunnel_port(f"join:{run_id}:{host.name}")
            forwarded["RTB_REGISTRY"] = _replace_loopback_port(reg, rport)
            tunnel = ["-R", f"127.0.0.1:{rport}:127.0.0.1:{port}"]
        given = "".join(f"{name}={shlex.quote(val)} " for name, val in forwarded.items())
        line = (f"cd {shlex.quote(host.checkout)} && {'env ' + given if given else ''}.venv/bin/rtb join "
                f"{shlex.quote(there)} --name {shlex.quote(host.name)}; code=$?; rm -f {shlex.quote(there)}; exit $code")
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("ab") as out:
            return subprocess.Popen(["ssh", *SSH_OPTIONS, "-o", "ExitOnForwardFailure=yes", "-o",
                                     "StreamLocalBindUnlink=yes", "-R", f"{there}:{address}", *tunnel, host.name,
                                     f"bash -lc {shlex.quote(line)}"],
                                    stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                    start_new_session=True)


def _is_transient_ssh(text: str) -> bool:
    low = (text or "").lower()
    return any(tok in low for tok in _TRANSIENT_SSH)


def _allow_partial_fleet() -> bool:
    return (os.environ.get(PARTIAL_FLEET_ENV) or "").strip().lower() in ("1", "true", "yes", "on")


def ready(hosts: Sequence[Host], images: dict[str, str | None], say, transport: Ssh | None = None) -> list[str]:
    """Ensure every solver image of `images` (by its ID here: None where this machine holds none) is held on every
    remote host concurrently by pulling by content digest from GHCR / `RTB_REGISTRY` or this machine's local fleet
    registry (replacing `docker save | ssh docker load`). Retries transient SSH/registry glitches.

    Raises ValueError by the host's name where a host cannot be prepared, unless `RTB_ALLOW_PARTIAL_FLEET=1` and at
    least one healthy host remains (in which case skipped host names are returned)."""
    from ..install import images as _images

    transport = transport or Ssh()
    away = [host for host in hosts if not host.here]
    if not away or not images:
        return []
    mine = arch()
    pushed: dict[str, tuple[str, int | None]] = {}
    push_lock = threading.Lock()
    say_lock = threading.Lock()

    def _say(msg: str) -> None:
        with say_lock:
            say(msg)

    def remote_for(image: str) -> tuple[str, int | None]:
        with push_lock:
            if image not in pushed:
                if "@sha256:" in image:
                    pushed[image] = (image, _images.loopback_port(image))
                else:
                    where = _images.registry() or _images.ensure_local_registry()
                    _say(f"publishing {image} to registry {where} for fleet digest pull")
                    ref = _images.push_image(image, where)
                    pushed[image] = (ref, _images.loopback_port(where))
            return pushed[image]

    def _prepare_one(host: Host) -> None:
        held = None
        for attempt in range(1, 3):
            try:
                held = transport.ask(host, list(images))
                break
            except (ValueError, OSError, subprocess.SubprocessError) as exc:
                if attempt >= 2 or not _is_transient_ssh(str(exc)):
                    raise
                time.sleep(random.uniform(0.3, 0.9) * attempt)
        assert held is not None
        for image, id_ in images.items():
            if held["images"].get(image) == id_ and id_ is not None:
                continue
            if "@sha256:" not in image:
                if id_ is None:
                    raise ValueError(f"this machine holds no {image} to share with {host.name}: build or pull it here")
                if held["arch"] != mine:
                    raise ValueError(f"host {host.name} is {held['arch']} and this machine {mine}: {image} as it is here "
                                     f"can't run there, so push a multi-arch digest or build it on {host.name} too")
            remote_ref, tunnel_port = remote_for(image)
            _say(f"pulling {image} on {host.name} by digest ({remote_ref})")
            why = None
            for attempt in range(1, 3):
                why = transport.pull(host, image, remote_ref, tunnel_port=tunnel_port)
                if why is None or attempt >= 2 or not _is_transient_ssh(why):
                    break
                time.sleep(random.uniform(0.5, 1.5) * attempt)
            if why is not None:
                raise ValueError(f"host {host.name} does not hold {image} as this machine does, and it could not be "
                                 f"pulled by digest: {why}")

    failures: list[tuple[Host, Exception]] = []
    if len(away) == 1:
        try:
            _prepare_one(away[0])
        except Exception as exc:  # noqa: BLE001
            failures.append((away[0], exc))
    else:
        with ThreadPoolExecutor(max_workers=min(len(away), 8), thread_name_prefix="rtb-host-ready") as pool:
            futs = {pool.submit(_prepare_one, h): h for h in away}
            for fut in as_completed(futs):
                host = futs[fut]
                try:
                    fut.result()
                except Exception as exc:  # noqa: BLE001
                    failures.append((host, exc))

    if not failures:
        return []
    skipped = [h.name for h, _ in failures]
    remaining = [h for h in hosts if h.name not in skipped]
    if _allow_partial_fleet() and remaining:
        for h, exc in failures:
            _say(f"warning: skipping unreachable host {h.name} ({PARTIAL_FLEET_ENV}=1): {exc}")
        return skipped
    raise failures[0][1]
