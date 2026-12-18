"""A machine taking a run's trials: `rtb join ADDRESS`, and the part
of a run that its own machine plays.

**Joining.** The machine opens its line to the run's socket (rtb/bench/wire.py) and is given the run's plan. It keeps
the plan's secrets in its own process's environment, where a solver's box is given them by name as anywhere
(rtb/box/solver.py); checks that it holds each solver image by the run's ID and that each robot of the plan is set up
here (rtb/install/doctor.py's `ready`, whose lack it names with the `rtb setup` that gets it); makes this tree's own
images for those robots (rtb/trial/trial.py's `build`); and says it is fit, or why not.

**Taking trials.** Every RENEW_S, and as soon as a trial of its ends, it asks the run what waits that it may take, and
takes what its keeper says it has room for now. For each kind that waits it builds the very ask its trial will put to
the keeper (`Trial.ask`) and asks the keeper how many more of them it holds (`holds`), beside its own trials that have
not asked yet: each of its trials asks under the word `<run>/<trial>` (rtb/keeper/client.py's `asking_for`), which the
keeper's `status` tells back. A machine running none of the run's trials takes one of the first kind it could ever
hold though the keeper says it has no room now. A cold layout blocked on another scene stays with the run so
a different worker may take it. Where memory allows, hint one upcoming CPU model to the current renderer. A kind it could never hold it names to the run (`never`): one too large for its
CPUs or its memory, by its keeper's word, and a camera kind whose every GPU here is too small for a renderer
(rtb/render/health.py's `never_draws`), which until 2 December 2026 it took, each trial refused as it started and
not judged, where another machine could have drawn it. While it asks its keeper,
which may take longer to answer than a lease lasts, it tells the run it is alive every RENEW_S (`_alive_while`): a
lease is renewed only by what its machine says. Until 2 December 2026 one slow keeper lost a machine every trial it
held (the review's A-D).

**Playing one.** Each trial is played in a thread of its own, under a stop of its own (rtb/core/stopping.py), into a
folder of its own (`<into>/<id>.try<n>`): `play` or `play_match` (rtb/trial/play.py), each side by its player, the
run's solver or the house at its level. An error that leaves `play` is the record's (`failed`), not the machine's: it
would fail again. Then its record goes back to the run, with its folder where the machine is not the run's own, on a
connection of its own (`give`), and the folder is removed here (`remove_tree`: what a trial's containers wrote as root
too). The run's own machine plays into the run's folder, and sends no folder.

**The run decides, the machine follows.** A trial the run took back (its lease ran out while the machine said
nothing) is stopped, and its record is not given; so is every trial of a machine the run counts gone (it said nothing
for a lease's length), which is told so as it next speaks, and leaves. The run's `stop` stops every trial; its `over`, with none running
here, ends the machine. A run whose line closes is gone: every trial is stopped, since its record could go nowhere.
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
from collections import deque
from collections.abc import Callable
from contextvars import copy_context
from dataclasses import dataclass, field
from enum import Enum, auto
from functools import partial
from pathlib import Path
from typing import TypeVar

from ..box import solver as box_mod
from ..core import stopping
from ..core.adaptive import backoff_delay
from ..core.ending import MachineUnready
from ..core.provenance import tree_fingerprint
from ..exits import Exit
from ..keeper import client as keeper
from ..moves import no_move
from . import wire
from .bench import SOLVER, Planned

ASK_MOST = 64  # kinds of trial the run says wait, at once: the first of them
RECENT_WORLD_S = 180.0  # worlds run within the renderer's idle window stay preferred without cross-process probing
STOP_LOOK_S = 0.5  # cheap control heartbeat during a stop-on-void run, independent of capacity checks
JOIN_TRIES = 10  # a second apart
GIVE_TRIES = 4  # transient socket retries when uploading a finished trial record/folder
R = TypeVar("R")


class PlayPhase(Enum):
    """Explicit lifecycle of one trial playing on a machine: RUNNING -> ENDED or TAKEN_BACK (both terminal)."""

    RUNNING = auto()
    ENDED = auto()
    TAKEN_BACK = auto()


_PLAY_NEXT: dict[PlayPhase, frozenset[PlayPhase]] = {
    PlayPhase.RUNNING: frozenset({PlayPhase.ENDED, PlayPhase.TAKEN_BACK}),
    PlayPhase.ENDED: frozenset(),
    PlayPhase.TAKEN_BACK: frozenset(),
}


@dataclass
class _Playing:
    """One trial under way here: the run's trial, its try, its folder, its stop and its ask of the keeper."""

    trial: Planned
    try_: int
    folder: Path
    word: str
    ask: keeper.Ask
    stop: stopping.Stop = field(default_factory=stopping.Stop)
    phase: PlayPhase = PlayPhase.RUNNING
    world_void: dict | None = None

    def to(self, phase: PlayPhase) -> None:
        if phase not in _PLAY_NEXT[self.phase]:
            raise no_move(f"playing trial {self.trial.id}", self.phase, phase)
        self.phase = phase


def _to_stderr(text: str) -> None:
    print(f"rtb join: {text}", file=sys.stderr, flush=True)


class Unfit(RuntimeError):
    """This machine cannot take the run's trials, and why."""


class Machine:
    """One machine's part in a run (the module's text). `address`: the run's socket. `into`: where its trials are
    played (a folder of its own in RTB's cache unless given). `own`: the run's own machine, which plays into the run's
    folder (`into`) and sends no folder back."""

    def __init__(self, address: str | Path, *, name: str | None = None, into: Path | None = None, own: bool = False,
                 say: Callable[[str], None] = _to_stderr, reconnect_s: float | None = None):
        self.address, self.name, self.own, self.say = Path(address), name or socket.gethostname(), own, say
        self.into = into
        self.session = uuid.uuid4().hex[:12]
        if reconnect_s is None:
            raw_rec = os.environ.get("RTB_RECONNECT_S", "").strip()
            self.reconnect_s = float(raw_rec) if raw_rec else 0.0
        else:
            self.reconnect_s = max(0.0, float(reconnect_s))
        self.running: dict[str, _Playing] = {}
        self.ended = threading.Event()  # a trial of its ended or a live signal arrived: look again at once
        self.lock = threading.Lock()
        self._pending_signals: deque[dict] = deque(maxlen=128)
        self.asks: dict[str, keeper.Ask] = {}  # by kind
        self.drawn: dict[tuple[str, ...], str | None] = {}  # why no camera could draw on these devices here, if so
        self.line: wire.Line | None = None
        self.plan: dict = {}
        self.solver = None
        self.external_cases: dict[str, Path] = {}
        self._content: tempfile.TemporaryDirectory | None = None
        self.leaving = False  # its own operator stopped it: its trials go back to the run, to be played elsewhere
        self._slots = None  # lazy SlotPool for standing-slot reuse + standby pre-warming (RTB_SLOTS != "0")
        self._recent_worlds: dict[str, float] = {}  # world -> last monotonic time run on this machine

    # ---------------------------------------------------------------------------------------------------- its life
    def take(self) -> int:
        """Join the run and take its trials until it is over: `Exit.PASSED`; `NO_VERDICT` where no run answered, the
        run refused this machine or counts it gone, this machine was unfit for it (each said, with why) or the run went
        away; `INTERRUPTED` where its operator stopped it (`leave`)."""
        try:
            import resource

            soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
            want = min(65536, hard) if hard != resource.RLIM_INFINITY else 65536
            if soft < want:
                resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
        except (ImportError, OSError, ValueError):
            pass
        for left in range(JOIN_TRIES, 0, -1):  # SSH's forward of the run's socket may come a moment after its command
            try:
                self.line = wire.connect(self.address, 10.0)
                break
            except OSError as e:
                if left == 1:
                    self.say(f"no run answers at {self.address}: {e}")
                    return int(Exit.NO_VERDICT)
                stopping.sleep(1.0)
        try:
            if (why := self._join()) is not None:
                self.say(why)
                return int(Exit.NO_VERDICT)
            while True:
                try:
                    return self._rounds()
                except (wire.Closed, OSError, TimeoutError) as e:
                    if self.reconnect_s > 0.0 and not self.leaving and self._reconnect():
                        continue
                    self.say(f"the run's line closed ({type(e).__name__}: {e}): every trial here is stopped")
                    self._stop_all()
                    return int(Exit.NO_VERDICT)
        finally:
            self._wait_all()
            if self._slots is not None:
                self._slots.close()
                self._slots = None
            if self.line is not None:
                self.line.close()
            if self._content is not None:
                self._content.cleanup()

    def _reconnect(self) -> bool:
        """Attempt bounded jittered reconnect within `self.reconnect_s` while keeping in-flight trials alive."""
        deadline = time.monotonic() + self.reconnect_s
        attempt = 0
        while time.monotonic() < deadline and not self.leaving:
            attempt += 1
            if self.line is not None:
                try:
                    self.line.close()
                except OSError:
                    pass
                self.line = None
            delay = min(max(0.1, deadline - time.monotonic()), backoff_delay(attempt, base_s=0.5, cap_s=5.0))
            time.sleep(delay)
            try:
                line = wire.connect(self.address, min(10.0, max(1.0, deadline - time.monotonic())))
                line.send({
                    "op": "join",
                    "machine": self.name,
                    "tree": tree_fingerprint(),
                    "session": self.session,
                    "reconnect": True,
                    "reconnect_s": self.reconnect_s,
                })
                ans = line.receive(10.0)
                if ans.get("reconnected"):
                    self.line = line
                    self.say(f"{self.name} reconnected to run {self.plan.get('id')}")
                    return True
                line.close()
                if "refused" in ans:
                    return False
            except (wire.Closed, OSError, TimeoutError, ValueError):
                continue
        return False

    def _join(self) -> str | None:
        answer = self._say({
            "op": "join",
            "stage_external": not self.own,
            "machine": self.name,
            "tree": tree_fingerprint(),
            "session": self.session,
            **({"reconnect_s": self.reconnect_s} if self.reconnect_s > 0.0 else {}),
        })
        if "refused" in answer:
            return f"the run refused {self.name}: {answer['refused']}"
        self.plan = answer["plan"]
        if self.into is None:
            from ..core.paths import cache_dir

            self.into = cache_dir("joined", self.plan["id"])
        try:
            self._stage_external_cases()
            self._verify_cases()
            self._fit()
        except Unfit as e:
            self.line.send({"say": "unfit", "why": str(e)})
            return f"{self.name} cannot take this run's trials: {e}"
        self._say({"say": "fit"})
        self.say(f"{self.name} joined run {self.plan['id']}")
        return None

    def _stage_external_cases(self) -> None:
        """Use only verified files from this join, with local paths for readiness and execution."""
        from ..core.case_arg import path_digest

        content = self.plan.get("content")
        if not content:
            if not self.own and self.plan.get("external_cases"):
                raise Unfit("external cases require a complete package transfer")
            return
        self.into.mkdir(parents=True, exist_ok=True)
        self._content = tempfile.TemporaryDirectory(prefix=".external-", dir=self.into)
        base = Path(self._content.name).resolve()
        _, refused_files = wire.receive_folder(self.line, base)
        if refused_files or any(p.is_symlink() for p in base.rglob("*")) or path_digest(base) != content["hash"]:
            raise Unfit("incomplete or invalid external case transfer")
        for key, rel in content["paths"].items():
            dest = (base / rel).resolve()
            if not dest.is_relative_to(base) or not dest.exists():
                raise Unfit(f"invalid external case path {rel!r}")
            self.external_cases[key] = dest
        for field in ("robots", "worlds"):
            self.plan[field] = [str(self.external_cases.get(k, k)) for k in self.plan[field]]

    def _verify_cases(self) -> None:
        """A successful transfer alone does not prove the files still match the original plan."""
        for case, robot, expected in self.plan.get("case_digests", ()):
            try:
                local = str(self.external_cases.get(robot, robot))
                actual = self._case_arg(case).content_digest(robot=local)
            except (OSError, ValueError) as exc:
                raise Unfit(f"cannot load {case} for {robot}: {exc}") from exc
            if actual != expected:
                raise Unfit(f"case or robot inputs changed for {case} on {robot}")

    def _case_arg(self, named: str):
        from ..core.case_arg import CaseArg

        return CaseArg.from_root(self.external_cases.get(named, named))

    def _fit(self) -> None:
        from ..box.solver import Solver
        from ..install import doctor
        from ..trial import trial as T
        from .hosts import image_ids

        for name, value in (self.plan.get("secrets") or {}).items():  # kept in this process alone (the module's text)
            os.environ[name] = value
        try:
            self.solver = Solver.of(self.plan["solver"]) if self.plan.get("solver") else None
        except ValueError as e:
            raise Unfit(str(e)) from None
        wanted = self.plan.get("images") or {}
        held = image_ids(list(wanted))
        if wrong := [image for image, id_ in wanted.items() if held.get(image) != id_]:
            raise Unfit(", ".join(f"{image} is {held.get(image) or 'not here'}, the run's {wanted[image]}"
                                  for image in wrong))
        robots = list(self.plan.get("robots") or ())
        found = doctor.ready(doctor.built_images(), robots, self.plan.get("worlds"))
        if lacks := {robot: what for robot, what in found.items() if what}:
            raise Unfit("; ".join(f"{robot} lacks {', '.join(what)}" for robot, what in lacks.items())
                        + ": `rtb setup" + "".join(f" --robot {robot}" for robot in lacks) + "` here gets it")
        try:
            for robot in robots:
                T.build(robot=robot)
        except Exception as e:  # noqa: BLE001 (said whole: a machine that cannot make its images takes nothing)
            raise Unfit(f"this tree's images could not be made: {type(e).__name__}: {e}") from None

    def _on_signal(self, trial_id: str, sig) -> None:
        """Enqueue a live mid-trial upstream signal from a solver thread and wake `_rounds` promptly."""
        with self.lock:
            self._pending_signals.append({"trial": trial_id, **sig.as_dict()})
        self.ended.set()

    def _flush_signals(self) -> None:
        with self.lock:
            if not self._pending_signals:
                return
            batch = list(self._pending_signals)
            self._pending_signals.clear()
        self._say({"say": "signal", "signals": batch})

    def _warm_worlds(self) -> set[str]:
        """Worlds currently running on this machine or finished within `RECENT_WORLD_S`."""
        now = time.monotonic()
        with self.lock:
            cutoff = now - RECENT_WORLD_S
            self._recent_worlds = {w: ts for w, ts in self._recent_worlds.items() if ts >= cutoff}
            return {p.ask.world for p in self.running.values() if p.ask and p.ask.world} | set(self._recent_worlds)

    def _warm_kinds(self, waiting: list[dict]) -> list[str]:
        """Return kind keys among `waiting` matching warm worlds (active/recent) or warm idle robot slots."""
        warm_robots = (self._slots.warm_robots()
                       if self._slots is not None and hasattr(self._slots, "warm_robots") else set())
        worlds = self._warm_worlds()
        if not warm_robots and not worlds:
            return []
        both, by_world, by_robot = [], [], []
        for k in waiting:
            kind = k["kind"]
            ask = self.asks.get(kind)
            w_hit = bool(ask and ask.world and ask.world in worlds)
            r_hit = (k.get("trial") or {}).get("robot") in warm_robots
            if w_hit and r_hit:
                both.append(kind)
            elif w_hit:
                by_world.append(kind)
            elif r_hit:
                by_robot.append(kind)
        return [*both, *by_world, *by_robot]

    def _world_void(self, playing: _Playing, verdict: dict) -> None:
        with self.lock:
            if playing.world_void is None:
                playing.world_void = verdict
                self.ended.set()

    def _heartbeat_s(self) -> float:
        if self.plan.get("stop_on_void"):
            return min(STOP_LOOK_S, wire.RENEW_S)
        return wire.RENEW_S

    def _rounds(self) -> int:
        while True:
            self._flush_signals()
            answer = self._say({"say": "waiting", "running": sorted(self.running)})
            if "refused" in answer:
                return self._gone(answer["refused"])
            yours = set(answer.get("yours") or ())
            with self.lock:
                for playing in self.running.values():
                    if playing.trial.id not in yours and playing.phase is PlayPhase.RUNNING:
                        playing.to(PlayPhase.TAKEN_BACK)  # its lease ran out: another machine has it
                        self.say(f"{playing.trial.id} was taken back by the run: stopped")
                        playing.stop.ask()
            if (answer.get("over") or answer.get("stop") or self.leaving) and not self.running:
                self._say({"say": "bye"})
                self.say(f"{self.name} leaves run {self.plan['id']}: " + ("its operator stopped it" if self.leaving
                                                                         else "it is over"))
                return int(Exit.INTERRUPTED if self.leaving else Exit.PASSED)
            waiting = answer.get("waiting") or []
            hint_wait = float(answer.get("wait_s") or 0.0)
            if waiting and not (answer.get("drain") or answer.get("stop") or self.leaving):
                (want, never), refused = self._alive_while(partial(self._room, waiting[:ASK_MOST]))
                if refused is not None:
                    return self._gone(refused)
                if want or never:
                    # A capped grant must include the scene the placement forecast relied on.
                    layouts = [k for k in want if k in self.asks and self.asks[k].gl_scene]
                    warm = layouts or self._warm_kinds(waiting[:ASK_MOST])
                    lease_msg = {"say": "lease", "want": want, "never": never, **({"warm": warm} if warm else {})}
                    lease_ans = self._say(lease_msg)
                    if lease_ans.get("wait_s"):
                        hint_wait = float(lease_ans["wait_s"])
                    for said in lease_ans.get("leased") or ():
                        self._start(said)
            sleep_s = min(wire.RENEW_S, max(0.05, hint_wait)) if hint_wait > 0.0 else wire.RENEW_S
            # Keep stop latency independent of the expensive keeper/capacity polling interval.
            deadline = time.monotonic() + sleep_s
            while not self.ended.wait(min(sleep_s, self._heartbeat_s())):
                sleep_s = deadline - time.monotonic()
                if sleep_s <= 0 or self._say({"say": "alive"}).get("stop"):
                    break
            self.ended.clear()

    def _say(self, message: dict) -> dict:
        if self.plan.get("stop_on_void"):
            with self.lock:
                for play in self.running.values():
                    if play.world_void and play.phase is not PlayPhase.TAKEN_BACK:
                        message["world_void"] = {"trial": play.trial.id, "try": play.try_,
                                                 "failure": play.world_void["failure"]}
                        break
        self.line.send(message)
        answer = self.line.receive(wire.RENEW_S * 12)
        if answer.get("stop"):
            self._stop_all()
        return answer

    def _alive_while(self, work: Callable[[], R]) -> tuple[R, str | None]:
        """`work()`, which says nothing on the line, while another thread says `{"say": "alive"}` on it every
        RENEW_S (the module's text): what it returned, and the run's refusal where the run counts this machine gone.
        A line that closes meanwhile is raised here, as any is."""
        done, heard = threading.Event(), {}

        def beat() -> None:
            try:
                while not done.wait(self._heartbeat_s()):
                    if "refused" in (answer := self._say({"say": "alive"})):
                        heard["refused"] = answer["refused"]
                        return
            except (wire.Closed, OSError, TimeoutError) as e:
                heard["closed"] = e

        beating = threading.Thread(target=beat, name="rtb-join-alive", daemon=True)
        beating.start()
        try:
            done_with = work()
        finally:
            done.set()
            beating.join()  # the line is the caller's again
        if "closed" in heard:
            raise heard["closed"]
        return done_with, heard.get("refused")

    def _gone(self, why: str) -> int:
        """The run counts this machine gone (it said nothing for a lease's length) and has given its trials to
        others: each is stopped here, its record given to nobody."""
        with self.lock:
            for playing in self.running.values():
                if playing.phase is PlayPhase.RUNNING:
                    playing.to(PlayPhase.TAKEN_BACK)
        self.say(f"the run counts {self.name} gone ({why}): every trial here is stopped")
        self._stop_all()
        return int(Exit.NO_VERDICT)

    # ------------------------------------------------------------------------------------------------------ room
    def _room(self, waiting: list[dict]) -> tuple[dict[str, int], dict[str, str]]:
        """How many of each kind that waits to take now, and the kinds this machine could never hold (the module's
        text)."""
        want: dict[str, int] = {}
        never: dict[str, str] = {}
        try:
            asked = {trial.get("owner") for trial in keeper.status().get("trials") or ()}
            with self.lock:
                beside = [p.ask for p in self.running.values() if p.word not in asked]
                alone = not self.running
            # OpenGL needs a quiet device to start. Place can join it once loaded.
            # Within each group, pack worlds already warm on this machine/renderer before cold worlds
            # (preserving plan order within each tie group) so sharded Filament workers stay hot.
            choices = []
            for kind in waiting:
                trial = Planned.of(kind["trial"])
                choices.append((kind, trial, self._ask_of(kind["kind"], trial)))
            warm_worlds = self._warm_worlds()
            preload = None
            for kind, trial, ask in sorted(
                choices,
                key=lambda item: (item[2].gl_scene is None, not (item[2].world and item[2].world in warm_worlds)),
            ):
                if (small := self._never_drawn(ask.devices)) is not None:
                    never[kind["kind"]] = small
                    continue
                held = keeper.holds(ask, beside=beside, most=kind["count"])
                if held["never"] is not None:
                    never[kind["kind"]] = held["never"]
                    continue
                if device := held.get("scene_wait"):
                    if preload is None and ask.gl_scene and held["can_preload"]:
                        preload = (device, ask.gl_scene, trial.seed)
                    continue
                n = held["count"] or (1 if alone else 0)
                if n:
                    want[kind["kind"]] = n
                    beside += [ask] * n
                    alone = False
            if preload:
                from ..render import start

                start.preload(*preload)
        except MachineUnready as e:  # its keeper did not answer: no room this round
            self.say(f"no room taken this round: {e}")
        return want, never

    def _never_drawn(self, devices: tuple[str, ...]) -> str | None:
        """Why this machine could never draw a trial's cameras on any of `devices` (rtb/render/health.py's
        `never_draws`), looked at once a run: a GPU's memory in all does not change."""
        from ..render import health

        if devices not in self.drawn:
            self.drawn[devices] = health.never_draws(devices)
        return self.drawn[devices]

    def _ask_of(self, kind: str, trial: Planned) -> keeper.Ask:
        """What a trial of `trial`'s kind asks of the keeper: its trial's own `ask`, built as its `play` builds it."""
        if kind not in self.asks:
            self.asks[kind] = self._trial(trial, Path(os.devnull)).ask()
        return self.asks[kind]

    def _trial(self, trial: Planned, folder: Path):
        from ..box.share import Share
        from ..box.solver import Solver
        from ..core.case_arg import CaseArg
        from ..trial import trial as T

        played = {side: T.SOLVER if isinstance(self._player_of(word), Solver) else self._player_of(word)
                  for side, word in trial.players}
        solver = box_mod.box_key(p for _, word in trial.players if isinstance(p := self._player_of(word), Solver))
        share = self.solver.box_share if self.solver is not None else Share()
        robot = str(self.external_cases.get(trial.robot, trial.robot))
        return T.Trial(self._case_arg(trial.case), trial.seed, folder, robot=None if trial.is_multi_robot else robot,
                       players=played, share=share, camera=self.plan.get("camera"), limit_s=trial.limit_override_s,
                       time_scale=trial.time_scale, solver=solver)

    def _player_of(self, word: str):
        """Who plays a side the plan says `word` plays: the run's solver (a `Solver`, or the house's level where the
        house is the run's solver), or the house at the level it names."""
        if word == SOLVER:
            return self.solver if self.solver is not None else self.plan["house"]
        return word.partition(":")[2]

    # ----------------------------------------------------------------------------------------------------- a trial
    def _start(self, said: dict) -> None:
        trial = Planned.of(said)
        playing = _Playing(trial, said["try"], self.into / f"{trial.id}.try{said['try']}",
                           f"{self.plan['id']}/{trial.id}", self.asks.get(said["kind"]) or self._ask_of(said["kind"],
                                                                                                   trial))
        with self.lock:
            self.running[trial.id] = playing
            if playing.ask and playing.ask.world:
                self._recent_worlds[playing.ask.world] = time.monotonic()
        self.say(f"{trial.id} (try {playing.try_}) starts")
        threading.Thread(target=copy_context().run, args=(self._play, playing), name=f"rtb-trial-{trial.id}",
                         daemon=True).start()

    def _play(self, playing: _Playing) -> None:
        from ..trial.play import observing_voids

        trial = playing.trial
        notify = partial(self._world_void, playing) if self.plan.get("stop_on_void") else None
        try:
            with observing_voids(notify), stopping.under(playing.stop), keeper.asking_for(playing.word), \
                    box_mod.observing_signals(partial(self._on_signal, trial.id)):
                try:
                    record = self._played(playing)
                except stopping.Stopped:
                    record = failed(trial, self.name, "it was stopped: the run's operator stopped it, or the run took "
                                                      "it back", stopped=True)
                except Exception as e:  # noqa: BLE001 (the record's: it would fail again)
                    record = failed(trial, self.name, f"{type(e).__name__}: {e}", error=traceback.format_exc())
            # A stop during solver grace can interrupt classification. Keep the triggering verdict.
            if playing.world_void and not record.get("result"):
                record["result"] = {"void": playing.world_void}
            with self.lock:
                if playing.phase is PlayPhase.RUNNING:
                    playing.to(PlayPhase.ENDED)
                give = playing.phase is PlayPhase.ENDED and not self.leaving
            if give:  # else the run gives it to another machine
                self._give(playing, record)
        except Exception as e:  # noqa: BLE001 (a record that could not be given: the run's lease runs out)
            self.say(f"{trial.id}: its record could not be given to the run: {type(e).__name__}: {e}")
        finally:
            if not self.own:
                remove_tree(playing.folder)
            with self.lock:
                self.running.pop(trial.id, None)
                if playing.ask and playing.ask.world:
                    self._recent_worlds[playing.ask.world] = time.monotonic()
            self.ended.set()

    def _use_slots(self) -> bool:
        from ..trial import play as P

        if os.environ.get("RTB_SLOTS", "1").strip().lower() in ("0", "false", "no", "off"):
            return False
        # Skip standing slots whenever a test has monkeypatched `rtb.trial.play.play`.
        return getattr(P.play, "__module__", "") == "rtb.trial.play"

    def _slot_pool(self):
        with self.lock:
            if self._slots is None:
                from ..trial.slot import SlotPool

                self._slots = SlotPool(max_standby=2)
            return self._slots

    def _played(self, playing: _Playing) -> dict:
        """The trial played into its folder, its `trial.json` naming the run, the trial and its try, and the bench
        file's name and hash (rtb/record): its record."""
        from ..trial.play import play, play_match

        trial, folder = playing.trial, playing.folder
        players = {side: self._player_of(word) for side, word in trial.players}
        case = self._case_arg(trial.case).source
        run = {"id": self.plan["id"], "trial": trial.id, "try": playing.try_, "bench": self.plan.get("bench")}
        options = {"camera": self.plan.get("camera"), "run": run}
        if trial.limit_override_s is not None:
            options["limit_s"] = run["limit_override_s"] = trial.limit_override_s
        if trial.time_scale is not None:
            options["time_scale"] = run["time_scale"] = trial.time_scale
        if trial.is_multi_robot:
            return play_match(case, trial.seed, players, folder, **options)
        robot = str(self.external_cases.get(trial.robot, trial.robot))
        if not trial.scripted and self._use_slots():
            return self._slot_pool().play(case, robot, trial.seed, players["robot"], folder, **options)
        return play(case, robot, trial.seed, players["robot"], folder, **options)

    def _give(self, playing: _Playing, record: dict) -> None:
        """Send finished trial record (and folder for remote workers) with jittered retry on transient socket errors."""
        last_err: Exception | None = None
        for attempt in range(1, GIVE_TRIES + 1):
            line = None
            try:
                line = wire.connect(self.address, 30.0)
                sends = not self.own and playing.folder.is_dir()
                line.send({"op": "give", "machine": self.name, "run": self.plan["id"], "id": playing.trial.id,
                           "try": playing.try_, "record": record, "folder": sends})
                if sends:
                    sent, unread = wire.send_folder(line, playing.folder)
                    if unread:
                        self.say(f"{playing.trial.id}: {len(unread)} files of its folder could not be read here, and were "
                                 f"left out: {', '.join(unread[:5])}")
                answer = line.receive(wire.FOLDER_S)
                if not answer.get("kept"):
                    self.say(f"{playing.trial.id}: the run did not keep its record: {answer.get('why')}")
                return
            except (wire.Closed, OSError, TimeoutError) as e:
                last_err = e
                if attempt < GIVE_TRIES and not self.leaving:
                    delay = backoff_delay(attempt, base_s=min(1.0, wire.RENEW_S * 0.5), cap_s=min(10.0, wire.RENEW_S * 2))
                    time.sleep(delay)
                    continue
                raise
            finally:
                if line is not None:
                    line.close()
        if last_err is not None:
            raise last_err

    # ------------------------------------------------------------------------------------------------- stopping
    def leave(self) -> None:
        """Its own operator's Ctrl-C: every trial here stopped, none given, and the machine leaves the run, which
        gives them to another machine (the module's text)."""
        self.leaving = True
        self._stop_all()
        self.ended.set()

    def _stop_all(self) -> None:
        with self.lock:
            for playing in self.running.values():
                playing.stop.ask()

    def _wait_all(self) -> None:
        """Until every trial here has ended, its teardown with it."""
        while self.running:
            self.ended.wait(1.0)
            self.ended.clear()


def failed(trial: Planned, machine: str, why: str, *, stopped: bool = False, error: str | None = None) -> dict:
    """The record of a trial that `play` could not end with one of its own: invalid, scored nowhere, run again by no
    one. Who played it is named as `play` names it."""
    return {"case": trial.label, "robot": trial.robot, "seed": trial.seed, "players": dict(trial.players),
            "machine_name": machine, "valid": False, "problems": [f"{machine} could not play it: {why}"],
            "notes": [], "metrics": {}, "result": None, **({"stopped_by": "operator"} if stopped else {}),
            **({"error": error} if error else {})}


def remove_tree(folder: Path) -> None:
    """`folder` removed, what a trial's containers wrote there as root with it: what this user cannot remove is
    removed from a container of this tree's world image, as root there (RTB's own image: nothing is fetched)."""
    shutil.rmtree(folder, ignore_errors=True)
    if not folder.exists():
        return
    from ..trial.trial import IMAGES

    subprocess.run(["docker", "run", "--rm", "--network", "none", "--entrypoint", "rm", "-v",
                    f"{folder.parent}:/gone", IMAGES["world"], "-rf", f"/gone/{folder.name}"],
                   capture_output=True, timeout=120)


def join(address: str | Path, *, name: str | None = None, into: Path | None = None) -> int:
    """`rtb join ADDRESS`: this machine takes the trials of the run whose socket is `address` until it is over (the
    module's text): its exit code (`Machine.take`); a Ctrl-C stops its trials and leaves them to the run, and a SIGTERM
    ends the process at once, its trials left to the keeper and the run."""
    from ..hosts.teardown import TERM_ENDS, owner

    machine = Machine(address, name=name, into=into)
    with owner(TERM_ENDS, act=machine.leave):
        return machine.take()

