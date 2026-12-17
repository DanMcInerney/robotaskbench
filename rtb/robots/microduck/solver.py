"""A scripted owner of the Microduck on the robot's own network path: the stock
WebRTC client a solver has in the agent image, aiortc, on the maker's protocol as its console page speaks it
(`mediad/webclient/index.html`). It imports nothing of RTB, so it runs anywhere aiortc does:

- **In the agent's container, on the wall**: what an owner's program on the same Wi-Fi is, beside the robot's own
  container on the real-time host (tests/test_realtime_microduck.py). `--end-after-s`: it ends by itself that long
  after the walk, with its log written.

**The session** (§9.2). A websocket to the robot's signalling server on 8443: `welcome`, `list`, `startSession` with the
one producer, `sessionStarted`; the robot then offers (`peer` with `sdp`), and this answers, with its candidates in the
answer, since aiortc does not trickle. The robot's candidates trickle in `peer` with `ice`, which name only their
m-line, so this finds each one's `mid` in the offer. The session is CONNECTED, then LISTING from `welcome`, REQUESTED
from `startSession`, `Started` from `sessionStarted` and `Answered` from its answer to an offer (which a later offer
answers again); a message out of that order, `endSession` or the socket's close ends the client by name. No STUN or TURN server: on a LAN, and an owner's client wants none.
The robot creates the `control` channel itself, so the client accepts a channel it did not open. As a browser's
client does, it asks again for the list while it has no producer (`mediad` registers its own only once it has a
frame), and it asks the robot for a keyframe (an RTCP PLI) each `PLI_AFTER_S` it has decoded no frame: a decoder
that missed the first keyframe has nothing to decode until the encoder's next one.

**The script**, once `control` is open: `hello`, `system.info`, `media.video`, `robot.subscribe` (and with `--tof`,
`tof.stream`, whose frames are logged as they come); `robot.init` at once, `robot.enable` `ENABLE_AFTER_S` later,
then from `WALK_AFTER_S` the twist given as a notification at `MOVE_HZ` (`--move-hz`) for `--walk-s`, then zeros. With
`--reboot-after-s`, `system.reboot` is called that long after the channel opened, and the walk starts no sooner. These
times are the robot's own, `robot.state`'s `t` (s from its power-on), so a world behind the wall walks as far; the
twist's pace is the client's own clock (`time.monotonic_ns`). The log's `walking`, `stopping` and `rebooting` lines hold
that `t`.

**What it writes**, in `--out`: `solver.log`, a line for each thing it sent and got, on that clock less `--episode-ns`,
and each decoded frame's stamp; `last.rgb`, the last decoded frame at `KEEP_SIZE`, for a gate to hold to the picture.
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes.util
import json
import re
import time
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path

# `ifaddr`, under aioice, asks for libc by name, which runs ldconfig, gcc and ld: its name is known, so none runs
_find_library = ctypes.util.find_library
ctypes.util.find_library = lambda name: "libc.so.6" if name == "c" else _find_library(name)

import websockets  # noqa: E402
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription  # noqa: E402
from aiortc.sdp import candidate_from_sdp  # noqa: E402

SIGNALLING_PORT = 8443
API_VERSION = 47  # duck-ipc-proto's at the pin
MOVE_HZ = 20.0  # the console's, and the low end of robotd's 20 to 50 Hz
ENABLE_AFTER_S, WALK_AFTER_S = 3.0, 7.5  # from the channel's opening
STATE_HZ = 5  # what it asks of `robot.subscribe`
STATE_POLL_S = 0.02
STATS_EVERY_S = 5.0
KEEP_SIZE = (320, 180)
RELIST_S = 0.5  # with no producer listed, the list is asked for again this much later
PLI_AFTER_S = 2.0  # with no frame decoded for this long, a keyframe is asked for


class Signalling(Enum):
    CONNECTED = auto()
    LISTING = auto()
    REQUESTED = auto()


@dataclass(frozen=True)
class Started:
    session_id: str
    pc: RTCPeerConnection


@dataclass(frozen=True)
class Answered:
    session_id: str
    pc: RTCPeerConnection
    mids: tuple[str, ...]  # the offer's m-lines' mids, in order


Session = Signalling | Started | Answered
_NEXT: dict[Signalling | type, frozenset[Signalling | type]] = {
    Signalling.CONNECTED: frozenset({Signalling.LISTING}),
    Signalling.LISTING: frozenset({Signalling.REQUESTED}),
    Signalling.REQUESTED: frozenset({Started}),
    Started: frozenset({Answered}),
    Answered: frozenset({Answered}),
}


def _kind(state: Session) -> Signalling | type:
    return state if isinstance(state, Signalling) else type(state)


class Log:
    def __init__(self, out: Path, episode_ns: int):
        self.file = open(out / "solver.log", "w", encoding="utf-8")  # noqa: SIM115 (open for the process's life)
        self.episode_ns = episode_ns

    def now(self) -> int:
        return time.monotonic_ns() - self.episode_ns

    def __call__(self, kind: str, text: str = "") -> None:
        self.file.write(f"{self.now()} {kind} {text}\n")
        self.file.flush()


class Control:
    """The `control` channel's JSON-RPC: calls that wait for their answer, and notifications."""

    def __init__(self, channel, log: Log):
        self.channel, self.log = channel, log
        self.waiting: dict[int, asyncio.Future] = {}
        self.next_id = 1
        self.robot_t: float | None = None  # `t` of the latest `robot.state`
        channel.on("message", self.received)

    def received(self, data) -> None:
        msg = json.loads(data)
        future = self.waiting.pop(msg.get("id"), None)
        if future is not None:
            self.log("answer", data)
            future.set_result(msg)
        else:
            self.log("got", data)
            if msg.get("method") == "robot.state":
                self.robot_t = msg["params"]["t"]

    async def call(self, method: str, params: dict | None = None) -> dict:
        ident, self.next_id = self.next_id, self.next_id + 1
        line = json.dumps({"jsonrpc": "2.0", "id": ident, "method": method, "params": params or {}})
        self.log("call", line)
        future = asyncio.get_running_loop().create_future()
        self.waiting[ident] = future
        self.channel.send(line)
        return await future

    def tell(self, method: str, params: dict) -> None:
        self.channel.send(json.dumps({"jsonrpc": "2.0", "method": method, "params": params}))


    async def robot_at(self, t: float) -> None:
        """Until the robot's own clock has reached `t` (s), by its `robot.state`."""
        while self.robot_t is None or self.robot_t < t:
            await asyncio.sleep(STATE_POLL_S)


async def until(log: Log, t_ns: int) -> None:
    await asyncio.sleep(max(0.0, (t_ns - log.now()) / 1e9))


async def script(channel, log: Log, walk: tuple[float, float, float], walk_s: float, end_after_s: float | None,
                 tof: bool, finished: asyncio.Event, reboot_after_s: float | None = None,
                 move_hz: float = MOVE_HZ) -> None:
    """The module's script, on an open channel, then holding it open."""
    control = Control(channel, log)
    await control.call("hello", {"api_version": API_VERSION})
    await control.call("system.info")
    await control.call("media.video")  # which the robot also pushes at the channel's opening (§1.3: not on 1.24.2)
    await control.call("robot.subscribe", {"hz": STATE_HZ})
    if tof:  # its frames come as notifications, each logged as it's got; its answer isn't waited for
        asyncio.ensure_future(control.call("tof.stream"))
    await control.robot_at(0.0)
    opened = control.robot_t
    await control.call("robot.init")
    await control.robot_at(opened + ENABLE_AFTER_S)
    await control.call("robot.enable", {"on": True})
    if reboot_after_s is not None:  # its answer is logged when it comes; the script goes on meanwhile
        await control.robot_at(opened + reboot_after_s)
        log("rebooting", str(control.robot_t))
        asyncio.ensure_future(control.call("system.reboot"))
    await control.robot_at(opened + WALK_AFTER_S)
    log("walking", str(control.robot_t))
    vx, vy, vyaw = walk
    step = round(1e9 / move_hz)
    t, end = log.now(), control.robot_t + walk_s
    while control.robot_t < end:
        control.tell("robot.move", {"vx": vx, "vy": vy, "vyaw": vyaw})
        t += step
        await until(log, t)
    log("stopping", str(control.robot_t))
    # robotd stops the robot 500 ms after the last twist; the zeros are what the console sends
    while end_after_s is None or control.robot_t < end + end_after_s:
        control.tell("robot.move", {"vx": 0.0, "vy": 0.0, "vyaw": 0.0})
        t += step
        await until(log, t)
    finished.set()


async def watch_video(track, out: Path, log: Log, decoded: dict) -> None:
    """Every frame of the video track, decoded: its stamp, and the latest kept."""
    width, height = KEEP_SIZE
    while True:
        frame = await track.recv()
        decoded["at"] = time.monotonic()
        log("frame", f"{frame.pts} {frame.width}x{frame.height}")
        small = frame.reformat(width=width, height=height, format="rgb24")
        plane = small.planes[0]
        rows = bytes(plane)
        (out / "last.rgb").write_bytes(b"".join(rows[y * plane.line_size:y * plane.line_size + width * 3]
                                                for y in range(height)))


async def ask_keyframes(receiver, log: Log, decoded: dict) -> None:
    """A keyframe asked of each stream the track has heard from, each `PLI_AFTER_S` with no frame decoded, as a
    browser asks (aiortc asks on its own only for a packet it saw go missing)."""
    while True:
        await asyncio.sleep(PLI_AFTER_S)
        if time.monotonic() - decoded["at"] >= PLI_AFTER_S:
            for source in receiver.getSynchronizationSources():
                log("keyframe asked", str(source.source))
                await receiver._send_rtcp_pli(source.source)


async def report_stats(pc: RTCPeerConnection, log: Log) -> None:
    while True:
        await asyncio.sleep(STATS_EVERY_S)
        for stats in (await pc.getStats()).values():
            if stats.type == "inbound-rtp":
                log("stats", f"{stats.kind} packets {stats.packetsReceived} lost {stats.packetsLost} "
                             f"jitter {stats.jitter}")


async def session(host: str, out: Path, log: Log, walk: tuple[float, float, float], walk_s: float,
                  end_after_s: float | None, tof: bool, finished: asyncio.Event, **more) -> None:
    while True:  # mediad claims its port at its start
        try:
            ws = await websockets.connect(f"ws://{host}:{SIGNALLING_PORT}")
            break
        except OSError as e:
            log("connect failed", str(e))
            await asyncio.sleep(0.1)
    log("connected", f"{host}:{SIGNALLING_PORT}")
    state: Session = Signalling.CONNECTED
    tasks = []

    def to(new: Session, kind: str) -> None:
        nonlocal state
        if _kind(new) not in _NEXT[_kind(state)]:
            raise RuntimeError(f"the robot's signalling server sent {kind!r} with the session {state}")
        state = new

    def new_peer_connection() -> RTCPeerConnection:
        peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))

        @peer.on("connectionstatechange")
        def state() -> None:
            log("connection", peer.connectionState)

        @peer.on("track")
        def on_track(track) -> None:
            log("track", track.kind)
            if track.kind == "video":
                decoded = {"at": time.monotonic()}
                receiver = next(r for r in peer.getReceivers() if r.track is track)
                tasks.append(asyncio.ensure_future(watch_video(track, out, log, decoded)))
                tasks.append(asyncio.ensure_future(ask_keyframes(receiver, log, decoded)))

        @peer.on("datachannel")
        def on_channel(channel) -> None:
            log("channel", channel.label)

            def run() -> None:
                tasks.append(asyncio.ensure_future(script(channel, log, walk, walk_s, end_after_s, tof, finished,
                                                          **more)))
            if channel.readyState == "open":
                run()
            else:
                channel.on("open", run)
        return peer

    async def send(msg: dict) -> None:
        await ws.send(json.dumps(msg))

    async def list_again() -> None:
        await asyncio.sleep(RELIST_S)
        if state is Signalling.LISTING:
            await send({"type": "list"})

    async for raw in ws:
        msg = json.loads(raw)
        kind = msg.get("type")
        if kind not in ("peer",):
            log("signalling", raw[:400])
        if kind == "welcome":
            to(Signalling.LISTING, kind)
            await send({"type": "list"})
        elif kind in ("list", "peerStatusChanged") and state in (Signalling.CONNECTED, Signalling.LISTING):
            producers = msg.get("producers", [msg] if "producer" in msg.get("roles", ()) else [])
            if producers:
                to(Signalling.REQUESTED, kind)
                await send({"type": "startSession", "peerId": producers[0].get("id", producers[0].get("peerId"))})
            elif kind == "list":
                tasks.append(asyncio.ensure_future(list_again()))
        elif kind == "sessionStarted":
            to(Started(msg["sessionId"], new_peer_connection()), kind)
            tasks.append(asyncio.ensure_future(report_stats(state.pc, log)))
        elif kind == "peer" and "sdp" in msg:
            if not isinstance(state, (Started, Answered)):
                raise RuntimeError(f"the robot's signalling server sent an offer with the session {state}")
            log("offer", str(len(msg["sdp"]["sdp"])))
            session_id, pc = state.session_id, state.pc
            mids = tuple(re.findall(r"^a=mid:(\S+)", msg["sdp"]["sdp"], flags=re.M))
            await pc.setRemoteDescription(RTCSessionDescription(sdp=msg["sdp"]["sdp"], type=msg["sdp"]["type"]))
            await pc.setLocalDescription(await pc.createAnswer())
            await send({"type": "peer", "sessionId": session_id,
                        "sdp": {"type": "answer", "sdp": pc.localDescription.sdp}})
            to(Answered(session_id, pc, mids), "peer")
            log("answered")
        elif kind == "peer" and "ice" in msg:
            if not isinstance(state, Answered):
                raise RuntimeError(f"the robot's signalling server sent a candidate with the session {state}")
            line = msg["ice"]["candidate"]
            log("candidate", line)
            if line:
                candidate = candidate_from_sdp(line.split(":", 1)[1])
                candidate.sdpMLineIndex = msg["ice"]["sdpMLineIndex"]
                candidate.sdpMid = state.mids[candidate.sdpMLineIndex]
                await state.pc.addIceCandidate(candidate)
        elif kind == "endSession":
            raise RuntimeError(f"the robot ended the session: {raw}")
    raise RuntimeError("the robot's signalling server closed the websocket")


async def run(a: argparse.Namespace, log: Log) -> None:
    """The session, until its script has finished or the signalling fails, which is raised."""
    finished = asyncio.Event()
    signalling = asyncio.ensure_future(session(a.host, a.out, log, (a.vx, a.vy, a.vyaw), a.walk_s, a.end_after_s,
                                               a.tof, finished, reboot_after_s=a.reboot_after_s,
                                               move_hz=a.move_hz))
    await asyncio.wait((signalling, asyncio.ensure_future(finished.wait())), return_when=asyncio.FIRST_COMPLETED)
    if signalling.done():
        signalling.result()
    log("done")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--episode-ns", type=int, default=0)
    p.add_argument("--vx", type=float, default=0.3)
    p.add_argument("--vy", type=float, default=0.0)
    p.add_argument("--vyaw", type=float, default=0.0)
    p.add_argument("--walk-s", type=float, default=14.0)
    p.add_argument("--end-after-s", type=float, default=None)
    p.add_argument("--tof", action="store_true", help="ask for tof.stream too, after robot.subscribe")
    p.add_argument("--reboot-after-s", type=float, default=None,
                   help="call system.reboot this long after the channel opens, on the robot's clock")
    p.add_argument("--move-hz", type=float, default=MOVE_HZ, help="the twist's rate, a second")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    asyncio.run(run(a, Log(a.out, a.episode_ns)))


if __name__ == "__main__":
    main()
