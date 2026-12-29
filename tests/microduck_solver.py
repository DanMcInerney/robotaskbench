"""A scripted owner of the Microduck on the robot's network: aiortc, the stock WebRTC client a solver has, on the
maker's protocol as its console page speaks it (mediad/webclient/index.html). It imports nothing of RTB. Its times are
the robot's own (`robot.state`'s `t`), so a world behind the wall walks as far. `--out` gets `solver.log` and
`last.rgb`, the last frame."""

from __future__ import annotations

import argparse
import asyncio
import ctypes.util
import json
import re
import time
from pathlib import Path

# `ifaddr`, under aioice, asks for libc by name, which would run ldconfig, gcc and ld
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
KEEP_SIZE = (320, 180)
RELIST_S = 0.5  # with no producer listed, the list is asked for again this much later: mediad registers late
PLI_AFTER_S = 2.0  # with no frame decoded for this long, a keyframe is asked for


class Log:
    def __init__(self, out: Path):
        self.file = open(out / "solver.log", "w", encoding="utf-8")  # noqa: SIM115 (open for the process's life)

    def __call__(self, kind: str, text: str = "") -> None:
        self.file.write(f"{time.monotonic_ns()} {kind} {text}\n")
        self.file.flush()


class Control:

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
        """Until the robot's own clock has reached `t` (s)."""
        while self.robot_t is None or self.robot_t < t:
            await asyncio.sleep(STATE_POLL_S)


async def script(channel, log: Log, vx: float, walk_s: float, end_after_s: float, finished: asyncio.Event) -> None:
    control = Control(channel, log)
    await control.call("hello", {"api_version": API_VERSION})
    await control.call("system.info")
    await control.call("media.video")  # the robot pushes it at the opening too, but not with GStreamer 1.24.2
    await control.call("robot.subscribe", {"hz": STATE_HZ})
    await control.robot_at(0.0)
    opened = control.robot_t
    await control.call("robot.init")
    await control.robot_at(opened + ENABLE_AFTER_S)
    await control.call("robot.enable", {"on": True})
    await control.robot_at(opened + WALK_AFTER_S)

    async def move(vx: float, until: float) -> None:
        while control.robot_t < until:
            control.tell("robot.move", {"vx": vx, "vy": 0.0, "vyaw": 0.0})
            await asyncio.sleep(1 / MOVE_HZ)

    log("walking", str(control.robot_t))
    stop = control.robot_t + walk_s
    await move(vx, stop)
    log("stopping", str(control.robot_t))
    await move(0.0, stop + end_after_s)  # the zeros the console sends
    finished.set()


async def watch_video(track, out: Path, log: Log, decoded: dict) -> None:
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
    """Asks for a keyframe each `PLI_AFTER_S` with no frame decoded, as a browser does: aiortc asks only for a packet it
    saw go missing, and a decoder that missed the first keyframe decodes nothing."""
    while True:
        await asyncio.sleep(PLI_AFTER_S)
        if time.monotonic() - decoded["at"] >= PLI_AFTER_S:
            for source in receiver.getSynchronizationSources():
                log("keyframe asked", str(source.source))
                await receiver._send_rtcp_pli(source.source)


async def session(a: argparse.Namespace, log: Log, finished: asyncio.Event) -> None:
    while True:  # mediad claims its port at its start
        try:
            ws = await websockets.connect(f"ws://{a.host}:{SIGNALLING_PORT}")
            break
        except OSError as e:
            log("connect failed", str(e))
            await asyncio.sleep(0.1)
    log("connected", f"{a.host}:{SIGNALLING_PORT}")
    asked = False  # for the robot's session
    session_id, pc = "", None  # once the session has started
    mids: list[str] = []  # the offer's m-lines' mids, in order
    tasks = []

    def new_peer_connection() -> RTCPeerConnection:
        peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))

        @peer.on("connectionstatechange")
        def changed() -> None:
            log("connection", peer.connectionState)

        @peer.on("track")
        def on_track(track) -> None:
            log("track", track.kind)
            if track.kind == "video":
                decoded = {"at": time.monotonic()}
                receiver = next(r for r in peer.getReceivers() if r.track is track)
                tasks.append(asyncio.ensure_future(watch_video(track, a.out, log, decoded)))
                tasks.append(asyncio.ensure_future(ask_keyframes(receiver, log, decoded)))

        @peer.on("datachannel")
        def on_channel(channel) -> None:
            log("channel", channel.label)

            def run() -> None:
                tasks.append(asyncio.ensure_future(script(channel, log, a.vx, a.walk_s, a.end_after_s, finished)))
            if channel.readyState == "open":
                run()
            else:
                channel.on("open", run)
        return peer

    async def send(msg: dict) -> None:
        await ws.send(json.dumps(msg))

    async def list_again() -> None:
        await asyncio.sleep(RELIST_S)
        if not asked:
            await send({"type": "list"})

    async for raw in ws:
        msg = json.loads(raw)
        kind = msg.get("type")
        if kind != "peer":
            log("signalling", raw[:400])
        if kind == "welcome":
            await send({"type": "list"})
        elif kind in ("list", "peerStatusChanged") and not asked:
            producers = msg.get("producers", [msg] if "producer" in msg.get("roles", ()) else [])
            if producers:
                asked = True
                await send({"type": "startSession", "peerId": producers[0].get("id", producers[0].get("peerId"))})
            elif kind == "list":
                tasks.append(asyncio.ensure_future(list_again()))
        elif kind == "sessionStarted":
            session_id, pc = msg["sessionId"], new_peer_connection()
        elif kind == "peer" and "sdp" in msg:
            log("offer", str(len(msg["sdp"]["sdp"])))
            mids = re.findall(r"^a=mid:(\S+)", msg["sdp"]["sdp"], flags=re.M)
            await pc.setRemoteDescription(RTCSessionDescription(sdp=msg["sdp"]["sdp"], type=msg["sdp"]["type"]))
            await pc.setLocalDescription(await pc.createAnswer())
            await send({"type": "peer", "sessionId": session_id,
                        "sdp": {"type": "answer", "sdp": pc.localDescription.sdp}})
            log("answered")
        elif kind == "peer" and "ice" in msg:
            line = msg["ice"]["candidate"]
            log("candidate", line)
            if line:
                candidate = candidate_from_sdp(line.split(":", 1)[1])
                candidate.sdpMLineIndex = msg["ice"]["sdpMLineIndex"]
                candidate.sdpMid = mids[candidate.sdpMLineIndex]
                await pc.addIceCandidate(candidate)
        elif kind == "endSession":
            raise RuntimeError(f"the robot ended the session: {raw}")
    raise RuntimeError("the robot's signalling server closed the websocket")


async def run(a: argparse.Namespace, log: Log) -> None:
    """Until the script has finished or the signalling fails, which is raised."""
    finished = asyncio.Event()
    signalling = asyncio.ensure_future(session(a, log, finished))
    await asyncio.wait((signalling, asyncio.ensure_future(finished.wait())), return_when=asyncio.FIRST_COMPLETED)
    if signalling.done():
        signalling.result()
    log("done")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--host", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--vx", type=float, required=True)
    p.add_argument("--walk-s", type=float, required=True)
    p.add_argument("--end-after-s", type=float, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    asyncio.run(run(a, Log(a.out)))


if __name__ == "__main__":
    main()
