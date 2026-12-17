"""A live camera, its pictures drawn by the renderer of its device: what a world's robot sees.

The plant asks for a frame at the camera's rate with the poses of that moment; the camera's own thread has it drawn
while the world keeps running, and the newest frame is what `observe` returns, stamped with the simulation time it
shows. A request is skipped while the previous one is still being drawn, so a slow renderer lowers the frame rate
instead of building a queue. A picture that fails stops the camera: the error, printed and kept with the time of the
picture it was for (`report`'s `error` and `error_t`), makes a trial's record invalid (rtb/trial/classify.py), and
every later request is skipped.

The camera's `state`: starting while its part joins its world's scene in the renderer (link.py), then idle; drawing
from a request until its frame is published, and idle again; stopped, with its error, by a start or a picture that
failed; closed by `close`, after which nothing more is asked of it (a frame being drawn is still published, and a
picture that fails then still stops it with its error).

    cam = Camera(world, width=640, height=480, fovy=70, movers=[...])
    cam.request(t, cam_pose, {"resident": (x, y, yaw)})   # non-blocking: its `Ticket`; None while the last frame is drawing
    cam.latest()   # {"t", "format": "jpeg", "width", "height", "data": base64} or None
    cam.draw(60.0, t, cam_pose)   # that frame, waited for, or why it wasn't drawn (stills, measuring)
    cam.close()

- **Its own picture or none:** a request taken gives a `Ticket`, whose `picture(timeout)` is the frame of that request
  and no other, or raises why there is none: what stopped the camera, its close, or the time given being up. So a frame
  waited for is never the one before it under another's name. `latest` is the newest frame, for who asks for no one's.
- **What it draws:** the world's visual model (rtb/blender/visual.py, built offline with Blender and cached), but for
  the objects the run leaves out (`hide`), with the case's movers (Rocketbox people and pets, from the people's visual
  model, unless `people` is off) and, as `robot`, the robots' and loose objects' visual geoms (rtb/mujoco/geoms.py's
  export, its meshes in `npz`), whose poses each request carries. The world is the renderer's scene, loaded once for
  every camera that draws it; what is the camera's own is its part (rtb/render/part.py), which goes when it closes.
- **Further cameras:** a robot with more than one (LeKiwi's front and wrist) has one camera for them all: `views` names
  the cameras after the first (each with its size and vertical field), each request carries their poses, and they are
  drawn from the same moment. The frame then holds each one's picture under `views` (name: picture, with the frame's
  own keys but `t`). A view the product's driver turns (`rotate`, degrees clockwise) is drawn as its sensor sees it
  and turned here, as the driver does, so its picture's width and height are the view's swapped (`picture_size`).
- **A product's lens:** with `lens` (a kit's camera under a case's `look: calibrated`, rtb/mujoco/lens.py), the first picture
  is drawn through the product's own lens: the renderer draws the faces of a cube about the lens, which the camera
  remaps into the lens's picture (`lens.Faces`), so the frame is the size the lens's calibration is for. Without one it
  is MuJoCo's pinhole (`lens.Pinhole`). Either way the further cameras are drawn after it.
- **A plan view:** `ortho` makes the first camera orthographic, `fovy` metres high.
- **Depth:** a depth-enabled camera returns millimetres as a 16-bit PNG. The primary picture and its depth
  share a pose, timestamp, lens and delivery delay. Each exposure gets its own sample of sensor noise.
- **The pictures:** JPEG at `quality`. A kit may ask for its pictures uncompressed instead (`encoding="rgb"`: the
  frame's `data` is then the rows of RGB bytes, top first), and may take them itself as they're drawn (`raw`, with
  `encoding="rgb"` and no further cameras): each picture's time and RGB array (height x width x 3, top row first) go
  to `raw(t, rgb)` on the camera's thread, before the frame is published, and the frame then carries no `data` (the
  Microduck's, rtb/robots/microduck/camera.py, at up to 30 a second); with `record_dir`, a JPEG of one of them is kept
  at most RAW_RECORD_HZ times a second, as the recording below, for the run's record (rtb/record/senses.py). Or it may
  look at them as they're drawn and leave the frame as it is (`tap(t, rgb, views)`, `views` each further camera's array
  by name, turned): the real-time LeKiwi's, rtb/robots/lekiwi/realtime.py, whose robot gets its own copy. A camera that
  will encode a JPEG encodes a small one as it starts: PIL loads its encoder at a process's first, which took 26 to 34
  ms more than the next (measured, 1 December 2026), and that was every camera's first picture's.
- **Recording:** with `record_dir` (a robot's `eyes/` in its trial's record, rtb/record), every picture is also
  queued for ordered writing after the initial probe, each camera's in a folder of its name (`name` the first's, then each further one's),
  numbered alike, with a line in that folder's index.jsonl ({"t", "file", "render_ms"}), so a
  trial keeps what its robot's cameras saw.
- **Each second's count:** the report's `seconds` has, for each whole second of the pictures' time in which a
  picture was asked for, `[the second, how many were asked for and taken, how many of those are drawn, the slowest
  of them in ms from its request to its frame, how many requests were refused while one was drawing]`. A wall-clock
  run whose camera drew fewer in a second than its rate allows is void by them, `camera_late`, on every host, as one
  whose camera stopped is void, `camera_failed` (rtb/core/voids.py, which takes the rate from the report's `hz`,
  rtb/mujoco/eye.py's).
- **What draws it:** the renderer of the device its trial was given, or of the one the setting chooses
  (`RTB_CAMERA_DEVICE`, rtb/hosts/gpus.py), a GPU's or the CPU's (link.py). The report names it, in every record of a
  run with a camera (the plant's `camera` block): `device` (`cpu`, or `gpu:<k>`) and `gl`, the driver's own name for
  itself. Its times: `render_ms`, a frame's from its request's being taken to its publishing (the picture's drawing,
  its pixels' way back, its encoding), and `draw_ms`, the renderer's own drawing of it, which is the device's time
  the keeper counts (rtb/keeper/room.py's `DRAW_SHARE`). For the slowest completed frame only, split request
  latency into dispatch, drawing, the rest of the renderer round trip (including queueing and transfer), sensor
  processing and encoding, then publication including recording or a raw feed callback. These durations belong
  to the trial report, never to an image delivered to the robot.
"""

from __future__ import annotations

import base64
import copy
import enum
import io
import json
import math
import threading
import time
import traceback
from collections.abc import Callable
from concurrent import futures
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..core.rng import rng_stream
from ..moves import no_move

READY_TIMEOUT_S = 600.0  # a camera's start: its part's joining, its world's scene loaded first where none is
MAX_WRITES = 24  # bounded backlog of encoded exposures, including the one being written
RAW_RECORD_HZ = 5  # a raw camera's pictures kept a second, at most (the module's text)


def picture_size(view: dict) -> dict:
    """A view's picture's width and height: the view's, swapped when it is turned on its side."""
    w, h = view["width"], view["height"]
    return {"width": h, "height": w} if view.get("rotate", 0) % 180 else {"width": w, "height": h}


def _jpeg(rgb: np.ndarray, quality: int) -> bytes:
    from PIL import Image

    out = io.BytesIO()
    Image.fromarray(rgb).save(out, "JPEG", quality=quality)
    return out.getvalue()


# a frame's format: how its picture is encoded, and its recorded files' suffix
ENCODINGS = {"jpeg": (_jpeg, ".jpg"), "rgb": (lambda rgb, _q: rgb.tobytes(), ".rgb")}


class Ticket:
    """A request the camera took (`Camera.request`), of the picture of time `t`: its picture, or why there is none
    (the module's text). The camera's thread settles it, once (`drawn` or `failed`)."""

    def __init__(self, t: float):
        self.t = t
        self._settled: futures.Future = futures.Future()  # a second settling is refused by it

    def picture(self, timeout: float) -> dict:
        """This request's frame, waited for; raises what stopped the camera first, or `TimeoutError`."""
        if not futures.wait([self._settled], timeout).done:
            raise TimeoutError(f"the camera had not drawn its picture of t {self.t:g} s in {timeout:g} s")
        error = self._settled.exception()
        if error is not None:
            raise RuntimeError(f"the camera drew no picture of t {self.t:g} s: {error}") from error
        return copy.deepcopy(self._settled.result())

    def drawn(self, frame: dict) -> None:
        self._settled.set_result(frame)

    def failed(self, error: BaseException) -> None:
        self._settled.set_exception(error)

    @property
    def settled(self) -> bool:
        return self._settled.done()


class Phase(enum.Enum):
    """A camera's states that hold nothing (`Camera`)."""

    STARTING = "starting"
    IDLE = "idle"
    CLOSED = "closed"


@dataclass(frozen=True)
class Drawing:
    """A camera drawing the frame `req` asks for (`Camera.request`), `ticket` its ticket."""

    req: dict
    ticket: Ticket


@dataclass(frozen=True)
class Stopped:
    """A camera stopped by `error`: a picture's, of time `t`, or its start's (`t` None)."""

    error: BaseException
    t: float | None
    stage: str = "start"


def _kind(state) -> object:
    return state if isinstance(state, Phase) else type(state)


_NEXT = {Phase.STARTING: frozenset({Phase.IDLE, Stopped, Phase.CLOSED}),
         Phase.IDLE: frozenset({Drawing, Stopped, Phase.CLOSED}),  # Stopped: a raw camera's kept picture, after its frame
         Drawing: frozenset({Phase.IDLE, Stopped, Phase.CLOSED}),
         Phase.CLOSED: frozenset({Stopped}),
         Stopped: frozenset()}


def begin_record(record_dir: Path, names: list[str]) -> None:
    """A camera's record begun in `record_dir`, in a folder of each of its cameras' `names`: what an earlier camera
    recorded there is removed, its index and the pictures it names. A camera numbers its pictures from 00000 and adds
    its lines to index.jsonl, so in a folder used again (`python -m rtb.trial --run-dir DIR` twice) the index kept the earlier
    run's rows over pictures the new run had replaced: a run's video then played at the wrong rate and ended with the
    earlier run's tail, and its MCAP paired old times with new pictures."""
    record_dir.mkdir(parents=True, exist_ok=True)
    for folder in (record_dir / name for name in names):
        index = folder / "index.jsonl"
        try:
            rows = index.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for row in rows:
            try:
                (folder / Path(str(json.loads(row)["file"])).name).unlink(missing_ok=True)
            except (ValueError, KeyError, TypeError, OSError):
                pass
        index.unlink(missing_ok=True)


def scene_of(world, *, samples: int, people: bool) -> dict:
    """The scene a camera of `world` (a `WorldMap`, or its name) draws in (renderer.py's `join`): its visual model,
    the people's (built, where `people`) and the pictures' `samples`, as folders of the render cache. The people's is
    named wherever it is built, whether or not this camera draws people, so every camera of a world shares one scene."""
    from ..core.paths import cache_root
    from ..blender.visual import build_people_visual, build_visual, people_visual_dir

    root = cache_root().resolve()
    visual = build_visual(world).resolve()
    folks = (build_people_visual() if people else people_visual_dir()).resolve()
    return {"visual": str(visual.relative_to(root)),
            "people": str(folks.relative_to(root)) if (folks / "done").exists() else None, "samples": int(samples)}


class CameraStream:
    """One frame lifecycle for every renderer. A source opens and closes on its camera thread
    and returns the planes for one snapshot. Only the source chooses how to draw them."""

    def __init__(self, *, width, height, fovy, quality, record_dir, name, views, encoding, raw, tap,
                 lens, noise_std, blur_radius, grayscale, seed, depth):
        from ..mujoco.camera import DepthSensor, FrameDelay
        from ..mujoco.lens import first_picture

        if encoding not in ENCODINGS:
            raise ValueError(f"camera encoding {encoding!r}: one of {', '.join(ENCODINGS)}")
        if raw is not None and (encoding != "rgb" or views):
            raise ValueError("a camera's raw pictures are its one camera's, uncompressed: encoding rgb, no views")
        self.raw, self.tap = raw, tap
        self.first = first_picture(width, height, fovy, lens, depth=depth is not None)
        self.depth = DepthSensor(depth, seed) if depth else None
        self.tap_depth = getattr(tap, "takes_depth", False)
        if self.tap_depth:
            from ..kits.ros_camera_feed import lens_fields

            optics = getattr(self.first, "lens", None)
            tap.lens["camera_info"] = lens_fields(optics.camera_info() if optics else None, width, height, fovy)
        self.width, self.height, self.fovy = width, height, fovy
        self.quality, self.encoding = quality, encoding
        self.noise_std = max(0.0, float(noise_std))
        self.blur_radius = max(0.0, float(blur_radius))
        self.grayscale = bool(grayscale)
        self.seed = seed
        self.views = [dict(v, width=int(v.get("width", v.get("w", width))),
                           height=int(v.get("height", v.get("h", height))), fovy=float(v.get("fovy", fovy)))
                      for v in views or []]
        primary = [dict(v, depth=True) for v in self.first.views] if self.depth else self.first.views
        self.render_views = [*primary, *self.views]
        self.record_dir = Path(record_dir) if record_dir is not None else None
        self.name = name  # the first camera's, its pictures' folder in record_dir (rtb/mujoco/robots/base.py's default)
        self.recorded = 0
        self._writes = 0
        self._writer = futures.ThreadPoolExecutor(1, thread_name_prefix="replay") if record_dir else None
        self.slowest: dict[str, float] | None = None
        self.next_record_t = 0.0  # a raw camera's next picture to keep
        self.lock = threading.Lock()  # held for every move of `state`
        self.wake = threading.Condition(self.lock)
        self.ready = threading.Event()
        self.state: Phase | Drawing | Stopped = Phase.STARTING
        self._pending = False  # includes raw recording, which can outlive publication
        self.asked: Ticket | None = None  # the newest request taken
        self.frames = FrameDelay()
        self.render_ms: list[float] = []
        self.draw_ms: list[float] = []
        self.latency_ms: list[float] = []
        self.live_hz: float | None = None  # set by a live eye before its first request
        self.stages_ms: list[tuple[float, ...]] = []
        self.skipped = 0
        # by the whole second of the pictures' time: [asked for and taken, drawn, the slowest ms from its request to its
        # frame, requests refused], judged against the camera's rate (`report`'s `seconds`; rtb/core/voids.py)
        self.seconds: dict[int, list] = {}
        self.fewest_accepted = math.inf
        self.ready_info: dict = {}

    def _start(self, source, timeout: float) -> None:
        """Enter the renderer on its own thread, then wait until it can take requests."""
        if self.record_dir is not None:
            begin_record(self.record_dir, [self.name, *(v["name"] for v in self.views)])
        t = time.perf_counter()
        self.thread = threading.Thread(target=self._run, args=(source,), name=f"rtb-camera-{self.name}", daemon=True)
        self.thread.start()
        try:
            started = self.ready.wait(timeout)
        except BaseException:  # a signal while it starts
            self.close()
            raise
        if not started or self.error is not None:
            err = self.error or TimeoutError(f"its renderer took no part of it in {timeout:g} s")
            self.close()
            raise RuntimeError(f"the camera did not start: {err}") from err
        self.ready_info["warm_ms"] = round(1e3 * (time.perf_counter() - t), 1)

    @property
    def error(self) -> BaseException | None:
        """What stopped the camera, or None."""
        state = self.state
        return state.error if isinstance(state, Stopped) else None

    def _to(self, new) -> None:
        """The one move of `state`, with the lock held."""
        if _kind(new) not in _NEXT[_kind(self.state)]:
            raise no_move(type(self).__name__, self.state, new)
        self.state = new

    # ------------------------------------------------------------------------------------------- the camera's thread
    def _run(self, source) -> None:
        try:
            with source as render:
                if self.encoding == "jpeg" or self.record_dir is not None:
                    _jpeg(np.zeros((8, 8, 3), np.uint8), self.quality)
                with self.lock:
                    if self.state is Phase.STARTING:
                        self._to(Phase.IDLE)
                self.ready.set()
                while True:
                    with self.lock:
                        while self.state is Phase.IDLE:
                            self.wake.wait()
                        state = self.state
                        if not isinstance(state, Drawing):
                            break
                    try:
                        self._draw(render, state.req, state.ticket)
                    except Exception as error:
                        traceback.print_exc()
                        with self.lock:
                            if not isinstance(self.state, Stopped):
                                self._to(Stopped(error, state.req["t"], state.req.get("stage", "dispatch")))
                        break
                    with self.lock:
                        if self.asked is state.ticket:
                            self._pending = False
                            self.wake.notify_all()
        except BaseException as error:
            with self.lock:
                if not isinstance(self.state, Stopped):
                    self._to(Stopped(error, None))
        finally:
            self.ready.set()
            if self._writer is not None:
                self._writer.shutdown()
            with self.lock:
                self.wake.notify_all()
            if self.asked is not None and not self.asked.settled:
                self.asked.failed(self.error or RuntimeError("the camera was closed first"))

    def _draw(self, render, req: dict, ticket: Ticket) -> None:
        a = time.perf_counter()
        further = list(req["views"] or [])[:len(self.views)]
        further += [req["cam"]] * (len(self.views) - len(further))
        poses = [*self.first.poses(req["cam"]), *further]
        req["stage"] = "renderer"
        req["began"] = time.perf_counter()
        request = {"cams": poses, "t": req["t"], **req["snapshot"]}
        # The next request can report publication of the last frame. Skip the pre-clock probe.
        if self.live_hz and len(self.latency_ms) > 1:
            scale = self.live_hz / 1000
            request["frame_timing"] = [self.latency_ms[-1] * scale, self.draw_ms[-1] * scale]
        ms, pictures = render(request)
        req["returned"] = time.perf_counter()
        req["stage"] = "process"
        self.draw_ms.append(ms)
        from ..mujoco.camera import degrade_rgb

        exposure = round(req["t"] * 1e9)
        depth = None
        if self.depth is not None:
            # All views share the exposure time. Process depth once here, before video latency or repeat reads.
            planes = pictures[len(self.render_views):]
            depth = self.depth.capture(self.first, planes, exposure)
            req["depth_done"] = time.perf_counter()

        def _post(img: np.ndarray, name: str = self.name) -> np.ndarray:
            return degrade_rgb(
                img,
                noise_std=self.noise_std,
                blur_radius=self.blur_radius,
                grayscale=self.grayscale,
                rng=rng_stream(self.seed, "rgb", name, exposure) if self.noise_std else None,
            )

        if self.raw is not None:
            self._hand_over(req, ticket, a, _post(self.first.picture(pictures.__getitem__)), depth)
            return
        encode, suffix = ENCODINGS[self.encoding]
        rgbs = [_post(self.first.picture(pictures.__getitem__))]
        after = len(self.first.views)  # the further cameras' views come after the first picture's
        for i, v in enumerate(self.views):
            rgb = pictures[after + i]
            if v.get("rotate", 0) % 360:  # turned clockwise, as the product's driver turns it
                rgb = np.rot90(rgb, k=-(v["rotate"] // 90))
            rgbs.append(_post(rgb, v["name"]))
        if self.tap is not None:
            extra = {"depth": depth} if self.tap_depth else {}
            self.tap(req["t"], rgbs[0], {v["name"]: p for v, p in zip(self.views, rgbs[1:])}, **extra)
        pictures = [encode(np.ascontiguousarray(rgb), self.quality) for rgb in rgbs]
        req["processed"] = time.perf_counter()
        ms = round(1e3 * (req["processed"] - a), 2)
        if self.record_dir is not None:
            req["stage"] = "record"
            self._queue_record(req["t"], pictures, suffix, ms)
        req["stage"] = "publish"
        frame = {"t": req["t"], "format": self.encoding, "width": self.width, "height": self.height,
                 "data": base64.b64encode(pictures[0]).decode("ascii")}
        if depth is not None:
            frame["depth"] = depth
        if req.get("mounts"):
            frame["mounts"] = req["mounts"]
        if self.views:
            frame["views"] = {v["name"]: {"format": self.encoding, **picture_size(v),
                                          "data": base64.b64encode(p).decode("ascii")}
                              for v, p in zip(self.views, pictures[1:])}
        with self.lock:
            self._drawn(req, ticket, frame, ms)

    def _second(self, t: float) -> list:
        """The counts of the second a picture of time `t` is in (`seconds`), with the lock held."""
        k = int(round(t, 4))
        if k not in self.seconds:
            # Requests are chronological. A refusal may open the next second
            # while the previous exposure is still drawing. Count it as possible
            # until settle() decides its fate. Only an irreversible miss ends play.
            previous = next(reversed(self.seconds), -1)
            if k > previous + 1:
                self.fewest_accepted = 0
            elif previous >= 0:
                self.fewest_accepted = min(self.fewest_accepted, self.seconds[previous][0])
            self.seconds[k] = [0, 0, 0.0, 0]
        return self.seconds[k]

    def _count_drawn(self, t: float) -> None:
        """A picture of time `t` is drawn, with the lock held and its latency just kept: counted in its second
        (`seconds`), with the slowest of that second's."""
        row = self._second(t)
        row[1] += 1
        row[2] = max(row[2], self.latency_ms[-1])

    def _drawn(self, req: dict, ticket: Ticket, frame: dict, ms: float) -> None:
        """The frame `req` asked for is published, with the lock held: idle, unless the camera was closed while it was
        drawn, and the frame its ticket's."""
        if isinstance(self.state, Stopped):
            return  # its deadline passed before this draw completed
        self.render_ms.append(ms)
        published = time.perf_counter()
        latency = 1e3 * (published - req["sent"])
        self.latency_ms.append(latency)
        trip = 1e3 * (req["returned"] - req["began"])
        depth_done = req.get("depth_done", req["returned"])
        self.stages_ms.append((1e3 * (req["began"] - req["sent"]), max(0., trip - self.draw_ms[-1]),
                               1e3 * (depth_done - req["returned"]), 1e3 * (req["processed"] - depth_done),
                               1e3 * (published - req["processed"])))
        if self.slowest is None or latency > self.slowest["latency_ms"]:
            self.slowest = {
                "t": req["t"], "latency_ms": latency, "dispatch_ms": 1e3 * (req["began"] - req["sent"]),
                "draw_ms": self.draw_ms[-1], "wait_and_transfer_ms": max(0., trip - self.draw_ms[-1]),
                "process_ms": 1e3 * (req["processed"] - req["returned"]),
                "publish_ms": 1e3 * (published - req["processed"]),
            }
        self._count_drawn(req["t"])
        self.frames.push(frame)
        if isinstance(self.state, Drawing):
            self._to(Phase.IDLE)
        ticket.drawn(frame)

    def _queue_record(self, t: float, pictures: list[bytes], suffix: str, ms: float) -> None:
        """Keep disk latency out of sensor delivery. A full queue or failed write voids the trial.
        Probe the path synchronously on the first exposure, before the clock starts.
        """
        if not t:
            self._record(t, pictures, suffix, ms)
            return
        with self.wake:
            if self._writes >= MAX_WRITES:
                raise OSError("camera replay writer fell behind")
            self._writes += 1

        def save():
            try:
                if self.error is None:
                    self._record(t, pictures, suffix, ms)
            except Exception as error:
                traceback.print_exc()
                with self.wake:
                    if self.state is not Phase.CLOSED and not isinstance(self.state, Stopped):
                        self._to(Stopped(error, t, "record"))
            finally:
                with self.wake:
                    self._writes -= 1
                    self.wake.notify_all()

        self._writer.submit(save)

    def _record(self, t: float, pictures: list[bytes], suffix: str, ms: float) -> None:
        """A frame's pictures into `record_dir`, each camera's in its folder, with its line in index.jsonl."""
        row = {"t": t, "file": f"{self.recorded:05d}{suffix}", "render_ms": ms}
        folders = [self.record_dir / self.name, *(self.record_dir / v["name"] for v in self.views)]
        for folder, data in zip(folders, pictures):
            folder.mkdir(exist_ok=True)
            (folder / row["file"]).write_bytes(data)
            with open(folder / "index.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        self.recorded += 1

    def _hand_over(self, req: dict, ticket: Ticket, a: float, rgb: np.ndarray, depth: dict | None = None) -> None:
        """A raw camera's picture: to the kit's `raw`, then a frame with no data (the module's text). `render_ms` is the
        drawing and the read; the kit's own time is in its own report. With `record_dir`, a JPEG of it is kept too, at
        most RAW_RECORD_HZ a second of the pictures' time, after the kit has it and with the camera free for the next
        request)."""
        req["processed"] = time.perf_counter()
        ms = round(1e3 * (req["processed"] - a), 2)
        req["stage"] = "publish"
        self.raw(req["t"], rgb)
        frame = {"t": req["t"], "format": self.encoding, "width": self.width, "height": self.height}
        if depth is not None:
            frame["depth"] = depth
        with self.lock:
            self._drawn(req, ticket, frame, ms)
        if self.record_dir is not None and req["t"] + 1e-6 >= self.next_record_t:
            while self.next_record_t <= req["t"] + 1e-6:
                self.next_record_t += 1.0 / RAW_RECORD_HZ
            req["stage"] = "record"
            self._queue_record(req["t"], [_jpeg(np.ascontiguousarray(rgb), self.quality)], ".jpg", ms)

    # ------------------------------------------------------------------------------------------- the caller's side
    def refuses(self, t: float) -> bool:
        """Whether a request of time t would be refused (`request`), and it is counted as one that was: for a caller
        that asks often, before it gathers what the request would show."""
        with self.lock:
            return self._refused(t)

    def _refused(self, t: float) -> bool:
        if self.state is Phase.IDLE:
            return False
        self.skipped += 1
        self._second(float(t))[3] += 1
        return True

    def _snapshot(self, movers, robot, shots) -> dict:
        """Freeze the renderer inputs on the physics thread only for accepted exposures."""
        raise NotImplementedError

    def request(self, t: float, cam: list[float], movers: dict | None = None, robot: list | None = None,
                views: list | None = None, shots: dict | None = None, mounts: dict | None = None) -> Ticket | None:
        """Ask for a frame of time t, with the further cameras' poses (`views`) and the pellets' streaks and marks
        (`shots`, pellets.py's `drawn`): its ticket; None (and nothing asked, but counted) while the previous frame is
        still drawing, and by a camera that has stopped or is closed."""
        with self.lock:
            if self._refused(t):
                return None
            req = {"t": round(float(t), 9), "cam": [float(v) for v in cam],
                   "snapshot": self._snapshot(movers, robot, shots), "views": views, "mounts": mounts, "sent": time.perf_counter()}
            self._pending = True
            self.asked = ticket = Ticket(req["t"])
            self._to(Drawing(req, ticket))
            self._second(req["t"])[0] += 1
            self.wake.notify()
        return ticket

    def draw(self, timeout: float, t: float, cam: list[float], **shown) -> dict:
        """The frame of time t, asked for (`request`, whose arguments these are) and waited for `timeout` s at the most:
        that frame, or it raises why there is none, a camera that takes no request among them."""
        ticket = self.request(t, cam, **shown)
        if ticket is None:
            raise RuntimeError(f"the camera took no request for a picture of t {t:g} s: {self._is()}") from self.error
        return ticket.picture(timeout)

    def _is(self) -> str:
        state = self.state
        return (f"it stopped ({state.error})" if isinstance(state, Stopped) else "it is drawing another"
                if isinstance(state, Drawing) else f"it is {state.value}")

    def latest(self, now: float = math.inf) -> dict | None:
        """Newest completed exposure delivered by simulation time now."""
        with self.lock:
            return self.frames.ready(now)

    def settle(self, deadline: float) -> None:
        """The last accepted exposure must complete or leave a terminal fault before scoring."""
        with self.wake:
            def complete():
                return (not self._pending and not self._writes) or isinstance(self.state, Stopped)

            if not self.wake.wait_for(complete, timeout=deadline - time.monotonic()):
                error = TimeoutError("camera still processing an exposure at the scoring deadline")
                self._to(Stopped(error, self.asked.t, "settle"))

    def report(self) -> dict:
        with self.lock:
            r, lat, d = np.array(self.render_ms), np.array(self.latency_ms), np.array(self.draw_ms)
            out = {"frames": len(r), "skipped_requests": self.skipped, "warm_ms": self.ready_info.get("warm_ms"),
                   "device": self.ready_info.get("device"), "gl": self.ready_info.get("gl")}
            if len(r):
                out.update({"render_ms_median": round(float(np.median(r)), 1),
                            "render_ms_p95": round(float(np.percentile(r, 95)), 1),
                            "latency_ms_median": round(float(np.median(lat)), 1),
                            "latency_ms_p95": round(float(np.percentile(lat, 95)), 1)})
            if self.stages_ms:
                stages = ("dispatch", "wait_and_transfer", "depth_process", "rgb_process", "publish")
                percentiles = np.percentile(self.stages_ms, (50, 95), axis=0).T
                out["stages_ms"] = {name: {"median": round(float(mid), 2), "p95": round(float(high), 2)}
                                    for name, (mid, high) in zip(stages, percentiles, strict=True)}
            if len(d):
                out.update({"draw_ms_median": round(float(np.median(d)), 2),
                            "draw_ms_p95": round(float(np.percentile(d, 95)), 2)})
            if isinstance(self.state, Stopped):  # the trial's record is invalid by it (rtb/trial/classify.py)
                out.update({"error": repr(self.state.error), "error_t": self.state.t, "error_stage": self.state.stage})
            if self.slowest:
                out["slowest"] = {k: v if k == "t" else round(v, 2) for k, v in self.slowest.items()}
            # each second of the pictures' time that had a request (the module's text), which `camera_late` judges
            out["seconds"] = [[k, asked, drawn, round(worst, 1), refused]
                              for k, (asked, drawn, worst, refused) in sorted(self.seconds.items())]
            return out

    def close(self) -> None:
        with self.lock:
            if self.state is Phase.STARTING or self.state is Phase.IDLE or isinstance(self.state, Drawing):
                self._to(Phase.CLOSED)
            self.wake.notify()
        if self.thread.is_alive() and threading.current_thread() is not self.thread:
            self.thread.join(timeout=10)  # the last frame recorded whole before its part goes


class Camera(CameraStream):
    """A camera of `world` (the module's text). `robot` is rtb/mujoco/geoms.py's export of the bodies it draws
    besides the world and the movers, `npz` their meshes."""

    def __init__(self, world, *, width: int = 640, height: int = 480, fovy: float = 70.0, samples: int = 4,
                 quality: int = 85, movers: list[dict] | None = None, hide: list[str] | None = None,
                 people: bool = True, ortho: bool = False, robot: dict | None = None, npz: bytes | None = None,
                 record_dir: Path | None = None, name: str = "front", views: list[dict] | None = None,
                 encoding: str = "jpeg", raw: Callable[[float, np.ndarray], None] | None = None,
                 tap: Callable[[float, np.ndarray, dict[str, np.ndarray]], None] | None = None, shots: bool = False,
                 lens: dict | None = None, noise_std: float = 0.0, blur_radius: float = 0.0,
                 grayscale: bool = False, seed: int = 0, depth: tuple[float, float] | None = None):
        if lens is not None and ortho:
            raise ValueError("a plan view is orthographic, and a lens is a product's: a camera has one or the other")
        super().__init__(width=width, height=height, fovy=fovy, quality=quality, record_dir=record_dir, name=name,
                         views=views, encoding=encoding, raw=raw, tap=tap, lens=lens, noise_std=noise_std,
                         blur_radius=blur_radius, grayscale=grayscale, seed=seed, depth=depth)
        draws_people = people and bool(movers)
        part = {"views": self.render_views, "hidden": list(hide or []), "movers": list(movers or []),
                "drawn": robot, "people": draws_people, "ortho": ortho, "shots": shots}
        self.link = None
        self._start(self._source(world, samples, draws_people, part, npz), READY_TIMEOUT_S)

    def _snapshot(self, movers, robot, shots) -> dict:
        return {"movers": {k: [float(x) for x in v] for k, v in (movers or {}).items()},
                "robot": robot, "shots": shots}

    @contextmanager
    def _source(self, world, samples, people, part, npz):
        from .link import join

        self.link = join(scene_of(world, samples=samples, people=people), part, npz)
        try:
            said = self.link.said
            self.ready_info.update({k: said[k] for k in ("device", "gl", "scene", "part")})
            yield self.link.draw
        finally:
            self.link.close()
