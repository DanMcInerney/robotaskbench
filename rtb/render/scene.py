"""A world's scene in a renderer: the world's visual model loaded once, on a device, and drawn for
every trial's camera in that world (part.py).

- **The world** (`World`): every mesh of the world's visual model (rtb/blender/visual.py), each cut into pieces by the
  floor square it stands over (cull.py), every object's among them (a seed hides its unused places in its own
  pictures, part.py), with their materials and textures, the lamps and the sky; and, where its trials draw people,
  the people's materials with their images (`people`), which a part's characters are drawn in. One MuJoCo model, its
  `MjrContext` in the scene's own OpenGL context.
- **Its own context and thread** (`Scene`): everything drawn in it is drawn on its thread, one job at a time (`submit`):
  a part's meshes put in, a part's picture, a part's going. Two scenes draw at once, each on its context. A part's
  picture sets the world's lamps and geom groups for its camera as it starts, and nothing else touches them.
- **Its parts' meshes** (`Meshes`): put in once for every part whose meshes are the same (part.py's `meshes_key`),
  as a case's trials' are (the same robots and people), and kept `KEEP_S` after the last of them goes. Putting a
  house part's in took the scene's thread 25 to 73 ms, every other camera's picture waiting; while each part put its
  own in, 100 of the 101 pictures over 50 ms in two runs of step 5's proof came within 1.5 s of one.
- **Its life** (`state`, against `NEXT`): `Loading` (its model built, its context made and the world put in it, a
  first picture drawn), `Loaded` (with parts), `Unused(since)` (with none, kept for the next trial of its world) and
  `Dropped(why)`: freed, unused too long, or failed. A scene whose job outlasts its limit is dropped by the renderer's
  watch (renderer.py), every part on it failing; its thread, still in its draw, frees the context when the draw
  returns, and draws nothing more.
- **Its first picture** has `FIRST_S` on a GPU: a fresh OpenGL context on NVIDIA's GB10 is now and then slow from its
  first picture, 9 to 90 s each, its thread spinning a core with the GPU idle, while another context in the same
  process draws in milliseconds.
  Such a scene is dropped before any part draws on it, and the renderer makes another. On the CPU a picture is only
  slow (`picture_limit`).
"""

from __future__ import annotations

import json
import queue
import threading
import time
from collections.abc import Callable
from concurrent import futures
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from ..moves import no_move
from . import cull, model
from .gl import as_asked, check_drawn, context, strings
from .model import MAX_LIGHTS, SHADOW_PX

MAX_GEOMS = 20000  # in a picture's scene: the world's pieces and a part's geoms
FIRST_S = 2.0  # for a scene's first picture on a GPU (the module's text): a normal one takes milliseconds, a stall 9 s
LOAD_S = 300.0  # for a scene to load: its model built from its files, its context made, the world put in it
KEEP_S = 120.0  # parts' meshes no part draws with are kept this long (`Meshes`), for the next trial of their case
# A picture's limit on the CPU, where a slow one is only slow: llvmpipe draws a set in 85 to 212 ms on a DGX Spark's
# cores, more beside other work, and no stall like a GB10 context's was ever seen there.
# One past this has hung.
CPU_PICTURE_S = 60.0


def picture_limit(device: str, gpu_s: float) -> float:
    """How long one picture on `device` may take before its scene is dropped: `gpu_s` on a GPU, `CPU_PICTURE_S` on
    the CPU."""
    return CPU_PICTURE_S if device == "cpu" else gpu_s


@dataclass(frozen=True)
class Key:
    """What makes two trials' scenes one: the world's visual model and the people's (folders under the render
    cache, or None), and the pictures' samples a pixel."""

    visual: str
    people: str | None
    samples: int

    def said(self) -> str:
        return f"{Path(self.visual).name}{' with people' if self.people else ''}, {self.samples} samples"


class World:
    """The world's visual model `visual`, whole, with the people's materials of `people` (the module's text), its
    offscreen buffer first `width` x `height`, `samples` to a pixel. Built on any thread; `upload` on its scene's."""

    def __init__(self, visual: Path, people: Path | None, *, samples: int, width: int, height: int):
        visual = Path(visual)
        info = json.loads((visual / "model.json").read_text(encoding="utf-8"))
        self.open_sky = bool(info.get("open_sky"))
        spec = mujoco.MjSpec()
        model.settings(spec, width=width, height=height, samples=samples, shadow=SHADOW_PX,
                       ambient=model.ambient(self.open_sky, False))
        model.sky(spec)
        textures: dict[str, str] = {}
        groups = info["groups"]
        pieces = [(key, piece) for key, mesh in model.meshes(visual, lambda g: True, with_group=True)
                  for piece in cull.pieces(mesh)]
        mats: dict[int, str] = {}
        for k, ((_, m), mesh) in enumerate(pieces):
            if m not in mats:
                mats[m] = model.material(spec, f"m{m}", info["materials"][m], visual / "tex", textures)
            model.mesh_geom(spec, spec.worldbody, f"world{k}", mesh, mats[m], group=0)
        self.objects = np.array([groups[grp] for (grp, _), _ in pieces], dtype=object)  # each piece's object's name
        boxes = [cull.box(mesh) for _, mesh in pieces]
        self.light_xyz = model.lamps(spec, info)
        self.n_panels = len(self.light_xyz)
        self.people = people is not None
        if people is not None:
            pinfo = json.loads((Path(people) / "model.json").read_text(encoding="utf-8"))
            for m, mat in enumerate(pinfo["materials"]):
                model.material(spec, f"pm{m}", mat, Path(people) / "tex", textures)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        m = self.model
        model.trim()  # the arrays the build made and let go of (model.py's text)
        self.people_mats = {m.material(i).name: i for i in range(m.nmat) if m.material(i).name.startswith("pm")}
        self.ids = np.array([m.geom(f"world{k}").id for k in range(len(pieces))], int)
        self.lo = np.array([lo for lo, _ in boxes], float).reshape(-1, 3)
        self.hi = np.array([hi for _, hi in boxes], float).reshape(-1, 3)
        self.world_lo = self.lo.min(0) if len(boxes) else np.zeros(3)
        self.world_hi = self.hi.max(0) if len(boxes) else np.zeros(3)
        mujoco.mj_kinematics(m, self.data)
        mujoco.mj_camlight(m, self.data)
        self.stats = {"pieces": len(pieces), "triangles": int(sum(len(mesh["F"]) for _, mesh in pieces)),
                      "textures": int(m.ntex), "texture_mb": round(m.ntexdata / 2**20), "lights": self.n_panels,
                      "materials": int(m.nmat)}
        self.con = self.scn = None

    def upload(self) -> None:
        """Into the current OpenGL context, on its scene's thread: its meshes, textures and buffers."""
        self.con = model.upload(self.model, mujoco.mjtFontScale.mjFONTSCALE_100)
        self.con.readDepthMap = mujoco.mjtDepthMap.mjDEPTH_ZEROFAR
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.con)
        self.scn = mujoco.MjvScene(self.model, maxgeom=MAX_GEOMS)
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
        self.pert = mujoco.MjvPerturb()

    def fit(self, width: int, height: int) -> None:
        """An offscreen buffer at least `width` x `height`: a part's largest view."""
        con = self.con
        if width > con.offWidth or height > con.offHeight:
            mujoco.mjr_resizeOffscreen(max(width, con.offWidth), max(height, con.offHeight), con)

    def set_lights(self, at, lit: bool, shadows: int = 1) -> None:
        """The MAX_LIGHTS panels nearest `at` on, the nearest `shadows` of them casting shadows; none in a plan view
        (`lit` False)."""
        m, n = self.model, self.n_panels
        if not n:
            return
        if not lit:
            m.light_active[:n] = 0
            m.light_castshadow[:n] = 0
            return
        order = np.argsort(np.linalg.norm(self.light_xyz[:, :2] - np.asarray(at[:2]), axis=1))
        on = np.zeros(n, np.uint8)
        on[order[:MAX_LIGHTS]] = 1
        cast = np.zeros(n, np.uint8)
        cast[order[:shadows]] = 1
        m.light_active[:n] = on
        m.light_castshadow[:n] = cast

    def first_picture(self) -> None:
        """One picture of the whole world from its middle, at the offscreen buffer's size: what a fresh context
        draws first (the module's text)."""
        m, d, con = self.model, self.data, self.con
        m.geom_group[self.ids] = 0
        self.set_lights((self.world_lo + self.world_hi) / 2, lit=True)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = (self.world_lo + self.world_hi) / 2
        cam.distance, cam.azimuth, cam.elevation = 1.0, 0.0, -10.0
        mujoco.mjv_updateScene(m, d, self.opt, self.pert, cam, mujoco.mjtCatBit.mjCAT_ALL, self.scn)
        rect = mujoco.MjrRect(0, 0, con.offWidth, con.offHeight)
        mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, con)
        mujoco.mjr_render(rect, self.scn, con)
        out = np.empty((con.offHeight, con.offWidth, 3), np.uint8)
        mujoco.mjr_readPixels(out, None, rect, con)
        check_drawn(0)

    def free(self) -> None:
        if self.con is not None:
            self.con.free()
            self.con = None


@dataclass(frozen=True)
class Loading:
    since: float


@dataclass(frozen=True)
class Loaded:
    since: float


@dataclass(frozen=True)
class Unused:
    since: float


@dataclass(frozen=True)
class Dropped:
    why: str


State = Loading | Loaded | Unused | Dropped
NEXT: dict[type, frozenset[type]] = {Loading: frozenset({Loaded, Unused, Dropped}),
                                     Loaded: frozenset({Unused, Dropped}), Unused: frozenset({Loaded, Dropped}),
                                     Dropped: frozenset()}


@dataclass
class Job:
    """One thing a scene's thread does (`Scene.submit`): `work`, at most `limit` seconds (the renderer's watch), its
    outcome in `done`."""

    what: str
    limit: float
    work: Callable[[], object]
    done: futures.Future


@dataclass
class Meshes:
    """Parts' meshes in a scene's OpenGL context (the module's text): the context made for the first of them
    (part.py's `upload`), the parts that draw with it, and when the last of them went."""

    con: mujoco.MjrContext
    parts: set = field(default_factory=set)
    since: float = 0.0


class Scene:
    """One world's scene on `device` (the module's text): `build()` makes its `World` on its thread, which then makes
    its context and puts the world in it. `clock` is its time (monotonic seconds)."""

    def __init__(self, key: Key, device: str, build: Callable[[], World], clock: Callable[[], float] = time.monotonic):
        self.key, self.device, self.clock = key, device, clock
        self.lock = threading.Lock()  # held for every move of `state`, and of `users` and `busy`
        self.state: State = Loading(clock())
        self.users = 0  # the parts joined or joining
        self.busy: tuple[str, float, float] | None = None  # what its thread does, since when, and its limit
        self.current: Job | None = None  # the job its thread does, failed at once where the scene is dropped
        self.world: World | None = None
        self.meshes: dict[str, Meshes] = {}  # its parts' meshes in its context, by their key: its thread's alone
        self.strings: dict = {}  # what draws it: the device, and the driver's own strings
        self.loaded = threading.Event()  # its load is over: it draws, or it was dropped
        self._jobs: queue.SimpleQueue = queue.SimpleQueue()
        self.thread = threading.Thread(target=self._run, args=(build,), daemon=True, name=f"scene {key.said()}")
        self.thread.start()

    # ------------------------------------------------------------------------------------------- its moves
    def _to(self, new: State) -> None:
        """The one move of `state`, with the lock held."""
        if type(new) not in NEXT[type(self.state)]:
            raise no_move("a scene", self.state, new)
        self.state = new

    @property
    def dropped(self) -> str | None:
        """Why it was dropped, or None."""
        state = self.state
        return state.why if isinstance(state, Dropped) else None

    def take(self) -> bool:
        """One more part is joining it: False where it was dropped (the renderer makes another)."""
        with self.lock:
            if isinstance(self.state, Dropped):
                return False
            self.users += 1
            if isinstance(self.state, Unused):
                self._to(Loaded(self.clock()))
            return True

    def let_go(self) -> None:
        """A part has gone from it, or never joined: unused once none is left."""
        with self.lock:
            self.users -= 1
            if self.users == 0 and isinstance(self.state, Loaded):
                self._to(Unused(self.clock()))

    def drop_unused(self, after_s: float) -> bool:
        """Dropped where it has had no part for `after_s`, in one move with its state looked at: a part that joins it
        meanwhile keeps it (`take`)."""
        with self.lock:
            state = self.state
            if not isinstance(state, Unused) or self.clock() - state.since < after_s:
                return False
            self._to(Dropped(f"no part drew on it for {after_s:g} s"))
        self._dropped()
        return True

    def drop(self, why: str) -> bool:
        """Dropped (the module's text): every job waiting fails with `why`, and its thread ends after the one it
        does. False where it was dropped already."""
        with self.lock:
            if isinstance(self.state, Dropped):
                return False
            self._to(Dropped(why))
        self._dropped()
        return True

    def _dropped(self) -> None:
        """What a drop does once its state has moved: its waiters woken, its thread told, its jobs failed, the one its
        thread is in among them (a stalled picture's camera is told now, not when the draw returns, if it ever does)."""
        self.loaded.set()
        self._jobs.put(None)
        with self.lock:
            job = self.current
        if job is not None:
            _settle(job.done, error=RuntimeError(f"the renderer's scene of {self.key.said()} was dropped: "
                                                 f"{self.dropped}"))
        self._fail_waiting()

    def overdue(self) -> str | None:
        """What its thread has done for longer than its limit, said; None while it keeps to its limits."""
        with self.lock:
            busy = self.busy
        if busy is None:
            return None
        what, since, limit = busy
        took = self.clock() - since
        return f"{what} took more than {limit:g} s ({took:.1f} s so far)" if took > limit else None

    # ------------------------------------------------------------------------------------------- its jobs
    def submit(self, what: str, limit: float, work: Callable[[], object]) -> futures.Future:
        """`work` done on its thread, after the jobs before it: its outcome, which fails where the scene is or is
        then dropped."""
        job = Job(what, limit, work, futures.Future())
        if self.dropped is not None:
            job.done.set_exception(RuntimeError(f"the renderer's scene of {self.key.said()} was dropped: "
                                                f"{self.dropped}"))
            return job.done
        self._jobs.put(job)
        if self.dropped is not None:  # dropped as it was put in: failed with the rest
            self._fail_waiting()
        return job.done

    def _fail_waiting(self) -> None:
        while True:
            try:
                job = self._jobs.get_nowait()
            except queue.Empty:
                return
            if job is not None:
                _settle(job.done, error=RuntimeError(f"the renderer's scene of {self.key.said()} was dropped: "
                                                     f"{self.dropped}"))
            else:
                self._jobs.put(None)  # for its thread
                return

    # ------------------------------------------------------------------------------------------- its parts' meshes
    def hold(self, part) -> None:
        """`part`'s meshes in its context, on its thread: those put in for another part with the same, where they
        are still kept, or put in now (`Meshes`); and those no part has drawn with for `KEEP_S` freed."""
        self._free_unused()
        held = self.meshes.get(part.meshes_key)
        if held is None:
            held = self.meshes[part.meshes_key] = Meshes(part.upload())
        else:
            part.upload(held.con)
        held.parts.add(part)

    def release(self, part) -> None:
        """`part` draws no more, on its thread: its meshes kept for `KEEP_S` where no other part draws with them."""
        held = self.meshes.get(part.meshes_key)
        if held is not None and part in held.parts:
            held.parts.discard(part)
            if not held.parts:
                held.since = self.clock()
        part.free()
        self._free_unused()

    def _free_unused(self) -> None:
        now = self.clock()
        for key in [k for k, held in self.meshes.items() if not held.parts and now - held.since >= KEEP_S]:
            self.meshes.pop(key).con.free()

    def _busy(self, what: str | None, limit: float = 0.0) -> None:
        val = None if what is None else (what, self.clock(), limit)
        with self.lock:
            self.busy = val

    def _run(self, build: Callable[[], World]) -> None:
        gl = None
        try:
            self._busy("its load", LOAD_S)
            self.world = build()
            gl = context(self.device)
            gl.make_current()
            said = strings()
            self.strings = {"device": as_asked(self.device, said["renderer"]), "gl": said["renderer"],
                            "vendor": said["vendor"], "version": said["version"]}
            self.world.upload()
            self._busy("its first picture", picture_limit(self.device, FIRST_S))
            self.world.first_picture()
            self._busy(None)
            with self.lock:
                if isinstance(self.state, Loading):
                    self._to(Loaded(self.clock()) if self.users else Unused(self.clock()))
            self.loaded.set()
            while True:
                job = self._jobs.get()
                if job is None or self.dropped is not None:
                    if job is not None:
                        _settle(job.done, error=RuntimeError(f"the renderer's scene was dropped: {self.dropped}"))
                    break
                with self.lock:
                    self.current = job
                self._busy(job.what, job.limit)
                try:
                    _settle(job.done, result=job.work())
                except BaseException as e:  # noqa: BLE001 (the job's, said to whoever waits on it)
                    _settle(job.done, error=e)
                finally:
                    with self.lock:
                        self.current = None
                    self._busy(None)
        except BaseException as e:  # noqa: BLE001 (its load failed: said to the parts that wait for it)
            self.drop(f"it did not load: {type(e).__name__}: {e}")
        finally:
            self._busy(None)
            self._fail_waiting()
            for held in self.meshes.values():  # in its context: freed there, before it goes
                held.con.free()
            self.meshes.clear()
            if self.world is not None:
                self.world.free()
            if gl is not None:
                gl.free()


def _settle(done: futures.Future, result: object = None, error: BaseException | None = None) -> None:
    """A job's outcome, where nothing settled it first (a scene dropped as it worked)."""
    try:
        if error is not None:
            done.set_exception(error)
        else:
            done.set_result(result)
    except futures.InvalidStateError:
        pass
