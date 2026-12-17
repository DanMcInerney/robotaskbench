"""A renderer: what draws every camera's pictures on one device.

- **A scene for each world** (scene.py), loaded by the first trial that draws in it and shared by every other
  (`join`): its key is the world's visual model, the people's where its trials draw people, and the pictures'
  samples, adding minimal incremental memory per additional concurrent trial.
- **A part for each camera** (part.py), built on the joining thread and its meshes put in its scene's context on
  the scene's thread, once for every part whose meshes are the same (scene.py's `Meshes`); `draw` poses it on the
  asking thread and draws it on the scene's, and says how long the drawing took there (`ms`): the device's time,
  which the keeper counts (rtb/keeper/room.py's `DRAW_SHARE`). `leave` lets it go.
- **The watch** (`_watch`, every `WATCH_S`): a scene whose thread has been on one job past its limit is dropped
  (`STALLED_S` for a picture on a GPU; on the CPU, scene.py's `picture_limit`), every part on it failing and its
  camera with it (`camera_failed`, the machine's: its trial is played again), the one waiting on the stalled picture
  at once. An unused scene is freed after `UNUSED_S` when the device is quiet. A scene whose first picture stalled is
  made again for the part that waits on it, `REMAKES` times at the most (scene.py's text says why). A picture OpenGL
  says it lost (gl.py's `Lost`: the context, its memory or its framebuffer gone) drops its scene too, so the trials
  played again draw in a new one.

**A shared renderer is a shared fate** (the design's §16): one that dies fails every camera trial on its device at
once, each void as the machine's and played again. The renderer's own process is rtb/render/__main__.py's, in a
container of its own (start.py); a process with no renderer to ask draws with one of its own (link.py).
"""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from .gl import Lost
from .part import Part
from .scene import FIRST_S, LOAD_S, Key, Scene, World, picture_limit

STALLED_S = 2.0  # a GPU's picture not drawn in this is on a stalled scene: one takes 1 to 2 ms (step-5/)
UPLOAD_S = 60.0  # a part's meshes put in its scene's context, or freed
UNUSED_S = 120.0  # a scene with no part is kept this long, for the next trial of its world
WATCH_S = 0.25  # how often the watch looks
REMAKES = 5  # scenes made in turn for a part whose scene's first picture stalled (scene.py's text)


@dataclass(frozen=True)
class Joined:
    """A part on its scene: what `draw` and `leave` take, and what drew it (`said`: the device, the driver's own
    name for itself, and the scene's and the part's figures)."""

    scene: Scene
    part: Part
    said: dict


def _to_stderr(text: str) -> None:
    print(f"renderer: {text}", file=sys.stderr, flush=True)


class Renderer:
    """The renderer of `device` (`cpu`, or `gpu:<k>`), whose scenes' files are under `root` (the render cache). `say`
    hears what happens to its scenes."""

    def __init__(self, device: str, root: Path, *, say: Callable[[str], None] = _to_stderr,
                 clock: Callable[[], float] = time.monotonic):
        self.device, self.root, self.say, self.clock = device, Path(root), say, clock
        self.scenes: dict[Key, Scene] = {}
        self.lock = threading.Lock()
        self._loader = ThreadPoolExecutor(max_workers=1, thread_name_prefix="layout-loader")
        self._next: tuple[Key, Future, float] | None = None
        self._closing = threading.Event()
        self.idle_cleanup: Callable[[], None] = self.free_unused
        self.watch = threading.Thread(target=self._watch, daemon=True, name="renderer's watch")
        self.watch.start()

    # ------------------------------------------------------------------------------------------- a part's life
    def _folder(self, rel: str | None) -> Path | None:
        """A visual model's folder under the render cache, as a part names it, built; or None."""
        if rel is None:
            return None
        root = self.root.resolve()
        path = (root / rel).resolve()
        if root not in path.parents:
            raise ValueError(f"{rel!r} is no folder of the render cache")
        if not (path / "done").exists():
            raise ValueError(f"the visual model {rel} is not built in the render cache ({root}): the host builds it "
                             "before its trial starts (rtb/blender/visual.py's `build_visuals`)")
        return path

    def preload(self, scene: dict) -> bool:
        """Compile at most one upcoming layout on the CPU. Never create a context or take a user."""
        key = Key(str(scene["visual"]), scene.get("people"), int(scene.get("samples", 4)))
        visual, people = self._folder(key.visual), self._folder(key.people)
        with self.lock:
            if self._closing.is_set() or key in self.scenes:
                return False
            if self._next:
                current, future, _ = self._next
                if current == key or not future.done():
                    return False
                self._next = None
            # Offscreen buffers grow to fit the first part at join, on the GL thread.
            future = self._loader.submit(World, visual, people, samples=key.samples, width=640, height=480)
            self._next = key, future, self.clock()
            return True

    def join(self, scene: dict, part: dict, npz: bytes | None = None) -> Joined:
        """A part (`part`: part.py's `Part`'s arguments as said, `views` among them) on the scene `scene` describes
        (`visual`, `people`, `samples`), loaded where it is not; `npz` the drawn geoms' meshes."""
        key = Key(str(scene["visual"]), scene.get("people"), int(scene.get("samples", 4)))
        visual, people = self._folder(key.visual), self._folder(key.people)
        views = list(part["views"])
        width, height = max(int(v["width"]) for v in views), max(int(v["height"]) for v in views)
        for made in range(REMAKES + 1):
            s = self._scene(key, lambda: World(visual, people, samples=key.samples, width=width, height=height))
            s.loaded.wait(LOAD_S + picture_limit(self.device, FIRST_S) + 10 * WATCH_S)  # the watch drops one past
            # its limit, so this ends
            if s.dropped is None and s.world is not None:
                break
            s.let_go()
            why = s.dropped or "it did not load in time"
            if not why.startswith("its first picture") or made == REMAKES:
                raise RuntimeError(f"the renderer's scene of {key.said()} on {self.device}: {why}")
            self.say(f"the scene of {key.said()} stalled at its first picture: dropped, another made "
                     f"({made + 1} of {REMAKES})")
        try:
            p = Part(s.world, views, hidden=part.get("hidden") or (), movers=part.get("movers"),
                     drawn=part.get("drawn"), npz=npz, people=people if part.get("people") else None,
                     ortho=bool(part.get("ortho")), shots=bool(part.get("shots")))

            def put_in() -> None:
                s.world.fit(width, height)
                s.hold(p)

            s.submit("a part's meshes put in", UPLOAD_S, put_in).result(UPLOAD_S + 10 * WATCH_S)
        except BaseException:
            s.let_go()
            raise
        return Joined(s, p, {**s.strings, "scene": {"key": key.said(), **s.world.stats}, "part": p.stats})

    def draw(self, joined: Joined, poses: dict) -> float:
        """The part's views drawn at `poses` (part.py's `pose`'s arguments, by name: `cams`, `movers`, `robot`, `t`,
        `shots`), each then in the part's `read`: how long the drawing took on its scene's thread, in ms. Raises
        where its scene failed or was dropped."""
        p = joined.part
        p.pose(poses["cams"], poses.get("movers"), poses.get("robot"), poses.get("t"), poses.get("shots"))

        def work() -> float:
            began = time.perf_counter()
            p.draw()
            return 1e3 * (time.perf_counter() - began)

        limit = picture_limit(self.device, STALLED_S)
        try:
            return joined.scene.submit("a picture", limit, work).result(limit + LOAD_S)
        except Lost as e:  # its context, its memory or its framebuffer is gone: every part's pictures with it
            joined.scene.drop(f"OpenGL lost a picture: {e}")
            raise

    def leave(self, joined: Joined) -> None:
        """The part let go of on its scene's thread (its meshes kept a while for another part with the same: scene.py's
        `Meshes`), and its scene let go of."""
        s, p = joined.scene, joined.part
        s.submit("a part's going", UPLOAD_S, lambda: s.release(p))
        s.let_go()

    def _scene(self, key: Key, build: Callable[[], World]) -> Scene:
        """The scene of `key`, taken for one more part: the one there is, or a new one, loading."""
        with self.lock:
            s = self.scenes.get(key)
            if s is None or not s.take():
                if self._next and self._next[0] == key:
                    _, future, _ = self._next
                    self._next = None
                    if not future.done() or future.exception() is None:
                        build = future.result
                        self.say(f"taking the preloaded CPU model of {key.said()}")
                s = self.scenes[key] = Scene(key, self.device, build, self.clock)
                s.take()
                self.say(f"a scene of {key.said()} loads")
            return s

    # ------------------------------------------------------------------------------------------- the watch
    def _watch(self) -> None:
        while not self._closing.wait(WATCH_S):
            self.look()

    def look(self) -> None:
        """One look of the watch (the module's text)."""
        with self.lock:
            if self._next and self._next[1].done() and self.clock() - self._next[2] > UNUSED_S:
                self._next = None
            scenes = list(self.scenes.items())
        for key, s in scenes:
            why = s.overdue()
            if why is not None and s.drop(why):
                self.say(f"the scene of {key.said()} was dropped: {why}")
            if s.dropped is not None:
                with self.lock:
                    if self.scenes.get(key) is s:
                        del self.scenes[key]
        self.idle_cleanup()

    def free_unused(self) -> None:
        """Release idle contexts between cameras. Even a different scene can lose several frames
        while the driver frees one. Keep new joins out until the context thread has finished."""
        with self.lock:
            if any(s.users for s in self.scenes.values()):
                return
            for key, s in list(self.scenes.items()):
                if s.drop_unused(UNUSED_S):
                    del self.scenes[key]
                    s.thread.join(timeout=10)
                    self.say(f"the scene of {key.said()} was dropped: {s.dropped}")

    def status(self) -> dict:
        """Its device and its scenes, each with its state, how many parts it holds and how many sets of their meshes
        are in its context (scene.py's `Meshes`)."""
        with self.lock:
            return {"device": self.device,
                    "scenes": [{"key": key.said(), "state": type(s.state).__name__, "parts": s.users,
                                "meshes": len(s.meshes), **({"gl": s.strings["gl"]} if s.strings else {})}
                               for key, s in self.scenes.items()]}

    def close(self) -> None:
        """Every scene dropped, and the watch stopped."""
        self._closing.set()
        with self.lock:
            scenes = list(self.scenes.values())
            self.scenes.clear()
            self._next = None
        self._loader.shutdown(wait=False, cancel_futures=True)
        for s in scenes:
            s.drop("the renderer closed")
        for s in scenes:
            s.thread.join(timeout=10)
