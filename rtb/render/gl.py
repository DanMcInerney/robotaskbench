"""An OpenGL context on the device a renderer draws on: a GPU of the machine's list, or the CPU.

The device is `cpu` or `gpu:<k>`, a GPU of rtb/hosts/gpus.py's list (whose setting `RTB_CAMERA_DEVICE` chooses it,
and whose text says why the CPU may draw since 29 November 2026). `context(device)` makes one; `strings()` says what
drew: the device and the driver's own strings.

- **On Linux, EGL's device for it** (`egl_devices`, `egl_index`): the GPU's own, found by its `/dev/dri` nodes,
  NVIDIA's own driver's in preference to Mesa's view of the same card (which starts no display: seen on the DGX
  Spark), or Mesa's software device for the CPU, with llvmpipe's threads set (`gpus.cpu_threads`). MuJoCo's own EGL
  context takes the first device that starts, one display a process; `EglContext` is that context on the device
  asked for, a display a device, so a process may draw on the CPU after a GPU. Under WSL2 the GPU is Mesa's d3d12
  driver in the software device's place, asked for by name (`GALLIUM_DRIVER=d3d12`) so that it fails rather than falls
  to llvmpipe. Elsewhere (Windows, macOS) the context is GLFW's, the system's, and nothing here picks its device.
- **A GPU that comes up as software is an error by name** (`CpuRendering`): the context is made, its renderer string
  read, and a software one (llvmpipe, softpipe, lavapipe, swrast, Direct3D's Basic Render Driver) where a GPU was
  asked for is refused, saying what to do (`as_asked`). Asked for `cpu`, the same string is what it should be.
- **A picture GL did not draw is an error, not the one before it** (`Lost`): a view is read into the same array each
  time, so a read that writes nothing would leave the last picture there, to go out under a new time. After each
  view's read the driver's error flag is asked (`check_drawn`; MuJoCo asks it nowhere in a draw), and one that says
  the context, its memory or its framebuffer is gone raises. Other flags (a call a driver dislikes) say nothing of
  the picture and are passed by. Asking takes about 4 us a view on a DGX Spark's GPU and 10 us on its CPU's renderer
  (30 November 2026).

`drawn_by` opens a context as a renderer does and says what came up: `rtb doctor`'s probe, in the world's image.
"""

from __future__ import annotations

import atexit
import ctypes
import os
import threading

import mujoco

from ..hosts import gpus, machine

# what a software OpenGL renderer calls itself: Mesa's, and Direct3D 12's own (WARP) under Mesa's d3d12 driver
CPU_RENDERERS = ("llvmpipe", "softpipe", "lavapipe", "swrast", "basic render driver")
EGL_SOFTWARE, EGL_NVIDIA = "EGL_MESA_device_software", "EGL_NV_device_cuda"  # in a device's extensions: whose it is
EGL_NODES = (("EGL_EXT_device_drm", 0x3233), ("EGL_EXT_device_drm_render_node", 0x3377))  # its card and render node


class CpuRendering(RuntimeError):
    """A GPU was asked for and the context came up on the CPU: refused."""


class Lost(RuntimeError):
    """OpenGL said that a view was not drawn or not read."""


class NoContext(RuntimeError):
    """No OpenGL context on the device asked for."""


# GL's errors that say a view's picture is not there: no framebuffer to draw to or read from, no memory, no context
LOST = {0x0506: "GL_INVALID_FRAMEBUFFER_OPERATION", 0x0505: "GL_OUT_OF_MEMORY", 0x0507: "GL_CONTEXT_LOST"}


def check_drawn(view: int) -> None:
    """OpenGL's error flags since they were last asked, with its context current: `Lost` for one in LOST (the module's
    text). A few at the most: a lost context may raise its flag at every asking."""
    for _ in range(8):
        error = mujoco.mjr_getError()
        if error in LOST:
            raise Lost(f"OpenGL did not draw view {view}: {LOST[error]}")
        if not error:
            return


def software(renderer: str) -> bool:
    """Whether an OpenGL renderer's own name is a software renderer's."""
    return any(c in renderer.lower() for c in CPU_RENDERERS)


def egl_devices() -> list[dict]:
    """EGL's devices in this process, in EGL's order: for each its `handle`, whether it is Mesa's `software` one or
    NVIDIA's own driver's (`nvidia`), and its `nodes` in /dev/dri where it says them."""
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")  # read when PyOpenGL is first imported
    from mujoco.egl import egl_ext as EGL

    try:
        query = ctypes.CFUNCTYPE(ctypes.c_char_p, EGL.EGLDeviceEXT, EGL.EGLint)(
            EGL.eglGetProcAddress("eglQueryDeviceStringEXT"))
    except TypeError:  # no EGL_EXT_device_query: the devices say nothing of themselves
        query = None
    out = []
    for handle in EGL.eglQueryDevicesEXT(64):
        extensions = ((query(handle, EGL.EGL_EXTENSIONS) if query else None) or b"").decode().split()
        nodes = [(query(handle, code) or b"").decode() for name, code in EGL_NODES if name in extensions]
        EGL.eglGetError()  # a device with the extension and no node leaves an error behind
        out.append({"handle": handle, "software": EGL_SOFTWARE in extensions, "nvidia": EGL_NVIDIA in extensions,
                    "nodes": [n for n in nodes if n]})
    return out


def egl_index(devices: list[dict], gpu: gpus.Gpu | None) -> int:
    """Which of EGL's `devices` draws for `gpu`, or for the CPU (None): its place in the list, or why none does."""
    said = "; ".join(("Mesa's software device" if d["software"] else "NVIDIA's" if d["nvidia"] else "a device")
                     + (f" at {', '.join(d['nodes'])}" if d["nodes"] else "") for d in devices) or "none"
    if gpu is None or gpu.driver == "dxg":  # d3d12 draws in the software device's place (the module's text)
        for i, d in enumerate(devices):
            if d["software"]:
                return i
        raise NoContext("EGL shows no software device in this process (it shows: " + said + "), so nothing can "
                        "draw " + ("through Mesa's d3d12 driver" if gpu else "on the CPU") + ": install Mesa's EGL "
                        "and drivers (Ubuntu's libegl-mesa0 and libgl1-mesa-dri)" +
                        ("" if gpu else f", or set {gpus.SETTING} to a GPU"))
    own = [(i, d) for i, d in enumerate(devices) if not d["software"] and d["nvidia"] == (gpu.driver == "nvidia")]
    for i, d in own:
        if set(d["nodes"]) & set(gpu.nodes):
            return i
    if gpu.driver == "nvidia" and gpu.smi is not None and gpu.smi < len(own) and not any(d["nodes"] for _, d in own):
        return own[gpu.smi][0]  # a driver that names no nodes: in nvidia-smi's order
    raise NoContext(f"EGL shows no device for {gpu} at {', '.join(gpu.nodes) or 'no node'} in this process (it shows: "
                    f"{said}): " + ("give the container the GPU's graphics libraries (the NVIDIA Container Toolkit, "
                                    "with NVIDIA_DRIVER_CAPABILITIES holding graphics)" if gpu.driver == "nvidia" else
                                    f"the Mesa here needs a driver for it ({gpu.driver}) and its nodes readable") +
                    f", or set {gpus.SETTING}=cpu to draw on the CPU")


class EglContext:
    """An OpenGL context on one of EGL's devices: mujoco.egl's GLContext, which takes the first device that starts and
    keeps one display for the process, with the device asked for and a display for each (the module's text). The
    display is made once and kept, as MuJoCo keeps its own, and closed as the process ends."""

    displays: dict[int, object] = {}
    lock = threading.Lock()

    def __init__(self, index: int, device: dict):
        import mujoco.egl as megl
        from mujoco.egl import egl_ext as EGL
        from OpenGL import error

        self.EGL, self.context = EGL, None
        EGL.eglReleaseThread()
        with self.lock:
            display = self.displays.get(index)
            if display is None:
                display = EGL.eglGetPlatformDisplayEXT(EGL.EGL_PLATFORM_DEVICE_EXT, device["handle"], None)
                started = display != EGL.EGL_NO_DISPLAY and EGL.eglGetError() == EGL.EGL_SUCCESS
                try:  # raises or returns false, by how PyOpenGL was set up
                    started = (started and EGL.eglInitialize(display, None, None) == EGL.EGL_TRUE
                               and EGL.eglGetError() == EGL.EGL_SUCCESS)
                except error.GLError:
                    started = False
                if not started:
                    raise NoContext("EGL's device " + (f"at {', '.join(device['nodes'])} " if device["nodes"] else "")
                                    + "started no display")
                atexit.register(EGL.eglTerminate, display)
                self.displays[index] = display
        self.display = display
        configs, found = (EGL.EGLConfig * 1)(), ctypes.c_long()
        EGL.eglChooseConfig(display, megl.EGL_ATTRIBUTES, configs, 1, found)
        if found.value < 1:
            raise NoContext("EGL's device has no framebuffer configuration MuJoCo's renderer draws to")
        EGL.eglBindAPI(EGL.EGL_OPENGL_API)
        self.context = EGL.eglCreateContext(display, configs[0], EGL.EGL_NO_CONTEXT, None)
        if not self.context:
            raise NoContext("EGL made no OpenGL context on its device")

    def make_current(self) -> None:
        EGL = self.EGL
        if not EGL.eglMakeCurrent(self.display, EGL.EGL_NO_SURFACE, EGL.EGL_NO_SURFACE, self.context):
            raise NoContext("EGL's context could not be made current")

    def free(self) -> None:
        """The context destroyed; nothing where its display has ended first (the process's end, whose hook ends every
        display before a renderer kept for the process's life is closed: link.py's `own`), as its contexts went with
        it."""
        from OpenGL import error

        EGL = self.EGL
        if self.context:
            try:
                current = EGL.eglGetCurrentContext()
                if current and self.context.address == current.address:
                    EGL.eglMakeCurrent(self.display, EGL.EGL_NO_SURFACE, EGL.EGL_NO_SURFACE, EGL.EGL_NO_CONTEXT)
                EGL.eglDestroyContext(self.display, self.context)
                EGL.eglReleaseThread()
            except error.Error as e:
                if getattr(e, "err", None) != EGL.EGL_NOT_INITIALIZED:
                    raise
        self.context = None


def context(device: str, width: int = 64, height: int = 64):
    """An OpenGL context for `device`, not yet current: on Linux EGL's, on the device's own EGL device; elsewhere
    GLFW's, the system's, `width` x `height`."""
    if not machine.host().linux:
        from mujoco.glfw import GLContext

        return GLContext(width, height)
    gpu = gpus.named(device)
    if gpu is None:  # the CPU: llvmpipe, with the threads the machine's count says (gpus.py)
        os.environ["GALLIUM_DRIVER"] = "llvmpipe"
        os.environ["LP_NUM_THREADS"] = str(gpus.cpu_threads())
    elif gpu.driver == "dxg":  # WSL2's GPU, in this process or a container's (gpus.py's `container_args`)
        os.environ["GALLIUM_DRIVER"] = "d3d12"
        if gpu.smi is not None:  # NVIDIA's adapter rather than an integrated GPU WSL shows too
            os.environ.setdefault("MESA_D3D12_DEFAULT_ADAPTER_NAME", "NVIDIA")
    devices = egl_devices()
    index = egl_index(devices, gpu)
    return EglContext(index, devices[index])


def strings() -> dict:
    """The current context's driver strings: `vendor`, `renderer`, `version`."""
    from OpenGL import GL

    return {k: (GL.glGetString(v) or b"").decode() for k, v in
            (("vendor", GL.GL_VENDOR), ("renderer", GL.GL_RENDERER), ("version", GL.GL_VERSION))}


def as_asked(device: str, renderer: str) -> str:
    """Hold what came up to what was asked, and name it: a GPU's context that is a software renderer's is refused by
    name. The CPU's that is a GPU's can only be the system's own context (GLFW's), which nothing here places: refused
    where the setting asked for the CPU, and elsewhere named `gpu`, a GPU the machine's list doesn't have."""
    if device != gpus.CPU and software(renderer):
        raise CpuRendering(f"the renderer was to draw on {gpus.named(device)} and its OpenGL came up as a software "
                           f"renderer ({renderer}), which would draw on the CPU unsaid: mend the GPU's driver here "
                           f"(`rtb doctor` says what a container sees), or set {gpus.SETTING}=cpu to draw on the CPU "
                           "by choice")
    if device == gpus.CPU and not software(renderer):
        if gpus.asked() == gpus.CPU:
            raise NoContext(f"{gpus.SETTING}=cpu, and this system's one OpenGL context is {renderer}'s, which RTB "
                            f"can't place: leave {gpus.SETTING} unset here")
        return "gpu"
    return device


def drawn_by(device: str | None = None) -> dict:
    """What a renderer here would draw on, by opening a context as one does: {"device", "gl"}, the driver's own name
    for itself, or {"device", "error"}, why none opens or why what opened is refused (`rtb doctor`'s probe)."""
    try:
        device = device or gpus.chosen()
        gl = context(device, 16, 16)
    except Exception as e:  # noqa: BLE001
        return {"device": device, "error": str(e)}
    try:
        gl.make_current()
        renderer = strings()["renderer"]
        return {"device": as_asked(device, renderer), "gl": renderer}
    except Exception as e:  # noqa: BLE001
        return {"device": device, "error": str(e)}
    finally:
        gl.free()
