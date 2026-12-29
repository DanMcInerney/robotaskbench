"""Which GPU of a machine draws a camera, or its CPU, what a renderer's container is given for it, and what a busy,
small or lost GPU comes to. The machines are made up here, as the code reads one: no GPU is asked anything."""

import json
import subprocess
from types import SimpleNamespace

import pytest
from daemon import Daemon, after

from rtb.box.network import WayOut
from rtb.core.world import REPO
from rtb.hosts import docker_cli
from rtb.hosts import gpus as machine
from rtb.hosts.room import NoAnswer, NoRoom, TooSmall
from rtb.install import doctor, images
from rtb.render import health, start
from rtb.render.health import gpu_state as query_gpu
from rtb.trial import trial as seal

ONE = machine.Gpu(0, "nvidia", "a stand-in GPU", "nvidia", ("/dev/dri/card1", "/dev/dri/renderD128"), 16.0, smi=0)


def a_machine(tmp_path, monkeypatch, drm=(), smi=None, dxg=False) -> list[machine.Gpu]:
    """The GPUs that RTB lists of a machine. `drm`: its devices in /sys/class/drm, each (driver, "vvvv:dddd" or None
    off PCI, PCI address, card number, render node's number or None, its other sysfs files). `smi`: the rows nvidia-smi
    prints, or None where it isn't installed. `dxg`: it has WSL2's /dev/dxg."""
    sys_drm, dev = tmp_path / "sys", tmp_path / "dev"
    (dev / "dri").mkdir(parents=True)
    sys_drm.mkdir()
    for driver, pci, bus, card, render, files in drm:
        nodes = [f"card{card}"] * (card is not None) + [f"renderD{render}"] * (render is not None)
        for node in nodes:
            device = sys_drm / node / "device"
            (device / "drm").mkdir(parents=True)
            (device / "uevent").write_text(f"DRIVER={driver}\n" + (f"PCI_ID={pci.upper()}\nPCI_SLOT_NAME={bus}\n"
                                                                   if pci else "OF_COMPATIBLE_0=a,chip\n"))
            for name, text in files.items():
                (device / name).write_text(text)
            for sibling in nodes:
                (device / "drm" / sibling).mkdir()
            (dev / "dri" / node).write_text("")
    if dxg:
        (dev / "dxg").write_text("")

    def nvidia_smi(cmd, **kw):
        assert "--query-gpu=index,name,driver_version,memory.total,pci.bus_id" in cmd, cmd
        return subprocess.CompletedProcess(cmd, 0, "\n".join(smi) + "\n", "")

    monkeypatch.setattr(machine.shutil, "which", lambda name: None if smi is None else f"/usr/bin/{name}")
    monkeypatch.setattr(machine.subprocess, "run", nvidia_smi)
    for name, value in (("SYS_DRM", sys_drm), ("DEV", dev), ("PCI_IDS", ()), ("_FOUND", None)):
        monkeypatch.setattr(machine, name, value)
    for name in (machine.SETTING, machine.GIVEN, machine.THREADS):
        monkeypatch.delenv(name, raising=False)
    return machine.gpus()


def said(args) -> dict:
    """What `docker run` arguments tell the container by `-e`."""
    return dict(args[i + 1].split("=", 1) for i, a in enumerate(args) if a == "-e" and "=" in args[i + 1])


# --------------------------------------------------------------------------------------------------------- each machine
def test_an_intel_or_amd_gpu_is_listed_from_sysfs_and_given_to_a_container_by_its_dri_nodes(tmp_path, monkeypatch):
    """With no `--gpus`, which is NVIDIA's toolkit's. The boot's framebuffer has no render node and is no GPU."""
    intel = a_machine(tmp_path / "laptop", monkeypatch, drm=[("i915", "8086:a7a0", "0000:00:02.0", 1, 128, {})])
    assert [(g.index, g.vendor, g.driver, g.smi, g.memory_gb) for g in intel] == [(0, "intel", "i915", None, None)]
    dri = tmp_path / "laptop" / "dev" / "dri"
    assert intel[0].nodes == (str(dri / "card1"), str(dri / "renderD128")) and intel[0].name == "Intel 8086:a7a0"
    args = machine.container_args(machine.candidates()[0])
    assert args[:4] == ["--device", str(dri / "card1"), "--device", str(dri / "renderD128")] and "--gpus" not in args
    assert said(args)[machine.SETTING] == "gpu:0" and json.loads(said(args)[machine.GIVEN])["driver"] == "i915"
    amd = a_machine(tmp_path / "desktop", monkeypatch, drm=[
        ("simple-framebuffer", None, None, 0, None, {}),
        ("amdgpu", "1002:744c", "0000:03:00.0", 1, 128, {"mem_info_vram_total": str(24 * 2**30)})])
    assert [(g.index, g.vendor, g.driver, g.memory_gb) for g in amd] == [(0, "amd", "amdgpu", 24.0)]
    assert machine.chosen() == "gpu:0"
    assert "--device" in machine.container_args(amd[0]) and "--gpus" not in machine.container_args(amd[0])


def test_each_of_two_nvidia_gpus_is_given_alone_and_a_trial_may_draw_on_either(tmp_path, monkeypatch):
    """nvidia-smi and sysfs write a PCI address differently and number the two the other way round. In its container a
    GPU is the only one, and nvidia-smi's first."""
    monkeypatch.setenv("RTB_CACHE", str(tmp_path / "cache"))
    two = a_machine(tmp_path, monkeypatch, drm=[("nvidia", "10de:2684", "0000:41:00.0", 0, 128, {}),
                                                 ("nvidia", "10de:2684", "0000:01:00.0", 1, 129, {})],
                    smi=["0, NVIDIA GeForce RTX 4090, 580.65.06, 24564, 00000000:01:00.0",
                         "1, NVIDIA GeForce RTX 4090, 580.65.06, 24564, 00000000:41:00.0"])
    dri = tmp_path / "dev" / "dri"
    assert [(g.index, g.vendor, g.smi, g.memory_gb, g.version) for g in two] == [
        (0, "nvidia", 0, 24.0, "580.65.06"), (1, "nvidia", 1, 24.0, "580.65.06")]
    assert [g.nodes for g in two] == [(str(dri / "card1"), str(dri / "renderD129")),  # nvidia-smi's 0 is at 01:00.0
                                      (str(dri / "card0"), str(dri / "renderD128"))]
    args = machine.container_args(two[1])
    assert args[:2] == ["--gpus", "device=1"] and "--device" not in args and said(args)[machine.SETTING] == "gpu:1"
    assert machine.chosen() == "gpu:0" and [g.index for g in machine.candidates()] == [0, 1]
    monkeypatch.setenv(machine.SETTING, "gpu:1")
    assert machine.chosen() == "gpu:1" and [g.index for g in machine.candidates()] == [1]
    monkeypatch.setenv(machine.SETTING, "cpu")
    assert machine.chosen() == "cpu" and machine.candidates() == []
    monkeypatch.delenv(machine.SETTING)
    # in the container given the second GPU: nvidia-smi there lists one GPU, as its first
    for name, value in said(args).items():
        monkeypatch.setenv(name, value)
    inside = machine.candidates()
    assert [(g.index, g.device, g.smi, g.nodes) for g in inside] == [(1, "gpu:1", 0, two[1].nodes)], inside
    assert machine.chosen() == "gpu:1" and machine.named("gpu:1") == inside[0]


@pytest.mark.parametrize("dxg, smi", [(True, True), (True, False), (False, True)], ids=["wsl2", "wsl2-integrated", "windows"])
def test_under_windows_cameras_draw_on_the_cpu_and_a_solver_may_have_the_gpu(tmp_path, monkeypatch, dxg, smi):
    """A container reaches every GPU through Direct3D 12, for which Ubuntu's Mesa has no Vulkan driver. NVIDIA's is given
    by its toolkit, an integrated one by its device. Not run under Windows."""
    if not dxg:
        monkeypatch.setattr(machine, "host", lambda: SimpleNamespace(kind="windows", apart=dict))
    [gpu] = a_machine(tmp_path, monkeypatch, dxg=dxg, smi=[
        "0, NVIDIA GeForce RTX 5090 Laptop GPU, 581.29, 24463, 00000000:01:00.0"] if smi else None)
    assert gpu.vendor == "d3d12" and (gpu.smi == 0) == smi
    assert machine.chosen() == "cpu" and machine.candidates() == []
    monkeypatch.setenv(machine.SETTING, "gpu:0")
    with pytest.raises(machine.NoSuchDevice, match="names no GPU here that a camera can draw on"):
        machine.chosen()
    args = machine.solver_args()
    assert args[:2] == (["--gpus", "all"] if smi else ["--device", "/dev/dxg"])
    assert args[2:] == ["-v", "/usr/lib/wsl:/usr/lib/wsl:ro", "-e", "GALLIUM_DRIVER=d3d12"]


def test_a_machine_with_no_gpu_draws_on_the_cpu_and_a_gpu_asked_for_that_is_not_there_fails_by_name(tmp_path,
                                                                                                    monkeypatch):
    """A virtual machine's GPU draws through the host's or not at all, so it is used only when it is named."""
    runner = a_machine(tmp_path, monkeypatch, drm=[("hyperv_drm", None, None, 0, None, {}),
                                                    ("virtio-pci", "1af4:1050", "0000:00:01.0", 1, 128, {})])
    assert [(g.device, g.vendor) for g in runner] == [("gpu:0", "other")]
    assert machine.candidates() == [] and machine.chosen() == "cpu"
    args = machine.container_args(None)
    assert args == ["-e", "RTB_CAMERA_DEVICE=cpu", "-e", "RTB_CAMERA_THREADS=4"]
    monkeypatch.setenv(machine.THREADS, "2")
    told = said(machine.container_args(None))
    with monkeypatch.context() as inside:  # the container: none of the host's environment but what it was told
        inside.delenv(machine.THREADS)
        for name, value in told.items():
            inside.setenv(name, value)
        assert machine.cpu_threads() == 2, "the camera in the container draws with the threads the host counted"
    monkeypatch.setenv(machine.SETTING, "gpu")
    with pytest.raises(machine.NoSuchDevice, match="asks for a GPU and this machine shows none that draws.*"
                                                   "RTB_CAMERA_DEVICE=cpu.*or name one of gpu:0"):
        machine.candidates()
    monkeypatch.setenv(machine.SETTING, "gpu:2")
    with pytest.raises(machine.NoSuchDevice, match="gpu:2 names no GPU here that a camera can draw on. There is gpu:0"):
        machine.chosen()
    monkeypatch.setenv(machine.SETTING, "gpu:0")
    assert machine.candidates() == runner
    monkeypatch.setenv(machine.SETTING, "the fast one")
    with pytest.raises(machine.NoSuchDevice, match="one of auto, cpu, gpu, or gpu:<k>"):
        machine.asked()


def test_rtb_doctor_says_what_would_draw_a_camera_and_fails_no_machine_for_having_no_gpu(tmp_path, monkeypatch):
    a_machine(tmp_path / "runner", monkeypatch)
    (line,) = doctor.gpu()
    assert line.state == "pass" and "draws on the CPU, with Mesa's lavapipe on 4 threads" in line.text, line
    assert "the machine shows no GPU that draws, and RTB_CAMERA_DEVICE is unset (auto)" in line.text, line
    assert "draws under 80% of its case's rate in a second is void (`camera_late`)" in line.text, line
    a_machine(tmp_path / "laptop", monkeypatch, drm=[("xe", "8086:7d55", "0000:00:02.0", 0, 128, {})])
    listed, drawn = doctor.gpu()
    assert (listed.state, drawn.state) == ("pass", "pass") and listed.text == "gpu:0 (Intel 8086:7d55, xe)", listed
    assert drawn.text.startswith("a camera draws on gpu:0 (RTB_CAMERA_DEVICE is unset (auto))"), drawn
    monkeypatch.setenv(machine.SETTING, "cpu")
    assert "draws on the CPU" in doctor.gpu()[-1].text and "(RTB_CAMERA_DEVICE=cpu)" in doctor.gpu()[-1].text
    monkeypatch.setenv(machine.SETTING, "gpu:3")
    failed = doctor.gpu()[-1]
    assert failed.state == "fail" and "gpu:3 names no GPU here that a camera can draw on" in failed.text and failed.fix, failed
    # a card no renderer could ever start on (health.py's floor, in all) fails, by the settings that change it
    a_machine(tmp_path / "small", monkeypatch, drm=[("nvidia", "10de:1f82", "0000:01:00.0", 0, 128, {})],
              smi=["0, NVIDIA GeForce GTX 1650, 580.65.06, 4096, 00000000:01:00.0"])
    monkeypatch.setattr(health, "gpu_state", lambda smi=0: {"temp_c": 40.0, "free_mb": 3700.0, "used_mb": 196.0,
                                                            "util": 0.0})
    small = doctor.gpu()[-1]
    assert small.state == "fail" and "no camera can start on gpu:0: the GPU has 3896 MB in all" in small.text, small
    assert "RTB_GPU_MIN_FREE_MB" in small.fix and "RTB_CAMERA_DEVICE to another GPU or cpu" in small.fix, small


# ----------------------------------------------------------------------------------------------------------- its health
def test_renderer_admission_recovers_after_loss_exhaustion_and_broken_telemetry(monkeypatch):
    # Exercise the real parser at the process boundary without querying a GPU.
    monkeypatch.setattr(health, "gpu_state", query_gpu)
    monkeypatch.setattr(health.shutil, "which", lambda _: "nvidia-smi")
    monkeypatch.setattr(health, "_unified_memory_mb", lambda: (9000., 500.))
    monkeypatch.setenv("RTB_GPU_MIN_FREE_MB", "4000")
    replies = iter(["GPU is lost", "", "54, 100", "54, NaN, 12000, 40", "54, [N/A], 12000, 40",
                    "54, 500, 12500, 98", "54, [N/A], [N/A], 10", "54, 8500, 4500, 10"])

    def smi(*args, **kwargs):
        return subprocess.CompletedProcess(args, 0, next(replies), "")

    monkeypatch.setattr(health.subprocess, "run", smi)
    with pytest.raises(health.GpuLost):
        health.check_gpu(wait_s=0)
    for _ in range(4):
        with pytest.raises(NoRoom, match="incomplete GPU telemetry"):
            health.check_gpu(wait_s=0)
    with pytest.raises(NoRoom, match="500 MB free"):
        health.check_gpu(wait_s=0)
    assert health.check_gpu(wait_s=0)["free_mb"] == 9000
    assert health.check_gpu(wait_s=0)["free_mb"] == 8500


@pytest.mark.parametrize("state, error, why", [
    ({"temp_c": 91.0, "free_mb": 9000.0}, NoRoom, "too busy"),
    ({"temp_c": 60.0, "free_mb": 1000.0, "used_mb": 15000, "util": 99}, NoRoom, "MB free"),
    # a 4 GB card is under the floor in all: refused at once by the settings that change it, and no void
    ({"temp_c": 40.0, "free_mb": 3700.0, "used_mb": 196, "util": 0}, TooSmall,
     "3896 MB in all.*RTB_GPU_MIN_FREE_MB.*RTB_CAMERA_DEVICE=cpu"),
    ({"temp_c": 60.0, "free_mb": 9000.0, "used_mb": 1, "util": 10}, None, ""),
    (None, None, "")])  # no NVIDIA tooling: nothing to check
def test_a_hot_or_full_gpu_is_the_machines_and_one_too_small_is_refused(monkeypatch, state, error, why):
    asked = []
    monkeypatch.setattr(health, "gpu_state", lambda smi: asked.append(smi) or state)
    if error is None:
        assert health.check_gpu(wait_s=0, smi=1) == state
    else:
        with pytest.raises(error, match=why):
            health.check_gpu(wait_s=60 if error is TooSmall else 0, smi=1)
    assert set(asked) == {1}  # the renderer's own, by nvidia-smi's index of it


# --------------------------------------------------------------------------------------------------- a trial's renderer
class _Rendering(Daemon):
    """The daemon, where a renderer answers once it runs."""

    def __init__(self, monkeypatch, out):
        super().__init__(monkeypatch, out)
        self.answering = set()
        monkeypatch.setattr(images, "ensure", lambda *names, **how: [])
        monkeypatch.setattr(start, "status", lambda device: {"device": device} if device in self.answering else None)

    def __call__(self, *args, **how) -> str:
        if "rtb.render" in args:
            self.answering.add(after(args, "--device"))
        return super().__call__(*args, **how)


def test_a_camera_trials_renderer_is_started_with_its_gpu_and_its_world_and_robot_get_none(keeper_here, monkeypatch,
                                                                                            tmp_path):
    """The GPU is judged on the host before anything of the trial is made. The next trial finds the renderer running."""
    keeper_here.real_renderers = True  # the renderer's own start, with this test's Docker
    monkeypatch.setenv("RTB_CACHE", str(tmp_path))
    monkeypatch.delenv(machine.SETTING, raising=False)
    docker = _Rendering(monkeypatch, tmp_path / "one")
    monkeypatch.setattr(machine, "_FOUND", [ONE])
    judged = []
    monkeypatch.setattr(health, "gpu_state", lambda *smi: judged.append(len(docker.calls)))

    def trial(name: str, camera: bool = True) -> seal.Trial:
        docker.out = tmp_path / name
        return seal.Trial(REPO / "tests" / "fixtures" / "w01.yaml", 0, docker.out, robot="lekiwi", camera=camera,
                          way_out=WayOut(internet=False))

    with trial("one") as episode:
        assert keeper_here.asked(episode.tag).device == "gpu:0"
        runs = docker.runs()
        renderer, world, robot = (runs[name] for name in (start.name("gpu:0"), episode.world, episode.stack.robot_name))
        assert len(judged) == 1 and not any(args[0] == "run" for args in docker.calls[:judged[0]])
        assert docker.calls.index(renderer) < docker.calls.index(world)
        assert said(renderer)[machine.SETTING] == "gpu:0"
        assert (after(renderer, "--gpus"), after(renderer, "--network")) == ("device=0", "none")
        assert said(world)["RTB_RENDER"] == f"{start.CACHE_MOUNT}/{start.FOLDER}/{start.ident()}/gpu0.sock"
        assert machine.SETTING not in said(world) and "--gpus" not in world
        assert any(a.endswith(f":{start.CACHE_MOUNT}:ro") for a in world)
        assert not any(":/out" in a for a in robot)  # the robot's container never has the run's folder
        assert any(a.startswith("max-size=") for a in robot)  # what a login prints can't fill Docker's disk unseen
    assert keeper_here.trials == {} and set(docker.kinds) == {start.name("gpu:0")}  # it runs on, for the next

    docker.calls.clear()
    with trial("two") as episode:
        (docker.out / "world" / "result.json").write_text("{}")  # over: the world is let close its camera
    assert start.name("gpu:0") not in docker.runs() and len(judged) == 1
    commands = [args[:2] for args in docker.calls]
    assert commands.index(("stop", "-t")) < commands.index(("wait", episode.world))

    docker.calls.clear()
    with trial("three", camera=False) as episode:
        assert "RTB_RENDER" not in said(docker.runs()[episode.world]) and keeper_here.asked(episode.tag).device is None
    assert len(judged) == 1

    monkeypatch.setenv(machine.SETTING, "cpu")
    with trial("four"):
        renderer = docker.runs()[start.name("cpu")]
        assert "--gpus" not in renderer and len(judged) == 1
    monkeypatch.delenv(machine.SETTING)

    docker.calls.clear()
    docker.answering.clear()
    monkeypatch.setattr(health, "gpu_state", lambda *smi: {"temp_c": 91.0, "free_mb": 9000.0})
    monkeypatch.setattr(health, "check_gpu", lambda wait_s=60.0, smi=0, real=health.check_gpu: real(0, smi))
    with pytest.raises(NoRoom, match="too busy"):
        trial("hot").__enter__()
    assert docker.runs() == {} and keeper_here.trials == {}


@pytest.mark.parametrize("next_hangs", [False, True])
def test_a_renderer_that_never_answers_is_replaced_once_and_a_second_is_the_machines(keeper_here, tmp_path, monkeypatch,
                                                                                      next_hangs):
    """It holds its name, so each start beside it is refused. It is removed by that exact name."""
    keeper_here.real_renderers = True
    monkeypatch.setenv("RTB_CACHE", str(tmp_path))
    monkeypatch.setattr(images, "ensure", lambda *names, **how: [])
    monkeypatch.setattr(start, "START_S", 0.3)
    ours = start.name("cpu")
    held, calls = {ours}, []

    def docker(*args, check=True, stderr=False, timeout=None):
        calls.append(args)
        if args[0] == "ps":
            return "a container" if ours in held else ""
        if args[:2] == ("rm", "-f"):
            held.discard(args[2])
        elif args[0] == "run":
            if ours in held:
                raise subprocess.CalledProcessError(125, args, "", f'Conflict. The container name "/{ours}" is '
                                                                   "already in use by container \"0f3c\".")
            held.add(ours)
        return ""

    def status(device: str) -> dict | None:
        return {"device": device} if ("rm", "-f", ours) in calls and ours in held and not next_hangs else None

    monkeypatch.setattr(docker_cli, "docker", docker)
    monkeypatch.setattr(start, "status", status)
    if next_hangs:
        with pytest.raises(NoAnswer, match="hung before it"):
            start.ensure("cpu")
    else:
        assert start.ensure("cpu") == start.socket_path("cpu")
    order = [args[0] for args in calls if args[0] in ("run", "rm")]
    assert order[0] == "run" and order[-2:] == ["rm", "run"] and order.count("rm") == 1, order
