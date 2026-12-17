"""The cameras' devices and the GPU safeguards, without a GPU: which GPU of a machine draws a camera, or its CPU, and
what a renderer's container is given for it (rtb/hosts/gpus.py), on machines made up here as the code reads one; the
health check (rtb/render/health.py); and a camera trial's renderer, started and its GPU judged on the host before
anything of the trial is made, and one of its name that hangs replaced (rtb/render/start.py)."""

import json
import subprocess
from pathlib import Path

import pytest

from rtb.core.ending import Telling
from rtb.hosts import gpus as machine
from rtb.hosts.room import NoRoom, TooSmall
from rtb.render import health
from rtb.render.health import gpu_state as query_gpu

ONE = machine.Gpu(0, "nvidia", "a stand-in GPU", "nvidia", ("/dev/dri/card1", "/dev/dri/renderD128"), 16.0, smi=0)


@pytest.fixture
def one_gpu(tmp_path, monkeypatch):
    monkeypatch.setenv("RTB_CACHE", str(tmp_path))  # this test's own cache, where its renderers' folders are
    monkeypatch.delenv(machine.SETTING, raising=False)
    monkeypatch.delenv(machine.GIVEN, raising=False)
    monkeypatch.setattr(machine, "_FOUND", [ONE])  # and its own machine, of one GPU, whatever this one has


def a_machine(tmp_path, monkeypatch, drm=(), smi=None, dxg=False) -> list[machine.Gpu]:
    """A machine as rtb/hosts/gpus.py reads one, and what it lists of it. `drm`: its devices in /sys/class/drm, each
    (driver, "vvvv:dddd" or None off PCI, PCI address, card number or None, render node's number or None, its other
    sysfs files); `smi`: the rows nvidia-smi prints, or None where it isn't installed; `dxg`: WSL2's /dev/dxg."""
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
    """What `docker run` arguments tell the container (`-e NAME=value`)."""
    return dict(args[i + 1].split("=", 1) for i, a in enumerate(args) if a == "-e" and "=" in args[i + 1])


def world_is_ready(args: tuple) -> None:
    """A recorded Docker's world, ready as soon as it is run, which it says in its folder by its own writer."""
    if args[:3] == ("run", "-d", "--name") and args[3].startswith("rtb-world-"):
        (out,) = [a.removesuffix(":/out") for a in args if a.endswith(":/out")]
        Telling(Path(out)).ready({"ready": "ipc:///run/rtb-world/bridge", "tasks": "/run/rtb-box/tasks"})


def test_an_intel_or_amd_gpu_is_listed_from_sysfs_and_given_to_a_container_by_its_dri_nodes(tmp_path, monkeypatch):
    """A laptop with Intel's integrated GPU and a desktop with an AMD card, neither with nvidia-smi: each GPU is listed
    with its vendor, kernel driver and nodes, `auto` chooses it, and a container is given its /dev/dri nodes and told
    which GPU it is, with no `--gpus`, which is NVIDIA's toolkit's. The boot's framebuffer, a card with no render
    node, draws nothing and is no GPU. Not run on such a machine: this is the arguments' construction alone."""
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
    """A machine with two NVIDIA GPUs: both listed in nvidia-smi's order with their nodes, found by PCI address though
    nvidia-smi and sysfs write it differently and number the two the other way round; a renderer's container is given
    one of them by its index (`--gpus device=<k>`), never both, and told which; and the container, which sees one GPU
    and calls it its first, draws on the one it was told. A camera started on the host draws on the first the setting
    allows, and a trial offers its keeper every one of them (tests/test_keeper.py: the one that draws the least is
    its)."""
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


def test_under_wsl2_a_gpu_is_reached_through_dxg_with_its_libraries(tmp_path, monkeypatch):
    """WSL2 shows /dev/dxg and no /dev/dri: a GPU there is Direct3D 12's whoever made it. NVIDIA's, which nvidia-smi
    lists, is given as since 5 November (`--gpus all`, WSL's libraries read-only, Mesa's d3d12 driver by name on
    NVIDIA's adapter). With no NVIDIA GPU (a laptop's integrated one) it is the one adapter d3d12 takes by default,
    given by the device itself: no `--gpus`, which needs NVIDIA's toolkit, and no adapter's name. A Windows host lists
    its NVIDIA GPU by nvidia-smi alone and gives it the same way when Docker's kernel is WSL2's. Not run under WSL2."""
    libs = ["-v", "/usr/lib/wsl:/usr/lib/wsl:ro", "-e", "GALLIUM_DRIVER=d3d12"]
    nvidia = a_machine(tmp_path / "nvidia", monkeypatch, dxg=True,
                       smi=["0, NVIDIA GeForce RTX 5090 Laptop GPU, 581.29, 24463, 00000000:01:00.0"])
    dxg = str(tmp_path / "nvidia" / "dev" / "dxg")
    assert [(g.vendor, g.driver, g.nodes, g.name, g.smi) for g in nvidia] == [
        ("d3d12", "dxg", (dxg,), "NVIDIA GeForce RTX 5090 Laptop GPU", 0)]
    args = machine.container_args(machine.candidates()[0])
    assert args[:8] == ["--gpus", "all", *libs, "-e", "MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA"], args
    inside = json.loads(said(args)[machine.GIVEN])
    assert (inside["driver"], inside["nodes"], said(args)[machine.SETTING]) == ("dxg", ["/dev/dxg"], "gpu:0")
    integrated = a_machine(tmp_path / "integrated", monkeypatch, dxg=True)
    assert [(g.vendor, g.driver, g.smi) for g in integrated] == [("d3d12", "dxg", None)]
    args = machine.container_args(machine.candidates()[0])
    assert args[:6] == ["--device", "/dev/dxg", *libs] and "--gpus" not in args, args
    assert not any("ADAPTER_NAME" in a for a in args), "d3d12's own choice of adapter"
    windows = a_machine(tmp_path / "windows", monkeypatch,
                        smi=["0, NVIDIA GeForce RTX 5090 Laptop GPU, 581.29, 24463, 00000000:01:00.0"])
    assert [(g.vendor, g.driver, g.nodes) for g in windows] == [("nvidia", "nvidia", ())]
    args = machine.container_args(windows[0], wsl2=True)
    assert args[:8] == ["--gpus", "all", *libs, "-e", "MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA"], args
    assert json.loads(said(args)[machine.GIVEN])["driver"] == "dxg", "the container draws through d3d12"


def test_a_machine_with_no_gpu_draws_on_the_cpu_and_a_gpu_asked_for_that_is_not_there_fails_by_name(tmp_path,
                                                                                                    monkeypatch):
    """A CI runner or a Mac's Docker: no nvidia-smi, a framebuffer, and a virtual machine's GPU, which draws through
    the host's or not at all. `auto` takes the CPU there: a renderer's container is given no GPU, told `cpu`, and told
    the host's count of llvmpipe's threads, so the renderer in the container draws with as many: with
    `RTB_CAMERA_THREADS=2` on the host, 2 there, where until 30 November 2026 a container was not told the setting and
    drew with 4. A GPU asked for is never the CPU: `gpu` fails by name, saying what to set, and so does a GPU's index
    the machine doesn't have. The virtual GPU is used only when it is named."""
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
    with pytest.raises(machine.NoSuchDevice, match="gpu:2 names no GPU of this machine, which shows gpu:0"):
        machine.chosen()
    monkeypatch.setenv(machine.SETTING, "gpu:0")
    assert machine.candidates() == runner
    monkeypatch.setenv(machine.SETTING, "the fast one")
    with pytest.raises(machine.NoSuchDevice, match="one of auto, cpu, gpu, or gpu:<k>"):
        machine.asked()


def test_rtb_doctor_says_what_would_draw_a_camera_and_fails_no_machine_for_having_no_gpu(tmp_path, monkeypatch):
    """`rtb doctor`'s GPU lines: each GPU the machine shows, then what a camera would draw on and why. A machine with
    no GPU passes, its line saying the CPU, its threads and that a camera that falls behind voids its run (until 30
    November 2026 it said that nothing yet voided one, which had not been true since the void was made); one whose setting
    names a GPU it doesn't have fails, by name."""
    from rtb.install import doctor

    a_machine(tmp_path / "runner", monkeypatch)
    (line,) = doctor.gpu()
    assert line.state == "pass" and "draws on the CPU, with Mesa's llvmpipe on 4 threads" in line.text, line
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
    assert failed.state == "fail" and "gpu:3 names no GPU of this machine" in failed.text and failed.fix, failed
    # a card no renderer could ever start on (health.py's floor, in all) fails, by the settings that change it
    a_machine(tmp_path / "small", monkeypatch, drm=[("nvidia", "10de:1f82", "0000:01:00.0", 0, 128, {})],
              smi=["0, NVIDIA GeForce GTX 1650, 580.65.06, 4096, 00000000:01:00.0"])
    monkeypatch.setattr(health, "gpu_state", lambda smi=0: {"temp_c": 40.0, "free_mb": 3700.0, "used_mb": 196.0,
                                                            "util": 0.0})
    small = doctor.gpu()[-1]
    assert small.state == "fail" and "no camera can start on gpu:0: the GPU has 3896 MB in all" in small.text, small
    assert "RTB_GPU_MIN_FREE_MB" in small.fix and "RTB_CAMERA_DEVICE to another GPU or cpu" in small.fix, small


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


def test_a_hot_or_full_gpu_is_refused_a_too_small_one_at_once_and_a_lost_one_raises(monkeypatch):
    monkeypatch.setattr(health, "gpu_state", lambda: {"temp_c": 91.0, "free_mb": 9000.0, "used_mb": 1, "util": 99})
    with pytest.raises(RuntimeError, match="too busy"):
        health.check_gpu(wait_s=0)
    monkeypatch.setattr(health, "gpu_state", lambda: {"temp_c": 60.0, "free_mb": 1000.0, "used_mb": 15000, "util": 99})
    with pytest.raises(RuntimeError, match="MB free"):
        health.check_gpu(wait_s=0)
    # a 4 GB card, the driver keeping 200 MB of it, is under the floor in all: refused at once, by the settings that
    # change it, and no void (`TooSmall`), where until 2 December 2026 it waited a minute and voided each try
    monkeypatch.setattr(health, "gpu_state", lambda: {"temp_c": 40.0, "free_mb": 3700.0, "used_mb": 196, "util": 0})
    with pytest.raises(TooSmall, match="3896 MB in all.*RTB_GPU_MIN_FREE_MB.*RTB_CAMERA_DEVICE=cpu"):
        health.check_gpu(wait_s=60)
    monkeypatch.setattr(health, "gpu_state", lambda: {"temp_c": 60.0, "free_mb": 9000.0, "used_mb": 1, "util": 10})
    assert health.check_gpu(wait_s=0)["temp_c"] == 60.0
    monkeypatch.setattr(health, "gpu_state", lambda: None)  # no NVIDIA GPU tooling: nothing to check
    assert health.check_gpu(wait_s=0) is None
    asked = []  # a renderer's GPU is the one asked about, by nvidia-smi's index of it: the second's, not the first's
    monkeypatch.setattr(health, "gpu_state", lambda *smi: asked.append(smi) or {"temp_c": 91.0, "free_mb": 9000.0})
    with pytest.raises(RuntimeError, match="too busy"):
        health.check_gpu(wait_s=0, smi=1)
    assert health.check_gpu(wait_s=0, smi=None) is None and asked == [(1,)], "the CPU, or a GPU nvidia-smi doesn't list"


def test_a_camera_trials_renderer_is_started_and_its_gpu_judged_on_the_host_before_anything_of_it_is_made(
        one_gpu, keeper_here, monkeypatch, tmp_path):
    """The trial is given the device that draws its camera with the rest of its room. Its tree's renderer of that
    device is started first, where none runs (rtb/render/start.py): its GPU judged on the host with the host's limits,
    once, then a container of its own given that GPU, on a Docker whose kernel is WSL2's with WSL's libraries,
    read-only, and Mesa's d3d12 driver on NVIDIA's adapter. The world is given the renderer's socket and the render
    cache read-only, and no GPU (until 1 December 2026 each world was given the GPU and drew its own camera). The next
    trial finds the renderer running and judges nothing; a trial with no camera starts none; a renderer on the CPU is
    no trial's cost, as one on a GPU is not (the machine's other programs', rtb/keeper/room.py). A GPU too busy for a
    renderer stops the trial before anything of it is made, as the machine's. Docker is a recorder here."""
    from rtb.box.network import WayOut
    from rtb.core.world import REPO
    from rtb.hosts import docker_cli
    from rtb.install import images
    from rtb.render import start
    from rtb.trial import stack as container
    from rtb.trial import trial as seal

    case = REPO / "tests" / "fixtures" / "w01.yaml"
    keeper_here.real_renderers = True  # the renderer's own start, with Docker this test's
    judged, running = [], set()
    monkeypatch.setattr(health, "gpu_state", lambda *smi: judged.append(smi) or None)  # nothing to say against it
    monkeypatch.setattr(seal, "prepare_camera", lambda case_path, seed: None)
    monkeypatch.setattr(container, "_windows", lambda: False)
    monkeypatch.setattr(images, "ensure", lambda *names, **kw: [])  # the world's image is here
    monkeypatch.setattr(start, "status", lambda device: {"device": device} if device in running else None)
    calls = []  # (the docker arguments, how often the GPU had been judged by then)

    def docker(*args, check=True, stderr=False, timeout=None):
        calls.append((args, len(judged)))
        world_is_ready(args)
        if args[:4] == ("run", "-d", "--rm", "--name") and args[4].startswith("rtb-render"):  # answers once run
            options = args[args.index("rtb.render") + 1:]
            running.add(options[options.index("--device") + 1])
            assert options[options.index("--keeper") + 1] == "/cache/keeper/rtb-keeper-test/keeper.sock"
        if args[0] == "info":  # the Docker host's kernel: Docker Desktop's on Windows
            return "6.6.87.2-microsoft-standard-WSL2"
        if args[0] == "exec" and args[-1].endswith(f"{seal.NET_DEVICES}/*/address"):  # the agent's interface by its address
            return f"{seal.NET_DEVICES}/eth0/address"
        return "0" if args[0] == "wait" else "10.0.0.2"

    def started(prefix: str) -> list[tuple]:
        return [c[0] for c in calls if c[0][0] == "run" and any(a.startswith(prefix) for a in c[0][3:5])]

    monkeypatch.setattr(docker_cli, "docker", docker)
    monkeypatch.setattr(seal.Trial, "_equip", lambda self, box: None)  # no Docker here to put `rtb-task` in a box with
    socket = f"{start.CACHE_MOUNT}/{start.FOLDER}/{start.ident()}/gpu0.sock"
    with seal.Trial(case, 0, tmp_path / "one", robot="lekiwi", camera=True, way_out=WayOut(internet=False)) as episode:
        assert keeper_here.asked(episode.tag).device == "gpu:0" and episode.line.device == "gpu:0"
        (renderer,) = started("rtb-render")
        seen = next(c[1] for c in calls if c[0] == renderer)
        assert seen == 1 and renderer[4] == start.name("gpu:0"), "the GPU is judged before its renderer starts, once"
        assert renderer[renderer.index("--gpus") + 1] == "all" and said(renderer)[machine.SETTING] == "gpu:0"
        wsl = {"/usr/lib/wsl:/usr/lib/wsl:ro", "GALLIUM_DRIVER=d3d12", "MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA"}
        assert wsl <= set(renderer), "WSL2's GPU: its libraries, and Mesa's d3d12 driver on NVIDIA's adapter"
        assert renderer[renderer.index("--network") + 1] == "none", "a renderer reaches nothing"
        (world,) = started("rtb-world-")
        assert calls.index(next(c for c in calls if c[0] == renderer)) < calls.index(next(c for c in calls
                                                                                     if c[0] == world))
        assert said(world)["RTB_RENDER"] == socket and machine.SETTING not in said(world), said(world)
        assert "--gpus" not in world and not wsl & set(world), "a world draws nothing: no GPU of its own"
        assert any(a.endswith(f":{start.CACHE_MOUNT}:ro") for a in world), "the render cache is mounted read-only"
        assert "camera=false" not in world, "the case's own camera runs"
        robot = next(c[0] for c in calls if c[0][0] == "run" and c[0][3].startswith("rtb-robot-"))
        assert not any(":/out" in a for a in robot), "the robot's container never has the run's folder"
        assert any(a.startswith("max-size=") for a in robot), "what a login's shell prints can't fill Docker's disk unseen"
    assert keeper_here.trials == {} and (episode.tag, None) in keeper_here.removed, "its room let go, its things removed"
    assert not any(c[0][0] == "wait" for c in calls), "a world with no result yet is removed at once"
    assert not started("rtb-render-") or running, "a trial's end leaves its tree's renderer running, for the next"
    calls.clear()
    judged.clear()
    with seal.Trial(case, 0, tmp_path / "four", robot="lekiwi", camera=True, way_out=WayOut(internet=False)) as episode:
        over = tmp_path / "four" / "world" / "result.json"  # the episode is over: the world now closes its camera
        over.parent.mkdir(parents=True, exist_ok=True)
        over.write_text("{}")
    assert not started("rtb-render") and not judged, "the renderer that runs is used as it is"
    names = [c[0][:2] for c in calls]
    stopped, waited = names.index(("stop", "-t")), names.index(("wait", episode.world))
    assert calls[stopped][0][-1] == episode.world and stopped < waited, "its linger is ended (SIGTERM), then it closes"
    assert episode.world_exit == 0
    calls.clear()
    with seal.Trial(case, 0, tmp_path / "three", robot="lekiwi", camera=False, way_out=WayOut(internet=False)) as episode:  # no camera: no renderer, no GPU
        (world,) = started("rtb-world-")
        assert "camera=false" in world and "RTB_RENDER" not in said(world) and not started("rtb-render") and not judged
        assert keeper_here.asked(episode.tag).device is None
    world_cpus = {}
    for device in ("gpu:0", "cpu"):
        monkeypatch.setenv(machine.SETTING, device)
        calls.clear()
        with seal.Trial(case, 0, tmp_path / device, robot="lekiwi", camera=True, way_out=WayOut(internet=False)) as episode:
            world_cpus[device] = keeper_here.asked(episode.tag).use.world_cpus
    assert world_cpus["cpu"] == world_cpus["gpu:0"], world_cpus
    (renderer,) = started("rtb-render")
    assert renderer[4] == start.name("cpu") and "--gpus" not in renderer and not any("wsl" in a for a in renderer)
    shaders = f"{start.CACHE_MOUNT}/{start.FOLDER}/{start.SHADERS}"
    assert said(renderer) == {"RTB_CAMERA_DEVICE": "cpu", "RTB_CAMERA_THREADS": "4", "RTB_CACHE": start.CACHE_MOUNT,
                              "HOME": "/tmp", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": "/rtb",
                              "__GL_SHADER_DISK_CACHE": "1", "__GL_SHADER_DISK_CACHE_PATH": shaders}, renderer
    assert any(a.endswith(f":{shaders}") for a in renderer), "what a GPU's driver compiles outlives the container"
    monkeypatch.delenv(machine.SETTING)
    # a GPU too busy for a renderer: the machine's, before anything of the trial is made
    calls.clear()
    running.clear()
    monkeypatch.setattr(health, "gpu_state", lambda *smi: {"temp_c": 91.0, "free_mb": 9000.0})
    monkeypatch.setattr(health, "check_gpu", lambda wait_s=60.0, smi=0, real=health.check_gpu: real(0, smi))
    with pytest.raises(NoRoom, match="too busy"):
        seal.Trial(case, 0, tmp_path / "hot", robot="lekiwi", camera=True, way_out=WayOut(internet=False)).__enter__()
    assert not any(c[0][0] == "run" or c[0][1:2] == ("create",) for c in calls), [c[0][:2] for c in calls]
    assert keeper_here.trials == {}


def test_a_renderer_of_its_name_that_never_answers_is_replaced_once_and_another_that_hangs_is_the_machines(
        keeper_here, tmp_path, monkeypatch):
    """A renderer of the tree's name that runs and never answers (hung, under an earlier trial) holds its name, so
    each start beside it is refused as a name in use. After `START_S` it is removed by its exact name and another
    started in its place, which the trial then draws with. Where that one never answers either, the start fails as
    the machine's (`NoAnswer`, so the trial is played again), with no second removal. Docker is a recorder here."""
    from rtb.hosts import docker_cli
    from rtb.hosts.room import NoAnswer
    from rtb.install import images
    from rtb.render import start

    keeper_here.real_renderers = True  # the renderer's own start, with Docker this test's
    monkeypatch.setenv("RTB_CACHE", str(tmp_path))
    monkeypatch.setattr(images, "ensure", lambda *names, **kw: [])  # the world's image is here
    monkeypatch.setattr(start, "START_S", 0.3)
    ours = start.name("cpu")
    held, answering, calls, fixed = set(), set(), [], [True]  # containers of each name; which answer; Docker's calls

    def docker(*args, check=True, stderr=False, timeout=None):
        calls.append(args)
        if args[:2] == ("rm", "-f"):
            held.discard(args[2])
            answering.discard(args[2])
        elif args[0] == "run":
            name = args[args.index("--name") + 1]
            if name in held:
                raise subprocess.CalledProcessError(125, args, "", f'Conflict. The container name "/{name}" is '
                                                                   "already in use by container \"0f3c\".")
            held.add(name)
            if fixed[0]:
                answering.add(name)
        return ""

    monkeypatch.setattr(docker_cli, "docker", docker)
    monkeypatch.setattr(start, "status", lambda device: {"device": device} if start.name(device) in answering else None)
    for again in (False, True):
        held.add(ours)  # the hung one
        calls.clear()
        fixed[0] = not again
        if again:
            with pytest.raises(NoAnswer, match="hung before it"):
                start.ensure("cpu")
        else:
            assert start.ensure("cpu") == start.socket_path("cpu") and ours in answering
        removed = [c for c in calls if c[:2] == ("rm", "-f")]
        assert removed == [("rm", "-f", ours)], removed  # once, by its exact name: no pattern of names
        order = [c[0] for c in calls if c[0] in ("run", "rm")]
        assert order[0] == "run" and order[-2:] == ["rm", "run"], f"refused, then started once: {order}"
        held.clear()
        answering.clear()
