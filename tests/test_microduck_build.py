"""The Microduck's onboard programs as the world image holds them,
built by docker/world.Dockerfile's stage `microduck-daemons` from the maker's tag, checked in one world container
(`--network none`), so a pin bump that breaks any of it shows here:

- each of the six programs the units start answers `--help` from /opt/robot/daemon/current/bin/, their ExecStart's
  directory;
- GStreamer finds webrtcsink with the plugin path mediad's unit sets, from the registry the image built, and finds that
  registry current: no plugin stale, no plugin scanner started, the file left as it was. It stays current with the
  device nodes a GPU or a camera brings into a container (`/dev/dri/renderD128`, `/dev/video0`, `/dev/media0`),
  with `HOME` unset and with `LIBVA_DRIVER_NAME` set. With `HOME=/`, the beta's mediad user's home, GStreamer finds no
  registry and scans: the rule the test shows is that D4 starts mediad with `HOME=/root` (or `GST_REGISTRY`);
- the release is laid out as an update installs it (`current` and `golden` at 0.18.3, with its models, and the
  policy set's `current`), and `dlopen("libonnxruntime.so")` loads ONNX Runtime 1.28.0 from /usr/lib, where the
  recipe's /usr/local/lib link also leads;
- the licence lists are there, one line per crate or package.

What the build checks itself (the policies' hashes, the beta board, no journalctl and no aplay, every element mediad
makes, no plugin recording an external dependency) is not checked again here. Nothing in an episode runs the daemons
yet (PRs D2 to D5). Skipped where Docker is not running. The world image is built from this checkout first, once per
test run (`trial.build`), and its tag is `RTB_SEAL_TAG`'s.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess

import pytest

from rtb.hosts import docker_cli
from rtb.trial import trial as seal

PROGRAMS = ("configd", "updaterd", "sounds", "robotd", "tofd", "mediad")  # the units' ExecStart
RELEASE = "0.18.3"  # daemon-v0.18.3
PLUGIN_PATH = "/usr/local/lib/gstreamer-1.0"  # mediad.service's GST_PLUGIN_PATH
# where the image builds it (HOME=/root), named for the machine as Linux names it (`uname -m`): the image is built for the
# machine it runs on, which Windows calls AMD64
REGISTRY = "/root/.cache/gstreamer-1.0/registry.{}.bin".format(
    {"amd64": "x86_64", "arm64": "aarch64"}.get(platform.machine().lower(), platform.machine().lower()))
ORT = "/usr/lib/libonnxruntime.so.1.28.0"

CHECK = r'''
import ctypes, json, os, re, stat, subprocess, sys
from pathlib import Path

programs, plugin_path, registry = sys.argv[1].split(","), sys.argv[2], Path(sys.argv[3])
daemon, policies = Path("/opt/robot/daemon"), Path("/opt/robot/policies")
out = {"help": {}}
for name in programs:
    r = subprocess.run([str(daemon / "current/bin" / name), "--help"], capture_output=True, text=True)
    usage = [ln for ln in r.stdout.splitlines() if ln.startswith("Usage:")]
    out["help"][name] = [r.returncode, usage[0] if usage else (r.stdout + r.stderr)[-400:]]

# the nodes a GPU (NVIDIA's runtime with graphics, or CDI) or a camera puts in a container
for node, major, minor in (("/dev/dri/renderD128", 226, 128), ("/dev/video0", 81, 0), ("/dev/media0", 239, 0)):
    os.makedirs(os.path.dirname(node), exist_ok=True)
    os.mknod(node, stat.S_IFCHR | 0o660, os.makedev(major, minor))
base = {k: v for k, v in os.environ.items() if k != "HOME"}

def lookup(**env):  # mediad's: its unit's plugin path, in a fresh container, as GStreamer's registry log tells it
    env = {**base, "GST_PLUGIN_PATH": plugin_path, "GST_DEBUG": "GST_REGISTRY:5", "GST_DEBUG_NO_COLOR": "1", **env}
    before = registry.stat()
    r = subprocess.run(["gst-inspect-1.0", "webrtcsink"], capture_output=True, text=True, env=env)
    after = registry.stat()
    log = r.stderr.splitlines()
    return {"code": r.returncode,
            "files": [ln.split(None, 1)[-1] for ln in r.stdout.splitlines() if "Filename" in ln],
            "read": [m.group(1) for ln in log for m in [re.search(r"loaded (\S+) in ", ln)] if m],
            "kept": (before.st_mtime_ns, before.st_size) == (after.st_mtime_ns, after.st_size),
            "stale": [ln.split("cached info for ", 1)[-1].split()[0] for ln in log if " is stale" in ln],
            "scanner": sum("Starting plugin scanner" in ln for ln in log)}

out["lookups"] = {"HOME=/root": lookup(HOME="/root"), "HOME unset": lookup(),
                  "LIBVA_DRIVER_NAME set": lookup(HOME="/root", LIBVA_DRIVER_NAME="iHD")}
out["home_slash"] = lookup(HOME="/")  # last: it writes a registry of its own, under /.cache
out["links"] = {n: os.readlink(daemon / n) for n in ("current", "golden")}
out["links"]["policies"] = os.readlink(policies / "current")
out["models"] = sorted(p.name for p in (daemon / "current/models").iterdir())
ctypes.CDLL("libonnxruntime.so")
out["onnxruntime"] = sorted({ln.split()[-1] for ln in open("/proc/self/maps") if "libonnxruntime.so" in ln})
out["onnxruntime_link"] = os.path.realpath("/usr/local/lib/libonnxruntime.so")
out["licences"] = {p.name: len(p.read_text().splitlines()) for p in Path("/opt/rtb/microduck/licences").rglob("*")
                   if p.is_file()}
print(json.dumps(out))
'''


@pytest.fixture(scope="module")
def world() -> str:
    if not docker_cli.docker_ready():
        pytest.skip("Docker is not running")
    seal.build("world", once=os.environ.get("PYTEST_XDIST_TESTRUNUID"))
    return seal.IMAGES["world"]


def test_the_microducks_six_programs_answer_and_webrtcsink_comes_from_a_registry_no_device_or_home_makes_stale(world):
    run = subprocess.run(["docker", "run", "--rm", "--network", "none", "--entrypoint", "/rtb/.venv/bin/python", world,
                          "-I", "-c", CHECK, ",".join(PROGRAMS), PLUGIN_PATH, REGISTRY], capture_output=True,
                         text=True, timeout=120)
    assert run.returncode == 0, (run.stdout + run.stderr)[-3000:]
    got = json.loads(run.stdout.strip().splitlines()[-1])

    for name, (code, usage) in got["help"].items():
        assert code == 0 and usage.startswith(f"Usage: {name} "), (name, code, usage)
    for shape, look in got["lookups"].items():
        assert look["code"] == 0 and look["files"] == [f"{PLUGIN_PATH}/libgstrswebrtc.so"], (shape, look)
        assert look["read"] == [REGISTRY] and look["kept"] and not look["stale"] and not look["scanner"], \
            f"{shape}: GStreamer found the image's registry stale, so mediad would start the plugin scanner: {look}"
    slash = got["home_slash"]
    assert not slash["read"] and slash["scanner"], \
        f"with HOME=/ GStreamer is expected to find no registry (it reads $HOME/.cache): {slash}"
    # So the rule, for D4: mediad starts with HOME=/root, or GST_REGISTRY naming the image's file.

    assert got["links"] == {"current": f"releases/{RELEASE}", "golden": f"releases/{RELEASE}",
                            "policies": "releases/seed-v8"}
    assert got["models"] == ["pet_detect.onnx", "pickup_detector.onnx"]
    assert got["onnxruntime"] == [ORT] and got["onnxruntime_link"] == ORT, got
    lists = got["licences"]
    assert lists.keys() >= {"daemons.txt", "gst-plugins-rs.txt", "apt.txt", "ThirdPartyNotices.txt"}, lists
    assert all(lists[name] > 0 for name in ("daemons.txt", "gst-plugins-rs.txt", "apt.txt")), lists
