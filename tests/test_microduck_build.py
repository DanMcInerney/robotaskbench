"""The Microduck's onboard programs as its image holds them: a pin moved in docker/microduck.Dockerfile that breaks
one shows here, in one container with no network. What the build checks itself is not checked again."""

from __future__ import annotations

import json
import platform
import subprocess

import pytest

from rtb.install import images

PROGRAMS = ("configd", "updaterd", "sounds", "robotd", "tofd", "mediad")  # the units' ExecStart
RELEASE = "0.18.3"  # daemon-v0.18.3
PLUGIN_PATH = "/usr/local/lib/gstreamer-1.0"  # mediad.service's GST_PLUGIN_PATH
# built with HOME=/root and named for the machine as Linux names it, which Windows calls AMD64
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


@pytest.mark.manual
def test_the_six_programs_answer_and_webrtcsink_comes_from_a_registry_no_device_or_home_makes_stale():
    """With HOME=/, the beta's mediad's, GStreamer finds no registry and scans, so mediad is started with HOME=/root."""
    images.ensure("microduck")
    run = subprocess.run(["docker", "run", "--rm", "--network", "none", "--entrypoint", "python3", images.ref("microduck"),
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

    assert got["links"] == {"current": f"releases/{RELEASE}", "golden": f"releases/{RELEASE}",
                            "policies": "releases/seed-v8"}
    assert got["models"] == ["pet_detect.onnx", "pickup_detector.onnx"]
    assert got["onnxruntime"] == [ORT] and got["onnxruntime_link"] == ORT, got
    lists = got["licences"]
    assert lists.keys() >= {"daemons.txt", "gst-plugins-rs.txt", "ThirdPartyNotices.txt"}, lists
    assert all(lists[name] > 0 for name in ("daemons.txt", "gst-plugins-rs.txt")), lists
