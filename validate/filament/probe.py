"""Exercise real-time ALOHA cameras on one GPU without starting solvers or scoring."""

import argparse
import base64
from contextlib import closing
import json
import multiprocessing as mp
import os
import signal
from pathlib import Path
import tempfile
import time


def load_backend(module):
    import mujoco

    if module:
        if mujoco.__version__ != "4.1.0":
            raise RuntimeError("This experimental module targets MuJoCo 4.1.0.")
        mujoco.__path__.insert(0, str(module))
    import mujoco._render_filament as backend

    if module and Path(backend.__file__).resolve().parent != module:
        raise RuntimeError("The renderer did not load the requested module.")
    from rtb.render import filament

    print(f"Using {backend.__file__}", flush=True)
    service = filament.service()
    if not service._state.vulkan:
        raise RuntimeError("This comparison requires Vulkan")
    return service


def serve(socket, module):
    load_backend(module)
    from rtb.render.__main__ import main

    raise SystemExit(main([str(socket), "--device", "gpu:0", "--idle", "180"]))


def world(seed, options, start, boot, socket):
    os.environ["RTB_RENDER"] = str(socket)
    import numpy as np

    from rtb.core.case import load_case
    from rtb.mujoco.plant import MujocoPlant

    out = options.output / str(seed)
    with closing(MujocoPlant(render=True, direct_dev=True)) as plant:
        with boot:
            plant.reset(load_case("suites/standard/cases/task-06-kitchen-bimanual-cleanup.yaml"), seed)
            eye = plant.eyes["robot"]
            report = eye.report()
            if "Filament" not in report["gl"] or report["device"] != "gpu:0" or report["hz"] != 10:
                raise RuntimeError(f"Unexpected camera backend or rate {report}")
            if eye.camera._remote_pipe is None:
                raise RuntimeError("Expected a shared renderer connection")
            home = plant.observe()["hands"]
            out.with_suffix(".ready").touch()

        while not start.value:
            time.sleep(.005)
        # Offset independent world starts within a camera period. Never retime a running eye.
        begin = start.value + (0 if options.burst else .1 * seed / options.worlds)
        lag = []
        for tick in range(options.seconds * 200):
            due = begin + tick / 200
            delay = due - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            if tick % 200 == 0:
                for arm, delta in (("left", [.08, .04, -.06]), ("right", [-.08, -.04, -.04])):
                    target = np.asarray(home[arm]) + np.array(delta) * ((tick // 200 + 1) % 2)
                    x, y, z = map(float, target)
                    result = plant.command(dict(verb="move_hand_to", arm=arm, x=x, y=y, z=z))
                    if not result["ok"]:
                        raise RuntimeError(result)
            plant.step(.005)
            lag.append(1000 * (time.monotonic() - due))

        plant.settle()
        report = eye.report()
        report.update(sim=float(plant.data.time), eye_failed=eye.failed(True),
                      plant_failed=plant.failed(realtime=True), maxlag=max(lag),
                      lag95=float(np.percentile(lag, 95)))
        frame = eye.ready(float("inf"))
        if frame:
            report["last_t"] = frame["t"]
            out.with_suffix(".jpg").write_bytes(base64.b64decode(frame["data"]))
            out.with_suffix(".png").write_bytes(base64.b64decode(frame["depth"]["data"]))
        out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")


def renderer_status(socket, expected):
    from rtb.render import wire

    with closing(wire.connect(socket)) as pipe:
        pipe.send({"op": "status"})
        reply, _ = pipe.receive(5.)
    status = reply["status"]
    if status["device"] != "gpu:0" or sum(s["parts"] for s in status["place_scenes"]) != expected:
        raise RuntimeError(f"Expected {expected} camera clients on gpu:0, got {status}")
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new result directory")
    parser.add_argument("--module", type=Path, help="directory containing the experimental _render_filament.so")
    parser.add_argument("--worlds", type=int, required=True)
    parser.add_argument("--renderers", type=int, default=1,
                        help="independent renderer processes sharing gpu:0, assigned round robin")
    parser.add_argument("--seconds", type=int, default=12)
    parser.add_argument("--burst", action="store_true", help="start all worlds simultaneously")
    args = parser.parse_args()
    if args.worlds < 1 or args.seconds < 1:
        parser.error("worlds and seconds must be positive")
    if not 1 <= args.renderers <= args.worlds:
        parser.error("renderer count must be between one and the number of worlds")
    if args.module:
        args.module = args.module.resolve(strict=True)
    args.output.mkdir(parents=True)
    ctx = mp.get_context("spawn")
    boot = ctx.Semaphore(3)
    start = ctx.Value("d", 0)
    with tempfile.TemporaryDirectory() as tmp:
        sockets = [Path(tmp) / f"r{i}.sock" for i in range(args.renderers)]
        servers, children = [], []
        try:
            until = time.monotonic() + 150
            for socket in sockets:
                server = ctx.Process(target=serve, args=(socket, args.module))
                server.start()
                servers.append(server)
            while not all(socket.exists() for socket in sockets):
                if not all(s.is_alive() for s in servers) or time.monotonic() > until:
                    raise RuntimeError("Renderer startup failed")
                time.sleep(.05)
            for i in range(args.worlds):
                socket = sockets[i % args.renderers]
                child = ctx.Process(target=world, args=(i, args, start, boot, socket))
                child.start()
                children.append(child)
            while len(list(args.output.glob("*.ready"))) < args.worlds:
                if (not all(c.is_alive() for c in [*servers, *children])
                        or time.monotonic() > until):
                    raise RuntimeError("World startup failed")
                time.sleep(.1)
            states = [renderer_status(socket, len(range(i, args.worlds, args.renderers)))
                      for i, socket in enumerate(sockets)]
            (args.output / "renderers.jsonl").write_text("".join(json.dumps(s) + "\n" for s in states))
            start.value = time.monotonic() + .2
            print("Start (monotonic)", start.value, "worlds", args.worlds, "renderers", args.renderers, flush=True)
            for child in children:
                child.join(max(0, start.value + args.seconds + 12 - time.monotonic()))
                if child.exitcode != 0:
                    raise RuntimeError(f"World stopped or timed out with exit code {child.exitcode}")
        finally:
            for child in [*children, *servers]:
                if child.is_alive():
                    child.terminate()
                child.join(5)
                if child.is_alive():
                    child.kill()
                    child.join()
            for i, socket in enumerate(sockets):
                log = socket.with_suffix(".log")
                if log.exists():
                    name = "renderer.log" if args.renderers == 1 else f"renderer-{i}.log"
                    (args.output / name).write_bytes(log.read_bytes())

    for server in servers:
        if server.exitcode != 128 + signal.SIGTERM:
            raise RuntimeError(f"Unexpected renderer exit code {server.exitcode}")
    failed = False
    for seed in range(args.worlds):
        r = json.loads((args.output / f"{seed}.json").read_text())
        # A camera can recover its rate while still having refused some requests.
        counts = {second: drawn for second, _, drawn, *_ in r["seconds"]}
        short = sum(counts.get(second, 0) < r["hz"] for second in range(args.seconds))
        print(seed, "frames", r["frames"], "short seconds", short, "refused requests", r["skipped_requests"],
              "camera p95 (ms)", r.get("latency_ms_p95"), "max step finish lag (ms)", round(r["maxlag"], 2))
        failed |= (r["plant_failed"] or r["eye_failed"] or short > 0
                   or r.get("last_t", -1) < args.seconds - .005 or abs(r["sim"] - args.seconds) > .005)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
