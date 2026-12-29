"""The TurtleBot3 Burger whole, for tests/test_turtlebot3.py: the kit in a 4 x 3 m room in a stack of its own, booted,
then driven by `DRIVER`, RTB's own ROS 2 node on the robot's computer in the relay's place. It publishes a TwistStamped
every 50 ms from the episode's 0 (the `go` file the world writes in the reference link's folder) and prints the odometry
and the pack that ROBOTIS's node publishes, by CLOCK_MONOTONIC, which both containers share.

    turtlebot3_bench.run(out, seconds=5.0, faults=[("drop2", 2.0)])    # on the host: both containers, made and gone

It needs the images (`seal.build("world", "turtlebot3")`), and the world image holds the model only if
`turtlebot3.model_dir()` ran before its build. It writes, in OUT: `bench.json`, how the run ended, with the kit's report
and the episode's 0 on both clocks; `robot/`, the kit's own record as a trial's keeps it; and what the two containers
printed. """

from __future__ import annotations

import json
import sys
import traceback
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np

from rtb.core.cachefile import owned_by_out
from rtb.core.root import REPO
from rtb.hosts.realtime import REFERENCE, ROOT, BootFailed, Realtime, Unit
from rtb.record import robot as robot_record
from rtb.record import world as world_record
from rtb.robots.turtlebot3 import kit as tb
from rtb.robots.turtlebot3.realtime import HOME, USER, realtime
from rtb.trial.lane import TESTS
from rtb.trial.stack import Stack

GO = f"{ROOT}/{REFERENCE}/go"  # the episode's 0 on CLOCK_MONOTONIC, once the world has it
ROOM = (-1.5, 2.5, -1.5, 1.5)  # x_min, x_max, y_min, y_max of the room's inner walls, the Burger at the origin
DRIVE_FROM_S, DRIVE_M_S = 0.5, 0.1
BOOT_AND_STOP_S = 420.0  # the world's start, the boot and the stop, on the host's clock, on a loaded machine

DRIVER = f"""
import time
import rclpy
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import BatteryState


def say(text):
    print(f"{{time.monotonic_ns()}} {{text}}", flush=True)


rclpy.init()
node = rclpy.create_node("rtb_bench_driver")
pub = node.create_publisher(TwistStamped, "cmd_vel", 10)
node.create_subscription(Odometry, "odom", lambda m: say(
    f"odom {{m.pose.pose.position.x:.5f}} {{m.pose.pose.position.y:.5f}}"), 10)
node.create_subscription(BatteryState, "battery_state", lambda m: say(f"battery {{m.voltage:.3f}}"), 10)


def tick():
    try:
        t = (time.monotonic_ns() - int(open({GO!r}).read())) / 1e9
    except (OSError, ValueError):
        return  # no episode yet
    message = TwistStamped()
    message.header.stamp = node.get_clock().now().to_msg()
    message.twist.linear.x = {DRIVE_M_S} if t >= {DRIVE_FROM_S} else 0.0
    pub.publish(message)


node.create_timer(0.05, tick)
rclpy.spin(node)
"""


def room_xml() -> str:
    x0, x1, y0, y1 = ROOM
    walls = [((x1 + 0.05, 0), (0.05, 2, 0.3)), ((x0 - 0.05, 0), (0.05, 2, 0.3)),
             ((0.5, y1 + 0.05), (2.2, 0.05, 0.3)), ((0.5, y0 - 0.05), (2.2, 0.05, 0.3))]
    geoms = "".join(f'<geom type="box" pos="{x} {y} 0.3" size="{a} {b} {c}"/>' for (x, y), (a, b, c) in walls)
    return (f'<mujoco model="tb3 bench room"><worldbody><geom name="floor" type="plane" size="5 5 0.1"/>{geoms}'
            "</worldbody></mujoco>")


def bound(**options) -> tuple[tb.Kit, mujoco.MjModel, mujoco.MjData]:
    """The Burger in the room, bound with none of the robot's programs."""
    scene = mujoco.MjSpec.from_string(room_xml())
    kit = tb.Kit(options)
    kit.build(scene, "tb3/", (0.0, 0.0, 0.0), 0.0)
    model = scene.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    kit.bind(model, data, "tb3/", np.random.default_rng(0))
    return kit, model, data


def world(out: Path) -> None:
    """In the world's container: the bench's run, from `out`'s config.json, to `out`'s bench.json."""
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    faults = [(kind, float(at)) for kind, at in config["faults"]]
    kit, model, data = bound(relay=True)
    kit.REALTIME = Realtime.from_json(config["robot"])
    kit.records = True
    result: dict = {"status": "ok"}
    fired: list[str] = []
    t = 0.0
    try:
        kit.start(None, 0)
        for step in range(round(config["seconds"] * 1e9) // tb.STEP_NS):
            t = step * tb.STEP_NS / 1e9
            while faults and faults[0][1] <= t and kit.in_episode:  # the episode's clock, from its first step
                kind, at = faults.pop(0)
                kit.fault(kind, kit.moment_at(t).t_ns)
                fired.append(f"{kind}@{at:g}")
            kit.control(t)
            if step == 0:  # the episode's 0, for the driver and the records
                result["episode_host_ns"] = kit.anchor_ns
                result["episode_mono_ns"] = kit.host.t0 + kit.anchor_ns
                Path(GO).write_text(str(result["episode_mono_ns"]), encoding="ascii")
            mujoco.mj_step(model, data)
            if "turtlebot3_node" in kit.host.exits:  # the robot's own crash: the run ends
                result.update(status="node_exited", code=kit.host.exits["turtlebot3_node"])
                break
    except BootFailed as e:
        result.update(status="boot_failed", error=str(e)[:3000])
    except Exception:  # noqa: BLE001 (RTB's own failure, recorded as that)
        result.update(status="rtb_error", error=traceback.format_exc()[-3000:])
    finally:
        result.update(ended_s=round(t, 3), faults=fired, report=kit.report())
        robot_record(out).mkdir(parents=True, exist_ok=True)
        kit.save(robot_record(out))
        kit.close()
    (out / "bench.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    owned_by_out(out)


def run(out: Path, *, seconds: float, faults: list[tuple[str, float]]) -> dict:
    """One bench run, both containers made and gone: the world's bench.json. `faults` are the kit's
    (`turtlebot3.FAULTS`), each with the episode's second it is made at, in order."""
    out.mkdir(parents=True, exist_ok=True)
    robot = replace(realtime(), reference_units=(Unit("driver", ("python3", "-c", DRIVER), USER, cwd=HOME),))
    (out / "config.json").write_text(json.dumps({"seconds": seconds, "faults": faults, "robot": robot.to_json()}),
                                     encoding="utf-8")
    with Stack({"robot": robot}, out, [f"{TESTS}/turtlebot3_bench.py"],
               world_args=["-v", f"{REPO / 'tests'}:{TESTS}:ro"]) as stack:
        stack.wait_world(seconds + BOOT_AND_STOP_S)
    path = out / "bench.json"
    if not path.exists():
        raise RuntimeError(f"the world wrote no bench.json: {world_record(out) / 'world.log'} says why")
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    world(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/out"))
