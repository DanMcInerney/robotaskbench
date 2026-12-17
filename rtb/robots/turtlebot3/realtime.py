"""The TurtleBot3 Burger on the real-time host: what its kit declares (`realtime()`, the wire's
`REALTIME`), RTB's relay, and a bench of the whole robot. The kit is rtb/robots/turtlebot3/kit.py's `Kit`.

**The robot's computer** is a container of its own (docker/turtlebot3.Dockerfile): ROBOTIS's three programs, unmodified, as
robot.launch.py starts them for TURTLEBOT3_MODEL=burger and LDS_MODEL=LDS-03, in its order (`ROBOTIS_UNITS`):
robot_state_publisher, coin_d4_driver and turtlebot3_node, and after them the camera's node, RTB's own in the place of
camera.launch.py's camera_ros (rtb/robots/turtlebot3/camera.py), with the parameters launch_ros would write to /tmp
written once into the image. They run as `ubuntu` on the host name `ubuntu`, a Burger's after ROBOTIS's SBC setup. Their environment is ROBOTIS's quick start's: Jazzy and the workspace sourced, ROS_DOMAIN_ID
30, TURTLEBOT3_MODEL and LDS_MODEL, and Fast DDS as Jazzy has it but for one line, the world's whole-datagram rule
(docker/turtlebot3/fastdds.xml): no message over 1,400 bytes, so a scan crosses the episode's network in RTPS fragments,
never IP ones, whose pool in the Docker host's kernel every episode shares (docker/ros2/fastdds-world.xml). Their two
ports are real ptys (`Serial`, group `dialout`): /dev/ttyACM0, the OpenCR's USB, and /dev/tb3_lidar, the LDS-03's USB
serial bridge. The world holds their masters and answers as the board and the head do (the kit's text).

**The relay** (`reference_units`: where RTB drives the robot itself, `relay: true`, which `kits.wire.relayed` sets): the
drive's (rtb/kits/drive.py), from the manifest's `drive`, which publishes each velocity the kit takes from the reference
link's socket (`REFERENCE_SOCKET`) as one geometry_msgs/TwistStamped on /cmd_vel, once turtlebot3_node's reader has
matched its writer.

**The gate's limits** (`LIMITS`): turtlebot3_node's DynamixelSDK waits 34-36 ms for the board's answer to each of its packets
(its packet timeout: the packet's bytes at 1 Mbps, twice the 16 ms latency timer, and 2 ms), and reads an answer later than that as
the next packet's: from then on its reads are out of step until a READ's status lands in a WRITE's buffer and smashes its stack
(tests/test_turtlebot3.py's faults show it). The board's answer is the world's, so one answer that takes longer than
`wait_ms` is a void run (`late_run` 1): the robot's own OpenCR never answers that late. The board is the devices process's, on the
wall's time (the kit's text), so its answers wait for nothing the physics does, however late a step is; what the physics'
lateness costs is the age of what the board reads, which `lag_ms` bounds: the host's standard 75 ms, as every robot's (at the Burger's 0.22 m/s, under 2 cm of travel), past which the run is void as the machine's.

**The devices process at a real-time priority** (`DEVICES_PRIORITY`, the declaration's `devices_priority`): the devices
process and its firmware child (the OpenCR's program under QEMU) hand each other about four wake-ups a millisecond, the
firmware's ticks. On a kernel that preempts lazily, as this machine's (PREEMPT_LAZY, HZ 1000), a fair task woken onto a CPU
another fair task is running waits, by our reading (inferred from the waits' 1 ms steps and the wakes' landing just after a
tick, not traced), for that CPU's next tick, so in a busy spell of the machine (a neighbour's process starts,
its test workers) each wake waits about 1 ms: a firmware turn becomes 2 ms, the devices loop's pass of 15 turns 30 ms, and
an answer misses `wait_ms`. At SCHED_FIFO a wake runs at once. Their world's container is given that rtprio limit, and no other robot's,
and no capability beyond Docker's default set (container.py).

**The bench** (`run`, which tests/test_turtlebot3.py drives): the kit in a 4 x 3 m room in a stack of its own (rtb/hosts/realtime/
container.py), booted, then driven by a plan for some seconds by a driver of the bench's (`DRIVER`), RTB's own ROS 2 node on the
robot's computer in the relay's place, started with ROBOTIS's programs so it has found them by the episode's 0. It publishes the
plan's TwistStamped every 50 ms from the episode's 0 (the `go` file the world writes in the reference link's folder) and prints
what it sends and every message it reads, by CLOCK_MONOTONIC, which both containers share. The plan's faults are the kit's
(`turtlebot3.FAULTS`), made by the world, and `killnode`, SIGKILL of turtlebot3_node by the driver, which is its user.

    from . import realtime as turtlebot3_realtime
    turtlebot3_realtime.run(out, plan="gate", seconds=12.0)    # on the host: both containers, made and gone

It needs the images (`seal.build("world", "turtlebot3")`), and the world image holds the model only if `turtlebot3.model_dir()`
ran before its build. It writes, in OUT: `config.json`; `bench.json`, the world's (how the run ended, the kit's report, the episode's
0 on CLOCK_MONOTONIC and on the host's clock, which the kit's records keep); `truth.log` (the base's x, y and yaw every
10 ms of the episode); `robot/`, the kit's own record as a trial's keeps it (rtb/record): `realtime.json`, the host's
report, each unit's log, the driver's among them, and `turtlebot3/`, the kit's records (`fw.log.gz`, `bus.log`,
`usb.log`, `lidar.log`); and `world.log` and `launcher.log`, what the two containers printed.
"""

from __future__ import annotations

import json
import math
import signal
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path

from rtb.hosts.realtime import REFERENCE, ROOT, BootFailed, Limits, Realtime, Serial, Unit
from rtb.kits import drive
from rtb.robots import robot

from . import camera as turtlebot3_camera

ROS = "/opt/ros/jazzy"
PREFIX = "/opt/rtb/turtlebot3"  # turtlebot3 2.3.7 and coin_d4_driver 1.0.1, in the robot's image
PARAMS = "/etc/rtb/turtlebot3"  # the parameter files robot.launch.py would write (docker/turtlebot3/params.py)
OPENCR_PORT = "/dev/ttyACM0"  # robot.launch.py's usb_port
LIDAR_PORT = "/dev/tb3_lidar"  # coin_d4_driver's single_lidar_node.yaml
DOMAIN_ID = 30  # ROBOTIS's quick-start setting
USER = HOSTNAME = "ubuntu"  # Ubuntu Server's for the Raspberry Pi, which ROBOTIS's SBC setup flashes and doesn't rename
HOME = f"/home/{USER}"
CPUS = 4  # a Raspberry Pi 4's
# The world's, beside its own, for the firmware's child (QEMU): 0.16 of a core at SCHED_FIFO with no spin, under bursts; 0.26 when it spun 0.2 ms after each tick in the fair class
FIRMWARE_CPUS = 0.2
# The devices process's share of a CPU, besides the firmware's child (FIRMWARE_CPUS): it used
# 0.24 of one in a quiet 10 s cruise bench (4.05 CPU s in 16.6 s up, its start's imports and the firmware's lead included, 12
# November; `realtime.json`'s `devices`) and 0.26 in a 60 s one (17.3 CPU s in 66.5 s up; one run read 0.30, with the machine
# busier), rounded up to the next tenth. Those are the fair class's; at SCHED_FIFO the review read 0.057 to 0.061 of a core
# from the 23 November runs' records (not re-measured): it errs on the safe side of what a trial is counted at
DEVICES_CPUS = 0.3
DEVICES_PRIORITY = 10  # SCHED_FIFO's, low among real-time tasks (the kernel's own run at 50 and over): the module's text
MEMORY = "4g"  # assumed: ROBOTIS's listings name a Raspberry Pi 4 and not its memory; the programs peak near 400 MB
NAMESPACE = ("-r", "__ns:=/")  # robot.launch.py's PushRosNamespace of `namespace:=` (empty), as launch_ros passes it
ROBOTIS_UNITS = (
    Unit("robot_state_publisher", (f"{ROS}/lib/robot_state_publisher/robot_state_publisher", "--ros-args", *NAMESPACE,
                                   "--params-file", f"{PARAMS}/robot_state_publisher.params.yaml"), USER, cwd=HOME),
    Unit("coin_d4_driver", (f"{PREFIX}/lib/coin_d4_driver/single_coin_d4_node", "--ros-args", *NAMESPACE,
                            "--params-file", f"{PREFIX}/share/coin_d4_driver/params/single_lidar_node.yaml"), USER, cwd=HOME),
    Unit("turtlebot3_node", (f"{PREFIX}/lib/turtlebot3_node/turtlebot3_ros", "-i", OPENCR_PORT, "--ros-args", *NAMESPACE,
                             "--params-file", f"{PREFIX}/share/turtlebot3_bringup/param/burger.yaml",
                             "--params-file", f"{PARAMS}/turtlebot3_node.params.yaml"), USER, cwd=HOME),
)
# and the camera's node, RTB's own in camera_ros's place (rtb/robots/turtlebot3/camera.py), after them
UNITS = (*ROBOTIS_UNITS, turtlebot3_camera.unit(USER, HOME))
# Each of ROBOTIS's programs is on the solver's DDS domain, which reaches it with no login (its topics, its services), so
# its crash on a healthy host is the solver's: scored, not void. The
# camera's node is RTB's, so its death is the machine's, as the Microduck's feed's
SOLVER_REACHES = tuple(u.name for u in ROBOTIS_UNITS)
# Four Burger stacks at once voided three of four long runs (d1-cover, 6 November): the world 100-178 ms late mid-sweep
# while its own step took at most 8 ms and its cgroup waited at most 6 ms for a CPU, the board's 1 kHz handoffs slowed
# (250-430 ms of a bad second against about 120), on a host the gate didn't find starved and in a world with no CPU
# quota to throttle it, nor throttled (0 throttled periods in every container). At three, 2 of 6 runs of h1-cover (300 s)
# voided the same way, so about 4% of its pairs would void all of a test's three tries. So until 1 December 2026 a
# machine ran two of its stacks at once unless it had measured more; the
# machine's keeper holds them by what they use now, with each world on shared fast cores (rtb/keeper/)
ENV = {"HOME": HOME, "USER": USER, "LOGNAME": USER, "LANG": "C.UTF-8",
       "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
       "ROS_DOMAIN_ID": str(DOMAIN_ID), "TURTLEBOT3_MODEL": "burger", "LDS_MODEL": "LDS-03",
       "FASTRTPS_DEFAULT_PROFILES_FILE": f"{PARAMS}/fastdds.xml"}  # the whole-datagram rule (the module's text)
SETUP = f". {ROS}/setup.sh && . {PREFIX}/setup.sh"
# the lidar's bytes are its packets, which exist once the physics has stepped (rtb/kits/lds03.py): no answer to a write
NODES = (Serial(OPENCR_PORT, "dialout"), Serial(LIDAR_PORT, "dialout", answers=False))
# The gate's (the module's text): the physics at most the host's standard 75 ms behind the wall, so the board reads physics at
# most about 76 ms old. `wait_ms` is from DynamixelSDK 4.0.3's packet timeout where it is shortest: the status of the
# node's 36-byte velocity WRITE, 11 bytes (0.01 x 11 + 2 x 16 + 2 = 34.11 ms), less 2 ms for what the world's clock doesn't
# see (the request's read, a physics step), rounded down. It is the whole time an answer may take from its request's
# arrival, the board's own work in it (4.5-6.1 ms for that WRITE's status in a healthy run's usb.log, every other about
# 1.4): an answer that takes longer voids the run before the node can time out on it (the final review's F10;
# tests/test_turtlebot3.py holds one either side). `loop_hz` is turtlebot3_node's
# writes to the board, which it makes whatever it's asked: 29-32 in the worst second of every counted run of h1-go and
# h1-cover (6 November, 3 stacks at once), and 21 is three quarters of the least, as the Microduck's 75 of its 100. They
# fall a second or so before the node's death as it reads late replies out of step (its faults), so a slow loop then is
# the death's (`loop_unit`, gate.py)
LIMITS = Limits(lag_ms=75.0, loop=OPENCR_PORT, loop_hz=21, wait_ms=32.1, late_run=1, loop_unit="turtlebot3_node")
# A reference's time against its baseline's: 2.5 times the widest range of counted reruns, rounded up to 0.1 s. The
# widest is the longest case's: h1-cover seed 102, 304.45-305.1 s over 2 runs (0.65 s) and 304.65-305.15 over 4. h1-go
# seed 0 came 43.05-43.2 over 11. So 2.5 x 0.65 = 1.625, and the band is 1.7 s. It's a test tolerance, not a
# validity limit.
TIME_BAND_S: float | None = 1.7

REFERENCE_SOCKET = f"{ROOT}/{REFERENCE}/pilot.sock"
GO = f"{ROOT}/{REFERENCE}/go"  # the bench's: the episode's 0 on CLOCK_MONOTONIC, once the world has it

def realtime() -> Realtime:
    """What the kit declares (the contract's `REALTIME`)."""
    # it ends by itself, 0, once the kit closes its link at the run's end: the gate's `died` is for a program that shouldn't
    relay = drive.unit(robot("turtlebot3").drive, REFERENCE_SOCKET, USER, HOME)
    return Realtime("turtlebot3", cpus=CPUS, memory=MEMORY, nodes=NODES, units=UNITS, env=ENV, setup=SETUP,
                    reference_units=(relay,), limits=LIMITS, time_band_s=TIME_BAND_S, docker_args=("--hostname", HOSTNAME),
                    world_cpus=FIRMWARE_CPUS + DEVICES_CPUS, scored_deaths=SOLVER_REACHES,
                    devices_priority=DEVICES_PRIORITY)


# ---------------------------------------------------------------- the bench

ROOM = (-1.5, 2.5, -1.5, 1.5)  # x_min, x_max, y_min, y_max of the room's inner walls, the Burger at the origin
PLANS = {  # (from s, linear m/s, angular rad/s), episode seconds
    "still": [(0.0, 0.0, 0.0)],
    "gate": [(0.0, 0.0, 0.0), (0.5, 0.1, 0.0), (3.5, 0.0, 0.0), (4.5, 0.0, 1.0), (6.0, 0.0, 0.0), (7.0, 0.1, 0.0),
             (8.0, 0.5, 0.0), (9.0, 0.0, 5.0), (10.0, 0.2, 1.0), (11.0, 0.0, 0.0)],
    "cruise": [(0.0, 0.0, 0.0), (0.5, 0.1, 0.0)],
    # 2 m along the room, a quarter turn left, 1.1 m across it: the odometry's drift against the truth, on a path that
    # doesn't come back on itself (out and back, a wheel's scale error cancels)
    "corner": [(0.0, 0.0, 0.0), (0.5, 0.15, 0.0), (13.83, 0.0, 0.0), (14.3, 0.0, 0.5), (17.44, 0.0, 0.0),
               (17.9, 0.15, 0.0), (25.23, 0.0, 0.0)],
}
READY_WAIT_S = 300.0  # the world's start and the boot, on the host's clock, under a builder's load
STOP_WAIT_S = 120.0
TRUTH_NS = 10_000_000  # the truth's period: 10 ms, five of the physics' steps

DRIVER = r"""
import json, math, os, signal, sys, time
plan, faults, go = json.loads(sys.argv[1]), json.loads(sys.argv[2]), sys.argv[3]
import rclpy
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import BatteryState, Imu, JointState, LaserScan
from turtlebot3_msgs.msg import SensorState


def say(text):
    print(f"{time.monotonic_ns()} {text}", flush=True)


def yaw(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


rclpy.init()
node = rclpy.create_node("rtb_bench_driver")
pub = node.create_publisher(TwistStamped, "cmd_vel", 10)
node.create_subscription(Odometry, "odom", lambda m: say(
    f"odom {m.pose.pose.position.x:.5f} {m.pose.pose.position.y:.5f} {yaw(m.pose.pose.orientation):.5f} "
    f"{m.twist.twist.linear.x:.5f} {m.twist.twist.angular.z:.5f}"), 10)
node.create_subscription(JointState, "joint_states", lambda m: say(
    "joints " + " ".join(f"{n}:{p:.5f}:{v:.5f}" for n, p, v in zip(m.name, m.position, m.velocity))), 10)
node.create_subscription(Imu, "imu", lambda m: say(
    f"imu {yaw(m.orientation):.5f} {m.angular_velocity.x:.5f} {m.angular_velocity.y:.5f} {m.angular_velocity.z:.5f} "
    f"{m.linear_acceleration.x:.4f} {m.linear_acceleration.y:.4f} {m.linear_acceleration.z:.4f}"), 10)
node.create_subscription(BatteryState, "battery_state", lambda m: say(f"battery {m.voltage:.3f} {m.percentage:.3f}"), 10)
node.create_subscription(SensorState, "sensor_state", lambda m: say(f"sensors {m.bumper} {m.button} {m.battery:.3f}"), 10)
node.create_subscription(LaserScan, "scan", lambda m: say(
    f"scan {len(m.ranges)} {sum(math.isfinite(r) for r in m.ranges)}"), qos_profile_sensor_data)
episode = []


def kill(name):
    for pid in os.listdir("/proc"):
        try:
            argv0 = open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0")[0]
        except OSError:
            continue
        if argv0.endswith(name.encode()):
            os.kill(int(pid), signal.SIGKILL)
            say(f"killed {name} {pid}")


def tick():
    if not episode:
        try:
            episode.append(int(open(go).read()))
        except (OSError, ValueError):
            return
    t = (time.monotonic_ns() - episode[0]) / 1e9
    if t < 0:
        return
    while faults and faults[0][1] <= t:
        kind, _ = faults.pop(0)
        if kind == "killnode":
            kill("turtlebot3_ros")
    v, w = next((v, w) for at, v, w in reversed(plan) if at <= t)
    message = TwistStamped()
    message.header.stamp = node.get_clock().now().to_msg()
    message.twist.linear.x, message.twist.angular.z = float(v), float(w)
    pub.publish(message)
    say(f"sent {v:g} {w:g}")


node.create_timer(0.05, tick)
rclpy.spin(node)
"""
DRIVER_FAULTS = ("killnode",)  # the driver's to make; the rest are the kit's (`turtlebot3.FAULTS`)


def room_xml() -> str:
    x0, x1, y0, y1 = ROOM
    walls = [((x1 + 0.05, 0), (0.05, 2, 0.3)), ((x0 - 0.05, 0), (0.05, 2, 0.3)),
             ((0.5, y1 + 0.05), (2.2, 0.05, 0.3)), ((0.5, y0 - 0.05), (2.2, 0.05, 0.3))]
    geoms = "".join(f'<geom type="box" pos="{x} {y} 0.3" size="{a} {b} {c}"/>' for (x, y), (a, b, c) in walls)
    return (f'<mujoco model="tb3 bench room"><worldbody><geom name="floor" type="plane" size="5 5 0.1"/>{geoms}'
            "</worldbody></mujoco>")


def bench_robot(plan: str, faults: list[tuple[str, float]]) -> Realtime:
    """The kit's declaration with the bench's driver as its only reference unit, in the relay's place."""
    driver_faults = sorted([k, s] for k, s in faults if k in DRIVER_FAULTS)
    driver = Unit("driver", ("python3", "-c", DRIVER, json.dumps(PLANS[plan]), json.dumps(driver_faults), GO), USER,
                  cwd=HOME)
    return replace(realtime(), reference_units=(driver,))


def world(out: Path) -> None:
    """In the world's container: the bench's run, from `out`'s config.json, to `out`'s bench.json."""
    import mujoco
    import numpy as np

    from rtb.core.cachefile import owned_by_out
    from rtb.hosts.realtime.kit import Stall
    from rtb.record import robot as robot_record

    from . import kit as tb

    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    seconds, seed = float(config["seconds"]), int(config["seed"])
    hold = config.get("hold")  # [at s, held s]: the world's thread held once, mid-run (the kit's `stall` fault)
    kit_faults = sorted(((k, float(s)) for k, s in config["faults"] if k not in DRIVER_FAULTS), key=lambda f: f[1])
    scene = mujoco.MjSpec.from_string(room_xml())
    kit = tb.Kit({"pack_v": float(config["pack_v"]), "relay": True})
    kit.REALTIME = Realtime.from_json(config["robot"])
    kit.records = True
    kit.build(scene, "tb3/", (0.0, 0.0, 0.0), 0.0)
    model = scene.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    kit.bind(model, data, "tb3/", np.random.default_rng(seed))
    free = model.joint("tb3/base_joint").qposadr[0]
    stop: list[bool] = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(True))
    result: dict = {"config": {k: v for k, v in config.items() if k != "robot"}, "status": "ok"}
    truth: list[str] = []
    fired: list[str] = []
    step = 0
    wall0 = time.monotonic()
    if hold:
        kit.stall = Stall(hold[1] * 1000.0, (float(hold[0]),))
    try:
        kit.start(None, seed)
        result["boot_wall_s"] = round(time.monotonic() - wall0, 3)
        held = time.perf_counter() + float(config.get("gap_s", 0.0))
        while time.perf_counter() < held:  # the world's thread held, as an episode's making and an agent's reset hold it
            pass
        steps = round(seconds * 1e9) // tb.STEP_NS
        for step in range(steps):
            t = step * tb.STEP_NS / 1e9
            while kit_faults and kit_faults[0][1] <= t and kit.in_episode:  # the episode's clock, from its first step
                kind, at = kit_faults.pop(0)
                kit.fault(kind, kit.moment_at(t).t_ns)
                fired.append(f"{kind}@{at:g}")
            kit.control(t)
            if step == 0:  # the episode's 0, for the driver and the records
                result["episode_host_ns"] = kit.phase.anchor_ns
                result["episode_mono_ns"] = kit.host.t0 + kit.phase.anchor_ns
                Path(GO).write_text(str(result["episode_mono_ns"]), encoding="ascii")
                print(json.dumps({"ready": {"episode_mono_ns": result["episode_mono_ns"]}}), flush=True)
            mujoco.mj_step(model, data)
            if (step + 1) * tb.STEP_NS % TRUTH_NS == 0:
                q = data.qpos[free:free + 7]
                yaw = math.atan2(2 * (q[3] * q[6] + q[4] * q[5]), 1 - 2 * (q[5] ** 2 + q[6] ** 2))
                truth.append(f"{(step + 1) * tb.STEP_NS} {q[0]:.5f} {q[1]:.5f} {yaw:.5f}")
            if stop:
                result["status"] = "stopped"
                break
            if "turtlebot3_node" in kit.host.exits:  # the robot's own crash, or the driver's kill: the run ends
                result.update(status="node_exited", code=kit.host.exits["turtlebot3_node"])
                break
    except BootFailed as e:
        result.update(status="boot_failed", error=str(e)[:3000])
    except Exception as e:  # noqa: BLE001 (RTB's own failure, recorded as that)
        result.update(status="rtb_error", error=f"{type(e).__name__}: {e}\n{traceback.format_exc()}"[-3000:])
    finally:
        if kit.stall is not None and kit.stall.made:  # when, ns on the host's clock
            at, held_ms = kit.stall.made[0]
            began = kit.moment_at(at).t_ns
            result["held"] = [began, began + round(held_ms * 1e6)]
        result.update(ended_s=round(step * tb.STEP_NS / 1e9, 3), faults=fired, report=kit.report())
        robot_record(out).mkdir(parents=True, exist_ok=True)
        kit.save(robot_record(out))
        kit.close()
    (out / "truth.log").write_text("".join(ln + "\n" for ln in truth), encoding="utf-8")
    (out / "bench.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    owned_by_out(out)


def run(out: Path, *, plan: str = "gate", seconds: float = 12.0, seed: int = 0, pack_v: float = 12.0,
        faults: tuple[tuple[str, float], ...] = (), robot_args: list[str] | None = None, gap_s: float = 0.0,
        hold: tuple[float, float] | None = None) -> dict:
    """One bench run, both containers made and gone: the world's bench.json. `gap_s`: the world's thread held that long
    between the boot's end and the episode's first step, busy, as an episode's making and an agent's reset hold it. `hold`,
    (at s, held s): held that long once the episode's `at` s has come, as a host that stalls holds it; bench.json's `held`
    says when, ns on the host's clock."""
    from rtb.record import world as world_record
    from rtb.trial.stack import Stack

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    robot = bench_robot(plan, list(faults))
    (out / "config.json").write_text(json.dumps({"plan": plan, "seconds": seconds, "seed": seed, "pack_v": pack_v,
                                                 "faults": [list(f) for f in faults], "robot": robot.to_json(),
                                                 "gap_s": gap_s, "hold": hold}),
                                     encoding="utf-8")
    with Stack(robot, out, ["-m", "rtb.robots.turtlebot3.realtime"], robot_args=robot_args) as stack:
        stack.wait_world(READY_WAIT_S + seconds + STOP_WAIT_S)
    path = out / "bench.json"
    if not path.exists():
        raise RuntimeError(f"the world wrote no bench.json: {world_record(out) / 'world.log'} says why")
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    world(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/out"))
