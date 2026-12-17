"""A bench for the Crazyflie 2.1+'s firmware in the loop: one drone
(rtb/robots/crazyflie/drone.py's `Drone`: its sensors, firmware, radio, motors and battery) and RTB's CRTP client on its
link, stepped 1 ms at a time on its clock (rtb/hosts/clock.py, as the kit steps it), with no episode and no kit, in a
minimal MuJoCo world of a floor and the drone, its four rotors driven by the firmware's PWM.

- **At rest** (`flight=False`): the drone stands level on the floor and does not move whatever its motors do (the
  world is never stepped; its sensors still look at it): boots, the radio, parameters, logs and faults.
- **Flying** (`flight=True`): the world steps every tick: scripted flights.

`step` runs one tick: the drone's tick at its truth, then the world's physics for [n, n + 1). `until(condition,
timeout_s)` steps until the condition holds and fails loudly at the timeout, with the firmware's console in the error.
`disconnect` and `reconnect` close the client's link and open a new one, as a cflib client does.

**What it carries** (`fit`, stock by default) gives its mass, its firmware's build and its owner's saved base thrust,
as the kit's drone has them (`program_path` and `saved` take others). With the launcher deck, flying, each trip of its
hammer is fired into the world's pellets (rtb/mujoco/pellets.py) as the plant fires a kit's shots: the recoil on the
drone and the pellet's flight to the floor (`pellets`).

`replay` runs a recorded bench again from its fw.log: "motor" drives the physics from the log's PWM alone, with no
firmware; "firmware" runs the firmware again on the log's GO records, bit for bit, and `check_readings` (on the
platform the run was recorded on) checks that the physics regenerates those readings too.

**Across platforms** (design §5): `python -m rtb.robots.crazyflie.bench record DIR` flies a bench flight and saves its
fw.log in DIR; `python -m rtb.robots.crazyflie.bench replay DIR` runs the firmware again on it, on another platform (the
world image's Linux), and prints the ticks that matched or exits 1 at the first that did not.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import mujoco
import numpy as np

from rtb.hosts import machine
from rtb.hosts.clock import ClockGroup
from rtb.kits.surfaces import DEFAULT_FLOOR, Floors

from .build import toc
from .crtp import Client
from .drone import STEP_NS, Drone
from .firmware import T_BOOT_S, Board, Done, FirmwareReplay, Fit, MotorReplay, ReplayMismatch
from .plant import AT_REST, DT, Readout, crazyflie_spec, truth_of
from .sensing import Rangers

FLOOR = DEFAULT_FLOOR  # the bench's floor: a busy matt one (the Flow deck tracks it)


def flight_spec(fit: Fit = Fit.STOCK) -> mujoco.MjSpec:
    """The drone (its four rotors, stepped every ms, with what `fit` adds) over a floor."""
    spec = crazyflie_spec(fit)
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[20.0, 20.0, 0.1],
                            rgba=[0.5, 0.5, 0.5, 1.0])
    return spec


class Bench:
    """One drone's firmware in the loop (see the module's text). `seed` seeds its sensors' noise."""

    def __init__(self, seed: int = 0, flight: bool = False, replay: str | None = None, log: Path | None = None,
                 program_path: Path | None = None, check_readings: bool = True, fit: Fit = Fit.STOCK, saved=None,
                 endless_battery: bool = False):
        rng = np.random.default_rng(seed)
        self.flight = flight
        self.model = flight_spec(fit).compile()
        self.data = mujoco.MjData(self.model)
        self.root = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cf2")
        self.joint_vel = int(self.model.jnt_dofadr[self.model.body_jntadr[self.root]])
        acc = int(self.model.sensor("body_linacc").adr[0])
        self.acc_adr = slice(acc, acc + 3)
        self.motor_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"motor{i}")
                          for i in range(1, 5)]
        mujoco.mj_forward(self.model, self.data)
        floors = Floors()
        floors.ground = FLOOR
        readout = Readout(rng, Rangers(self.model, self.data, self.root, floors, rng))
        kw = {"program_path": program_path or fit.build.program(), "fit": fit, "saved": saved}
        if replay is None:
            board = Board(**kw)
        elif replay == "motor":
            board = MotorReplay(log)
        elif replay == "firmware":
            board = FirmwareReplay(log, check_readings=check_readings, **kw)
        else:
            raise ValueError(f"a replay is 'motor' or 'firmware', not {replay!r}")
        try:  # the board's firmware runs from here: a failure before the bench is held closes it
            self.replay = replay
            self.client = Client(toc(kw["program_path"]), rows={})
            self.drone = Drone(board, readout, self.client.out, self.client.receive, fit=fit,
                               endless_battery=endless_battery)
            self.pellets = None
            self.shots: list[tuple[int, object]] = []  # (tick, the launcher's Trip) of every trip, flying or not
            if fit.launcher:
                from rtb.mujoco.pellets import Pellets, Target

                from .plant import RADIUS

                bodies = frozenset(b for b in range(self.model.nbody) if b and self.model.body_rootid[b] == self.root)
                self.pellets = Pellets(self.model, self.data, {"cf2": Target(self.root, bodies, RADIUS)},
                                       np.full(self.model.ngeom, -1), [])
            self.group = ClockGroup(STEP_NS)
            self.group.add_tick(self.drone)
            self.group.start()
        except BaseException:
            board.close()
            raise

    # ---- the drone's parts, as the tests watch them
    @property
    def n(self) -> int:
        return self.drone.n

    @property
    def board(self):
        return self.drone.board

    @property
    def readout(self) -> Readout:
        return self.drone.readout

    @property
    def radio(self):
        return self.drone.radio

    @property
    def done(self) -> Done | None:
        return self.drone.done

    # ---- one tick
    def truth(self):
        if not self.flight:
            return AT_REST
        return truth_of(self.data, self.root, self.joint_vel, self.acc_adr)

    def step(self) -> Done:
        self.drone.truth = self.truth()
        self.group.advance(self.drone.n)
        trip = self.drone.trip
        if trip is not None:
            self.shots.append((self.drone.n, trip))
        if self.flight:
            self.data.ctrl[self.motor_ids] = self.drone.thrust
            if self.pellets is None:
                mujoco.mj_step(self.model, self.data)
            else:
                if trip is not None:
                    from .kit import Kit

                    self.pellets.fire("cf2", Kit._shot(trip, self.drone.truth), float(self.data.time))
                self.pellets.apply()
                mujoco.mj_step(self.model, self.data)
                self.pellets.release()
                self.pellets.fly(float(self.data.time), DT)
        return self.drone.done

    def until(self, condition, timeout_s: float) -> int:
        """Steps until `condition()` holds; returns the tick it held at. At the timeout (simulated s) it fails, with
        the radio's state, what the firmware printed on its console and what the program printed (RTB's lines)."""
        end = self.n + round(timeout_s / DT)
        while not condition():
            if self.n >= end:
                program = self.board.output()[-1500:] if hasattr(self.board, "output") else "(a motor replay)"
                link = f"{self.radio.state}, first ACK at tick {self.radio.contact}" if self.radio else "closed"
                raise TimeoutError(f"not by tick {self.n} ({timeout_s} s); link {link}; console:\n"
                                   f"{self.client.console[-3000:]}\nprogram:\n{program}")
            self.step()
        return self.n

    def run(self, seconds: float) -> None:
        for _ in range(round(seconds / DT)):
            self.step()

    # ---- the client's link
    def disconnect(self) -> None:
        """The client closes its link (the drone's `disconnect`)."""
        self.drone.disconnect()

    def reconnect(self) -> None:
        """A new link (the drone's `connect`). The client keeps what it has received."""
        self.drone.connect()

    # ---- the drone
    def position(self) -> np.ndarray:
        return self.data.xpos[self.root].copy() if self.flight else AT_REST.pos.copy()

    def rpy(self) -> tuple[float, float, float]:
        """Roll, pitch and yaw (rad) of the true attitude."""
        R = self.data.xmat[self.root].reshape(3, 3) if self.flight else AT_REST.R
        return (math.atan2(float(R[2, 1]), float(R[2, 2])), -math.asin(max(-1.0, min(1.0, float(R[2, 0])))),
                math.atan2(float(R[1, 0]), float(R[0, 0])))

    def save(self, out_dir: Path) -> None:
        self.board.save(Path(out_dir))

    def stop(self) -> None:
        self.board.stop()

    def close(self) -> None:
        self.board.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ---------------------------------------------------------------- across platforms (design §5)


def record(out_dir: Path, seed: int = 4) -> str:
    """A bench flight saved in `out_dir` (fw.log, fw-report.json): booted for T_boot, a takeoff to 0.5 m in 2 s, 1 s
    held, a landing in 2 s and 3 s on the floor. Returns the log's sha16."""
    with Bench(seed=seed, flight=True) as b:
        b.run(T_BOOT_S)
        b.client.takeoff(0.5, 2.0)
        b.run(3.0)
        b.client.land(0.0, 2.0)
        b.run(5.0)
        b.stop()
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        b.save(out_dir)
        return b.board.log.sha16


def replay_firmware(log: Path) -> int:
    """The firmware again on a recorded bench's fw.log, to its end, on any platform: its GO records in, every output
    compared (the readings are not: MuJoCo's and NumPy's last bits differ between platforms). Returns the ticks that
    matched; raises `ReplayMismatch` at the first that did not."""
    with Bench(flight=True, replay="firmware", log=log, check_readings=False) as b:
        try:
            while True:
                b.step()
        except EOFError:
            b.stop()
            return b.n


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m rtb.robots.crazyflie.bench",
                                description="Record a firmware bench flight on one platform; replay it on another.")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record", help="fly a bench flight and save its fw.log and fw-report.json in DIR")
    r.add_argument("dir", type=Path)
    r.add_argument("--seed", type=int, default=4)
    q = sub.add_parser("replay", help="run the firmware again on DIR/fw.log: every output must match, bit for bit")
    q.add_argument("dir", type=Path)
    a = p.parse_args(argv)
    if a.cmd == "record":
        print(f"recorded {a.dir / 'fw.log'}: sha16 {record(a.dir, a.seed)} on {machine.host().python_platform}")
        return 0
    try:
        n = replay_firmware(a.dir / "fw.log")
    except ReplayMismatch as e:
        print(f"MISMATCH on {machine.host().python_platform}: {e}")
        return 1
    print(f"every one of the log's {n} ticks matched on {machine.host().python_platform}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
