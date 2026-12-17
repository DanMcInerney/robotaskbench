"""RTB's relay on an arm's PC, for an unsealed run: the reBot B601-DM's and the SO-101's (rtb/robots/b601/realtime.py,
rtb/robots/so101/realtime.py). A unit of the robot's container, `reference_units`, which only a run with `relay: true`
starts (only `kits.wire.relayed` sets it); a sealed run never starts it, and its solver logs in and runs LeRobot itself.

RTB's own program on the PC, in LeRobot's environment there, makes LeRobot's follower as an owner's script does,
connects it, and sends it the pose it measures first, so the arm holds where it is (LeRobot's rule for a robot that
holds its position, the B601's `supports_position_hold`; the SO-101's servos hold their goal, which is that pose too).
Then each 1/30 s of the wall (`PERIOD_S`, a LeRobot control loop's rate) it sends every action line the kit wrote to the
reference link's socket (`SOCKET`) since its last pass, folded in order into one action, and writes back the
observation's state, one JSON line, which the kit's `observe_state` reads. An action names any of the motors and the
others keep their targets, so two actions for different motors in one pass both reach the arm, as two calls of LeRobot's
`send_action` do, and of two for one motor the later one stands. (Until 30 November 2026 the B601's sent the last line
alone: both answered ok and the first one's motors never moved.) So RTB's tools drive the arm through LeRobot's own
`send_action` and read `get_observation`. It ends by itself, 0, once the kit closes its link at the run's end, and
disconnects the follower, which turns the motors off.
"""

from __future__ import annotations

from rtb.hosts.realtime import REFERENCE, ROOT, Unit

SOCKET = f"{ROOT}/{REFERENCE}/pilot.sock"  # the reference link's socket, in the robot's volume
PERIOD_S = 1 / 30
SCRIPT = r"""
import importlib, json, socket, sys, time
path, module, follower, config, port, robot_id, period = sys.argv[1:8]
listener = socket.socket(socket.AF_UNIX)
listener.bind(path)
listener.listen(1)
lerobot = importlib.import_module(module)
robot = getattr(lerobot, follower)(getattr(lerobot, config)(port=port, id=robot_id))
robot.connect()
robot.send_action(robot.get_observation())  # its measured pose first (the module's text)
print("connected, holding the pose it measured", flush=True)
link = listener.accept()[0]
link.setblocking(False)
period, got, out, due = float(period), b"", b"", time.monotonic()
while True:
    try:
        while True:
            chunk = link.recv(1 << 16)
            if not chunk:
                raise EOFError
            got += chunk
    except BlockingIOError:
        pass
    except (EOFError, OSError):
        break
    *lines, got = got.split(b"\n")
    if lines:  # every action since the last pass, in order, as one: each motor's newest target (the module's text)
        action = {}
        for line in lines:
            action.update(json.loads(line))
        robot.send_action(action)
    state = robot.get_observation()
    if not out:  # one line at a time: a kit that isn't reading gets the newest when it reads again
        out = (json.dumps({k: float(v) for k, v in state.items()}) + "\n").encode()
    try:
        out = out[link.send(out):]
    except BlockingIOError:
        pass
    except OSError:
        break
    due += period
    now = time.monotonic()
    if due > now:
        time.sleep(due - now)
    elif now - due > 1.0:  # a long stall: the loop's rate starts again from now
        due = now
robot.disconnect()
print("the pilot closed its link", flush=True)
"""


def unit(python: str, module: str, follower: str, config: str, port: str, robot_id: str, user: str, home: str) -> Unit:
    """The relay as a unit of the PC: run by LeRobot's interpreter `python` as `user`, the follower the class `follower`
    of the module `module`, made from its config class `config` with the bus `port` and the calibration's `robot_id`."""
    # it ends by itself, 0, once the kit closes its link at the run's end (the gate's `died` is for one that shouldn't)
    return Unit("relay", (python, "-c", SCRIPT, SOCKET, module, follower, config, port, robot_id, repr(PERIOD_S)), user,
                cwd=home, ends=True)
