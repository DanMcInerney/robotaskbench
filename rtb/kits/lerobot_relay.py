"""RTB's relay on an arm's PC, for the reBot B601-DM and the SO-101. Only an unsealed run (`relay: true`) starts it.

It makes LeRobot's follower as an owner's script does and first sends it the pose it measures, so the arm holds still.
Every `PERIOD_S` it folds the kit's action lines into one action, so that two for different motors both reach the arm,
and writes back the observation's state, one JSON line. It ends when the kit closes the link, and turns the motors off.
"""

from __future__ import annotations

from rtb.hosts.realtime import RELAY_SOCKET, Unit

PERIOD_S = 1 / 30  # a LeRobot control loop's rate
SCRIPT = r"""
import importlib, json, socket, sys, time
path, module, follower, config, port, robot_id, period = sys.argv[1:8]
listener = socket.socket(socket.AF_UNIX)
listener.bind(path)
listener.listen(1)
lerobot = importlib.import_module(module)
robot = getattr(lerobot, follower)(getattr(lerobot, config)(port=port, id=robot_id))
robot.connect()
robot.send_action(robot.get_observation())  # its measured pose first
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
    if lines:  # every action since the last pass, in order, as one: each motor's newest target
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
    """The relay as a unit of the PC: LeRobot's `python`, `user`, and the module and classes of the follower."""
    # it ends by itself, so its end is not a death
    return Unit("relay", (python, "-c", SCRIPT, RELAY_SOCKET, module, follower, config, port, robot_id,
                          repr(PERIOD_S)), user, cwd=home, ends=True)
