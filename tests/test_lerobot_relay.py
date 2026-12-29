"""RTB's relay on an arm's PC (rtb/kits/lerobot_relay.py), as the reBot B601-DM's and the SO-101's units run it, against
a follower that writes down what it is asked."""

import json
import os
import socket
import subprocess
import sys
import time

import pytest

from rtb.hosts.realtime import RELAY_SOCKET
from rtb.kits import lerobot_relay
from rtb.robots.b601 import realtime as br
from rtb.robots.so101 import realtime as sr


FOLLOWER = '''
import json, os
LOG = os.environ["FOLLOWER_LOG"]


def said(*what):
    with open(LOG, "a") as f:
        f.write(json.dumps(what) + "\\n")


class Config:
    def __init__(self, port, id):
        self.port, self.id = port, id


class Follower:
    def __init__(self, config):
        self.at = {"shoulder_pan.pos": 10.0, "gripper.pos": 0.0}
        said("made", config.port, config.id)

    def connect(self):
        said("connect")

    def get_observation(self):
        return dict(self.at)

    def send_action(self, action):  # the motors it names, as LeRobot's: the others keep their targets
        said("send_action", action)
        self.at.update(action)
        return action

    def disconnect(self):
        said("disconnect")
'''


@pytest.mark.parametrize("arm", [br, sr], ids=["b601", "so101"])
def test_rtbs_relay_holds_the_measured_pose_then_sends_every_action_of_a_pass_as_one_and_gives_the_state_back(arm,
                                                                                                             tmp_path):
    """Three actions in one period: the pan's, the gripper's and the pan's again. Each was answered ok, so each reaches
    the follower."""
    (unit,) = arm.realtime().reference_units
    python, flag, script, path, module, follower, config, port, robot_id, period = unit.argv
    assert (flag, script, path, period) == ("-c", lerobot_relay.SCRIPT, RELAY_SOCKET,
                                            repr(lerobot_relay.PERIOD_S))
    assert (python, port, robot_id, unit.user, unit.cwd, unit.ends) == (arm.LEROBOT, arm.BUS_PORT, arm.ROBOT_ID,
                                                                         arm.USER, arm.HOME, True)
    parts = module.split(".")
    for k in range(1, len(parts) + 1):
        folder = tmp_path.joinpath(*parts[:k])
        folder.mkdir()
        (folder / "__init__.py").write_text("", encoding="utf-8")
    (folder / "__init__.py").write_text(f"{FOLLOWER}\n{config} = Config\n{follower} = Follower\n", encoding="utf-8")
    log, path = tmp_path / "follower.log", tmp_path / "pilot.sock"
    argv = [sys.executable, "-c", script, str(path), module, follower, config, port, robot_id, "0.01"]
    relay = subprocess.Popen(argv, env={**os.environ, "PYTHONPATH": str(tmp_path), "FOLLOWER_LOG": str(log)},
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for _ in range(500):
            if path.exists():
                break
            time.sleep(0.01)
        with socket.socket(socket.AF_UNIX) as link:
            link.settimeout(5.0)
            link.connect(str(path))
            got = b""

            def state():  # the relay's next state line
                nonlocal got
                while b"\n" not in got:
                    got += link.recv(4096)
                line, got = got.split(b"\n", 1)
                return json.loads(line)

            assert state() == {"shoulder_pan.pos": 10.0, "gripper.pos": 0.0}  # the measured pose, held
            link.sendall(b'{"shoulder_pan.pos": 20.0}\n{"gripper.pos": -200.0}\n{"shoulder_pan.pos": 30.0}\n')
            for _ in range(100):
                if state() == {"shoulder_pan.pos": 30.0, "gripper.pos": -200.0}:
                    break
            else:
                raise AssertionError("the relay's state never said both motors' newest targets")
        out, _ = relay.communicate(timeout=10)
    finally:
        relay.kill()
    assert relay.returncode == 0 and out.splitlines() == ["connected, holding the pose it measured",
                                                          "the pilot closed its link"], out
    calls = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert calls == [["made", port, robot_id], ["connect"],
                     ["send_action", {"shoulder_pan.pos": 10.0, "gripper.pos": 0.0}],
                     ["send_action", {"shoulder_pan.pos": 30.0, "gripper.pos": -200.0}], ["disconnect"]], calls
