"""RTB's relay on ALOHA's PC, for a run with no solver in it, with Interbotix's Python API and ALOHA's own functions, at
its 50 Hz. A line is JSON, both ways: each arm's six joints in radians and its gripper from 0 shut to 1 open.

    python3 relay.py /run/rtb/reference/pilot.sock
"""

from __future__ import annotations

import json
import socket
import sys
import time

SIDES = ("left", "right")


def main(path: str) -> None:
    from aloha.constants import (DT, FOLLOWER_GRIPPER_JOINT_UNNORMALIZE_FN, FOLLOWER_GRIPPER_POSITION_NORMALIZE_FN,
                                 JOINT_NAMES)
    from aloha.robot_utils import setup_follower_bot
    from interbotix_common_modules.common_robot.robot import create_interbotix_global_node, robot_shutdown, robot_startup
    from interbotix_xs_modules.xs_robot.arm import InterbotixManipulatorXS
    from interbotix_xs_msgs.msg import JointSingleCommand

    node = create_interbotix_global_node("rtb_relay")
    bots = {side: InterbotixManipulatorXS(robot_model="vx300s", robot_name=f"follower_{side}", node=node,
                                          iterative_update_fk=False) for side in SIDES}
    robot_startup(node)
    for bot in bots.values():
        setup_follower_bot(bot)
    listener = socket.socket(socket.AF_UNIX)
    listener.bind(path)
    listener.listen(1)
    print("both followers are set up", flush=True)
    link = listener.accept()[0]
    link.setblocking(False)

    def measured() -> dict[str, float]:
        out = {}
        for side, bot in bots.items():
            q = bot.core.joint_states.position
            out.update({f"{side}_{name}": q[i] for i, name in enumerate(JOINT_NAMES)})
            out[f"{side}_gripper"] = FOLLOWER_GRIPPER_POSITION_NORMALIZE_FN(q[7])
        return out

    goal = measured()
    got, out, due = b"", b"", time.monotonic()
    while True:
        try:
            while chunk := link.recv(1 << 16):
                got += chunk
            break  # the world has closed its end
        except BlockingIOError:
            pass
        except OSError:
            break
        *lines, got = got.split(b"\n")
        for line in lines:
            goal.update(json.loads(line))
        if lines:
            for side, bot in bots.items():
                bot.arm.set_joint_positions([goal[f"{side}_{name}"] for name in JOINT_NAMES], blocking=False)
                bot.gripper.core.pub_single.publish(JointSingleCommand(
                    name="gripper", cmd=FOLLOWER_GRIPPER_JOINT_UNNORMALIZE_FN(goal[f"{side}_gripper"])))
        out = out or (json.dumps(measured()) + "\n").encode()
        try:
            out = out[link.send(out):]
        except BlockingIOError:
            pass
        except OSError:
            break
        due = max(due + DT, time.monotonic() - 1.0)
        time.sleep(max(0.0, due - time.monotonic()))
    robot_shutdown(node)


if __name__ == "__main__":
    main(sys.argv[1])
