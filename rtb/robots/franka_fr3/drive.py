"""RTB's own driving of the arm on a run with no solver in it, on Franka's own client. It gives the newest line of a
socket to libfranka's asynchronous position control 50 times a second, and recovers from a reflex as an owner would.

    python3 drive.py SOCKET

A line is JSON: {"q": [7 angles, rad], "hand": [opening in m, force in N, or 0 to open or close with no grip asked]}.
"""

import json
import multiprocessing
import os
import socket
import sys
import threading
import time

from pylibfranka import AsyncPositionControlHandler, Gripper, RealtimeConfig, Robot

SPEEDS = [1.5, 1.5, 1.5, 1.5, 2.0, 2.0, 2.0]  # rad/s, at the most
said = {"q": None}


def listen(link, orders):
    held, hand = b"", None
    while got := link.recv(65536):
        *lines, held = (held + got).split(b"\n")
        if lines:
            said.update(json.loads(lines[-1]))
            if said["hand"] is not None and said["hand"] != hand:
                hand = said["hand"]
                orders.send(hand)
    os._exit(0)  # the world let go of it


def hand(orders, given):
    """A process of its own: Franka's Python binding keeps the interpreter to itself until a move of the hand is over,
    and the arm would stand still for as long."""
    given.close()  # the arm's end, so that this one ends with it
    gripper = Gripper("127.0.0.1")
    while True:
        try:
            width, force = orders.recv()
            while orders.poll():
                width, force = orders.recv()
        except EOFError:
            return
        try:
            if force:
                gripper.grasp(width, 0.1, force, 0.08, 0.08)
            else:
                gripper.move(width, 0.1)
        except Exception as e:  # one given up for the next
            print(f"drive: the hand: {e}", flush=True)


def arm(robot):
    made = AsyncPositionControlHandler.configure(robot, AsyncPositionControlHandler.Configuration(
        maximum_joint_velocities=SPEEDS, goal_tolerance=10.0))
    if made.error_message is not None:
        raise RuntimeError(made.error_message)
    while True:
        if said["q"] is not None:
            made.handler.set_joint_position_target(AsyncPositionControlHandler.JointPositionTarget(joint_positions=said["q"]))
        now = made.handler.get_target_feedback()
        if now.error_message is not None:
            raise RuntimeError(now.error_message)
        time.sleep(0.02)


def main():
    orders, given = multiprocessing.Pipe(duplex=False)
    multiprocessing.Process(target=hand, args=(orders, given), daemon=True).start()
    robot = Robot("127.0.0.1", RealtimeConfig.kIgnore)
    robot.set_collision_behavior([40.0] * 7, [40.0] * 7, [40.0] * 6, [40.0] * 6)
    door = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    door.bind(sys.argv[1])
    door.listen(1)
    link, _ = door.accept()
    threading.Thread(target=listen, args=(link, given), daemon=True).start()
    while True:
        try:
            arm(robot)
        except Exception as e:
            print(f"drive: {e}", flush=True)
            time.sleep(0.3)
            robot.automatic_error_recovery()


if __name__ == "__main__":
    main()
