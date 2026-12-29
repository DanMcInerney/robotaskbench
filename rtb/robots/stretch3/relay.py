"""RTB's own driving of the Stretch, on a run with no solver in it: a ROS 2 node in the robot's container that reads
JSON lines from a socket, `{"velocity": [m/s, rad/s]}` or `{"joints": {name: position}}`, and sets the driver's mode.

    python3 relay.py SOCKET
"""

import json
import socket
import sys
import time


def main(path: str) -> None:
    listener = socket.socket(socket.AF_UNIX)  # there before the slow imports, so a first line finds it
    listener.bind(path)
    listener.listen(1)
    import rclpy
    from control_msgs.action import FollowJointTrajectory
    from geometry_msgs.msg import Twist
    from rclpy.action import ActionClient
    from std_srvs.srv import Trigger
    from trajectory_msgs.msg import JointTrajectoryPoint

    rclpy.init()
    node = rclpy.create_node("rtb_relay")
    velocity = node.create_publisher(Twist, "/stretch/cmd_vel", 1)
    joints = ActionClient(node, FollowJointTrajectory, "/stretch_controller/follow_joint_trajectory")
    services = {mode: node.create_client(Trigger, f"/switch_to_{mode}_mode") for mode in ("navigation", "position")}
    mode = None
    for line in listener.accept()[0].makefile():
        said = json.loads(line)
        wanted = "navigation" if "velocity" in said else "position"
        if mode != wanted:
            services[wanted].wait_for_service()
            answer = services[wanted].call_async(Trigger.Request())
            rclpy.spin_until_future_complete(node, answer)
            if not answer.result().success:
                sys.exit(f"no {wanted} mode: {answer.result().message}")
            mode = wanted
        if wanted == "navigation":
            while not velocity.get_subscription_count():
                time.sleep(0.005)
            twist = Twist()
            twist.linear.x, twist.angular.z = said["velocity"]
            velocity.publish(twist)
        else:
            joints.wait_for_server()
            goal = FollowJointTrajectory.Goal()
            goal.trajectory.joint_names = list(said["joints"])
            goal.trajectory.points = [JointTrajectoryPoint(positions=list(said["joints"].values()))]
            rclpy.spin_until_future_complete(node, joints.send_goal_async(goal))
    print("RTB closed its link", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
