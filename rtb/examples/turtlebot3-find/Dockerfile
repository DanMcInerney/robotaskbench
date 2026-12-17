# A solver for RoboTaskBench's TurtleBot3 Burger, to start from: copy this folder and make it yours. Build it, and run it:
#
#     docker build -t my-solver rtb/examples/turtlebot3-find
#     rtb run rtb/examples/turtlebot3-find/bench.yaml --solver my-solver
#
# The base is this machine's copy of the image RTB runs a solver in: Ubuntu 24.04 with Python 3.12, ROS 2 Jazzy
# (rclpy and the `ros2` command line), LeRobot's client, Bitcraze's cflib, numpy, OpenCV, Node, Claude Code and Codex.
# `rtb setup` names it rtb-solver-base, again each time it runs, so run it once after you update RTB; give another
# with --build-arg BASE=... Its user is `agent`.
ARG BASE=rtb-solver-base
FROM ${BASE}

# What your solver needs beside those goes here, as RUN lines.

COPY --chown=agent:agent . /home/agent/solver
# RTB runs this with the task, in words, on its standard input. The robot is at $ROBOT_HOST by its product's own
# interface, and `rtb-task status` and `rtb-task close` speak to whoever judges the task. It starts in /work.
CMD ["python3", "/home/agent/solver/solve.py"]
