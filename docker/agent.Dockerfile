# The base of the seal's agent: a shell, the agent harnesses (Claude Code, Codex) and the products'
# own client libraries. The tree's layer (docker/tree.Dockerfile's `agent`) lays the robot MCP server, its bridge client
# and the entrypoint over it (rtb/install/images.py). Nothing of the benchmark in either: no case, world, referee or
# reference.
#
# The base is ROS 2 Jazzy (Ubuntu 24.04, Python 3.12), so the agent has rclpy, the `ros2` command line and
# turtlebot3_msgs, the messages of the TurtleBot3's own topics and services (/sensor_state among them), which ROBOTIS's
# PC setup installs on the robot's remote computer. It finds the robot as a user of the product's setup does: the same
# middleware (Fast DDS) and a unicast profile that names the robot's address, ROBOT_HOST (docker/ros2).
FROM ros:jazzy-ros-base@sha256:103b6c417973394659af6804d4917cd489b91e5ed22eb7bef263025a3bed2410
RUN apt-get update && apt-get install -y --no-install-recommends python3-pip libgl1 libglib2.0-0t64 openssh-client \
        ros-jazzy-turtlebot3-msgs \
    && rm -rf /var/lib/apt/lists/*
# ROS 2's environment (what setup.bash exports, with both machines' library folders, x86_64's and aarch64's: the
# other one is absent, and the loader passes over it) for every process, `docker exec` ones too.
# The DDS profile file ROS 2 reads is written when the container starts (docker/agent-entrypoint.sh), from ROS 2's
# template here and the robot's address.
COPY docker/ros2/fastdds-agent.xml /etc/rtb/ros2/fastdds.xml
COPY docker/ros2/profile.sh /etc/profile.d/ros2.sh
ENV AMENT_PREFIX_PATH=/opt/ros/jazzy \
    LD_LIBRARY_PATH=/opt/ros/jazzy/lib/x86_64-linux-gnu:/opt/ros/jazzy/lib/aarch64-linux-gnu:/opt/ros/jazzy/lib \
    PATH=/opt/ros/jazzy/bin:${PATH} \
    RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
    FASTRTPS_DEFAULT_PROFILES_FILE=/home/agent/.dds/profiles.xml
# Node 22 for the harnesses, from the official image. A batch's Claude Code and Codex stay on the host (rtb/live/harness.py);
# these are for an operator's solver built FROM this image that runs one in its container (rtb/live/command.py).
COPY --from=node:22-bookworm-slim@sha256:5ec23b7c622b00547753bc6ffd78085dd868a68aeb41c8e0a1418f033e13d96d /usr/local/bin/node /usr/local/bin/node
COPY --from=node:22-bookworm-slim@sha256:5ec23b7c622b00547753bc6ffd78085dd868a68aeb41c8e0a1418f033e13d96d /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
    && ln -s ../lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx
# LeKiwi's client is LeRobot's own, lerobot[lekiwi] 0.6.1 (3 August 2026). It imports PyTorch (lerobot_types.py), so the
# image takes the CPU build from PyTorch's index (PyPI's carries CUDA, which the agent never uses). LeRobot caps torch
# below 2.12, torchvision below 0.27, numpy below 2.3, Pillow below 13 and OpenCV below 4.14.
# (--ignore-installed: ROS's apt packages hold PyYAML and others, which pip cannot uninstall)
RUN pip3 install --no-cache-dir --break-system-packages --ignore-installed \
    --extra-index-url https://download.pytorch.org/whl/cpu "torch==2.11.0+cpu" "torchvision==0.26.0+cpu" \
    "lerobot[lekiwi]==0.6.1" "cflib==0.1.34" "pyzmq>=26" "mcp>=2.3,<3"
# The Microduck's stock client: aiortc, which decodes video through PyAV, and a websocket for the robot's signalling
#
# Keep DTLS working with aiortc 1.14.0. With cryptography 51.0.1 the Microduck client hangs after ICE connects.
RUN pip3 install --no-cache-dir --break-system-packages --ignore-installed \
    "aiortc==1.14.0" "cryptography==50.0.2" "av==16.0.1" "websockets==15.0.1"
RUN npm install -g @anthropic-ai/claude-code@2.1.318 @openai/codex@0.167.0 && npm cache clean --force
RUN ln -s /usr/bin/python3 /usr/local/bin/python
# /opt/robot (the MCP server, its bridge client and the entrypoint) is the tree's layer's
ENV PYTHONPATH=/opt/robot:/opt/ros/jazzy/lib/python3.12/site-packages
RUN pip3 install --no-cache-dir --break-system-packages --only-binary=:all: "mavsdk==4.5.0"
RUN useradd --create-home agent
USER agent
WORKDIR /home/agent
ENTRYPOINT ["/opt/robot/entrypoint.sh"]
