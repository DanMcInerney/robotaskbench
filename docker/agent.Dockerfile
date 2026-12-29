# The base of the seal's agent: a shell, the agent harnesses (Claude Code, Codex) and the robots' makers'
# own client libraries, as an owner has them on the computer beside the robot. The tree's layer (docker/tree.Dockerfile's
# `agent`) lays the robot MCP server, its bridge client and the entrypoint over it (rtb/install/images.py). Nothing of the
# benchmark in either: no case, world, referee or reference.
#
# The base is ROS 2 Jazzy (Ubuntu 24.04, Python 3.12), so the agent has rclpy, the `ros2` command line and
# turtlebot3_msgs, the messages of the TurtleBot3's own topics and services (/sensor_state among them), which ROBOTIS's
# PC setup installs on the robot's remote computer. It finds the robot as a user of the product's setup does: the same
# middleware (Fast DDS) and a unicast profile that names the robot's address, ROBOT_HOST (docker/ros2).
ARG ROS_BASE=ros:jazzy-ros-base@sha256:103b6c417973394659af6804d4917cd489b91e5ed22eb7bef263025a3bed2410

# ROS 2's packages: ROBOTIS's messages, the arm action Hello Robot's driver takes, and CycloneDDS's middleware, which
# Unitree tells ROS 2 users to install, since its robots' messages reach no other whole
FROM ${ROS_BASE} AS ros
RUN apt-get update && apt-get install -y --no-install-recommends python3-pip libgl1 libglib2.0-0t64 openssh-client \
        ros-jazzy-turtlebot3-msgs ros-jazzy-control-msgs ros-jazzy-rmw-cyclonedds-cpp ros-jazzy-rosidl-generator-dds-idl \
        ros-jazzy-tf-transformations \
    && rm -rf /var/lib/apt/lists/*

# What the makers publish as source alone, or with no build for ARM. Left to a solver, it is built on the trial's clock:
# in the paid runs of December 2026 no Franka moved before 193 s, and no G1 had walked a metre before 109 s.
FROM scratch AS sources
ADD --checksum=sha256:408d5f073238667bc610f1198bf5b6490037b2bc20ee282ce5fa189241dcca27 \
    https://github.com/unitreerobotics/unitree_sdk2/archive/be1afa825809fab7b0f1ebd42db6c25a6e080cdb.tar.gz /unitree_sdk2.tar.gz
ADD --checksum=sha256:5224e774cf7a2ff784b957685225300f9e9627eb0b4fe5a76b8146a4fcbf4743 \
    https://github.com/unitreerobotics/unitree_sdk2_python/archive/814556d15970dd2ecf1c9984e845ca02ab07e206.tar.gz /unitree_sdk2_python.tar.gz
ADD --checksum=sha256:3e96da843c611878e28148ce113d978e5464dec922fc06dcd8c340f8232a6883 \
    https://github.com/unitreerobotics/unitree_ros2/archive/668d1ec5a05d1c38d3306bdca7d59f2ba3581a88.tar.gz /unitree_ros2.tar.gz
ADD --checksum=sha256:f834962eabbdcdf4e9cd75cf87222f3c5ef22d9cb9e7ed651d9a8710fe984a30 \
    https://files.pythonhosted.org/packages/source/c/cyclonedds/cyclonedds-0.10.2.tar.gz /cyclonedds.tar.gz
# what hello_helpers does a transform's sums with, which ROS has no package of
ADD --checksum=sha256:3d7ce424e2b082073d2b5ccfd97c3e088a17bc59eaace372255f03d5a318236a \
    https://github.com/Box-Robotics/ros2_numpy/archive/1ee0d5b903ea11e440f0b02ccf0e6d1e3124aaa9.tar.gz /ros2_numpy.tar.gz

FROM ros AS makers
# Unitree's: its C++ library with the CycloneDDS it is built on, its Python library on that same CycloneDDS, both with
# their examples, and its ROS 2 messages
COPY --from=sources / /src/
RUN set -eu; cd /src; for name in *.tar.gz; do mkdir ${name%.tar.gz}; tar xzf $name -C ${name%.tar.gz} --strip-components 1; done; \
    cmake -S unitree_sdk2 -B /build -DBUILD_EXAMPLES=OFF -DCMAKE_BUILD_TYPE=Release; cmake --install /build; \
    DESTDIR=/out cmake --install /build; mkdir -p /out/opt/unitree/unitree_sdk2; mv unitree_sdk2_python /out/opt/unitree/; \
    mv unitree_sdk2/example unitree_sdk2/README.md unitree_sdk2/LICENSE /out/opt/unitree/unitree_sdk2/; \
    CYCLONEDDS_HOME=/usr/local pip3 install --no-cache-dir --no-deps --break-system-packages --root /out ./cyclonedds
RUN . /opt/ros/jazzy/setup.sh && cd /src && MAKEFLAGS=-j6 colcon build --merge-install --install-base /built \
        --packages-select unitree_api unitree_go unitree_hg ros2_numpy --cmake-args -DBUILD_TESTING=OFF
# The others' from their robots' own images (rtb/install/images.py's MADE_FROM), so that a solver has the version its
# robot has. ROS 2's go into ROS 2's own folder, where every program finds them.
COPY --from=franka_fr3 /opt/libfranka /out/opt/libfranka
COPY --from=franka_fr3 /etc/ld.so.conf.d/libfranka.conf /out/etc/ld.so.conf.d/
COPY --from=hunter_se /opt/agilex /agilex
COPY --from=stretch3 /home/hello-robot/ament_ws/install /hello_robot
COPY --from=stretch3 /opt/hello-robot /opt/hello-robot
COPY --from=dexi3 /home/dexi/dexi_ws/install /dexi
RUN set -eu; to=/out/opt/ros/jazzy; mkdir -p $to; \
    for package in built/unitree_api built/unitree_go built/unitree_hg built/ros2_numpy agilex/hunter_msgs \
            hello_robot/hello_helpers dexi/px4_msgs/px4_msgs dexi/dexi_interfaces/dexi_interfaces; do \
        cd /${package%/*}; find . -name "*${package##*/}*" -prune -exec cp -a --parents -t $to {} +; \
    done; \
    mkdir -p /out/usr/share/doc/makers; cd /; cp --parents -t /out/usr/share/doc/makers src/unitree_ros2/LICENSE \
        src/ros2_numpy/LICENSE agilex/LICENSE.hunter_ros2 opt/hello-robot/LICENSE.stretch_ros2.md dexi/*/LICENSE; \
    printf '/opt/libfranka\n/opt/unitree/unitree_sdk2_python\n' > /out/usr/local/lib/python3.12/dist-packages/makers.pth
# ROS 2's CycloneDDS and Unitree's have one file name and can't stand in for each other: Unitree's programs abort on ROS's.
# Theirs comes first on the library path below, so ROS 2's middleware is told where its own is.
RUN set -eu; lib=/opt/ros/jazzy/lib; pip3 install --no-cache-dir --break-system-packages patchelf==0.17.2.4; \
    patchelf --force-rpath --set-rpath "\$ORIGIN/$(uname -m)-linux-gnu" $lib/librmw_cyclonedds_cpp.so; \
    cp $lib/librmw_cyclonedds_cpp.so /out$lib/

FROM ros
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
    "lerobot[lekiwi]==0.6.1" "scipy==1.18.1" "pyzmq>=26" "mcp>=2.3,<3" "pyquaternion==0.9.9" "rich-click==1.9.9"
# The Microduck's stock client: aiortc, which decodes video through PyAV, and a websocket for the robot's signalling
# (the versions are docker/microduck/solver's, the stand-in's in the world)
# Keep DTLS working with aiortc 1.14.0. With cryptography 51.0.1 the Microduck client hangs after ICE connects.
RUN pip3 install --no-cache-dir --break-system-packages --ignore-installed \
    "aiortc==1.14.0" "cryptography==50.0.2" "av==16.0.1" "websockets==15.0.1"
RUN npm install -g @anthropic-ai/claude-code@2.1.318 @openai/codex@0.177.1 && npm cache clean --force
RUN ln -s /usr/bin/python3 /usr/local/bin/python
# /opt/robot (the MCP server, its bridge client and the entrypoint) is the tree's layer's
ENV PYTHONPATH=/opt/robot:/opt/ros/jazzy/lib/python3.12/site-packages
# (transforms3d, which hello_helpers' sums end in: Ubuntu's breaks on the NumPy 2 that LeRobot brings)
RUN pip3 install --no-cache-dir --break-system-packages --only-binary=:all: "mavsdk==4.5.0" "transforms3d==0.4.2"
COPY --from=makers /out /
ENV LD_LIBRARY_PATH=/usr/local/lib:$LD_LIBRARY_PATH
RUN ldconfig && PYTHONDONTWRITEBYTECODE=1 python -c "import pylibfranka, unitree_sdk2py.go2.sport.sport_client, unitree_sdk2py.idl.unitree_hg.msg.dds_, \
unitree_api.msg, unitree_go.msg, unitree_hg.msg, hunter_msgs.msg, px4_msgs.msg, dexi_interfaces.srv, hello_helpers.hello_misc, mavsdk"
RUN useradd --create-home agent
USER agent
WORKDIR /home/agent
ENTRYPOINT ["/opt/robot/entrypoint.sh"]
