# The TurtleBot3 Burger's own computer on the real-time host: ROBOTIS's three programs, unmodified, on the world's Ubuntu 24.04 and Jazzy, with the
# host's launcher and device layer. A robot image of its own, run as the robot's container beside the world's, so the
# robot's programs run on the real clock and a solver's ROS 2 meets them on the episode's network as on the robot's Wi-Fi.
# This file is the image's base (rtb/install/images.py), built with the repository as its context; the tree's layer
# (docker/tree.Dockerfile's `turtlebot3`) brings RTB's own files, and `seal.build("turtlebot3")` makes both
# (rtb/live/seal.py's ROBOT_IMAGES). The OpenCR's firmware isn't here: it's the board's, which the world runs
# (rtb/kits/turtlebot3_firmware.py).
#
# - ROBOTIS's programs, built here: turtlebot3 2.3.7 and coin_d4_driver 1.0.1 at 79d1833, pinned by tag and commit,
#   against Jazzy's builds at docker/ros2/jazzy-pins.txt.
# - The Jazzy packages they load, as the world image's final stage installs them, from the same snapshot.
# - The account is a Burger's after ROBOTIS's SBC setup: Ubuntu Server's `ubuntu` (the base's, uid 1000), in `dialout` for
#   the OpenCR's /dev/ttyACM0 and the lidar's /dev/tb3_lidar; the host name is `ubuntu` too (the kit's `docker_args`).
# - The parameter files robot.launch.py would write to /tmp, written here once (docker/turtlebot3/params.py) to
#   /etc/rtb/turtlebot3: the launch is never run (its units are flat, as the Pupper's).
# - The camera's node, RTB's own in camera_ros's place (rtb/kits/turtlebot3_camera.py): rtb/kits/ros_camera_feed.py with
#   the ring's reader beside it in /opt/rtb/camera (the tree's layer's, as the host's launcher is), on the base's rclpy
#   and sensor_msgs and Ubuntu's Pillow for the JPEG. camera_ros and Raspberry Pi's libcamera, which ROBOTIS's setup
#   builds, are not here: there is no sensor to open.
# - Fast DDS's profile there (docker/turtlebot3/fastdds.xml): Jazzy's defaults but for the world's whole-datagram rule.
# - The host's device layer, compiled here from rtb/hosts/realtime/rtdev.c, last: it is one of this base's inputs.
ARG ROS_BASE=ros:jazzy-ros-base@sha256:103b6c417973394659af6804d4917cd489b91e5ed22eb7bef263025a3bed2410

FROM ${ROS_BASE} AS turtlebot3-computer
ARG TB3_TAG=2.3.7
ARG TB3_COMMIT=fc817ce3073af1d6032397c64504134882af5e9a
ARG COIND4_COMMIT=79d183324729f0c1881f11ef431b6384c1aef957
COPY docker/ros2/jazzy.sh docker/ros2/jazzy-pins.txt /etc/rtb/ros2/
RUN sh /etc/rtb/ros2/jazzy.sh ros-jazzy-dynamixel-sdk ros-jazzy-turtlebot3-msgs ros-jazzy-xacro \
        ros-jazzy-nav-msgs ros-jazzy-sensor-msgs ros-jazzy-geometry-msgs ros-jazzy-tf2 ros-jazzy-tf2-ros \
        ros-jazzy-message-filters ros-jazzy-std-srvs python3-colcon-common-extensions build-essential git
RUN git init -q /ws/src/turtlebot3 \
    && git -C /ws/src/turtlebot3 fetch -q --depth 1 https://github.com/ROBOTIS-GIT/turtlebot3.git \
        "refs/tags/${TB3_TAG}:refs/tags/${TB3_TAG}" \
    && git -C /ws/src/turtlebot3 checkout -q "${TB3_TAG}" \
    && test "$(git -C /ws/src/turtlebot3 rev-parse HEAD)" = "${TB3_COMMIT}" \
    && git init -q /ws/src/coin_d4_driver \
    && git -C /ws/src/coin_d4_driver fetch -q --depth 1 https://github.com/ROBOTIS-GIT/coin_d4_driver.git \
        "${COIND4_COMMIT}" \
    && git -C /ws/src/coin_d4_driver checkout -q FETCH_HEAD \
    && test "$(git -C /ws/src/coin_d4_driver rev-parse HEAD)" = "${COIND4_COMMIT}"
WORKDIR /ws
RUN . /opt/ros/jazzy/setup.sh \
    && colcon build --merge-install --install-base /opt/rtb/turtlebot3 \
        --packages-select turtlebot3_node turtlebot3_bringup turtlebot3_description coin_d4_driver \
        --cmake-args -DCMAKE_BUILD_TYPE=RelWithDebInfo -DBUILD_TESTING=OFF \
    && . /opt/rtb/turtlebot3/setup.sh \
    && xacro /opt/rtb/turtlebot3/share/turtlebot3_description/urdf/turtlebot3_burger.urdf namespace:= \
        > /opt/rtb/turtlebot3/robot_description.urdf

FROM ${ROS_BASE} AS rtdev
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
COPY rtb/hosts/realtime/rtdev.c /src/rtdev.c
RUN gcc -O2 -Wall -Wextra -shared -fPIC -o /src/rtdev.so /src/rtdev.c -ldl -lpthread

FROM ${ROS_BASE}
COPY docker/ros2/jazzy.sh docker/ros2/jazzy-pins.txt /etc/rtb/ros2/
RUN sh /etc/rtb/ros2/jazzy.sh ros-jazzy-dynamixel-sdk ros-jazzy-turtlebot3-msgs ros-jazzy-robot-state-publisher \
        ros-jazzy-xacro python3-pil
COPY --from=turtlebot3-computer /opt/rtb/turtlebot3 /opt/rtb/turtlebot3
COPY docker/turtlebot3/params.py docker/turtlebot3/fastdds.xml /etc/rtb/turtlebot3/
RUN set -eu; \
    id -u ubuntu | grep -qx 1000; \
    usermod -aG dialout ubuntu; \
    python3 /etc/rtb/turtlebot3/params.py /opt/rtb/turtlebot3 /etc/rtb/turtlebot3; \
    test -s /etc/rtb/turtlebot3/robot_state_publisher.params.yaml; \
    test -s /etc/rtb/turtlebot3/turtlebot3_node.params.yaml
COPY --from=rtdev /src/rtdev.so /opt/rtb/realtime/rtdev.so
