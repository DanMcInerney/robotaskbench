# ALOHA's computer on the real-time host: the one PC its four arms' USB adapters and its four cameras are plugged into,
# with Interbotix's software as its own install guide leaves it, in ~/interbotix_ws.
#
# - Interbotix's, unmodified, each pinned by commit and hash: the X-series driver and its ROS 2 node (xs_sdk), the arms'
#   configuration and Python API, and ALOHA 2.0's launch file, settings and scripts. Built by colcon, as the guide says;
#   Jazzy's yaml_cpp_vendor no longer names its library to the gravity compensation's build, so the linker is told it,
#   and the arms' description asks for the viewer (rviz2), which is not here: an empty file answers for it.
# - modern_robotics 1.1.0, which that API solves its poses with, from Interbotix's own fork. Four times it names np.float,
#   which NumPy took out in 1.24 and which was only another name for float: those four words are changed.
# - Ubuntu's and ROS's packages below it, without the graphics drivers and the build files that OpenCV's packages ask for:
#   nothing here draws on a screen. `dpkg` is told to do without them, and the last step checks every library loads.
# - RTB's: `realsense2_camera`, a stand-in for Intel's node under its name (docker/aloha/realsense2_camera; the program is
#   the tree's layer's, rtb/robots/aloha/camera.py), the login (docker/aloha/sshd.sh) and the host's device layer.
#
# `interbotix` and `debs` are stages of their own so that a build can be given their files from a folder in place of the
# download (`docker build --build-context interbotix=DIR --build-context debs=DIR`).
ARG ROS_BASE=ros:jazzy-ros-base@sha256:103b6c417973394659af6804d4917cd489b91e5ed22eb7bef263025a3bed2410

FROM scratch AS interbotix
ADD --chmod=644 --checksum=sha256:e8a4913f521e810372d2c890997df3922652b27ff64b01d2b31fdf989031ed69 \
    https://github.com/Interbotix/interbotix_ros_core/archive/41ca7357935bb06b3f21f518ad5b0a88529ba395.tar.gz /core.tar.gz
ADD --chmod=644 --checksum=sha256:0803415cbe79d2ddc5754d0ac2ca9e395cf91d24dd7817c762d19478ab4de397 \
    https://github.com/Interbotix/interbotix_xs_driver/archive/da27b8b2b6c7677844f74581b82c01829a834e1c.tar.gz /xs_driver.tar.gz
ADD --chmod=644 --checksum=sha256:7eb8c0b063fa71f8eb43308294ee221eff354c6b5aba07e620f6379428f460f9 \
    https://github.com/Interbotix/dynamixel-workbench/archive/3ed8229d2382c4d0931b471fbe1c83a4888da6a8.tar.gz /workbench.tar.gz
ADD --chmod=644 --checksum=sha256:fff5f0dbb731e8345a8b3139d599f1d6af7a6e1c3582a5d0a80808ae83223f0e \
    https://github.com/Interbotix/interbotix_ros_manipulators/archive/01c557d65f781697c3a05bffebafbd3404e03eab.tar.gz /manipulators.tar.gz
ADD --chmod=644 --checksum=sha256:6906c3819304c2d74a2fce711c6b5454450df88d842aabb8e221093fbbf7faa5 \
    https://github.com/Interbotix/interbotix_ros_toolboxes/archive/27f7628eb4116e1b5179e6b5a1c44a0f95d0389f.tar.gz /toolboxes.tar.gz
ADD --chmod=644 --checksum=sha256:a7c673db3a21b5539922f58940286adb4431c2b804b06385e48049fce14bb1ef \
    https://github.com/Interbotix/aloha/archive/4fa6b2c4428f5334441a7bee5ab2b2e8071cff93.tar.gz /aloha.tar.gz
ADD --chmod=644 --checksum=sha256:873253fd5db8be497d5582bf2a28ada8319296f6431d701714d2cde99be30c6d \
    https://raw.githubusercontent.com/Interbotix/ModernRobotics/4a3d25ae0a64d6c9c65d78345452155e400efa8e/packages/Python/modern_robotics/__init__.py /modern_robotics/__init__.py
ADD --chmod=644 --checksum=sha256:c0b6325facf156a388169a6d13ac0e8f45b8d10ff8b8c9400097e5f8a0a0bc6f \
    https://raw.githubusercontent.com/Interbotix/ModernRobotics/4a3d25ae0a64d6c9c65d78345452155e400efa8e/packages/Python/modern_robotics/core.py /modern_robotics/core.py
ADD --chmod=644 --checksum=sha256:0d4228fe11f73493872564ba36cd0732edf61fa775f0e56ce368b0841a2e563d \
    https://raw.githubusercontent.com/Interbotix/ModernRobotics/4a3d25ae0a64d6c9c65d78345452155e400efa8e/packages/Python/modern_robotics/__version__.py /modern_robotics/__version__.py
ADD --chmod=644 --checksum=sha256:fceef33c97fed32a270a56069bb45c108e473dfd1642c2648fa84779a9455d88 \
    https://raw.githubusercontent.com/Interbotix/ModernRobotics/4a3d25ae0a64d6c9c65d78345452155e400efa8e/LICENSE /modern_robotics/LICENSE

FROM ${ROS_BASE} AS debs
COPY docker/ros2/jazzy.sh docker/aloha/jazzy-pins.txt docker/aloha/debs.sh /etc/rtb/ros2/
RUN sh /etc/rtb/ros2/debs.sh /debs

FROM ${ROS_BASE} AS pc
RUN --mount=type=bind,from=debs,source=/debs,target=/debs \
    DEBIAN_FRONTEND=noninteractive dpkg -i --force-depends /debs/*.deb && rm -f /etc/ssh/ssh_host_*

FROM pc AS build
COPY --from=interbotix / /get/
COPY rtb/hosts/realtime/rtdev.c /get/
RUN set -e; ws=/home/aloha/interbotix_ws; src=$ws/src; \
    unpack() { mkdir -p "$2"; tar xzf "/get/$1.tar.gz" -C "$2" --strip-components 1; }; \
    unpack core $src/interbotix_ros_core; unpack manipulators $src/interbotix_ros_manipulators; \
    unpack toolboxes $src/interbotix_ros_toolboxes; unpack aloha $src/aloha; \
    unpack workbench $src/interbotix_ros_core/interbotix_ros_xseries/dynamixel_workbench_toolbox; \
    unpack xs_driver $src/interbotix_ros_core/interbotix_ros_xseries/interbotix_xs_driver; \
    rm $src/interbotix_ros_core/interbotix_ros_xseries/COLCON_IGNORE; \
    cd $ws; . /opt/ros/jazzy/setup.sh; touch /get/rviz2Config.cmake; \
    MAKEFLAGS=-j2 colcon build --parallel-workers 3 --event-handlers console_direct- \
        --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DCMAKE_CXX_STANDARD_LIBRARIES=-lyaml-cpp \
            -Drviz2_DIR=/get \
        --packages-select dynamixel_workbench_toolbox interbotix_xs_driver interbotix_xs_msgs interbotix_xs_sdk \
            interbotix_common_modules interbotix_xs_modules interbotix_gravity_compensation \
            interbotix_xsarm_descriptions interbotix_xsarm_control interbotix_xsarm_dual aloha; \
    rm -rf build log; find . -name __pycache__ -prune -exec rm -rf {} +; \
    sed -i 's/astype(np\.float)/astype(float)/' /get/modern_robotics/core.py; \
    gcc -O2 -Wall -Wextra -shared -fPIC -o /get/rtdev.so /get/rtdev.c -ldl -lpthread

FROM pc
# The base's first user, ubuntu, becomes the PC's: Interbotix's guide names none. The login as every arm's PC has it
# (docker/so101.Dockerfile): a password no one can type, a key for the solver, `sudo`.
RUN set -eu; \
    usermod -l aloha -d /home/aloha -m ubuntu; groupmod -n aloha ubuntu; usermod -aG dialout -p '*' aloha; \
    echo 'aloha ALL=(ALL) NOPASSWD: ALL' > /etc/sudoers.d/010_aloha-nopasswd; chmod 440 /etc/sudoers.d/010_aloha-nopasswd; \
    mkdir -p /run/sshd; printf 'UsePAM no\nPasswordAuthentication no\n' > /etc/ssh/sshd_config.d/rtb.conf
COPY --from=build --chown=1000:1000 /home/aloha/interbotix_ws /home/aloha/interbotix_ws
COPY --from=build /get/modern_robotics /usr/local/lib/python3.12/dist-packages/modern_robotics
COPY --from=build /get/rtdev.so /opt/rtb/realtime/rtdev.so
COPY docker/aloha/realsense2_camera /opt/rtb/aloha/ros
COPY docker/aloha/sshd.sh docker/aloha/env.sh /etc/rtb/aloha/
RUN set -eu; \
    chmod 755 /opt/rtb/aloha/ros/lib/realsense2_camera/realsense2_camera_node; \
    printf '%s\n' '. /etc/rtb/aloha/env.sh' "$(cat /home/aloha/.bashrc)" > /home/aloha/.bashrc; \
    ldconfig; \
    su aloha -c '. /etc/rtb/aloha/env.sh; set -e; export PYTHONDONTWRITEBYTECODE=1; ros2 pkg prefix realsense2_camera; \
        python3 -c "import cv2, aloha.robot_utils, interbotix_xs_modules.xs_robot.arm; from cv_bridge.boost import cv_bridge_boost"; \
        cd ~/interbotix_ws/install; if ldd */lib/*/xs_sdk */lib/*/interbotix_gravity_compensation | grep "not found"; then exit 1; fi'
