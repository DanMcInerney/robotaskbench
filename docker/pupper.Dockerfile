# The Pupper v3's robot computer: the maker's ROS 2
# workspace, unmodified, built in place for this machine (x86-64, or ARM64 as the robot's own Raspberry Pi is) on the
# world's Ubuntu 24.04 and Jazzy. A robot image of its own,
# run as the robot's container beside the world's, so the world image
# does not grow. Every Pupper episode runs it. This file is the image's base (rtb/install/images.py), built with the
# repository as its context; the tree's layer (docker/tree.Dockerfile's `pupper`) brings RTB's own files, and
# `seal.build("pupper")` makes both (rtb/live/seal.py's ROBOT_IMAGES).
#
# - The layout is the robot's: the user `pi`, the maker's checkout at
#   /home/pi/pupperv3-monorepo with its Git LFS files, the extras the image builder clones in ros2_ws/src/common, and
#   ros2_ws built where it is, with the maker's ros2_ws/build.sh flags, isolated and with --symlink-install, and no
#   tests (BUILD_TESTING=OFF, the design's). The packages the robot's Jazzy deb carries at versions apt no longer has
#   (ros2_control's family, realtime_tools, control_msgs, generate_parameter_library, teleop_twist_joy) are built from
#   source at the deb's versions into an underlay of their own, /opt/rtb/ros2_control/install, sourced after Jazzy's
#   and before the workspace's, where the robot has them in /opt/ros/jazzy. Every pin is in docker/pupper/pins.txt.
# - The build's dependencies: rosdep for build, export and exec dependencies only (its test dependencies would pull
#   apt's newer ros2_control in under the pinned one), from the digest-pinned base's own rosdep cache (17 October 2026;
#   no `rosdep update`, so no live input), and xacro and joy_linux by name (the launch runs them; no package.xml names
#   them). No libcamera and no camera_ros (RTB's camera node stands in: the design's §7). The image keeps all of it, -dev
#   packages too, as the robot keeps what it built with (decision 22: no trim).
# - The launch table: `ros2 launch` is never run. The build evaluates neural_controller's launch.py
#   with its defaults and records each process's command instead of running it (rtb/hosts/ros_launch.py), with
#   launch_ros's parameter files kept by content; tests/test_pupper_image.py compares it with docker/pupper/launch/,
#   so a change of pin shows.
# - The licence lists (docker/pupper/licences.sh, and the Foxglove SDK's crates): a record; no licence fails the build.
# - The check (docker/pupper/check.sh), last, as pi: the checkouts and packages at their pins, no deb of a built
#   package, the table's programs' libraries, plugins and imports, and pi's home all pi's.
# - The real-time host's device layer (rtb/hosts/realtime/rtdev.c, compiled here: one of this base's inputs, as
#   rtb/hosts/ros_launch.py is), after all that, so a change to it rebuilds nothing above; then the login. The host's
#   launcher and RTB's camera node (rtb/kits/ros_camera_feed.py, at /opt/rtb/camera) are the tree's layer's.
#
# RTB's records are in /etc/rtb/pupper: pins.txt and sources.tsv (each built package's version, repository, commit and
# folder), base.txt and added.txt (the base's packages and what the build added), launch/ (launch.json and params/),
# licences/, and the scripts that made and check them. Build jobs: colcon's 4 workers, one make job each (the
# machine's rule: 4 workers or fewer).

# The world's base, pinned by digest (docker/world.Dockerfile's ROS_BASE), with its Jazzy packages from the world's
# dated snapshot (docker/ros2/jazzy.sh, which every apt step here goes through): one operating system for every robot
# computer
ARG ROS_BASE=ros:jazzy-ros-base@sha256:103b6c417973394659af6804d4917cd489b91e5ed22eb7bef263025a3bed2410

FROM ${ROS_BASE} AS pupper-sources
COPY docker/ros2/jazzy.sh docker/ros2/jazzy-pins.txt /etc/rtb/ros2/
RUN sh /etc/rtb/ros2/jazzy.sh git-lfs && git lfs install --system --skip-repo
COPY docker/pupper/pins.txt docker/pupper/sources.sh /etc/rtb/pupper/
RUN sh /etc/rtb/pupper/sources.sh /etc/rtb/pupper/pins.txt /sources

# The Foxglove SDK's crates: libfoxglove.a, which foxglove_bridge links statically, is the prebuilt
# SDK 0.16.5 (its CMake fetches it by SHA-256), the crate foxglove_c; its tag sdk/v0.16.5 has the same Cargo.lock and
# Rust sources as the bridge's pin (measured: `git diff --quiet sdk/v0.16.5 d415091 -- Cargo.lock Cargo.toml c rust`).
# `cargo tree` lists each crate it compiles in, with its licence expression, for this target and foxglove_c's default
# features, with Ubuntu's cargo 1.83 (the SDK's rust-version), the crates fetched by the lockfile's checksums.
FROM ${ROS_BASE} AS pupper-foxglove-crates
COPY docker/ros2/jazzy.sh docker/ros2/jazzy-pins.txt /etc/rtb/ros2/
RUN sh /etc/rtb/ros2/jazzy.sh cargo-1.83
COPY --from=pupper-sources /sources/home/pi/pupperv3-monorepo/ros2_ws/src/common/foxglove-sdk /src/foxglove-sdk
RUN cd /src/foxglove-sdk && export PATH=/usr/lib/rust-1.83/bin:$PATH && cargo tree --locked -p foxglove_c -e normal,build \
        --target "$(rustc -vV | sed -n 's/^host: //p')" --prefix none -f '{p} | {l}' \
    | sed 's/ (\*)$//; s/ (proc-macro)//; s/ | /\t/' | sort -u > /foxglove-crates.tsv \
    && echo "foxglove crates: $(wc -l < /foxglove-crates.tsv)"

FROM ${ROS_BASE}
ARG WORKERS=4
COPY docker/ros2/jazzy.sh docker/ros2/jazzy-pins.txt /etc/rtb/ros2/
# the base's own packages, before anything is added: the licence lists say what the Pupper adds to them
RUN mkdir -p /etc/rtb/pupper && dpkg-query -W -f='${Package}\n' | sort -u > /etc/rtb/pupper/base.txt
# Raspberry Pi OS's first user: pi, uid 1000, in spi, i2c and gpio. The base's own first user,
# ubuntu, holds uid 1000, so it goes, with its home and group.
RUN userdel -r ubuntu \
    && groupadd --system spi && groupadd --system i2c && groupadd --system gpio \
    && useradd --uid 1000 --user-group --create-home --shell /bin/bash --groups spi,i2c,gpio pi
# git-lfs, as the image builder installs it for the checkout; the libraries the build needs that no package.xml names
# (foxglove_bridge's websocketpp and JSON, libcap); and xacro at the world's pinned build
RUN sh /etc/rtb/ros2/jazzy.sh git-lfs libcap-dev libwebsocketpp-dev nlohmann-json3-dev ros-jazzy-xacro \
    && git lfs install --system --skip-repo
COPY --from=pupper-sources --chown=1000:1000 /sources/home/pi /home/pi
COPY --from=pupper-sources /sources/opt/rtb/ros2_control /opt/rtb/ros2_control
COPY --from=pupper-sources /sources/sources.tsv /etc/rtb/pupper/sources.tsv
COPY docker/pupper/pins.txt /etc/rtb/pupper/pins.txt
# rviz2 is a visualisation dependency of the description that the robot's launch never starts. The key database is
# the base's (17 October 2026): a key it cannot resolve fails here.
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive rosdep install --rosdistro jazzy --ignore-src -y --skip-keys rviz2 \
        -t build -t buildtool -t build_export -t buildtool_export -t exec \
        --from-paths $(cut -f5 /etc/rtb/pupper/sources.tsv) \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ros-jazzy-joy-linux \
    && rm -rf /var/lib/apt/lists/* \
    && dpkg-query -W -f='${Package}\n' | sort -u | comm -13 /etc/rtb/pupper/base.txt - > /etc/rtb/pupper/added.txt
# The underlay, a merged prefix as the deb's is, with the maker's flags and no tests; its build tree goes, as the deb
# has none. Each build sees only the folders of the packages it builds (sources.tsv's): a checkout's other packages,
# such as ros2_control's hardware_interface_testing, would otherwise count as dependencies through their test_depend.
WORKDIR /opt/rtb/ros2_control
RUN . /opt/ros/jazzy/setup.sh \
    && MAKEFLAGS=-j1 colcon build --merge-install --parallel-workers ${WORKERS} \
        --base-paths $(awk -F'\t' '$5 ~ "^/opt/rtb/ros2_control/" {print $5}' /etc/rtb/pupper/sources.tsv) \
        --event-handlers console_direct- \
        --cmake-args -DCMAKE_BUILD_TYPE=RelWithDebInfo -DPython3_EXECUTABLE=/usr/bin/python3 -DCMAKE_CXX_FLAGS=-g0 \
            -DBUILD_TESTING=OFF \
    && rm -rf build log
# The workspace, built by pi in its own tree: build.sh's colcon line (which must still be the maker's), with the
# underlay sourced, the launch's packages selected, no tests, and the machine's workers
USER pi
WORKDIR /home/pi/pupperv3-monorepo/ros2_ws
RUN grep -qxF 'colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DPython3_EXECUTABLE=/usr/bin/python3 -DCMAKE_CXX_FLAGS="-g0"' build.sh \
    || { echo "ros2_ws/build.sh's colcon line is not the one this image builds with" >&2; exit 1; }
RUN . /opt/ros/jazzy/setup.sh && . /opt/rtb/ros2_control/install/setup.sh \
    && MAKEFLAGS=-j1 colcon build --symlink-install --parallel-workers ${WORKERS} \
        --base-paths $(awk -F'\t' '$5 ~ "^/home/pi/" {print $5}' /etc/rtb/pupper/sources.tsv) \
        --event-handlers console_direct- \
        --cmake-args -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
            -DPython3_EXECUTABLE=/usr/bin/python3 -DCMAKE_CXX_FLAGS=-g0 -DBUILD_TESTING=OFF
USER root
WORKDIR /
COPY rtb/hosts/ros_launch.py docker/pupper/licences.sh docker/pupper/classify.py docker/pupper/check.sh \
    /etc/rtb/pupper/
# The launch table, under robot.sh's environment for `ros2 launch` (Jazzy's setup, the workspace's, and
# ROS_LOCALHOST_ONLY=1), with the underlay's between them. camera_ros and hailo are absent on purpose (the camera's
# stand-in; the Hailo-8).
RUN bash -c '. /opt/ros/jazzy/setup.bash && . /opt/rtb/ros2_control/install/local_setup.bash \
        && . /home/pi/pupperv3-monorepo/ros2_ws/install/local_setup.bash \
        && ROS_LOCALHOST_ONLY=1 PYTHONDONTWRITEBYTECODE=1 python3 -P /etc/rtb/pupper/ros_launch.py \
            /home/pi/pupperv3-monorepo/ros2_ws/install/neural_controller/share/neural_controller/launch/launch.py \
            /etc/rtb/pupper/launch --absent camera_ros --absent hailo' \
    && rm -rf /root/.ros/log
COPY --from=pupper-foxglove-crates /foxglove-crates.tsv /etc/rtb/pupper/licences/foxglove-crates.tsv
RUN bash /etc/rtb/pupper/licences.sh /etc/rtb/pupper /home/pi/pupperv3-monorepo /opt/rtb/ros2_control/src
# The check, as pi, the checkout's owner, as the robot's checkout is pi's (the maker's provisioning chowns the home to
# pi when it is done): its `git status` stores in .git/lfs the objects of the two debs the monorepo lists in Git LFS but
# keeps as plain blobs, as an owner's first `git status` does on the robot (`git lfs pull` stores them only on some
# runs). Run as root, it left them root's in pi's home.
USER pi
RUN bash -c '. /opt/ros/jazzy/setup.bash && . /opt/rtb/ros2_control/install/local_setup.bash \
        && . /home/pi/pupperv3-monorepo/ros2_ws/install/local_setup.bash \
        && bash /etc/rtb/pupper/check.sh /etc/rtb/pupper'
USER root
# The real-time host's device layer (rtb/hosts/realtime/), built against this image's libc
COPY rtb/hosts/realtime/rtdev.c /opt/rtb/realtime/
RUN gcc -O2 -Wall -Wextra -shared -fPIC -o /opt/rtb/realtime/rtdev.so /opt/rtb/realtime/rtdev.c -ldl -lpthread
# The login: what the maker's provisioning leaves on the robot, an sshd and `pi` with `sudo`
# (Raspberry Pi OS's 010_pi-nopasswd). `pi` gets a password no one can type, which sshd doesn't read as locked; PAM's
# loginuid needs what a container doesn't have; the agent gets a key. `ss` and `ip` for what a solver lists.
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends openssh-server iproute2 sudo \
    && rm -rf /var/lib/apt/lists/* /etc/ssh/ssh_host_* \
    && echo 'pi ALL=(ALL) NOPASSWD: ALL' > /etc/sudoers.d/010_pi-nopasswd && chmod 440 /etc/sudoers.d/010_pi-nopasswd \
    && usermod -p '*' pi && mkdir -p /run/sshd \
    && printf 'UsePAM no\nPasswordAuthentication no\n' > /etc/ssh/sshd_config.d/rtb.conf
COPY docker/pupper/sshd.sh /etc/rtb/pupper/sshd.sh
# The maker's environment for a login (§8.1), in a file a one-off command can source, and from ~/.bashrc as the maker's
# provisioning has it
COPY docker/pupper/ros2-login.sh /home/pi/.bashrc.d/ros2.sh
RUN echo '. ~/.bashrc.d/ros2.sh' >> /home/pi/.bashrc && chown -R pi:pi /home/pi/.bashrc.d
# The camera: RTB's node in camera_ros's camera_node's place (rtb/kits/ros_camera_feed.py) and,
# beside it, the ring it reads the world's pictures from (rtb/kits/picture_ring.py), are the tree's layer's
# (docker/tree.Dockerfile). The node's JPEG is Pillow's, which the image above already has (Ubuntu's python3-pil): the
# check fails the build, by the import's name, if a change of pin drops it. (Until 29 November 2026 the build also ran
# the node's `--help` here; the node is no longer in this image when it builds, and the Pupper's camera tests start it.)
RUN bash -c '. /opt/ros/jazzy/setup.bash && PYTHONDONTWRITEBYTECODE=1 python3 -c "import PIL.Image, rclpy, sensor_msgs.msg"'
