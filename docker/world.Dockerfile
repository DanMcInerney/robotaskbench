# The base of the simulator's image: everything it holds but RTB's own code, which docker/tree.Dockerfile lays over it
# (rtb/install/images.py). MuJoCo, ROS 2, the robots' models, PX4, the Burger's firmware program, and Vulkan's drivers for
# the cameras.
#
# It builds for the machine it's built on, x86-64 or ARM64 (BuildKit's TARGETARCH and `uname -m` pick what differs: the
# toolchains and libraries fetched, their checksums, the library folders). The firmware program is a 32-bit x86
# one, the board's own word size, which an ARM64 machine runs under QEMU (rtb/hosts/x86.py): there the firmware's
# stage is built for x86-64 all the same, by BuildKit's QEMU in a builder of its own (rtb/kits/firmware_build.py), into
# assets/cache with the emulator, and this image takes it from the cache (`models`) rather than from the stage.

# ROS 2 Jazzy, pinned by digest: ros:jazzy-ros-base as built on 17 October 2026 (Docker Hub moves the tag at each sync)
ARG ROS_BASE=ros:jazzy-ros-base@sha256:103b6c417973394659af6804d4917cd489b91e5ed22eb7bef263025a3bed2410

# The robot models (assets/cache, which version control ignores). `docker build --build-context models=DIR` replaces
# this stage: rtb/install/images.py gives a folder that holds only what this tree's pins name (the robots' models at
# their commits, and on ARM64 the current key's firmware build and QEMU), so an older key's build left in the cache
# is not in the image, and a checkout whose assets/cache is a link, which the build context does not follow, builds.
FROM scratch AS models
COPY assets/cache /

# Native PX4 SITL, the same release on both architectures. Keep the toolchain and source out of the world.
FROM ubuntu:24.04 AS px4-sitl
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential ca-certificates cmake git ninja-build python3-pip python3-dev zip unzip file pkg-config \
    && pip3 install --break-system-packages --no-cache-dir empy==3.3.4 kconfiglib==14.1.0 \
        jinja2==3.1.6 jsonschema==4.26.0 pyros-genmsg==0.5.8 pyyaml==6.0.5 numpy==2.5.5 \
        packaging==26.2 setuptools==80.10.2 toml==0.10.2 future==1.0.0 sympy==1.14.0 \
        pyserial==3.5 nunavut==3.1.1 lxml==6.2.1 requests==2.34.2
RUN git clone --depth 1 --branch v1.16.1 https://github.com/PX4/PX4-Autopilot.git /src \
    && cd /src && test "$(git rev-parse HEAD)" = 94cb2012792b2ae89f0b147cfee53ee31ae550be \
    && git submodule update --init --recursive --depth 1 --jobs 4 src/modules/mavlink/mavlink \
        src/drivers/gps/devices src/lib/events/libevents src/lib/heatshrink/heatshrink \
        src/modules/uxrce_dds_client/Micro-XRCE-DDS-Client \
    && cmake -S . -B build/px4_sitl_default -G Ninja -DCONFIG=px4_sitl_default \
    && cmake --build build/px4_sitl_default -j 6 \
    && cd build/px4_sitl_default && strip bin/px4 \
    && mkdir /stage && cp -a bin etc /src/LICENSE /stage/

# The TurtleBot3 Burger's OpenCR firmware: ROBOTIS's OpenCR board package at tag 1.5.2 and Dynamixel2Arduino at tag
# 0.6.2, unmodified, pinned by tag and commit, built by firmware/opencr/build.sh:
# the ARM reference build by the board package's own recipes with ARM's GCC 5-2016-q2 (the toolchain the board
# package's index names), which must be the image of the burger.opencr ROBOTIS ships for a ROS 2 Burger
# (OpenCR-Binaries' turtlebot3/ROS2/0.2.1) byte for byte. A stage of its own, so the world's base can change without it.
FROM ubuntu:24.04 AS opencr-firmware
ARG OPENCR_TAG=1.5.2
ARG OPENCR_COMMIT=b913ecf538234104dad40019a13d1a009b7f355d
ARG D2A_TAG=0.6.2
ARG D2A_COMMIT=3a54c46425e6076eeb708ec2e7786d8478092951
ARG GCC5=gcc-arm-none-eabi-5_4-2016q2-20160622-linux.tar.bz2
ARG GCC5_SHA256=9910b6b5df12efe564dbb3856bf1599d4c16178a6f28bd8a23c9e5c3edc219e4
ARG OPENCR_UPDATE_SHA256=df13eba4e915c6ab4ed225329c8a02ebd69cd5655675e9d60f72214c4d029518
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates curl git bzip2 python3 gcc g++ gcc-multilib g++-multilib \
    && rm -rf /var/lib/apt/lists/*
RUN git init -q /src/opencr \
    && git -C /src/opencr fetch -q --depth 1 --filter=blob:none https://github.com/ROBOTIS-GIT/OpenCR.git \
        "refs/tags/${OPENCR_TAG}:refs/tags/${OPENCR_TAG}" \
    && test "$(git -C /src/opencr rev-parse "${OPENCR_TAG}^{commit}")" = "${OPENCR_COMMIT}" \
    && git -C /src/opencr sparse-checkout set arduino/opencr_arduino/opencr \
    && git -C /src/opencr checkout -q "${OPENCR_TAG}" \
    && git init -q /src/d2a \
    && git -C /src/d2a fetch -q --depth 1 https://github.com/ROBOTIS-GIT/Dynamixel2Arduino.git \
        "refs/tags/${D2A_TAG}:refs/tags/${D2A_TAG}" \
    && git -C /src/d2a checkout -q "${D2A_TAG}" \
    && test "$(git -C /src/d2a rev-parse HEAD)" = "${D2A_COMMIT}"
RUN curl -fsSL -o /tmp/gcc5.tar.bz2 "https://launchpad.net/gcc-arm-embedded/5.0/5-2016-q2-update/+download/${GCC5}" \
    && echo "${GCC5_SHA256}  /tmp/gcc5.tar.bz2" | sha256sum -c - \
    && mkdir /opt/gcc5 && tar -xjf /tmp/gcc5.tar.bz2 -C /opt/gcc5 --strip-components=1 && rm /tmp/gcc5.tar.bz2 \
    && curl -fsSL -o /tmp/opencr_update.tar \
        https://github.com/ROBOTIS-GIT/OpenCR-Binaries/raw/master/turtlebot3/ROS2/0.2.1/opencr_update.tar.bz2 \
    && echo "${OPENCR_UPDATE_SHA256}  /tmp/opencr_update.tar" | sha256sum -c - \
    && tar -xf /tmp/opencr_update.tar -C /tmp opencr_update/burger.opencr \
    && mv /tmp/opencr_update/burger.opencr /opt/burger.opencr && rm -rf /tmp/opencr_update /tmp/opencr_update.tar
COPY firmware/opencr /rtb/firmware/opencr
COPY firmware/common /rtb/firmware/common
RUN bash /rtb/firmware/opencr/build.sh /src/opencr /src/d2a /opt/gcc5 /opt/burger.opencr /opt/rtb/opencr

# The OpenCR's program and its build's reports, for rtb/robots/turtlebot3/build.py's `build()` (`docker build --target
# opencr-firmware-out -o DIR`): the tests and the bench run it, in this stage's image on Windows
FROM scratch AS opencr-firmware-out
COPY --from=opencr-firmware /opt/rtb/opencr/opencr-rtb /opt/rtb/opencr/report.json /opt/rtb/opencr/link.cmd \
    /opt/rtb/opencr/surface.json /opt/rtb/opencr/layoutparity.json /opt/rtb/opencr/NOTICE /opt/rtb/opencr/COPYING /

# On ROS 2 Jazzy (Ubuntu 24.04, whose Python 3.12 is this project's), for the node of an imported ROS 2 robot, which runs
# here with `rclpy`. The environment is what ROS's setup.bash exports, with both machines' library folders: the loader
# passes over the one that is absent. In three stages, so that only x86-64 builds the firmware.
FROM ${ROS_BASE} AS world-base
# Fast DDS, Jazzy's default, on UDP alone
COPY docker/ros2/fastdds-world.xml /etc/rtb/ros2/fastdds.xml
ENV AMENT_PREFIX_PATH=/opt/ros/jazzy \
    PYTHONPATH=/opt/ros/jazzy/lib/python3.12/site-packages \
    LD_LIBRARY_PATH=/opt/ros/jazzy/lib/x86_64-linux-gnu:/opt/ros/jazzy/lib/aarch64-linux-gnu:/opt/ros/jazzy/lib \
    PATH=/opt/ros/jazzy/bin:${PATH} \
    RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
    FASTRTPS_DEFAULT_PROFILES_FILE=/etc/rtb/ros2/fastdds.xml
# The cameras are drawn through Vulkan (rtb/render/filament.py): by NVIDIA's driver, which its container toolkit brings from
# the host (`graphics`) and which asks for libegl1, or by Mesa's, for an Intel or AMD GPU and for the CPU (lavapipe).
# MuJoCo's own OpenGL is not used.
RUN apt-get update && apt-get install -y --no-install-recommends iproute2 libegl1 libvulkan1 mesa-vulkan-drivers \
    && rm -rf /var/lib/apt/lists/*
ENV MUJOCO_GL=disable NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics
COPY --from=ghcr.io/astral-sh/uv:0.9.10 /uv /usr/local/bin/uv
# uv builds the venv on the system's Python 3.12, the one rclpy is built for
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never UV_PYTHON=/usr/bin/python3.12
WORKDIR /rtb
# Without the `sdks` group: the products' own client libraries in it run in the agent's image, not in this one.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-cache --no-dev --no-install-project
# The project itself, with the dev group (pytest: the world lane runs a test item about the Burger here,
# tests/world_lane.py). uv installs it as hatchling's editable, a .pth that names /rtb and the `rtb` script, which
# hold nothing of the package's own files: an empty package stands in for it here, and the tree's layer brings the real
# one (docker/tree.Dockerfile), so no layer of this image changes with RTB's code.
RUN mkdir rtb && touch rtb/__init__.py README.md \
    && uv sync --frozen --no-cache \
    && rm -r rtb README.md
COPY --from=models / assets/cache

# On x86-64, the firmware program (BuildKit's TARGETARCH picks the stage, and builds the firmware's stage only for this
# one).
FROM world-base AS world-amd64
# the Burger's OpenCR firmware as a Linux program, with its licence (stage opencr-firmware; rtb/robots/turtlebot3/build.py)
COPY --from=opencr-firmware /opt/rtb/opencr/opencr-rtb /opt/rtb/opencr/NOTICE /opt/rtb/opencr/COPYING /opt/rtb/opencr/

# On ARM64, nothing here: the cache (`models`, above) holds the firmware's x86-64 build and QEMU, which runs it
# (seal.build makes them first), and the firmware's stage, an x86-64 one, isn't built for this one.
FROM world-base AS world-arm64

FROM world-${TARGETARCH}
# RTB's code is not here. The tree's layer (docker/tree.Dockerfile's `world`) brings rtb/, the cases, the worlds, the
# tests' fixtures and baselines, and what a firmware build's key hashes (this file and firmware/'s sources,
# rtb/kits/firmware_build.py; docker/qemu.Dockerfile, the emulator's key), and names the tree in RTB_TREE.
COPY --from=px4-sitl /stage/ /opt/rtb/px4/
ENTRYPOINT ["/rtb/.venv/bin/python", "-m", "rtb"]
