# The DEXI 3's own computer, a Raspberry Pi: DroneBlocks' ROS 2 programs, unmodified, laid out as their image build
# (DroneBlocks/dexi-os) lays them out, so that their own start-up script finds them. PX4 is not here: it flies the drone
# from the world's container, at the other end of this computer's serial port.
#
# - dexi_bringup (its start.bash and launch file), dexi_offboard, dexi_interfaces, dexi_cpp's telemetry node, and the
#   calibration file of dexi_camera: DroneBlocks', by commit and hash. px4_msgs for PX4 1.16, PX4's.
# - micro_ros_agent, micro-ROS's, with eProsima's agent library at the version its own CMake file asks for. It is built
#   here and not by that file, which would clone it.
# - rosbridge, rosapi and topic_tools: ROS's own packages, from the dated snapshot (docker/dexi3/ros-debs.txt).
# - docker/dexi3/stand-ins, RTB's: packages of the names that DroneBlocks' launch file asks for and this computer has no
#   hardware for. The camera's is a node of RTB's (rtb/robots/dexi3/camera.py, the tree's layer's). The LED strip's and
#   the object detector's hold no program.
#
# `sources` and `debs` are stages of their own so that a build can be given their files from a folder in place of the
# download (`docker build --build-context sources=DIR --build-context debs=DIR`).
ARG ROS_BASE=ros:jazzy-ros-base@sha256:103b6c417973394659af6804d4917cd489b91e5ed22eb7bef263025a3bed2410

FROM scratch AS sources
ADD --checksum=sha256:38d38bc4b8beee2c48135bb8d553f2bd1e8c1792aa10c6d66a187e712e2872ba \
    https://github.com/DroneBlocks/dexi_bringup/archive/ce6fc4cbfb3753ed65de81c27df4150596695a07.tar.gz /dexi_bringup.tar.gz
ADD --checksum=sha256:8f1f872f25952e077e466a0f4aea838995f3e5cd8a5b3c3074a9ec788846a552 \
    https://github.com/DroneBlocks/dexi_offboard/archive/c4227f68ea4f215cb2fbf0061a7006fdf6191a48.tar.gz /dexi_offboard.tar.gz
ADD --checksum=sha256:a9834f5764d382f5361dd33f4daec0d45421f8ff958c122cc84d2d039cee7565 \
    https://github.com/DroneBlocks/dexi_interfaces/archive/8aceac52ff79a4273bc0d8605801f716f1341e2e.tar.gz /dexi_interfaces.tar.gz
ADD --checksum=sha256:94b4569b3c680c02dbbe1f719a5349388d94f46db7b42746346b1d3cdd9dc920 \
    https://github.com/DroneBlocks/dexi_cpp/archive/4927c6cc4b4bdaaa425515662662f2382ae3f30b.tar.gz /dexi_cpp.tar.gz
ADD --checksum=sha256:8862367949b0a6d6de066bcae08762c3c66c125037193cc196d8748c97b542e3 \
    https://github.com/DroneBlocks/dexi_camera/archive/dc524885141a6a61e1c7b17e695ac9f136bfd54e.tar.gz /dexi_camera.tar.gz
ADD --checksum=sha256:2443e7bf980dcd8b529788a7851d6067c0c12f6bee8ccbf891e53284de5be6ab \
    https://github.com/PX4/px4_msgs/archive/392e831c1f659429ca83902e66820d7094591410.tar.gz /px4_msgs.tar.gz
ADD --checksum=sha256:75d245d61d1d619be1fc85208d81b175d6e0c8d9c96f3a919599d1bed404a94e \
    https://github.com/micro-ROS/micro-ROS-Agent/archive/81c801d913ee5a763f200cf26a39b860a2c491e5.tar.gz /micro-ROS-Agent.tar.gz
ADD --checksum=sha256:f9c5a4e8c6ed902cb24bdec33269f85dce5b1023c22267d941acbda800a2bf2a \
    https://github.com/eProsima/Micro-XRCE-DDS-Agent/archive/73622810d984349b80bbac0ef55fc0b694d62222.tar.gz /Micro-XRCE-DDS-Agent.tar.gz

FROM ${ROS_BASE} AS debs
COPY docker/dexi3/ros-debs.txt /
RUN set -eu; mkdir /debs; cd /debs; \
    grep "^$(dpkg --print-architecture) " /ros-debs.txt | while read -r _ sum path; do \
        curl -fsSLO "http://snapshots.ros.org/jazzy/2026-10-05/ubuntu/$path"; echo "$sum  $(basename "$path")" | sha256sum -c; \
    done; \
    apt-get update; apt-get download libdouble-conversion3 libi2c-dev libi2c0 libimagequant0 liblcms2-2 libopenjp2-7 libraqm0 \
        libwebpdemux2 libwebpmux3 python3-bson python3-cbor2 python3-pil python3-tornado python3-ujson

FROM ${ROS_BASE} AS build
COPY --from=debs /debs /debs
RUN dpkg -i /debs/*.deb
COPY --from=sources / /sources
COPY docker/dexi3/stand-ins /home/dexi/dexi_ws/src/
RUN set -eu; cd /home/dexi/dexi_ws/src; for name in dexi_bringup dexi_offboard dexi_interfaces dexi_cpp px4_msgs micro-ROS-Agent; do \
        mkdir "$name"; tar xzf "/sources/$name.tar.gz" -C "$name" --strip-components 1; done; \
    tar xzf /sources/dexi_camera.tar.gz -C dexi_camera --strip-components 1 --wildcards '*/config/picam_3_arducam_768x432.yaml' '*/LICENSE'; \
    mkdir /agent; tar xzf /sources/Micro-XRCE-DDS-Agent.tar.gz -C /agent --strip-components 1
WORKDIR /home/dexi/dexi_ws
# The agent's library, with the settings micro_ros_agent/cmake/SuperBuild.cmake gives it, and the base's own spdlog, whose
# fmt is newer than the library's and formats a streamable type only when told to
ENV CXXFLAGS=-DFMT_DEPRECATED_OSTREAM
RUN set -e; . /opt/ros/jazzy/setup.sh; \
    cmake -S /agent -B /agent/build -DCMAKE_INSTALL_PREFIX="$PWD/install/micro_ros_agent" -DUAGENT_SUPERBUILD=OFF \
        -DUAGENT_USE_SYSTEM_FASTDDS=ON -DUAGENT_USE_SYSTEM_FASTCDR=ON -DUAGENT_USE_SYSTEM_LOGGER=ON -DUAGENT_CED_PROFILE=OFF \
        -DUAGENT_P2P_PROFILE=OFF -DUAGENT_BUILD_EXECUTABLE=OFF -DUAGENT_ISOLATED_INSTALL=OFF; \
    cmake --build /agent/build -j 6; cmake --install /agent/build
RUN set -e; . /opt/ros/jazzy/setup.sh; export MAKEFLAGS=-j6 CMAKE_PREFIX_PATH="$PWD/install/micro_ros_agent:$CMAKE_PREFIX_PATH"; \
    colcon build --executor sequential --packages-select px4_msgs dexi_interfaces dexi_offboard dexi_cpp dexi_bringup \
        micro_ros_agent dexi_camera camera_ros dexi_led dexi_yolo \
        --cmake-args -DBUILD_TESTING=OFF -DMICROROSAGENT_SUPERBUILD=OFF --no-warn-unused-cli; \
    for name in src/*/LICENSE; do cp "$name" "install/$(basename "$(dirname "$name")" | sed s/micro-ROS-Agent/micro_ros_agent/)/"; done; \
    cp /agent/LICENSE install/micro_ros_agent/LICENSE.Micro-XRCE-DDS-Agent
COPY rtb/hosts/realtime/rtdev.c /src/
RUN gcc -O2 -Wall -Wextra -shared -fPIC -o /src/rtdev.so /src/rtdev.c -ldl -lpthread

FROM ${ROS_BASE}
COPY --from=debs /debs /debs
RUN dpkg -i /debs/*.deb && rm -r /debs && usermod -l dexi -d /home/dexi -m ubuntu && groupmod -n dexi ubuntu \
    && mkdir -p /home/dexi/ros2_jazzy && ln -s /opt/ros/jazzy /home/dexi/ros2_jazzy/install && echo cm5 > /etc/dexi-platform \
    && ln -s /opt/rtb/dexi3/dexi-config.yaml /home/dexi/.dexi-config.yaml
COPY --from=build --chown=dexi:dexi /home/dexi/dexi_ws/install /home/dexi/dexi_ws/install
COPY --from=build --chown=dexi:dexi /home/dexi/dexi_ws/src/dexi_bringup /home/dexi/dexi_ws/src/dexi_bringup
# The messages' sources, as the drone's workspace has them: another computer builds its own from these
COPY --from=build --chown=dexi:dexi /home/dexi/dexi_ws/src/dexi_interfaces /home/dexi/dexi_ws/src/dexi_interfaces
COPY --from=build --chown=dexi:dexi /home/dexi/dexi_ws/src/px4_msgs /home/dexi/dexi_ws/src/px4_msgs
COPY --from=build /src/rtdev.so /opt/rtb/realtime/
RUN bash -c '. /home/dexi/ros2_jazzy/install/setup.bash && . /home/dexi/dexi_ws/install/setup.bash && cd /home/dexi/dexi_ws/install \
    && PYTHONDONTWRITEBYTECODE=1 python3 -c "import PIL.Image, px4_msgs.msg, dexi_interfaces.srv, rosbridge_server, rosapi, dexi_bringup" \
    && ! ldd */lib/*.so */lib/*/* 2>/dev/null | grep "not found"'
