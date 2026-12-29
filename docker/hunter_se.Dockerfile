# The AgileX Hunter SE's own computer on the real-time host: AgileX's ROS 2 driver, unmodified, and the drivers of the lidar
# and the GPS receiver fitted to it, over RTB's stand-ins for the chassis and the two instruments.
#
# - hunter_base_node, AgileX's (hunter_ros2, with ugv_sdk under it), built by their own CMakeLists.txt from the files
#   docker/hunter_se/agilex.sha256 names, each at its commit and checked by its hash. The two repositories' archives hold
#   115 MB of manuals and pictures, and these files are 0.4 MB. demo_hunter_robot is the SDK's own example.
# - rplidar_composition and ublox_gps_node, the ROS 2 drivers of Slamtec's RPLIDAR and u-blox's receivers, as ROS builds
#   them: the packages of the snapshot the world's image pins (docker/ros2/jazzy-pins.txt), each by its hash.
# - chassis (docker/hunter_se/chassis.cpp), RTB's: the chassis's controller, on the CAN bus that canbus.c makes.
# - Intel's camera node's stand-in is the tree's layer's (rtb/kits/realsense_feed.py), on the base's rclpy.
#
# `agilex`, `drivers` and `asio` are stages of their own so that a build can be given their files from a folder in place of
# the download (`docker build --build-context agilex=DIR --build-context drivers=DIR --build-context asio=DIR`).
ARG ROS_BASE=ros:jazzy-ros-base@sha256:103b6c417973394659af6804d4917cd489b91e5ed22eb7bef263025a3bed2410

FROM ${ROS_BASE} AS fetch
ARG AGILEX=https://raw.githubusercontent.com/agilexrobotics
COPY docker/hunter_se/agilex.sha256 /
RUN mkdir /agilex && cd /agilex \
    && awk -v from="${AGILEX}" '{print "url = \"" from "/" $2 "\"\noutput = \"" $2 "\""}' /agilex.sha256 \
        | curl -fsS --retry 3 --create-dirs -K - \
    && sha256sum --quiet -c /agilex.sha256
FROM scratch AS agilex
COPY --from=fetch /agilex /

FROM scratch AS drivers-arm64
ARG POOL=http://snapshots.ros.org/jazzy/2026-10-05/ubuntu/pool/main/r
ADD --checksum=sha256:7c4a834c2ca36610ce54e115ea8880057c28b404214a930010b0d2febe10967d \
    ${POOL}/ros-jazzy-rplidar-ros/ros-jazzy-rplidar-ros_2.1.0-4noble.20260911.135910_arm64.deb /
ADD --checksum=sha256:7bd8ed4fee3e6a6650dd2d01450c866aca9fcb3fd657328101962ddb2a13c373 \
    ${POOL}/ros-jazzy-ublox-gps/ros-jazzy-ublox-gps_2.3.0-4noble.20260916.081041_arm64.deb /
ADD --checksum=sha256:7c5fe32096bd6803ba21b1d46819eb57a235c3d024f8edb78f4d4c31e811f1ce \
    ${POOL}/ros-jazzy-ublox-msgs/ros-jazzy-ublox-msgs_2.3.0-4noble.20260911.132609_arm64.deb /
ADD --checksum=sha256:229327db3103fa30bf583440b6fad2222e26c8463c9024287d50d570071afff6 \
    ${POOL}/ros-jazzy-ublox-serialization/ros-jazzy-ublox-serialization_2.3.0-4noble.20260305.223608_arm64.deb /
ADD --checksum=sha256:4947ab9f9ef30379698469614488fc87525f474b48c73ae1b574f5227ab471e5 \
    ${POOL}/ros-jazzy-diagnostic-updater/ros-jazzy-diagnostic-updater_4.2.7-1noble.20260911.112913_arm64.deb /

FROM scratch AS drivers-amd64
ARG POOL=http://snapshots.ros.org/jazzy/2026-10-05/ubuntu/pool/main/r
ADD --checksum=sha256:4872c548067076fb5e120c8709a3b5a593dd3a6cc0eca9ae29ac8f2643053715 \
    ${POOL}/ros-jazzy-rplidar-ros/ros-jazzy-rplidar-ros_2.1.0-4noble.20260911.143221_amd64.deb /
ADD --checksum=sha256:9fb721a5b999b2f520a76a2301c20c78bb0ec68187e01bf3a6c571284b1fd64d \
    ${POOL}/ros-jazzy-ublox-gps/ros-jazzy-ublox-gps_2.3.0-4noble.20260915.173910_amd64.deb /
ADD --checksum=sha256:f9d0e14fbc6dea8338580ced386aa6932e99a34f51275396c372118e4f38aa09 \
    ${POOL}/ros-jazzy-ublox-msgs/ros-jazzy-ublox-msgs_2.3.0-4noble.20260911.142210_amd64.deb /
ADD --checksum=sha256:af0a9ebdb2fe46899e3e84feca7f13191829c828714b5d710929752328e6e388 \
    ${POOL}/ros-jazzy-ublox-serialization/ros-jazzy-ublox-serialization_2.3.0-4noble.20260225.230729_amd64.deb /
ADD --checksum=sha256:9c10952df12cfaec78f82d77ff79df79d8c23a07a32b3b78f3a3894a9936698d \
    ${POOL}/ros-jazzy-diagnostic-updater/ros-jazzy-diagnostic-updater_4.2.7-1noble.20260912.163704_amd64.deb /
FROM drivers-${TARGETARCH} AS drivers

FROM scratch AS asio
ADD --checksum=sha256:658e0aa368003d2e7a89e228f652fe7a530de3883f7acd14ec7151470720e8e0 \
    http://archive.ubuntu.com/ubuntu/pool/universe/a/asio/libasio-dev_1.28.1-0.2_all.deb /

FROM ${ROS_BASE} AS build
COPY --from=asio / /asio
COPY --from=drivers / /drivers
COPY --from=agilex / /agilex
RUN set -eu; dpkg-deb -x /asio/libasio-dev_*.deb /; \
    mkdir -p /out /ws/src; for p in /drivers/*.deb; do dpkg-deb -x "$p" /out; done; \
    for repository in ugv_sdk hunter_ros2; do mv /agilex/$repository/* /ws/src/$repository; done
WORKDIR /ws
RUN . /opt/ros/jazzy/setup.sh && MAKEFLAGS=-j6 colcon build --merge-install --install-base /opt/agilex \
        --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
    && install -D build/ugv_sdk/bin/demo_hunter_robot /opt/agilex/bin/demo_hunter_robot
COPY docker/hunter_se/canbus.c docker/hunter_se/canbus.h docker/hunter_se/chassis.cpp rtb/hosts/realtime/rtdev.c /src/
RUN set -eu; mkdir -p /out/opt/rtb/hunter /out/opt/rtb/realtime; \
    gcc -O2 -Wall -Wextra -shared -fPIC -o /out/opt/rtb/hunter/canbus.so /src/canbus.c; \
    g++ -std=c++17 -O2 -Wall -Wextra -o /out/opt/rtb/hunter/chassis /src/chassis.cpp; \
    gcc -O2 -Wall -Wextra -shared -fPIC -o /out/opt/rtb/realtime/rtdev.so /src/rtdev.c -ldl -lpthread; \
    cp -r /opt/agilex /out/opt/; cp /ws/src/ugv_sdk/LICENSE /out/opt/agilex/LICENSE.ugv_sdk; \
    cp /ws/src/hunter_ros2/LICENSE /out/opt/agilex/LICENSE.hunter_ros2

FROM ${ROS_BASE}
COPY --from=build /out /
RUN set -e; usermod -aG dialout ubuntu; . /opt/ros/jazzy/setup.sh; . /opt/agilex/setup.sh; \
    if ldd /opt/agilex/lib/hunter_base/hunter_base_node /opt/ros/jazzy/lib/rplidar_ros/rplidar_composition \
            /opt/ros/jazzy/lib/ublox_gps/ublox_gps_node /opt/rtb/hunter/chassis | grep 'not found'; then exit 1; fi; \
    PYTHONDONTWRITEBYTECODE=1 python3 -c "import rclpy, sensor_msgs.msg"
