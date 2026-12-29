# The Franka Research 3's computer on the real-time host: RTB's stand-in for Franka's control box, and Franka's client.
#
# - fr3_control (docker/franka_fr3/), RTB's: Franka publishes no program that answers its client, so this one does, by
#   Franka's own message definitions (libfranka-common), on ports 1337 (the arm) and 1338 (the hand).
# - libfranka 0.21.3, Franka's own client with its Python binding and its examples, built by its own CMakeLists.txt and
#   unmodified, in /opt/libfranka with every library it needs beyond this base's. An owner has it on a computer of
#   their own. Here it is for RTB's own driving, on a run with no solver, and for the drop-in gate, which copies the
#   folder into the solver's box (tests/test_drop_in.py).
# - The cameras' node is the tree's layer's (rtb/kits/realsense_feed.py), on the base's rclpy.
#
# `franka`, `ros` and `debs` are stages of their own so that a build can be given their files from a folder in place of
# the download (`docker build --build-context franka=DIR --build-context ros=DIR --build-context debs=DIR`).
ARG ROS_BASE=ros:jazzy-ros-base@sha256:103b6c417973394659af6804d4917cd489b91e5ed22eb7bef263025a3bed2410
ARG TARGETARCH

FROM scratch AS franka
ADD --checksum=sha256:3de008ee89e117437517c6c17d8d0117c2174c2cd594b58e50d808a31e0caaf5 \
    https://github.com/frankarobotics/libfranka/archive/85912fe02258d8cb811d3eff1f11e52ce89e3217.tar.gz /libfranka.tar.gz
ADD --checksum=sha256:25a9d7f1203f7452425f266551b47d30ce043a408feee280403dd7d56d6d6772 \
    https://github.com/frankarobotics/libfranka-common/archive/2e090a65e51c94a98f9fc82b6ec3d1aa54d0f85f.tar.gz /libfranka-common.tar.gz

# Pinocchio, which libfranka is built on, and what it needs, from the ROS snapshot whose builds the base's own are
FROM scratch AS ros-arm64
ADD --checksum=sha256:eb9b76af1a931186fcd9d180392e93ed5803c87da649c304f9f8df6a9a10fb89 \
    http://snapshots.ros.org/jazzy/2026-10-05/ubuntu/pool/main/r/ros-jazzy-pinocchio/ros-jazzy-pinocchio_4.1.0-1noble.20260826.043905_arm64.deb /
ADD --checksum=sha256:e3054ebdbaa155749e87a9da9a3be760bb7948e11a7b011f74ef0f3f5eb47169 \
    http://snapshots.ros.org/jazzy/2026-10-05/ubuntu/pool/main/r/ros-jazzy-coal/ros-jazzy-coal_3.0.3-2noble.20260826.004450_arm64.deb /
ADD --checksum=sha256:5156e16407ea0ebdb8686f8255c576680941b4d9a10487253dcfe4ad59768ff4 \
    http://snapshots.ros.org/jazzy/2026-10-05/ubuntu/pool/main/r/ros-jazzy-eigenpy/ros-jazzy-eigenpy_3.13.0-1noble.20260825.203121_arm64.deb /
FROM scratch AS ros-amd64
ADD --checksum=sha256:340107301e1b678819e53f5ca2b30acfe70177b6b52ff177f86607f3129af690 \
    http://snapshots.ros.org/jazzy/2026-10-05/ubuntu/pool/main/r/ros-jazzy-pinocchio/ros-jazzy-pinocchio_4.1.0-1noble.20260826.071113_amd64.deb /
ADD --checksum=sha256:9dba1eee2cb16ee231c6e4ac07b8cf032dd504a7715e19423f14f41cafe4400b \
    http://snapshots.ros.org/jazzy/2026-10-05/ubuntu/pool/main/r/ros-jazzy-coal/ros-jazzy-coal_3.0.3-2noble.20260825.051040_amd64.deb /
ADD --checksum=sha256:7eea8cd4b7e391835add34ba6d551e402dc13b90e049cadb5262cb0b409c0e07 \
    http://snapshots.ros.org/jazzy/2026-10-05/ubuntu/pool/main/r/ros-jazzy-eigenpy/ros-jazzy-eigenpy_3.13.0-1noble.20260825.010420_amd64.deb /
FROM ros-${TARGETARCH} AS ros

FROM ${ROS_BASE} AS debs
RUN apt-get update && mkdir /debs && cd /debs && apt-get download libpoco-dev libpocofoundation80t64 libpoconet80t64 \
        libpcre3 libpcre3-dev libboost1.83-dev libboost-atomic1.83.0 libboost-atomic1.83-dev libboost-filesystem1.83.0 \
        libboost-filesystem1.83-dev libboost-python1.83.0 libboost-python1.83-dev libboost-serialization1.83.0 \
        libboost-serialization1.83-dev libboost-system1.83.0 libboost-system1.83-dev libassimp5 libassimp-dev \
        liboctomap1.9t64 liboctomap-dev libdraco8 libminizip1t64 libpugixml1v5

FROM ${ROS_BASE} AS build
COPY --from=debs /debs /debs
COPY --from=ros / /debs/
# the packages' own files alone: Poco's and Boost's development packages also ask for databases and compilers unused here
RUN set -eu; dpkg --force-depends -i /debs/*.deb; ldconfig
COPY --from=franka / /
RUN mkdir -p /src/libfranka && tar xzf /libfranka.tar.gz -C /src/libfranka --strip-components 1 \
    && tar xzf /libfranka-common.tar.gz -C /src/libfranka/common --strip-components 1
RUN . /opt/ros/jazzy/setup.sh && cmake -S /src/libfranka -B /build/libfranka -DCMAKE_BUILD_TYPE=Release \
        -DGENERATE_PYLIBFRANKA=ON -DCMAKE_INSTALL_PREFIX=/opt/libfranka \
    && cmake --build /build/libfranka -j 6 && cmake --install /build/libfranka
COPY docker/franka_fr3 /src/control
RUN . /opt/ros/jazzy/setup.sh && cmake -S /src/control -B /build/control -DCMAKE_BUILD_TYPE=Release \
        -DFRANKA_COMMON=/src/libfranka/common -DCMAKE_INSTALL_PREFIX=/usr/local \
    && cmake --build /build/control && cmake --install /build/control
COPY rtb/hosts/realtime/rtdev.c /src/
# What runs: Franka's examples and binding beside its library, and beside that each library the final base doesn't have
RUN set -eu; out=/out/opt/libfranka; mkdir -p $out/lib $out/bin $out/examples /out/usr/local/bin /out/opt/rtb/realtime /out/etc/ld.so.conf.d; \
    gcc -O2 -Wall -Wextra -shared -fPIC -o /out/opt/rtb/realtime/rtdev.so /src/rtdev.c -ldl -lpthread; \
    cp /usr/local/bin/fr3_control /out/usr/local/bin/; \
    cp -P /opt/libfranka/lib/libfranka.so* $out/lib/; cp -r /opt/libfranka/include $out/; \
    find /build/libfranka/examples -maxdepth 1 -type f -executable -exec cp {} $out/bin/ \; ; \
    cp /src/libfranka/examples/*.cpp /src/libfranka/examples/*.h /src/libfranka/pylibfranka/examples/*.py $out/examples/; \
    cp -r /src/libfranka/pylibfranka/pylibfranka $out/; cp /opt/libfranka/pylibfranka/*.so $out/pylibfranka/; \
    echo '__version__ = "0.21.3"' > $out/pylibfranka/_version.py; \
    cp /src/libfranka/LICENSE /src/libfranka/NOTICE $out/; \
    export LD_LIBRARY_PATH=/opt/libfranka/lib:/opt/ros/jazzy/lib/$(uname -m)-linux-gnu:/opt/ros/jazzy/lib; \
    for lib in $(ldd /usr/local/bin/fr3_control $out/pylibfranka/*.so $out/bin/* | awk '$2 == "=>" {print $3}' | sort -u); do \
        if dpkg -S "*/$(basename "$(realpath "$lib")")" 2>/dev/null | grep -qE '^(libpoco|libpcre3|libboost|libassimp|liboctomap|libdraco|libminizip|libpugixml|ros-jazzy-(pinocchio|coal|eigenpy|urdfdom))'; then \
            cp -L "$lib" $out/lib/; fi; \
    done; \
    printf '/opt/libfranka/lib\n' > /out/etc/ld.so.conf.d/libfranka.conf

FROM ${ROS_BASE}
COPY --from=build /out /
RUN set -eu; ldconfig; usermod -l franka -d /home/franka -m ubuntu; groupmod -n franka ubuntu; \
    if ldd /usr/local/bin/fr3_control /opt/libfranka/bin/* /opt/libfranka/pylibfranka/*.so | grep 'not found'; then exit 1; fi; \
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/opt/libfranka python3 -c 'import pylibfranka'; \
    bash -c '. /opt/ros/jazzy/setup.bash && PYTHONDONTWRITEBYTECODE=1 python3 -c "import numpy, rclpy, sensor_msgs.msg"'
