# The Stretch 3's own computer on the real-time host: Hello Robot's driver, unmodified, and what it loads.
#
# - stretch_body 0.7.31, Hello Robot's Python driver of the robot's boards and servos, and stretch_ros2's stretch_core and
#   hello_helpers, its ROS 2 node, launch files and helpers: every file pinned by commit and hash (docker/stretch3/sources.txt).
#   With them the robot's own URDF and the small collision meshes stretch_body's self-collision guard reads (stretch_urdf).
# - stretch_ros2 is its `humble` branch's, on Jazzy: Hello Robot's own `jazzy` branch has the same driver (the files of
#   stretch_core differ in nothing but an RViz one, and hello_helpers' are older), and its installer for Ubuntu 24.04 puts it on
#   Jazzy with this base's numpy. The solver's box is Jazzy too, and ROS carries no service or action between the two.
# - The Jazzy and Ubuntu packages it depends on (docker/stretch3/jazzy-pins.txt). Hello Robot's lidar launch starts Slamtec's node
#   from its `sllidar_ros2`; here that name leads to the same node as ROS packages it, `rplidar_ros`.
# - docker/stretch3/standins, RTB's: the Python packages stretch_body imports that neither Ubuntu nor ROS packages, or that
#   it only imports. Each file says what it stands for.
#
# `hello` and `debs` are stages of their own so that a build can be given their files from a folder in place of the
# download (`docker build --build-context hello=DIR --build-context debs=DIR`).
ARG ROS_BASE=ros:jazzy-ros-base@sha256:103b6c417973394659af6804d4917cd489b91e5ed22eb7bef263025a3bed2410

FROM ${ROS_BASE} AS hello-fetched
COPY docker/stretch3/fetch.sh docker/stretch3/sources.txt /etc/rtb/stretch3/
RUN sh /etc/rtb/stretch3/fetch.sh /hello
FROM scratch AS hello
COPY --from=hello-fetched /hello /

FROM ${ROS_BASE} AS debs-fetched
COPY docker/ros2/jazzy.sh docker/stretch3/jazzy-pins.txt /etc/rtb/ros2/
RUN rm -f /etc/apt/apt.conf.d/docker-clean && echo 'APT::Keep-Downloaded-Packages "true";' > /etc/apt/apt.conf.d/keep \
    && sh /etc/rtb/ros2/jazzy.sh python3-serial python3-filelock python3-click python3-meshio ros-jazzy-dynamixel-sdk \
        ros-jazzy-tf-transformations ros-jazzy-control-msgs ros-jazzy-diagnostic-updater ros-jazzy-joint-state-publisher \
        ros-jazzy-xacro ros-jazzy-laser-filters ros-jazzy-rplidar-ros
FROM scratch AS debs
COPY --from=debs-fetched /var/cache/apt/archives/*.deb /

FROM ${ROS_BASE} AS build
COPY docker/stretch3/sources.txt /src/
COPY --from=hello / /src/hello
RUN cd /src/hello && grep -v '^#' /src/sources.txt | sha256sum --quiet --strict -c - \
    && . /opt/ros/jazzy/setup.sh && cd /src && mkdir -p ws/src \
    && cp -r hello/stretch_ros2/stretch_core hello/stretch_ros2/hello_helpers ws/src/ && mkdir ws/src/stretch_core/rviz \
    && cd ws && colcon build --merge-install --install-base /home/hello-robot/ament_ws/install
COPY rtb/hosts/realtime/rtdev.c /src/
RUN gcc -O2 -Wall -Wextra -shared -fPIC -o /src/rtdev.so /src/rtdev.c -ldl -lpthread
COPY docker/stretch3/standins /src/standins
RUN set -eu; py=/out/usr/local/lib/python3.12/dist-packages; share=/out/home/hello-robot/ament_ws/install; \
    mkdir -p $py /out/opt/rtb/realtime /out/opt/hello-robot $share; \
    cp -r /src/hello/stretch_body/body/stretch_body /src/hello/stretch_urdf/stretch_urdf /src/standins/*.py $py/; \
    cp /src/hello/stretch_body/body/LICENSE.md /out/opt/hello-robot/LICENSE.stretch_body.md; \
    cp /src/hello/stretch_urdf/LICENSE.md /out/opt/hello-robot/LICENSE.stretch_urdf.md; \
    cp /src/hello/stretch_ros2/stretch_core/LICENSE.md /out/opt/hello-robot/LICENSE.stretch_ros2.md; \
    cp -r /home/hello-robot/ament_ws/install/. $share/; \
    # the package a calibration would leave this robot's own URDF in: with none there, Hello Robot's launch uses the nominal one
    mkdir -p $share/share/stretch_description; touch $share/share/ament_index/resource_index/packages/stretch_description; \
    mkdir -p $share/share/sllidar_ros2 $share/lib/sllidar_ros2; touch $share/share/ament_index/resource_index/packages/sllidar_ros2; \
    ln -s /opt/ros/jazzy/lib/rplidar_ros/rplidar_composition $share/lib/sllidar_ros2/sllidar_node; \
    cp /src/rtdev.so /out/opt/rtb/realtime/

FROM ${ROS_BASE}
COPY --from=debs / /tmp/debs/
# libboost-dev is headers, which laser_filters' package names and nothing here compiles against
RUN rm -f /tmp/debs/libboost* && dpkg -i --ignore-depends=libboost-dev /tmp/debs/*.deb && rm -r /tmp/debs
COPY --from=build /out /
RUN set -eu; usermod -l hello-robot -d /home/hello-robot ubuntu; groupmod -n hello-robot ubuntu; usermod -aG dialout hello-robot; \
    # the robot's own parameters, in the place its tools keep them; RTB's tree has the files themselves
    here=/home/hello-robot/stretch_user/stretch-se3-3001; mkdir -p $here /home/hello-robot/stretch_user/log /etc/hello-robot; \
    for file in configuration user; do ln -s /opt/rtb/stretch3/stretch_${file}_params.yaml $here/; done; \
    chown -Rh hello-robot: /home/hello-robot; \
    python3 -m compileall -q /usr/local/lib/python3.12/dist-packages
