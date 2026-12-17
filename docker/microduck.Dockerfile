# The Microduck's own computer on the real-time host: the
# maker's daemons, unmodified, as the world image builds them (its stage microduck-daemons), on the same Ubuntu 24.04 and
# GStreamer, with the host's launcher and device layer. A robot image of its own, run as the robot's container beside the
# world's, so a login on the robot finds the robot's files and none of RTB's world. This file is the image's base
# (rtb/install/images.py), built with the repository as its context and the world's base, built first, as the build
# context `world`; the tree's layer (docker/tree.Dockerfile's `microduck`) brings RTB's own files, and
# `seal.build("microduck")` makes both (rtb/live/seal.py's ROBOT_IMAGES).
#
# - The daemons, their release and policy set, robotd.toml and updater.toml, ONNX Runtime, webrtcsink and mediad's DTLS
#   preload come from the world image, where its stage put them: one build of the maker's code, the same bytes in both.
# - GStreamer is noble's 1.24.2, installed as the world image installs it, with the same plugins kept out, and its registry
#   built for mediad's lookup, so no container starts the plugin scanner.
# - The accounts are the robot's: the group robot and the system users btd, nfcd and mediad, in the world image's order, so
#   their ids match what updaterd's allow list names. The units run as root (`User=root`).
# - The camera's stand-in, rtb/kits/microduck_feed.py, the standard library only, is /opt/rtb/microduck/feed.py, with the
#   ring it reads beside it and the host's launcher at /opt/rtb/realtime/launcher.py: the tree's layer's. The host's device
#   layer is compiled here from rtb/hosts/realtime/rtdev.c, one of this base's inputs.
# - The system bus's socket, /run/dbus/system_bus_socket, is a symlink to the one on the volume, which the world serves
#   (rtb/kits/microduck.py's `RealtimeBus`).
ARG ROS_BASE=ros:jazzy-ros-base@sha256:103b6c417973394659af6804d4917cd489b91e5ed22eb7bef263025a3bed2410

FROM ${ROS_BASE} AS rtdev
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
COPY rtb/hosts/realtime/rtdev.c /src/rtdev.c
RUN gcc -O2 -Wall -Wextra -shared -fPIC -o /src/rtdev.so /src/rtdev.c -ldl -lpthread

FROM ${ROS_BASE}
RUN set -eu; \
    for p in gio va msdk video4linux2 v4l2codecs frei0r ladspa lv2 libvisual ttmlsubs; do \
        echo "path-exclude=/usr/lib/*/gstreamer-1.0/libgst$p.so"; \
    done > /etc/dpkg/dpkg.cfg.d/rtb-gstreamer; \
    apt-get update; \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends gstreamer1.0-tools \
        gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-plugins-bad gstreamer1.0-plugins-ugly \
        gstreamer1.0-nice dbus-x11; \
    rm -rf /var/lib/apt/lists/*; \
    v=$(dpkg-query -W -f '${Version}' libgstreamer1.0-0); \
    case "$v" in 1.24.2-*) ;; *) echo "noble's GStreamer is $v, not 1.24.2" >&2; exit 1 ;; esac
COPY --from=world /opt/robot /opt/robot
COPY --from=world /etc/robot /etc/robot
COPY --from=world /var/lib/robot /var/lib/robot
COPY --from=world /usr/local/lib/gstreamer-1.0 /usr/local/lib/gstreamer-1.0
COPY --from=world /usr/lib/libonnxruntime* /usr/lib/
COPY --from=world /usr/local/lib/libonnxruntime.so /usr/local/lib/
COPY --from=world /opt/rtb/microduck/dtls_p256.so /opt/rtb/microduck/
COPY --from=world /opt/rtb/microduck/licences /opt/rtb/microduck/licences
RUN set -eu; \
    groupadd --system robot; \
    for u in btd nfcd mediad; do useradd --system --no-create-home --gid robot --shell /usr/sbin/nologin "$u"; done; \
    mkdir -p /run/configd /run/updaterd /run/robotd /run/tofd /run/mediad /run/dbus; \
    ln -s /run/rtb/dbus/system_bus_socket /run/dbus/system_bus_socket; \
    ldconfig; \
    export HOME=/root GST_PLUGIN_PATH=/usr/local/lib/gstreamer-1.0; \
    for e in appsrc capsfilter videoflip tee queue webrtcsink appsink valve videorate videoscale videoconvert x264enc \
            h264parse videotestsrc identity webrtcbin rtpgccbwe clocksync errorignore rtph264pay nicesrc nicesink; do \
        gst-inspect-1.0 --exists "$e" || { echo "GStreamer has no $e" >&2; exit 1; }; \
    done; \
    test -s "/root/.cache/gstreamer-1.0/registry.$(uname -m).bin"
COPY --from=rtdev /src/rtdev.so /opt/rtb/realtime/rtdev.so
