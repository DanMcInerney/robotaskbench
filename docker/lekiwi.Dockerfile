# LeKiwi's own computer on the real-time host: LeRobot 0.6.1's own LeKiwi host, unmodified, with the host's launcher and device layer. A
# robot image of its own, run as the robot's container beside the world's, so the host runs on the real clock and a
# solver's LeKiwiClient meets it on the episode's network as on the robot's Wi-Fi. This file is the image's base
# (rtb/install/images.py), built with the repository as its context and the world's base, built first, as the build
# context `world`; the tree's layer (docker/tree.Dockerfile's `lekiwi`) brings RTB's own files, and
# `seal.build("lekiwi")` makes both (rtb/live/seal.py's ROBOT_IMAGES).
#
# - LeRobot's environment is hosts/lekiwi's, the one the world image builds from its uv.lock, hashed, on the same Ubuntu
#   24.04 and Python 3.12: copied from there, so one build of it, the same bytes in both.
# - The account is `pi`, uid 1000, in `dialout` for the servo bus's /dev/ttyACM0; the host name is `raspberrypi` (the kit's
#   `docker_args`). Raspberry Pi OS's, which LeRobot's guide doesn't name: RTB's assumption, which no solver sees.
# - The calibration file LeKiwi's `calibrate` would have written, where LeRobot reads it for `--robot.id=my_awesome_kiwi`
#   (docker/lekiwi/calibration.json, the kit's `calibration()`; tests/test_lekiwi_realtime.py holds the two together).
# - The cameras' stand-in, rtb/kits/lekiwi_feed.py, is /opt/rtb/lekiwi/feed.py, and the host's launcher
#   /opt/rtb/realtime/launcher.py: the tree's layer's.
# - The host's device layer, compiled here from rtb/hosts/realtime/rtdev.c, last: it is one of this base's inputs, so
#   a change to it makes a new base.
ARG ROS_BASE=ros:jazzy-ros-base@sha256:103b6c417973394659af6804d4917cd489b91e5ed22eb7bef263025a3bed2410

FROM ${ROS_BASE} AS rtdev
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
COPY rtb/hosts/realtime/rtdev.c /src/rtdev.c
RUN gcc -O2 -Wall -Wextra -shared -fPIC -o /src/rtdev.so /src/rtdev.c -ldl -lpthread

FROM ${ROS_BASE}
COPY --from=world /rtb/hosts/lekiwi/.venv /rtb/hosts/lekiwi/.venv
COPY docker/lekiwi/calibration.json /etc/rtb/lekiwi/calibration.json
RUN set -eu; \
    id -u ubuntu | grep -qx 1000; \
    usermod -l pi -d /home/pi -m ubuntu; \
    groupmod -n pi ubuntu; \
    usermod -aG dialout pi; \
    cal=/home/pi/.cache/huggingface/lerobot/calibration/robots/lekiwi; \
    install -d -o pi -g pi "$cal"; \
    install -o pi -g pi -m 644 /etc/rtb/lekiwi/calibration.json "$cal/my_awesome_kiwi.json"; \
    chown -R pi:pi /home/pi/.cache; \
    su pi -c '/rtb/hosts/lekiwi/.venv/bin/python -c "import lerobot.robots.lekiwi.lekiwi_host, lerobot.cameras.zmq, zmq, cv2"'
COPY --from=rtdev /src/rtdev.so /opt/rtb/realtime/rtdev.so
