# LeKiwi's own computer (rtb/robots/lekiwi): LeRobot 0.6.1's LeKiwi host, unmodified, with RTB's launcher and device
# layer. It runs beside the world on the real clock, and a solver's LeKiwiClient meets it as on the robot's Wi-Fi. This is
# the image's base; docker/tree.Dockerfile lays RTB's own files over it.
#
# - LeRobot's environment is built from docker/lekiwi/uv.lock, hashed, on Ubuntu 24.04's Python 3.12. No cache: the wheels
#   uv downloads (PyTorch's among them) would stay in the layer beside it.
# - The account is `pi`, uid 1000, in `dialout` for the servo bus's /dev/ttyACM0; the host name is `raspberrypi` (the kit's
#   `docker_args`). Raspberry Pi OS's, which LeRobot's guide doesn't name: RTB's assumption, which no solver sees.
# - The calibration file LeKiwi's `calibrate` would have written, where LeRobot reads it for `--robot.id=my_awesome_kiwi`
#   (docker/lekiwi/calibration.json, the kit's `calibration()`; tests/test_lekiwi_realtime.py holds the two together).
# - The host's device layer, compiled here from rtb/hosts/realtime/rtdev.c, last: it is one of this base's inputs, so
#   a change to it makes a new base.
ARG ROS_BASE=ros:jazzy-ros-base@sha256:103b6c417973394659af6804d4917cd489b91e5ed22eb7bef263025a3bed2410

FROM ${ROS_BASE} AS rtdev
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
COPY rtb/hosts/realtime/rtdev.c /src/rtdev.c
RUN gcc -O2 -Wall -Wextra -shared -fPIC -o /src/rtdev.so /src/rtdev.c -ldl -lpthread

FROM ${ROS_BASE} AS lerobot
COPY --from=ghcr.io/astral-sh/uv:0.9.10 /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never UV_PYTHON=/usr/bin/python3.12
COPY docker/lekiwi/pyproject.toml docker/lekiwi/uv.lock /opt/lerobot/
RUN UV_PROJECT_ENVIRONMENT=/home/pi/lerobot/.venv uv sync --frozen --no-cache --project /opt/lerobot

FROM ${ROS_BASE}
RUN set -eu; \
    id -u ubuntu | grep -qx 1000; \
    usermod -l pi -d /home/pi -m ubuntu; \
    groupmod -n pi ubuntu; \
    usermod -aG dialout pi
COPY --from=lerobot --chown=1000:1000 /home/pi/lerobot /home/pi/lerobot
COPY docker/lekiwi/calibration.json /etc/rtb/lekiwi/calibration.json
RUN set -eu; \
    cal=/home/pi/.cache/huggingface/lerobot/calibration/robots/lekiwi; \
    install -d -o pi -g pi "$cal"; \
    install -o pi -g pi -m 644 /etc/rtb/lekiwi/calibration.json "$cal/my_awesome_kiwi.json"; \
    chown -R pi:pi /home/pi/.cache; \
    su pi -c '/home/pi/lerobot/.venv/bin/python -c "import lerobot.robots.lekiwi.lekiwi_host, lerobot.cameras.zmq, zmq, cv2"'
COPY --from=rtdev /src/rtdev.so /opt/rtb/realtime/rtdev.so
