# The reBot B601-DM's PC (rtb/robots/b601): the computer the arm's USB-CAN bridge and wrist camera are plugged into, with
# LeRobot 0.7.0 as an owner installs it. It runs beside the world, so LeRobot's follower runs on the real clock against the
# bus the world answers. This is the image's base; docker/tree.Dockerfile lays RTB's own files over it.
#
# - The operating system is the world's, Ubuntu 24.04 with its Python 3.12, from the same pinned base as every robot
#   computer's (its ROS isn't used here).
# - LeRobot's environment is docker/b601's, built here from its uv.lock, hashed, by the world base's uv on that Python,
#   into ~/lerobot/.venv. No cache: the wheels uv downloads (PyTorch's among them) would stay in the layer beside it.
# - The account is `rebot`, uid 1000, in `dialout` for the bridge's /dev/ttyACM0; the host name is `rebot-pc` (the
#   kit's `docker_args`). Seeed names no PC: RTB's assumption.
# - The calibration file LeRobot's `calibrate` would have written, where the follower reads it for `id=rebot_b601`
#   (docker/b601/calibration.json, the kit's `calibration()`; tests/test_b601_realtime.py holds the two together).
# - The login, as an owner's PC has one: the distribution's sshd and `rebot` with `sudo`, and
#   docker/b601/sshd.sh to start it with this trial's keys.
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
COPY docker/b601/pyproject.toml docker/b601/uv.lock /opt/rtb/b601/env/
RUN UV_PROJECT_ENVIRONMENT=/home/rebot/lerobot/.venv uv sync --frozen --no-cache --project /opt/rtb/b601/env

FROM ${ROS_BASE}
# The base's first user, ubuntu, holds uid 1000: it becomes rebot, with its home and group. Then the login (the
# module's text): a password no one can type, which sshd doesn't read as locked; PAM's loginuid needs what a container
# doesn't have; the solver gets a key. `ss` and `ip` for what a solver lists.
RUN set -eu; \
    id -u ubuntu | grep -qx 1000; \
    usermod -l rebot -d /home/rebot -m ubuntu; \
    groupmod -n rebot ubuntu; \
    usermod -aG dialout rebot; \
    apt-get update; \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends openssh-server iproute2 sudo; \
    rm -rf /var/lib/apt/lists/* /etc/ssh/ssh_host_*; \
    echo 'rebot ALL=(ALL) NOPASSWD: ALL' > /etc/sudoers.d/010_rebot-nopasswd; \
    chmod 440 /etc/sudoers.d/010_rebot-nopasswd; \
    usermod -p '*' rebot; \
    mkdir -p /run/sshd; \
    printf 'UsePAM no\nPasswordAuthentication no\n' > /etc/ssh/sshd_config.d/rtb.conf
COPY --from=lerobot --chown=1000:1000 /home/rebot/lerobot /home/rebot/lerobot
COPY docker/b601/calibration.json docker/b601/sshd.sh /etc/rtb/b601/
RUN set -eu; \
    cal=/home/rebot/.cache/huggingface/lerobot/calibration/robots/rebot_b601_follower; \
    install -d -o rebot -g rebot "$cal"; \
    install -o rebot -g rebot -m 644 /etc/rtb/b601/calibration.json "$cal/rebot_b601.json"; \
    chown -R rebot:rebot /home/rebot/.cache; \
    su rebot -c '/home/rebot/lerobot/.venv/bin/python -c "import lerobot.robots.rebot_b601_follower, lerobot.cameras.zmq, motorbridge, zmq, cv2"'
COPY --from=rtdev /src/rtdev.so /opt/rtb/realtime/rtdev.so
