# The SO-101 follower arm's PC (rtb/robots/so101): the computer the arm's serial bus adapter and wrist camera are plugged
# into, with LeRobot 0.6.1 as an owner installs it. It runs beside the world, so LeRobot's follower runs on the real clock
# against the bus the world answers. This is the image's base; docker/tree.Dockerfile lays RTB's own files over it.
#
# - LeRobot's environment is LeKiwi's, LeRobot 0.6.1 with its Feetech and zmq parts (docker/lekiwi/uv.lock), where an
#   owner's is, ~/lerobot/.venv.
# - The account is `lerobot`, uid 1000, in `dialout` for the bus adapter's /dev/ttyACM0; the host name is `so101-pc`
#   (the kit's `docker_args`). LeRobot's SO-101 guide names no PC: RTB's assumption.
# - The calibration file LeRobot's `calibrate` would have written, where the follower reads it for
#   `id=my_awesome_follower_arm` (docker/so101/calibration.json, the kit's `calibration()`;
#   tests/test_so101_realtime.py holds the two together).
# - The login, as an owner's PC has one: the distribution's sshd and `lerobot` with `sudo`, and docker/so101/sshd.sh to
#   start it with this trial's keys.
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
RUN UV_PROJECT_ENVIRONMENT=/home/lerobot/lerobot/.venv uv sync --frozen --no-cache --project /opt/lerobot

FROM ${ROS_BASE}
# The base's first user, ubuntu, holds uid 1000: it becomes lerobot, with its home and group. Then the login (the
# module's text): a password no one can type, which sshd doesn't read as locked; PAM's loginuid needs what a container
# doesn't have; the solver gets a key. `ss` and `ip` for what a solver lists.
RUN set -eu; \
    id -u ubuntu | grep -qx 1000; \
    usermod -l lerobot -d /home/lerobot -m ubuntu; \
    groupmod -n lerobot ubuntu; \
    usermod -aG dialout lerobot; \
    apt-get update; \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends openssh-server iproute2 sudo; \
    rm -rf /var/lib/apt/lists/* /etc/ssh/ssh_host_*; \
    echo 'lerobot ALL=(ALL) NOPASSWD: ALL' > /etc/sudoers.d/010_lerobot-nopasswd; \
    chmod 440 /etc/sudoers.d/010_lerobot-nopasswd; \
    usermod -p '*' lerobot; \
    mkdir -p /run/sshd; \
    printf 'UsePAM no\nPasswordAuthentication no\n' > /etc/ssh/sshd_config.d/rtb.conf
COPY --from=lerobot --chown=1000:1000 /home/lerobot/lerobot /home/lerobot/lerobot
COPY docker/so101/calibration.json docker/so101/sshd.sh /etc/rtb/so101/
RUN set -eu; \
    cal=/home/lerobot/.cache/huggingface/lerobot/calibration/robots/so_follower; \
    install -d -o lerobot -g lerobot "$cal"; \
    install -o lerobot -g lerobot -m 644 /etc/rtb/so101/calibration.json "$cal/my_awesome_follower_arm.json"; \
    chown -R lerobot:lerobot /home/lerobot/.cache; \
    su lerobot -c "/home/lerobot/lerobot/.venv/bin/python -c 'import lerobot.robots.so_follower, lerobot.cameras.zmq, scservo_sdk, zmq, cv2'"
COPY --from=rtdev /src/rtdev.so /opt/rtb/realtime/rtdev.so
