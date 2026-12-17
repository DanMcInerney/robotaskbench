# The SO-101 follower arm's PC on the real-time host (rtb/robots/so101/kit.py, rtb/robots/so101/realtime.py): the
# computer the arm's serial bus adapter and wrist camera are plugged into, with LeRobot 0.6.1 installed as an owner
# installs it. A robot image of its own, run as the robot's container beside the world's, so LeRobot's follower
# runs on the real clock against the bus the world answers. This file is the image's base (rtb/install/images.py),
# built with the repository as its context and the world's base, built first, as the build context `world`; the tree's
# layer (docker/tree.Dockerfile) brings RTB's own files from the manifest's `files`.
#
# - The operating system is the world's, Ubuntu 24.04 with its Python 3.12, from the same pinned base as every robot
#   computer's (its ROS isn't used here).
# - LeRobot's environment is hosts/lekiwi's, LeRobot 0.6.1 with its Feetech and zmq parts, the one the world image
#   builds from its uv.lock, hashed: copied from there, so one build of it, the same bytes as LeKiwi's, and nothing
#   fetched. It goes where an owner's is, ~/lerobot/.venv, and its scripts' first lines and its activate scripts are
#   rewritten from the world's path, so nothing in it names where it was built.
# - The account is `lerobot`, uid 1000, in `dialout` for the bus adapter's /dev/ttyACM0; the host name is `so101-pc`
#   (the kit's `docker_args`). LeRobot's SO-101 guide names no PC: RTB's assumption.
# - The calibration file LeRobot's `calibrate` would have written, where the follower reads it for
#   `id=my_awesome_follower_arm` (docker/so101/calibration.json, the kit's `calibration()`;
#   tests/test_so101_realtime.py holds the two together).
# - The login, as an owner's PC has one: the distribution's sshd and `lerobot` with `sudo`, the B601's packages and
#   settings (docker/b601.Dockerfile's login), and docker/so101/sshd.sh to start it with this episode's keys. The
#   packages are the one thing fetched.
# - The camera's feed, rtb/kits/zmq_feed.py, is /opt/rtb/so101/feed.py beside rtb/kits/picture_ring.py, and the host's
#   launcher /opt/rtb/realtime/launcher.py: the tree's layer's.
# - The host's device layer, compiled from rtb/hosts/realtime/rtdev.c with the world's own compiler and copied in
#   last: it is one of this base's inputs, so a change to it makes a new base and rebuilds only that layer.
ARG ROS_BASE=ros:jazzy-ros-base@sha256:103b6c417973394659af6804d4917cd489b91e5ed22eb7bef263025a3bed2410

FROM world AS rtdev
COPY rtb/hosts/realtime/rtdev.c /src/rtdev.c
RUN gcc -O2 -Wall -Wextra -shared -fPIC -o /src/rtdev.so /src/rtdev.c -ldl -lpthread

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
COPY --from=world --chown=1000:1000 /rtb/hosts/lekiwi/.venv /home/lerobot/lerobot/.venv
COPY docker/so101/calibration.json docker/so101/sshd.sh /etc/rtb/so101/
RUN set -eu; \
    venv=/home/lerobot/lerobot/.venv; \
    grep -rlIZ /rtb/hosts/lekiwi/.venv "$venv/bin" | xargs -0 -r sed -i "s|/rtb/hosts/lekiwi/.venv|$venv|g"; \
    sed -i 's/rtb-lekiwi-host/lerobot/g' "$venv"/bin/activate* "$venv/pyvenv.cfg"; \
    if grep -rlI -e /rtb/ -e rtb-lekiwi "$venv/bin" "$venv/pyvenv.cfg"; then exit 1; fi; \
    cal=/home/lerobot/.cache/huggingface/lerobot/calibration/robots/so_follower; \
    install -d -o lerobot -g lerobot "$cal"; \
    install -o lerobot -g lerobot -m 644 /etc/rtb/so101/calibration.json "$cal/my_awesome_follower_arm.json"; \
    chown -R lerobot:lerobot /home/lerobot/.cache; \
    su lerobot -c "$venv/bin/python -c 'import lerobot.robots.so_follower, lerobot.cameras.zmq, scservo_sdk, zmq, cv2'"
COPY --from=rtdev /src/rtdev.so /opt/rtb/realtime/rtdev.so
