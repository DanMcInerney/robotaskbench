#!/bin/sh
# The arm's PC's login (rtb/kits/b601_realtime.py; the Pupper's pattern, docker/pupper/sshd.sh): the distribution's sshd
# as root, as on an owner's PC, with this episode's keys. The harness gives the agent /run/rtb-login/id_ed25519 and the
# host's public key.
set -e
ssh-keygen -q -t ed25519 -N "" -f /etc/ssh/ssh_host_ed25519_key
mkdir -p -m 700 /run/rtb-login
ssh-keygen -q -t ed25519 -N "" -f /run/rtb-login/id_ed25519
install -o rebot -g rebot -m 700 -d /home/rebot/.ssh
install -o rebot -g rebot -m 600 /run/rtb-login/id_ed25519.pub /home/rebot/.ssh/authorized_keys
install -m 600 /etc/ssh/ssh_host_ed25519_key.pub /run/rtb-login/host_key.pub
touch /run/rtb-login/ready
exec /usr/sbin/sshd -D -e
