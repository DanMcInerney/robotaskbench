#!/bin/sh
# The robot's login: the distribution's sshd as root, as on the Pi, with this episode's keys. The harness
# gives the agent /run/rtb-login/id_ed25519 and the host's public key.
set -e
ssh-keygen -q -t ed25519 -N "" -f /etc/ssh/ssh_host_ed25519_key
mkdir -p -m 700 /run/rtb-login
ssh-keygen -q -t ed25519 -N "" -f /run/rtb-login/id_ed25519
install -o pi -g pi -m 700 -d /home/pi/.ssh
install -o pi -g pi -m 600 /run/rtb-login/id_ed25519.pub /home/pi/.ssh/authorized_keys
install -m 600 /etc/ssh/ssh_host_ed25519_key.pub /run/rtb-login/host_key.pub
touch /run/rtb-login/ready
exec /usr/sbin/sshd -D -e
