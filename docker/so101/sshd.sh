#!/bin/sh
# The SO-101's PC's sshd, with this episode's keys (docker/so101.Dockerfile; rtb/robots/so101/realtime.py's `SSHD`), as
# docker/b601/sshd.sh starts the B601's: a host key and the solver's key, made at each start in the PC's own /run, so no
# image holds one and no two episodes share one. `ready` once both are written, just before sshd starts.
set -e
ssh-keygen -q -t ed25519 -N "" -f /etc/ssh/ssh_host_ed25519_key
mkdir -p -m 700 /run/rtb-login
ssh-keygen -q -t ed25519 -N "" -f /run/rtb-login/id_ed25519
install -o lerobot -g lerobot -m 700 -d /home/lerobot/.ssh
install -o lerobot -g lerobot -m 600 /run/rtb-login/id_ed25519.pub /home/lerobot/.ssh/authorized_keys
install -m 600 /etc/ssh/ssh_host_ed25519_key.pub /run/rtb-login/host_key.pub
touch /run/rtb-login/ready
exec /usr/sbin/sshd -D -e
