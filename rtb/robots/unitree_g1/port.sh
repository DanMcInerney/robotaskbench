#!/bin/sh
# Names the network port the robot is on, for its programs: the end of the cable to its operator's computer, once it is
# plugged in, or this computer's own loopback where the robot is on no network.
[ -e /sys/class/net/eth0 ] || { echo lo; exit; }
n=0
until grep -q '^eth1' /proc/net/route; do  # an address on the port is a route of its own
    n=$((n + 1))
    [ "$n" -le 600 ] || { echo "no cable" >&2; exit 1; }
    sleep 0.05
done
echo eth1
