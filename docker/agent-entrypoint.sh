#!/bin/sh
# What this computer runs first. Its robot's network drops multicast, so ROS 2 finds the robot by unicast: this writes
# the Fast DDS profile that ROS 2 (rmw_fastrtps) reads at $FASTRTPS_DEFAULT_PROFILES_FILE, with the robot at
# $ROBOT_HOST as its initial peer, from the template /etc/rtb/ros2/fastdds.xml (iRobot's "Middleware Config",
# create3_docs). Then it runs what was asked.
#
# ROS 2's participant sends no message over 1,400 bytes, as the robot's side does not, by
# `fastdds.max_message_size`, which leaves what it takes in at 65,500.
if [ -n "$ROBOT_HOST" ] && [ -n "$FASTRTPS_DEFAULT_PROFILES_FILE" ]; then
    mkdir -p "$(dirname "$FASTRTPS_DEFAULT_PROFILES_FILE")"
    sed "s|\${ROBOT_HOST}|$ROBOT_HOST|g
         s|</rtps>|<propertiesPolicy><properties><property><name>fastdds.max_message_size</name><value>1400</value></property></properties></propertiesPolicy></rtps>|" \
        /etc/rtb/ros2/fastdds.xml > "$FASTRTPS_DEFAULT_PROFILES_FILE"
fi
# A robot's login key and its host key, where there are any for this computer: ssh wants them in ~/.ssh, as its
# owner's alone.
KEYS=/run/rtb/login
if [ -f "$KEYS/id_ed25519" ]; then
    (umask 077 && mkdir -p "$HOME/.ssh" && cp "$KEYS/id_ed25519" "$KEYS/known_hosts" "$HOME/.ssh/")
fi
if [ $# -eq 0 ]; then
    set -- bash
fi
exec "$@"
