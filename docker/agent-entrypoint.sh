#!/bin/sh
# What this computer runs first. A robot on a wired network of its own is found there as on any: ROS 2 uses that network's
# interface, $ROBOT_INTERFACE, and no other (its other one leads to the same robot, and would bring every message twice).
# Any other robot's network drops multicast, so ROS 2 finds the robot by unicast: this writes
# the Fast DDS profile that ROS 2 (rmw_fastrtps) reads at $FASTRTPS_DEFAULT_PROFILES_FILE, with the robot at
# $ROBOT_HOST as its initial peer, from the template /etc/rtb/ros2/fastdds.xml (iRobot's "Middleware Config",
# create3_docs). Then it runs what was asked.
#
# A robot's programs are each a participant of ROS 2's, at a port of its own, and Fast DDS asks an address's first four
# only: `maxInitialPeersRange` has it ask 32, as many as a robot with a dozen programs could need.
#
# ROS 2's participant sends no message over 1,400 bytes, as the robot's side does not, by
# `fastdds.max_message_size`, which leaves what it takes in at 65,500.
#
# A camera's picture comes as 700 messages at once, and one that is lost loses it whole. Linux holds a quarter of a
# picture for a program that doesn't ask for more, so a computer busy for a millisecond lost most of them. This asks for
# the room of a few pictures. Linux gives up to net.core.rmem_max (`rtb doctor` looks at it).
UDP='<type>UDPv4</type><receiveBufferSize>4194304</receiveBufferSize>'
if [ -n "$ROBOT_INTERFACE" ] && [ -n "$FASTRTPS_DEFAULT_PROFILES_FILE" ]; then
    mkdir -p "$(dirname "$FASTRTPS_DEFAULT_PROFILES_FILE")"
    cat > "$FASTRTPS_DEFAULT_PROFILES_FILE" <<EOF
<?xml version="1.0" encoding="UTF-8" ?>
<profiles xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">
    <transport_descriptors><transport_descriptor>
        <transport_id>cable</transport_id>$UDP
        <interfaceWhiteList><interface>$ROBOT_INTERFACE</interface></interfaceWhiteList>
    </transport_descriptor></transport_descriptors>
    <participant profile_name="cable" is_default_profile="true"><rtps>
        <userTransports><transport_id>cable</transport_id></userTransports>
        <useBuiltinTransports>false</useBuiltinTransports>
    </rtps></participant>
</profiles>
EOF
elif [ -n "$ROBOT_HOST" ] && [ -n "$FASTRTPS_DEFAULT_PROFILES_FILE" ]; then
    mkdir -p "$(dirname "$FASTRTPS_DEFAULT_PROFILES_FILE")"
    sed "s|\${ROBOT_HOST}|$ROBOT_HOST|g
         s|<type>UDPv4</type>|$UDP<maxInitialPeersRange>32</maxInitialPeersRange>|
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
