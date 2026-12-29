#!/bin/sh
# Stands the robot up at power-on, as its owner does with the gamepad: Unitree's own example client asks for the stand
# (mode 4), waits for it, then for the decoupled whole-body controller (mode 506). stand.sh INTERFACE
set -eu
ask() { g1_loco_client_example --network_interface="$1" --set_fsm_id="$2"; }
mode() { g1_loco_client_example --network_interface="$1" --get_fsm_id | sed -n 's/.*current fsm_id: *//p'; }
for want in 4 506; do
    n=0
    until [ "$(mode "$1")" = "$want" ]; do
        n=$((n + 1))
        [ "$n" -le 30 ] || { echo "not in mode $want" >&2; exit 1; }
        ask "$1" "$want" > /dev/null
        sleep 0.5
    done
    [ "$want" = 506 ] || sleep 2  # its stand is a 2 s move (config.yaml's FixStand)
done
