#!/bin/sh
# `debs.sh FOLDER`: the packages ALOHA's computer adds to its base, as files. OpenCV's ask for build files, graphics
# drivers and map data that nothing here loads: those are left out.
set -eu
here=$(dirname "$0")
sh "$here/jazzy.sh"  # points apt at the pins' snapshot of the ROS 2 packages
arch=$(dpkg --print-architecture)
col=3; [ "$arch" = arm64 ] || col=2
apt-get update
mkdir -p "$1/partial"
# shellcheck disable=SC2046
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends --download-only -o Dir::Cache::archives="$1" \
    openssh-server iproute2 sudo python3-transforms3d \
    $(awk -v c="$col" '/^ros-/ {print $1 "=" $c}' "$here/jazzy-pins.txt")
cd "$1"
rm -rf partial lock ./*-dev_*.deb
for p in iso-codes proj-data libllvm20 mesa-libgallium libegl-mesa0 libgbm1 libgl1-mesa-dri libglx-mesa0 libdrm-amdgpu1 \
    libsensors-config libsensors5 libvulkan1 libwayland-client0 libxcb-present0 libxshmfence1 libxxf86vm1 \
    libopencv-superres406t64 libopencv-videostab406t64 libtiffxx6 libwebpdecoder3 libwebpdemux2; do
    rm -f "${p}"_*.deb
done
