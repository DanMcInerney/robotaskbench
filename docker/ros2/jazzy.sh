#!/bin/sh
# A stage's ROS 2 Jazzy packages, for docker/world.Dockerfile: `jazzy.sh PACKAGE...` points apt at the dated snapshot
# of the ROS 2 repository that docker/ros2/jazzy-pins.txt names (in place of the live repository, which keeps one build
# of each package and replaces it at each sync), installs each PACKAGE (a ros-jazzy-* one at its pinned build, which it
# must have; any other as apt has it), and fails unless every pinned package the stage then has is at its build and the
# base's own are all there. A build is this machine's: the pins' amd64 or arm64 column.
set -eu
pins="$(dirname "$0")/jazzy-pins.txt"
arch=$(dpkg --print-architecture)
case "$arch" in
amd64) col=2 ;;
arm64) col=3 ;;
*) echo "jazzy.sh: $pins has no builds for $arch" >&2; exit 1 ;;
esac
snapshot=$(sed -n 's/^# snapshot: //p' "$pins")
# The snapshots' Release files are signed by "ROS Snapshot builder" (read: the 2026-10-05 Release's signature, which
# apt rejects with NO_PUBKEY AD19BAB3CBF125EA under the live repository's key); the key comes from Ubuntu's
# keyserver, checked by its fingerprint.
fpr=4B63CF8FDE49746E98FA01DDAD19BAB3CBF125EA
GNUPGHOME=$(mktemp -d)
export GNUPGHOME
curl -fsSL "https://keyserver.ubuntu.com/pks/lookup?op=get&options=mr&search=0x$fpr" | gpg --dearmor \
    > /usr/share/keyrings/ros-snapshots.gpg
got=$(gpg --show-keys --with-colons /usr/share/keyrings/ros-snapshots.gpg | awk -F: '/^fpr/ {print $10; exit}')
rm -rf "$GNUPGHOME"
if [ "$got" != "$fpr" ]; then
    echo "jazzy.sh: the keyserver's key is $got, not the snapshots' $fpr" >&2
    exit 1
fi
rm -f /etc/apt/sources.list.d/ros2.sources /etc/apt/sources.list.d/ros2-latest.list
key=/usr/share/keyrings/ros-snapshots.gpg
echo "deb [signed-by=$key] http://snapshots.ros.org/jazzy/$snapshot/ubuntu noble main" \
    > /etc/apt/sources.list.d/ros2-snapshot.list

args=""
for p in "$@"; do
    case "$p" in
    ros-jazzy-*)
        v=$(awk -v p="$p" -v c="$col" '$1 == p {print $c}' "$pins")
        if [ -z "$v" ]; then
            echo "jazzy.sh: $p has no $arch build in $pins" >&2
            exit 1
        fi
        args="$args $p=$v" ;;
    *) args="$args $p" ;;
    esac
done
apt-get update
# shellcheck disable=SC2086
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends $args
rm -rf /var/lib/apt/lists/*

grep -v '^#' "$pins" | while read -r p amd64 arm64 where; do
    if [ "$arch" = amd64 ]; then v=$amd64; else v=$arm64; fi
    have=$(dpkg-query -W -f '${db:Status-Abbrev} ${Version}' "$p" 2>/dev/null || true)
    case "$have" in
    "ii  $v") echo "jazzy.sh: $p $v" ;;
    "ii  "*) echo "jazzy.sh: $p is ${have#ii  }, not its pinned $v" >&2; exit 1 ;;
    *) if [ "$where" = base ]; then echo "jazzy.sh: the base's $p is not installed" >&2; exit 1; fi ;;
    esac
done
