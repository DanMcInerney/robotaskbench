#!/bin/sh
# The Pupper v3's sources at their pins (docker/pupper/pins.txt), for docker/pupper.Dockerfile's sources stage:
#
#   sources.sh PINS ROOT
#
# checks each repository out at its commit under ROOT, at the place its line names (ROOT/home/pi/pupperv3-monorepo
# and so on): fetched by the commit itself, so a moved tag or branch cannot move it, with its Git LFS files pulled (each
# checked by its SHA-256, which the commit's pointer names), as the robot's image builder clones with git-lfs
# installed. It fails unless the checkout is that commit, and unless each package the line builds is in the checkout,
# once, at the line's version. It writes ROOT/sources.tsv, one line a built package: its name, its version, the
# repository, the commit, and the package's folder in the image.
set -eu
pins=$1
root=$2
mkdir -p "$root"
: > "$root/sources.tsv"
grep -v '^#' "$pins" | grep . | while read -r name url commit version where packages; do
    case "$where" in
    monorepo) dir=/home/pi/pupperv3-monorepo ;;
    common) dir=/home/pi/pupperv3-monorepo/ros2_ws/src/common/$name ;;
    underlay) dir=/opt/rtb/ros2_control/src/$name ;;
    *) echo "sources.sh: $name goes to $where, which is no place" >&2; exit 1 ;;
    esac
    d=$root$dir
    mkdir -p "$d"
    git -C "$d" init -q
    git -C "$d" remote add origin "$url"
    GIT_LFS_SKIP_SMUDGE=1 git -C "$d" fetch -q --depth 1 origin "$commit"
    GIT_LFS_SKIP_SMUDGE=1 git -C "$d" checkout -q FETCH_HEAD
    head=$(git -C "$d" rev-parse HEAD)
    if [ "$head" != "$commit" ]; then
        echo "sources.sh: $name is at $head, not its pin $commit" >&2
        exit 1
    fi
    if [ -n "$(git -C "$d" lfs ls-files -n)" ]; then
        git -C "$d" lfs pull
        echo "sources.sh: $name: $(git -C "$d" lfs ls-files -n | wc -l) Git LFS files"
    fi
    for pkg in $packages; do
        xmls=$(grep -rlx --include=package.xml "[[:space:]]*<name>$pkg</name>[[:space:]]*" "$d" || true)
        if [ "$(echo "$xmls" | grep -c .)" != 1 ]; then
            echo "sources.sh: $name has $(echo "$xmls" | grep -c .) packages called $pkg, not one" >&2
            exit 1
        fi
        have=$(sed -n 's:.*<version>\(.*\)</version>.*:\1:p' "$xmls" | head -1)
        if [ "$version" != - ] && [ "$have" != "$version" ]; then
            echo "sources.sh: $pkg from $name is $have, not the pin's $version" >&2
            exit 1
        fi
        printf '%s\t%s\t%s\t%s\t%s\n' "$pkg" "$have" "$name" "$commit" "$(dirname "${xmls#"$root"}")" \
            >> "$root/sources.tsv"
    done
done
echo "sources.sh: $(wc -l < "$root/sources.tsv") packages to build"
