#!/bin/sh
# Hello Robot's files (sources.txt beside this) into the folder named, each from its repository's pinned commit on GitHub:
# one by one, since the robot's descriptions beside them are 200 MB. Fails unless every file is the one pinned.
set -eu
list="$(dirname "$0")/sources.txt"
mkdir -p "$1"
sed -n 's/^# commit: //p' "$list" | while read -r repo commit; do
    grep -v '^#' "$list" | sed -n "s|^[0-9a-f]*  $repo/||p" | while read -r path; do
        printf 'url = "https://raw.githubusercontent.com/hello-robot/%s/%s/%s"\noutput = "%s/%s/%s"\n' \
            "$repo" "$commit" "$path" "$1" "$repo" "$path"
    done
done | curl -fsSL --create-dirs --parallel --parallel-max 8 --retry 3 -K -
grep -v '^#' "$list" | (cd "$1" && sha256sum --quiet --strict -c -)
