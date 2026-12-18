# RTB's own code, as the one last layer of each of its eight images (rtb/install/images.py). An image's base (docker/<name>.Dockerfile) holds everything else and changes only when a pin, a lock
# file or its Dockerfile does; this file lays the tree's files over it and nothing more, so a changed line of RTB's code
# makes one new layer of a few megabytes, in seconds, where it used to make 396 MB of them (measured 28 November 2026:
# every layer after the world image's `COPY rtb rtb`, of which 7 MB was code).
#
#     docker build -f docker/tree.Dockerfile --target world --build-arg BASE=rtb-world-base:<arch>-<key> \
#         --build-arg RTB_TREE=<tree> -t rtb-world:<tree> .
#
# Each image is two stages: `<name>-files`, FROM scratch, puts the files where the image has them, and `<name>`, FROM
# the base, takes them in one COPY, which is the image's one layer of RTB's. No stage runs anything: a RUN here would
# be a second layer, and would need the base's programs to build. What must be compiled or checked against a base (the
# real-time host's rtdev.so, the Pupper's launch table) is made in that base, from files its key hashes
# (`images.INPUTS`). A COPY copies as root whatever the base's USER is, as the files were root's before.
#
# BASE has a default only so that the stages a build doesn't target still parse.
ARG BASE=scratch

# ---------------------------------------------------------------------------------------------------------- world
# The simulator and the referee: the package, the cases and worlds, the tests' fixtures (the world lane runs a test
# item here, rtb/testing/world_lane.py) and the committed reference times (a case's limit and the result's
# `reference_time_s` are the host's, rtb/core/reference_time.py); and what a firmware build's key hashes
# (docker/world.Dockerfile's stages and firmware/'s sources, rtb/kits/firmware_build.py; docker/qemu.Dockerfile for the
# emulator's, rtb/hosts/x86.py), so an episode here computes the key its record names and runs the base's own build of
# that key.
FROM scratch AS world-files
COPY rtb /rtb/rtb
COPY cases /rtb/cases
COPY worlds /rtb/worlds
COPY suites /rtb/suites
COPY third_party /rtb/third_party
COPY tests/fixtures /rtb/tests/fixtures
COPY tests/baselines /rtb/tests/baselines
COPY firmware /rtb/firmware
COPY docker/world.Dockerfile docker/qemu.Dockerfile /rtb/docker/
COPY docker/pupper/launch/launch.json /rtb/docker/pupper/launch/launch.json

FROM ${BASE} AS world
COPY --from=world-files / /
# The tree this image holds (`seal.build` gives it): there's no git here, and every result names it
# (rtb/core/provenance.py). It is the image's tag too.
ARG RTB_TREE=
ENV RTB_TREE=${RTB_TREE}

# --------------------------------------------------------------------------------------------------------- render
# The accelerated GPU Filament renderer: identical RTB tree layer over `rtb-render-base` (the ~6 MB patched
# Filament extension layered over `rtb-world-base`, docker/render.Dockerfile).
FROM scratch AS render-files
COPY rtb /rtb/rtb
COPY cases /rtb/cases
COPY worlds /rtb/worlds
COPY suites /rtb/suites
COPY third_party /rtb/third_party
COPY tests/fixtures /rtb/tests/fixtures
COPY tests/baselines /rtb/tests/baselines
COPY firmware /rtb/firmware
COPY docker/world.Dockerfile docker/qemu.Dockerfile /rtb/docker/
COPY docker/pupper/launch/launch.json /rtb/docker/pupper/launch/launch.json

FROM ${BASE} AS render
COPY --from=render-files / /
ARG RTB_TREE=
ENV RTB_TREE=${RTB_TREE}

# ---------------------------------------------------------------------------------------------------------- agent
# The solver's box (rtb/box/): what every container of it starts with, and nothing else of RTB's. No case, world,
# referee or reference, and none of RTB's code but the task channel's command (rtb/box/rtb_task.py), which a trial
# puts into every box as it makes it, whatever its image: this image has it too, so that a tool's container started
# from it by hand (the test bed's `attach`, rtb/trial/bed.py) has it in its path as a box does.
FROM scratch AS agent-files
COPY --chmod=755 docker/agent-entrypoint.sh /opt/robot/entrypoint.sh
COPY --chmod=755 rtb/box/rtb_task.py /usr/local/bin/rtb-task

FROM ${BASE} AS agent
COPY --from=agent-files / /

# ---------------------------------------------------------------------------------------------------------- proxy
FROM scratch AS proxy-files
COPY docker/tinyproxy.conf /etc/tinyproxy/tinyproxy.conf
COPY docker/tinyproxy-home.conf /etc/tinyproxy/home.conf
COPY docker/proxy-allow /etc/tinyproxy/allow

FROM ${BASE} AS proxy
COPY --from=proxy-files / /

# ------------------------------------------------------------------------------------------- the robots' computers
# A robot's computer's layer is written from its manifest (rtb/robots/<robot>/robot.yaml's `computer: files`) by
# rtb/install/images.py's `robot_layer`, in the same two stages: the real-time host's launcher
# (rtb/hosts/realtime/launcher.py, beside the rtdev.so its base compiled) and what its manifest names, such as its
# camera's stand-in, which reads the world's pictures from the ring.
