# The base of the seal's simulator: everything the world's image holds but RTB's own code, which
# docker/tree.Dockerfile lays over it as one last layer (rtb/install/images.py: this base is named by a hash of what
# goes into it, pulled from a registry where one is configured, and built here otherwise). MuJoCo, ROS 2, the
# Microduck's daemons, LeKiwi's host and the firmware programs, with MuJoCo's renderer for the robot's camera (run it
# with `--gpus all`; rtb/live/seal.py does). The tree's layer brings the referee, the cases and the worlds.
#
# It builds for the machine it's built on, x86-64 or ARM64 (BuildKit's TARGETARCH and `uname -m` pick what differs: the
# toolchains and libraries fetched, their checksums, the library folders). The two firmware programs are 32-bit x86
# programs, the boards' own word size, which an ARM64 machine runs under QEMU (rtb/hosts/x86.py): there the firmware's
# stages are built for x86-64 all the same, by BuildKit's QEMU in a builder of its own (rtb/kits/firmware_build.py), into
# assets/cache with the emulator, and this image takes them from the cache (`models`) rather than from the stages.

# The ROS 2 base of the stages that run ROS's builds (microduck-daemons and the image itself), pinned by digest:
# ros:jazzy-ros-base as built on 17 October 2026 (Docker Hub moves the tag at each sync). Its ROS packages, and
# every one a stage adds, come from the dated snapshot whose builds the base's are (docker/ros2/jazzy-pins.txt, through
# docker/ros2/jazzy.sh). Ubuntu's own packages (build-essential,
# git, iproute2, Mesa's OpenGL) still come from Ubuntu's live archive.
ARG ROS_BASE=ros:jazzy-ros-base@sha256:103b6c417973394659af6804d4917cd489b91e5ed22eb7bef263025a3bed2410

# The robot models (assets/cache, which version control ignores). `docker build --build-context models=DIR` replaces
# this stage: rtb/install/images.py gives a folder that holds only what this tree's pins name (the robots' models at
# their commits, and on ARM64 the current keys' firmware builds and QEMU), so an older key's build left in the cache
# is not in the image, and a checkout whose assets/cache is a link, which the build context does not follow, builds.
FROM scratch AS models
COPY assets/cache /

# Native PX4 SITL, the same release on both architectures. Keep the toolchain and source out of the world.
FROM ubuntu:24.04 AS px4-sitl
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential ca-certificates cmake git ninja-build python3-pip python3-dev zip unzip file pkg-config \
    && pip3 install --break-system-packages --no-cache-dir empy==3.3.4 kconfiglib==14.1.0 \
        jinja2==3.1.6 jsonschema==4.26.0 pyros-genmsg==0.5.8 pyyaml==6.0.5 numpy==2.5.5 \
        packaging==26.2 setuptools==80.10.2 toml==0.10.2 future==1.0.0 sympy==1.14.0 \
        pyserial==3.5 nunavut==3.1.1 lxml==6.2.1 requests==2.34.2
RUN git clone --depth 1 --branch v1.16.1 https://github.com/PX4/PX4-Autopilot.git /src \
    && cd /src && test "$(git rev-parse HEAD)" = 94cb2012792b2ae89f0b147cfee53ee31ae550be \
    && git submodule update --init --recursive --depth 1 --jobs 4 src/modules/mavlink/mavlink \
        src/drivers/gps/devices src/lib/events/libevents src/lib/heatshrink/heatshrink \
        src/modules/uxrce_dds_client/Micro-XRCE-DDS-Client \
    && cmake -S . -B build/px4_sitl_default -G Ninja -DCONFIG=px4_sitl_default \
    && cmake --build build/px4_sitl_default -j 6 \
    && cd build/px4_sitl_default && strip bin/px4 \
    && mkdir /stage && cp -a bin etc /src/LICENSE /stage/

# The Crazyflie 2.1+'s firmware: Bitcraze's release, unmodified, pinned by tag and commit, with the three submodules its
# build uses, built by firmware/crazyflie/build.sh: Bitcraze's own ARM
# build as the reference, and from its compile commands the two programs RTB runs in the loop, a static 32-bit Linux
# one for this image and a static 32-bit Windows one for local episodes (the stage after this one). The three builds'
# tables must be equal and the checkout must stay clean, or the stage fails. Both programs link the drone's own libm,
# newlib's, built from Ubuntu's newlib-source (the ARM toolchain's version), and its contract test runs the drone's libm
# on QEMU's Cortex-M4: QEMU stays in this stage. A stage of its own, so the world's base can change without it; the
# image below takes the Linux program, its tables, the source and the licence files.
FROM ubuntu:24.04 AS crazyflie-firmware
ARG CRAZYFLIE_FIRMWARE_TAG=2026.08
ARG CRAZYFLIE_FIRMWARE_COMMIT=54f31e243a0b28b67efef5ba20dbb6d9890a5478
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates git make python3 gcc gcc-multilib gcc-arm-none-eabi libnewlib-arm-none-eabi \
        gcc-mingw-w64-i686 binutils-mingw-w64-i686 newlib-source xz-utils qemu-system-arm \
    && rm -rf /var/lib/apt/lists/*
RUN git init -q /fw \
    && git -C /fw fetch -q --depth 1 https://github.com/bitcraze/crazyflie-firmware.git \
        "refs/tags/${CRAZYFLIE_FIRMWARE_TAG}:refs/tags/${CRAZYFLIE_FIRMWARE_TAG}" \
    && git -C /fw checkout -q "${CRAZYFLIE_FIRMWARE_TAG}" \
    && test "$(git -C /fw rev-parse HEAD)" = "${CRAZYFLIE_FIRMWARE_COMMIT}" \
    && git -C /fw submodule update -q --init --depth 1 vendor/FreeRTOS vendor/CMSIS vendor/libdw1000
COPY firmware/crazyflie /rtb/firmware/crazyflie
COPY firmware/common /rtb/firmware/common
RUN bash /rtb/firmware/crazyflie/build.sh /fw /opt/rtb/crazyflie

# The Windows program and what goes with it, for `rtb assets --only crazyflie-firmware` (rtb/kits/crazyflie_firmware.py
# runs `docker build --target crazyflie-firmware-out -o DIR`), and the Linux program, for the firmware's own test on a
# Linux host and for episodes run outside this image; libm's contract test programs and the drone's results
# (libm-arm.json), for the same tests; and the second build's two programs and tables, with the launcher deck's driver
FROM scratch AS crazyflie-firmware-out
COPY --from=crazyflie-firmware /opt/rtb/crazyflie/cf2-rtb.exe /opt/rtb/crazyflie/cf2-rtb /opt/rtb/crazyflie/toc.json \
    /opt/rtb/crazyflie/toc-arm.json /opt/rtb/crazyflie/toc-linux.json /opt/rtb/crazyflie/toc-windows.json \
    /opt/rtb/crazyflie/cf2-rtb-launcher.exe /opt/rtb/crazyflie/cf2-rtb-launcher /opt/rtb/crazyflie/toc-launcher.json \
    /opt/rtb/crazyflie/toc-launcher-arm.json /opt/rtb/crazyflie/toc-launcher-linux.json \
    /opt/rtb/crazyflie/toc-launcher-windows.json \
    /opt/rtb/crazyflie/libm-arm.json /opt/rtb/crazyflie/libm-check /opt/rtb/crazyflie/libm-check.exe \
    /opt/rtb/crazyflie/source.tar.gz /opt/rtb/crazyflie/COPYING /opt/rtb/crazyflie/NOTICE /

# The TurtleBot3 Burger's OpenCR firmware: ROBOTIS's OpenCR board package at tag 1.5.2 and Dynamixel2Arduino at tag
# 0.6.2, unmodified, pinned by tag and commit, built by firmware/opencr/build.sh:
# the ARM reference build by the board package's own recipes with ARM's GCC 5-2016-q2 (the toolchain the board
# package's index names), which must be the image of the burger.opencr ROBOTIS ships for a ROS 2 Burger
# (OpenCR-Binaries' turtlebot3/ROS2/0.2.1) byte for byte. A stage of its own, so the world's base can change without it.
FROM ubuntu:24.04 AS opencr-firmware
ARG OPENCR_TAG=1.5.2
ARG OPENCR_COMMIT=b913ecf538234104dad40019a13d1a009b7f355d
ARG D2A_TAG=0.6.2
ARG D2A_COMMIT=3a54c46425e6076eeb708ec2e7786d8478092951
ARG GCC5=gcc-arm-none-eabi-5_4-2016q2-20160622-linux.tar.bz2
ARG GCC5_SHA256=9910b6b5df12efe564dbb3856bf1599d4c16178a6f28bd8a23c9e5c3edc219e4
ARG OPENCR_UPDATE_SHA256=df13eba4e915c6ab4ed225329c8a02ebd69cd5655675e9d60f72214c4d029518
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates curl git bzip2 python3 gcc g++ gcc-multilib g++-multilib \
    && rm -rf /var/lib/apt/lists/*
RUN git init -q /src/opencr \
    && git -C /src/opencr fetch -q --depth 1 --filter=blob:none https://github.com/ROBOTIS-GIT/OpenCR.git \
        "refs/tags/${OPENCR_TAG}:refs/tags/${OPENCR_TAG}" \
    && test "$(git -C /src/opencr rev-parse "${OPENCR_TAG}^{commit}")" = "${OPENCR_COMMIT}" \
    && git -C /src/opencr sparse-checkout set arduino/opencr_arduino/opencr \
    && git -C /src/opencr checkout -q "${OPENCR_TAG}" \
    && git init -q /src/d2a \
    && git -C /src/d2a fetch -q --depth 1 https://github.com/ROBOTIS-GIT/Dynamixel2Arduino.git \
        "refs/tags/${D2A_TAG}:refs/tags/${D2A_TAG}" \
    && git -C /src/d2a checkout -q "${D2A_TAG}" \
    && test "$(git -C /src/d2a rev-parse HEAD)" = "${D2A_COMMIT}"
RUN curl -fsSL -o /tmp/gcc5.tar.bz2 "https://launchpad.net/gcc-arm-embedded/5.0/5-2016-q2-update/+download/${GCC5}" \
    && echo "${GCC5_SHA256}  /tmp/gcc5.tar.bz2" | sha256sum -c - \
    && mkdir /opt/gcc5 && tar -xjf /tmp/gcc5.tar.bz2 -C /opt/gcc5 --strip-components=1 && rm /tmp/gcc5.tar.bz2 \
    && curl -fsSL -o /tmp/opencr_update.tar \
        https://github.com/ROBOTIS-GIT/OpenCR-Binaries/raw/master/turtlebot3/ROS2/0.2.1/opencr_update.tar.bz2 \
    && echo "${OPENCR_UPDATE_SHA256}  /tmp/opencr_update.tar" | sha256sum -c - \
    && tar -xf /tmp/opencr_update.tar -C /tmp opencr_update/burger.opencr \
    && mv /tmp/opencr_update/burger.opencr /opt/burger.opencr && rm -rf /tmp/opencr_update /tmp/opencr_update.tar
COPY firmware/opencr /rtb/firmware/opencr
COPY firmware/common /rtb/firmware/common
COPY firmware/crazyflie/tools/hostbuild.py firmware/crazyflie/tools/layoutparity.py /rtb/firmware/crazyflie/tools/
RUN bash /rtb/firmware/opencr/build.sh /src/opencr /src/d2a /opt/gcc5 /opt/burger.opencr /opt/rtb/opencr

# The OpenCR's program and its build's reports, for `rtb/kits/turtlebot3_build.py`'s `build()` (`docker build --target
# opencr-firmware-out -o DIR`): the tests and the bench run it, in this stage's image on Windows
FROM scratch AS opencr-firmware-out
COPY --from=opencr-firmware /opt/rtb/opencr/opencr-rtb /opt/rtb/opencr/report.json /opt/rtb/opencr/link.cmd \
    /opt/rtb/opencr/surface.json /opt/rtb/opencr/layoutparity.json /opt/rtb/opencr/NOTICE /opt/rtb/opencr/COPYING /

# The Microduck's onboard programs: six of Pollen
# Robotics' daemons at their tag daemon-v0.18.3, unmodified, for this machine with Rust 1.94.1, laid out as an update installs
# a release; ONNX Runtime 1.28.0; the v8 policy set (docker/microduck/policies-v8.sha256); and gst-plugins-rs's
# webrtcsink with Pollen's patch, on noble's GStreamer 1.24.2. Every source is pinned by commit or SHA-256 and checked,
# so a wrong one fails the stage. Each part's crates or notices are listed in /opt/rtb/microduck/licences, as a record.
# What the image takes is under /stage, at its place in the image. Each ARG is declared just before the layer that uses
# it, so a changed pin rebuilds only from there. `cargo -j 6`: the shared machine's cap.
FROM ${ROS_BASE} AS microduck-daemons
# noble's GStreamer to compile against, checked at 1.24.2, and the build's tools (aws-lc-sys's CMake and Clang)
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates curl git build-essential pkg-config cmake clang libclang-dev \
        libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev libgstreamer-plugins-bad1.0-dev \
    && rm -rf /var/lib/apt/lists/* \
    && v=$(dpkg-query -W -f '${Version}' libgstreamer1.0-0) && case "$v" in 1.24.2-*) ;; \
        *) echo "noble's GStreamer is $v, not 1.24.2" >&2; exit 1 ;; esac
# Rust by rustup-init, this machine's, checked by its SHA-256
ENV RUSTUP_HOME=/usr/local/rustup CARGO_HOME=/usr/local/cargo PATH=/usr/local/cargo/bin:${PATH}
ARG RUSTUP_VERSION=1.29.3
ARG RUSTUP_SHA256_X86_64=b1c8cb14e30889e7e2999e6b69e62d9e9b9ffc0f4df8180564d306d9680e6c55
ARG RUSTUP_SHA256_AARCH64=9f608c142e0e38a78957d0661ba1dfaf0b6fb37184cfaa4b9a0aa57af6184282
ARG RUST_VERSION=1.94.1
RUN m=$(uname -m) && case "$m" in x86_64) sum=${RUSTUP_SHA256_X86_64} ;; aarch64) sum=${RUSTUP_SHA256_AARCH64} ;; \
        *) echo "no rustup-init pinned for $m" >&2; exit 1 ;; esac \
    && curl -fsSL -o /tmp/rustup-init \
        "https://static.rust-lang.org/rustup/archive/${RUSTUP_VERSION}/$m-unknown-linux-gnu/rustup-init" \
    && echo "$sum  /tmp/rustup-init" | sha256sum -c - \
    && chmod +x /tmp/rustup-init \
    && /tmp/rustup-init -y -q --no-modify-path --profile minimal --default-toolchain "${RUST_VERSION}" \
    && rm /tmp/rustup-init \
    && rustc --version | grep -q "^rustc ${RUST_VERSION} "
# gst-plugins-rs's webrtc, rtp and tracers plugins as the image's recipe builds them, with Pollen's patch by its
# SHA-256, stripped of their debug information (§1.4). The target and cargo's downloads go in the same layer.
ARG GSTRS_COMMIT=08eeb63ff2f74405447089f20c48868478a6076d
ARG MICRODUCK_YOCTO_COMMIT=1ee58387810cebb67ae0d634c351d95024483bce
ARG GSTRS_PATCH=0001-webrtcsink-add-mpph264enc-encoder-support.patch
ARG GSTRS_PATCH_SHA256=15749843f5bcb077d08d2d40e9a2b105b6eae5c48e4d7aceb45c5b2398f6b726
RUN set -eu; \
    git init -q /src/gst-plugins-rs; \
    git -C /src/gst-plugins-rs fetch -q --depth 1 https://gitlab.freedesktop.org/gstreamer/gst-plugins-rs.git \
        "${GSTRS_COMMIT}"; \
    git -C /src/gst-plugins-rs checkout -q FETCH_HEAD; \
    test "$(git -C /src/gst-plugins-rs rev-parse HEAD)" = "${GSTRS_COMMIT}"; \
    curl -fsSL -o "/src/${GSTRS_PATCH}" "https://raw.githubusercontent.com/pollen-robotics/microduck_yocto/\
${MICRODUCK_YOCTO_COMMIT}/meta-microduck/recipes-multimedia/gstreamer/files/${GSTRS_PATCH}"; \
    echo "${GSTRS_PATCH_SHA256}  /src/${GSTRS_PATCH}" | sha256sum -c -; \
    git -C /src/gst-plugins-rs apply "/src/${GSTRS_PATCH}"; \
    cd /src/gst-plugins-rs; \
    set -- -p gst-plugin-webrtc -p gst-plugin-rtp -p gst-plugin-tracers; \
    cargo build --release --locked -j 6 "$@"; \
    mkdir -p /stage/usr/local/lib/gstreamer-1.0 /stage/opt/rtb/microduck/licences; \
    for p in webrtc rtp tracers; do \
        strip --strip-debug -o "/stage/usr/local/lib/gstreamer-1.0/libgstrs$p.so" "target/release/libgstrs$p.so"; \
    done; \
    cargo tree --locked -e normal,build --target "$(rustc -vV | sed -n 's/^host: //p')" --prefix none -f '{p} | {l}' "$@" \
        > /tmp/tree; \
    sed -e 's/ (\*)$//' -e 's/ (proc-macro)//' /tmp/tree | sort -u > /stage/opt/rtb/microduck/licences/gst-plugins-rs.txt; \
    rm -rf target /tmp/tree "${CARGO_HOME}/registry" "${CARGO_HOME}/git"
# The six programs in one build from the tag's Cargo.lock, into the release's bin/, unstripped (§1.4)
ARG MICRODUCK_TAG=daemon-v0.18.3
ARG MICRODUCK_COMMIT=b2b0d213a402caeac492dd662ea891faa17f67c0
RUN set -eu; \
    git init -q /src/microduck; \
    git -C /src/microduck fetch -q --depth 1 https://github.com/pollen-robotics/microduck.git \
        "refs/tags/${MICRODUCK_TAG}:refs/tags/${MICRODUCK_TAG}"; \
    git -C /src/microduck checkout -q "${MICRODUCK_TAG}"; \
    test "$(git -C /src/microduck rev-parse HEAD)" = "${MICRODUCK_COMMIT}"; \
    cd /src/microduck; \
    set -- -p configd -p updater -p sounds -p robotd -p tof -p mediad; \
    cargo build --release --locked -j 6 "$@"; \
    bin="/stage/opt/robot/daemon/releases/${MICRODUCK_TAG#daemon-v}/bin"; \
    mkdir -p "$bin"; \
    for b in configd updaterd sounds robotd tofd mediad; do install -m 0755 "target/release/$b" "$bin/"; done; \
    cargo tree --locked -e normal,build --target "$(rustc -vV | sed -n 's/^host: //p')" --prefix none -f '{p} | {l}' "$@" \
        > /tmp/tree; \
    sed -e 's/ (\*)$//' -e 's/ (proc-macro)//' /tmp/tree | sort -u > /stage/opt/rtb/microduck/licences/daemons.txt; \
    rm -rf target /tmp/tree "${CARGO_HOME}/registry" "${CARGO_HOME}/git"
# ONNX Runtime, Microsoft's build for this machine (x64 or arm64, the robot's own), laid out as the image's recipe lays
# out its aarch64 one: in /usr/lib, with the link in /usr/local/lib that the release's hooks read (§1.4). It comes from
# Microsoft's NuGet package of the release, which holds both machines' libraries: until 21 November 2026 it came from
# the release's tarballs at github.com/microsoft/onnxruntime, and that repository answered 404 that day, so an image
# was built only where Docker's cache still held this layer. The arm64 libraries here are, byte for byte, the tarball's
# (checked against an image built from it; the x64 ones were not checked against theirs), and the two licence files are
# the tarball's once their line ends are Unix's. The four checksums below are the files' own, as installed.
ARG ORT_VERSION=1.28.0
ARG ORT_NUPKG_SHA256=769d1d3ea8ab6cd69f737c9dd4d4462aa4ad0ccfa106eaf506efc40d7bead5db
ARG ORT_LIB_SHA256_X64=1461ef7cc3d9e49982591721683cc3e3a55580aeca9a5254e7aac47b75ee4bab
ARG ORT_LIB_SHA256_ARM64=f1ec1a08eb99bd6e5401340f0a2b101381bf4694415480291dc13bcaa30f9ec7
ARG ORT_LICENSE_SHA256=2f07c72751aed99790b8a4869cf2311df85a860b22ded05fa22803587a48922c
ARG ORT_NOTICES_SHA256=0e07b95f3a8d6230037707c5c4a2b554d12c4cb67369669ac255635528ffcee2
RUN set -eu; \
    case "$(uname -m)" in x86_64) a=x64; sum=${ORT_LIB_SHA256_X64} ;; aarch64) a=arm64; sum=${ORT_LIB_SHA256_ARM64} ;; \
        *) echo "no ONNX Runtime pinned for $(uname -m)" >&2; exit 1 ;; esac; \
    curl -fsSL -o /tmp/ort.nupkg "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/${ORT_VERSION}/\
microsoft.ml.onnxruntime.${ORT_VERSION}.nupkg"; \
    echo "${ORT_NUPKG_SHA256}  /tmp/ort.nupkg" | sha256sum -c -; \
    o=/tmp/ort; n="runtimes/linux-$a/native"; \
    python3 -I -c 'import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2], sys.argv[3:])' \
        /tmp/ort.nupkg "$o" "$n/libonnxruntime.so" "$n/libonnxruntime_providers_shared.so" LICENSE ThirdPartyNotices.txt; \
    lib=/stage/usr/lib; lic=/stage/opt/rtb/microduck/licences/onnxruntime; \
    mkdir -p "$lib" /stage/usr/local/lib "$lic"; \
    install -m 0755 "$o/$n/libonnxruntime.so" "$lib/libonnxruntime.so.${ORT_VERSION}"; \
    install -m 0755 "$o/$n/libonnxruntime_providers_shared.so" "$lib/"; \
    ln -s "libonnxruntime.so.${ORT_VERSION}" "$lib/libonnxruntime.so.1"; \
    ln -s libonnxruntime.so.1 "$lib/libonnxruntime.so"; \
    ln -s "/usr/lib/libonnxruntime.so.${ORT_VERSION}" /stage/usr/local/lib/libonnxruntime.so; \
    for f in LICENSE ThirdPartyNotices.txt; do tr -d '\r' < "$o/$f" > "$lic/$f"; done; \
    printf '%s  %s\n' "$sum" "$lib/libonnxruntime.so.${ORT_VERSION}" "${ORT_LICENSE_SHA256}" "$lic/LICENSE" \
        "${ORT_NOTICES_SHA256}" "$lic/ThirdPartyNotices.txt" | sha256sum -c -; \
    rm -rf /tmp/ort.nupkg "$o"
# The walking-policy set as the image's recipe installs it, each file checked by the recipe's SHA-256 (§1.4)
ARG POLICIES_TAG=v8
ARG POLICIES_REV=665ae4eb20bfe13bca1ef4ea6d4bb6b4a096e448
COPY docker/microduck/policies-${POLICIES_TAG}.sha256 /src/policies.sha256
RUN set -eu; \
    d="/stage/opt/robot/policies/releases/seed-${POLICIES_TAG}"; \
    mkdir -p "$d"; \
    cd "$d"; \
    for f in $(grep -v '^#' /src/policies.sha256 | awk '{print $2}'); do \
        curl -fsSL -o "$f" "https://huggingface.co/pollen-robotics/microduck-policies/resolve/${POLICIES_REV}/$f"; \
    done; \
    grep -v '^#' /src/policies.sha256 | sha256sum -c --strict -; \
    printf 'repo=pollen-robotics/microduck-policies\nversion=%s\n' "${POLICIES_TAG}" > .source; \
    ln -s "releases/seed-${POLICIES_TAG}" /stage/opt/robot/policies/current
# The release laid out as an update installs it, with its models/, `current` and `golden`; beside it (§1.4): robotd.toml
# declaring the beta board, updater.toml with its repository, the release keys, and the units' runtime and state
# directories
RUN set -eu; \
    s=/src/microduck; \
    v="${MICRODUCK_TAG#daemon-v}"; \
    r=/stage/opt/robot/daemon; \
    mkdir -p "$r/releases/$v/models"; \
    install -m 0644 "$s/duck-control/models/pickup_detector.onnx" "$s/pet-detect/models/pet_detect.onnx" \
        "$r/releases/$v/models/"; \
    ln -s "releases/$v" "$r/current"; \
    ln -s "releases/$v" "$r/golden"; \
    e=/stage/etc/robot; \
    mkdir -p "$e/trusted_keys"; \
    awk -v board=beta ' \
        /^\[/ { if (in_board && !done) { print "version = \"" board "\""; done = 1 } in_board = ($0 == "[board]") } \
        in_board && /^#? *version *= *"/ { if (!done) { print "version = \"" board "\""; done = 1 } next } \
        { print } \
        END { if (in_board && !done) print "version = \"" board "\"" }' "$s/deploy/robotd.toml" > "$e/robotd.toml"; \
    awk '/^\[/ { b = ($0 == "[board]") } b && /^version *= *"/' "$e/robotd.toml" | grep -q '"beta"'; \
    sed -e 's|^repo\( *\)= *"ORG/duck-daemon"|repo\1= "pollen-robotics/microduck_daemon"|' "$s/deploy/updater.toml" \
        > "$e/updater.toml"; \
    grep -q 'repo.*pollen-robotics/microduck_daemon' "$e/updater.toml"; \
    install -m 0644 "$s"/deploy/trusted_keys/*.pub "$e/trusted_keys/"; \
    mkdir -p /stage/run/configd /stage/run/updaterd /stage/run/robotd /stage/run/tofd /stage/run/mediad \
        /stage/var/lib/robot/config /stage/var/lib/robot/updater /stage/var/lib/robot/sounds
# `mediad`'s DTLS key on P-256, as the board's GStreamer makes it (rtb/kits/microduck_os.py's unit preloads it)
COPY docker/microduck/dtls_p256.c /src/dtls_p256.c
RUN mkdir -p /stage/opt/rtb/microduck && gcc -O2 -Wall -Werror -shared -fPIC -o /stage/opt/rtb/microduck/dtls_p256.so \
    /src/dtls_p256.c -ldl

# The final stage's base is ROS 2 Jazzy (Ubuntu 24.04, whose Python 3.12 is this project's). The Burger's programs no
# longer run here (they run in the robot's own image, docker/turtlebot3.Dockerfile), so the ROS 2 block below is no
# robot's: kept as the world's Fast DDS profile and `rclpy` in the project's own venv, through the environment it sets,
# which is what ROS's setup.bash exports, with both machines' library folders (x86_64's and aarch64's: the other one is
# absent, and the loader passes over it). The layers after the ROS block do not depend on the base. It ends in three
# stages, so that only x86-64 builds the firmware: `world-base`, then the firmware's copies (`world-amd64`, or nothing,
# `world-arm64`), then the rest.
FROM ${ROS_BASE} AS world-base
# The Jazzy packages the world's ROS 2 side loads, from the same snapshot as the robot images'. Here, before RTB's code,
# so a change to the code does not fetch them again.
COPY docker/ros2/jazzy.sh docker/ros2/jazzy-pins.txt /etc/rtb/ros2/
RUN sh /etc/rtb/ros2/jazzy.sh iproute2 ros-jazzy-dynamixel-sdk ros-jazzy-turtlebot3-msgs \
        ros-jazzy-robot-state-publisher ros-jazzy-xacro
# The middleware is Fast DDS (Jazzy's default, and the TurtleBot3's), on UDP only (docker/ros2): the image's default
# profile, for a ROS 2 participant here that names none of its own
COPY docker/ros2/fastdds-world.xml /etc/rtb/ros2/fastdds.xml
ENV AMENT_PREFIX_PATH=/opt/ros/jazzy \
    PYTHONPATH=/opt/ros/jazzy/lib/python3.12/site-packages \
    LD_LIBRARY_PATH=/opt/ros/jazzy/lib/x86_64-linux-gnu:/opt/ros/jazzy/lib/aarch64-linux-gnu:/opt/ros/jazzy/lib \
    PATH=/opt/ros/jazzy/bin:${PATH} \
    RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
    FASTRTPS_DEFAULT_PROFILES_FILE=/etc/rtb/ros2/fastdds.xml
# The cameras: MuJoCo's OpenGL renderer through EGL (rtb/mujoco/renderers.py), on the GPU the container is given
# (`--gpus all`): on Linux NVIDIA's own GL, whose libraries come from the host (`graphics`); under WSL2 Mesa's d3d12
# driver on the host's D3D12, whose libraries the seal mounts at /usr/lib/wsl on WSL2 only (seal.camera_args), so their
# directory is on the library path here and absent elsewhere. Mesa's software renderer comes with Mesa, and the camera
# refuses it. The seal mounts the render cache (the worlds' visual models) read-only and tells the world where it is and
# that the harness holds the episode's renderer slot (seal.py).
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libegl1 libegl-mesa0 libgl1-mesa-dri libvulkan1 \
    && rm -rf /var/lib/apt/lists/*
ENV MUJOCO_GL=egl PYOPENGL_PLATFORM=egl NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
    LD_LIBRARY_PATH=${LD_LIBRARY_PATH}:/usr/lib/wsl/lib
# The GStreamer the Microduck's mediad loads (its daemons are copied in below; nothing in an episode runs them yet):
# noble's 1.24.2, with x264enc and libnice, and dbus-x11 so that apt brings in no systemd. The ten plugins that record
# an external dependency in GStreamer's registry are kept out, by dpkg path-excludes so that no later apt run brings
# them back; the registry's layer below fails if any plugin records one. The packages added are listed with their
# licences (apt.txt). No journalctl and no aplay (§1.3). Here, before
# RTB's code, so a change to the code does not fetch them again.
RUN set -eu; \
    for p in gio va msdk video4linux2 v4l2codecs frei0r ladspa lv2 libvisual ttmlsubs; do \
        echo "path-exclude=/usr/lib/*/gstreamer-1.0/libgst$p.so"; \
    done > /etc/dpkg/dpkg.cfg.d/rtb-gstreamer; \
    dpkg-query -W -f '${Package}\n' | sort > /tmp/before; \
    apt-get update; \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends gstreamer1.0-tools \
        gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-plugins-bad gstreamer1.0-plugins-ugly \
        gstreamer1.0-nice dbus-x11; \
    rm -rf /var/lib/apt/lists/*; \
    v=$(dpkg-query -W -f '${Version}' libgstreamer1.0-0); \
    case "$v" in 1.24.2-*) ;; *) echo "noble's GStreamer is $v, not 1.24.2" >&2; exit 1 ;; esac; \
    for p in journalctl aplay; do \
        if command -v "$p"; then echo "the world image must not have $p" >&2; exit 1; fi; \
    done; \
    mkdir -p /opt/rtb/microduck/licences; \
    dpkg-query -W -f '${Package}\n' | sort | comm -13 /tmp/before - > /tmp/added; \
    while read -r p; do \
        c="/usr/share/doc/$p/copyright"; \
        l=$(sed -n 's/^License: *//p' "$c" 2>/dev/null | sort -u | paste -sd ';' -); \
        echo "$p $(dpkg-query -W -f '${Version}' "$p") | ${l:-see $c}"; \
    done < /tmp/added > /opt/rtb/microduck/licences/apt.txt; \
    rm /tmp/before /tmp/added

COPY --from=ghcr.io/astral-sh/uv:0.9.10 /uv /usr/local/bin/uv
# uv builds the venv on the system's Python 3.12, the one rclpy is built for
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never UV_PYTHON=/usr/bin/python3.12
WORKDIR /rtb
# Without the `sdks` group: the products' own client libraries in it run in the agent's image, not in this one.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-cache --no-dev --no-install-project
# LeKiwi's onboard program, LeRobot 0.6.1's own host, in its own environment on the same Python (hosts/lekiwi; the
# LeKiwi image takes it from here, docker/lekiwi.Dockerfile), before RTB's code so that a change to the code does not
# rebuild it. No cache: the wheels uv downloads (PyTorch's among them) would stay in the layer beside the venv.
COPY hosts hosts
RUN UV_PROJECT_ENVIRONMENT=/rtb/hosts/lekiwi/.venv uv sync --frozen --no-cache --project hosts/lekiwi
# The Microduck's scripted solver when it is a participant inside the group, the stock client the agent's image holds, in
# an environment of its own (rtb/kits/microduck_solver.py)
COPY docker/microduck/solver /opt/rtb/duck-solver
RUN UV_PROJECT_ENVIRONMENT=/opt/rtb/duck-solver/.venv uv sync --frozen --no-cache --project /opt/rtb/duck-solver
# The project itself, with the dev group (pytest: the world lane runs a test item about the Burger here,
# rtb/testing/world_lane.py). uv installs it as hatchling's editable, a .pth that names /rtb and the `rtb` script, which
# hold nothing of the package's own files: an empty package stands in for it here, and the tree's layer brings the real
# one (docker/tree.Dockerfile), so no layer of this image changes with RTB's code.
RUN mkdir rtb && touch rtb/__init__.py README.md \
    && uv sync --frozen --no-cache \
    && rm -r rtb README.md
COPY --from=models / assets/cache

# On x86-64, the two firmware programs (BuildKit's TARGETARCH picks the stage, and builds the firmware's stages only
# for this one).
FROM world-base AS world-amd64
# the Burger's OpenCR firmware as a Linux program, with its licence (stage opencr-firmware; rtb/kits/turtlebot3_build.py)
COPY --from=opencr-firmware /opt/rtb/opencr/opencr-rtb /opt/rtb/opencr/NOTICE /opt/rtb/opencr/COPYING /opt/rtb/opencr/
# the Crazyflie 2.1+'s firmware as a Linux program, with its tables, its source and its licence (stage crazyflie-firmware),
# and its second build, with the launcher deck's driver
COPY --from=crazyflie-firmware /opt/rtb/crazyflie/cf2-rtb /opt/rtb/crazyflie/toc.json \
    /opt/rtb/crazyflie/cf2-rtb-launcher /opt/rtb/crazyflie/toc-launcher.json /opt/rtb/crazyflie/source.tar.gz /opt/rtb/crazyflie/COPYING /opt/rtb/crazyflie/NOTICE /opt/rtb/crazyflie/

# On ARM64, nothing here: the cache (`models`, above) holds the firmware's x86-64 builds and QEMU, which runs them
# (seal.build makes them first), and the firmware's stages, x86-64 ones, aren't built for this one.
FROM world-base AS world-arm64

FROM world-${TARGETARCH}
# The Microduck's daemons, their release and policy set, ONNX Runtime and webrtcsink (stage microduck-daemons; its
# GStreamer is above), then GStreamer's registry, built for mediad's lookup: root's HOME and the plugin path mediad's
# unit sets. This layer owns mediad's GStreamer contract: it fails if GStreamer
# lacks an element mediad or webrtcsink makes on RTB's path, or if a plugin in the registry records an external
# dependency, whose change would make a container's registry stale and start the plugin scanner.
COPY --from=microduck-daemons /stage /
RUN set -eu; \
    groupadd --system robot; \
    for u in btd nfcd mediad; do useradd --system --no-create-home --gid robot --shell /usr/sbin/nologin "$u"; done; \
    /opt/rtb/duck-solver/.venv/bin/python -I -c 'import importlib.metadata as m; [print(d.name, d.version, d.metadata.get("License-Expression") or d.metadata.get("License") or [c for c in d.metadata.get_all("Classifier", ()) if c.startswith("License")]) for d in sorted(m.distributions(), key=lambda d: d.name.lower())]' > /opt/rtb/microduck/licences/solver.txt; \
    ldconfig; \
    export HOME=/root GST_PLUGIN_PATH=/usr/local/lib/gstreamer-1.0; \
    for e in appsrc capsfilter videoflip tee queue webrtcsink appsink valve videorate videoscale videoconvert x264enc \
            h264parse videotestsrc identity webrtcbin rtpgccbwe clocksync errorignore rtph264pay nicesrc nicesink; do \
        gst-inspect-1.0 --exists "$e" || { echo "GStreamer has no $e" >&2; exit 1; }; \
    done; \
    GST_DEBUG=GST_REGISTRY:6 GST_DEBUG_NO_COLOR=1 gst-inspect-1.0 --exists tee > /tmp/registry.log 2>&1; \
    grep -q "loaded /root/.cache/gstreamer-1.0/registry.$(uname -m).bin" /tmp/registry.log \
        || { echo "GStreamer did not read the registry this layer built" >&2; exit 1; }; \
    if grep -q 'Unpacking GstRegistryChunkDep' /tmp/registry.log; then \
        grep -E 'load_plugin_dep:.*(evar|path|name): ' /tmp/registry.log >&2; \
        echo "a plugin in GStreamer's registry records an external dependency" >&2; exit 1; \
    fi; \
    rm /tmp/registry.log
# RTB's code is not here. The tree's layer (docker/tree.Dockerfile's `world`) brings rtb/, the cases, the worlds, the
# tests' fixtures and baselines, and what a firmware build's key hashes (this file and firmware/'s sources,
# rtb/kits/firmware_build.py; docker/qemu.Dockerfile, the emulator's key), and names the tree in RTB_TREE.
COPY --from=px4-sitl /stage/ /opt/rtb/px4/
ENTRYPOINT ["/rtb/.venv/bin/python", "-m", "rtb"]
