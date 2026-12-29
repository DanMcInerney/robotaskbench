# The Microduck's own computer (rtb/robots/microduck): the maker's daemons, unmodified, with RTB's launcher and device
# layer. It runs beside the world, so a login on the robot finds the robot's files and none of RTB's. This is the image's
# base; docker/tree.Dockerfile lays RTB's own files over it.
#
# - GStreamer is noble's 1.24.2, with x264enc and libnice, and dbus-x11 so that apt brings in no systemd. The ten plugins
#   that record an external dependency in GStreamer's registry are kept out, by dpkg path-excludes so that no later apt run
#   brings them back. The registry is built here for mediad's lookup, so no container starts the plugin scanner: the build
#   fails if a plugin records such a dependency, or if an element that mediad or webrtcsink makes is missing.
# - The accounts are the robot's: the group robot and the system users btd, nfcd and mediad, whom updaterd's allow list
#   names. The units run as root (`User=root`).
# - RTB's device layer is compiled here from rtb/hosts/realtime/rtdev.c, one of this base's inputs.
# - The system bus's socket, /run/dbus/system_bus_socket, is a symlink to the one on the volume, which the world serves
#   (rtb/robots/microduck/os.py).
ARG ROS_BASE=ros:jazzy-ros-base@sha256:103b6c417973394659af6804d4917cd489b91e5ed22eb7bef263025a3bed2410

FROM ${ROS_BASE} AS rtdev
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
COPY rtb/hosts/realtime/rtdev.c /src/rtdev.c
RUN gcc -O2 -Wall -Wextra -shared -fPIC -o /src/rtdev.so /src/rtdev.c -ldl -lpthread

# The onboard programs: six of Pollen
# Robotics' daemons at their tag daemon-v0.18.3, unmodified, for this machine with Rust 1.94.1, laid out as an update installs
# a release; ONNX Runtime 1.28.0; the v8 policy set (docker/microduck/policies-v8.sha256); and gst-plugins-rs's
# webrtcsink with Pollen's patch, on noble's GStreamer 1.24.2. Every source is pinned by commit or SHA-256 and checked,
# so a wrong one fails the stage. Each part's crates or notices are listed in /opt/rtb/microduck/licences, as a record.
# What the robot takes is under /stage, at its place there. Each ARG is declared just before the layer that uses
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
# SHA-256, stripped of their debug information. The target and cargo's downloads go in the same layer.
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
# The six programs in one build from the tag's Cargo.lock, into the release's bin/, unstripped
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
# out its aarch64 one: in /usr/lib, with the link in /usr/local/lib that the release's hooks read. It comes from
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
# The walking-policy set as the image's recipe installs it, each file checked by the recipe's SHA-256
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
# The release laid out as an update installs it, with its models/, `current` and `golden`; beside it: robotd.toml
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
# `mediad`'s DTLS key on P-256, as the board's GStreamer makes it (rtb/robots/microduck/os.py's unit preloads it)
COPY docker/microduck/dtls_p256.c /src/dtls_p256.c
RUN mkdir -p /stage/opt/rtb/microduck && gcc -O2 -Wall -Werror -shared -fPIC -o /stage/opt/rtb/microduck/dtls_p256.so \
    /src/dtls_p256.c -ldl

FROM ${ROS_BASE}
RUN set -eu; \
    for p in gio va msdk video4linux2 v4l2codecs frei0r ladspa lv2 libvisual ttmlsubs; do \
        echo "path-exclude=/usr/lib/*/gstreamer-1.0/libgst$p.so"; \
    done > /etc/dpkg/dpkg.cfg.d/rtb-gstreamer; \
    apt-get update; \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends gstreamer1.0-tools \
        gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-plugins-bad gstreamer1.0-plugins-ugly \
        gstreamer1.0-nice dbus-x11; \
    rm -rf /var/lib/apt/lists/*; \
    v=$(dpkg-query -W -f '${Version}' libgstreamer1.0-0); \
    case "$v" in 1.24.2-*) ;; *) echo "noble's GStreamer is $v, not 1.24.2" >&2; exit 1 ;; esac
COPY --from=microduck-daemons /stage /
RUN set -eu; \
    groupadd --system robot; \
    for u in btd nfcd mediad; do useradd --system --no-create-home --gid robot --shell /usr/sbin/nologin "$u"; done; \
    mkdir -p /run/configd /run/updaterd /run/robotd /run/tofd /run/mediad /run/dbus; \
    ln -s /run/rtb/dbus/system_bus_socket /run/dbus/system_bus_socket; \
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
COPY --from=rtdev /src/rtdev.so /opt/rtb/realtime/rtdev.so
