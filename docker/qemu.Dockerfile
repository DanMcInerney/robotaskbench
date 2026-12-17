# QEMU's user-mode emulator for 32-bit x86, for an ARM64 machine, which runs the firmware programs under it
# (rtb/hosts/x86.py): QEMU 8.2.2 from its signed release, pinned by SHA-256, built static for the machine it's built on,
# with one change. `rtb setup` builds it (`docker build -f docker/qemu.Dockerfile --target qemu-i386-out -o DIR`) into
# assets/cache/qemu/<key>/, the key this file's hash, and the world image takes it from there.
#
# The change: where QEMU puts a 32-bit program's own mappings (its stack first) when the program names no address.
# QEMU takes it from a 32-bit x86 kernel with the 3G/1G split, 0x40000000; the kernel a firmware program meets on
# x86-64 maps them top-down from just under 4 GB. The boards' memory maps, which the programs map at their real
# addresses, have peripherals at 0x40000000 (the OpenCR's STM32F7: APB1, APB2 and AHB1), so under stock QEMU the
# program's MAP_FIXED_NOREPLACE finds QEMU's stack there and fails. 0x80000000 is in the half of a Cortex-M's map that
# neither firmware maps (its external RAM and devices), as an x86-64 kernel's mappings are.
FROM ubuntu:24.04 AS qemu-i386
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates curl xz-utils build-essential ninja-build pkg-config python3 python3-venv flex bison \
        libglib2.0-dev libpcre2-dev zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*
ARG QEMU_VERSION=8.2.2
ARG QEMU_SHA256=847346c1b82c1a54b2c38f6edbd85549edeb17430b7d4d3da12620e2962bc4f3
ARG TASK_UNMAPPED_BASE=0x80000000
RUN set -eu; \
    curl -fsSL -o /tmp/qemu.tar.xz "https://download.qemu.org/qemu-${QEMU_VERSION}.tar.xz"; \
    echo "${QEMU_SHA256}  /tmp/qemu.tar.xz" | sha256sum -c -; \
    mkdir /src; \
    tar -xJf /tmp/qemu.tar.xz -C /src --strip-components=1; \
    rm /tmp/qemu.tar.xz; \
    f=/src/linux-user/i386/target_mman.h; \
    grep -q '^#define TASK_UNMAPPED_BASE    0x40000000$' "$f"; \
    sed -i "s/^#define TASK_UNMAPPED_BASE    0x40000000\$/#define TASK_UNMAPPED_BASE    ${TASK_UNMAPPED_BASE}/" "$f"; \
    grep -q "^#define TASK_UNMAPPED_BASE    ${TASK_UNMAPPED_BASE}\$" "$f"; \
    cd /src; \
    ./configure --target-list=i386-linux-user --static --disable-system --disable-tools --disable-docs \
        --disable-guest-agent --disable-werror; \
    make -j"$(nproc)" qemu-i386; \
    mkdir /out; \
    strip -o /out/qemu-i386-static build/qemu-i386; \
    cp COPYING COPYING.LIB LICENSE /out/; \
    /out/qemu-i386-static --version | head -1
FROM scratch AS qemu-i386-out
COPY --from=qemu-i386 /out/ /
