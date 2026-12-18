# Accelerated shared GPU renderer base (docker/render.Dockerfile): adds ONLY the patched
# MuJoCo 4.1.0 + Google Filament `_render_filament.so` extension and its libc++ runtime
# (~6 MB uncompressed delta) on top of the exact `rtb-world-base` image, leaving `world`
# and all robot bases byte-identical.
#
# Built for the host architecture (arm64 or amd64) with:
#     docker build -f docker/render.Dockerfile \
#         --build-context world=docker-image://rtb-world-base:<arch>-<world-key> \
#         -t rtb-render-base:<arch>-<render-key> .
#
# Patches (validate/filament/mujoco.patch, validate/filament/filament.patch) eliminate:
#   - per-view full-atlas readbacks (reads shared target once after the last view)
#   - offscreen swap-chain & transient attachment recreation across RGB <-> Depth passes
#   - per-readback Vulkan staging buffer & fence allocation (recycles up to 4 buffers)
#   - slow R32F depth DataReshaper and Python RGBA->RGB alpha validation loop.

FROM world AS world-stage

FROM ubuntu:24.04 AS filament-builder
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates curl patch cmake ninja-build \
        clang-18 lld-18 libc++-18-dev libc++abi-18-dev libc++1-18 libc++abi1-18 \
        libunwind-18-dev libunwind-18 libeigen3-dev \
        python3 python3-dev python3-absl libx11-dev libgl-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /work
RUN set -eu; \
    fetch() { \
        name="$1"; url="$2"; digest="$3"; \
        curl --fail --silent --show-error --location --retry 3 \
            "https://codeload.github.com/${url}" -o "${name}.tar.gz"; \
        echo "${digest}  ${name}.tar.gz" | sha256sum -c -; \
        mkdir "${name}"; \
        tar -xzf "${name}.tar.gz" --strip-components=1 -C "${name}"; \
        rm -f "${name}.tar.gz"; \
    }; \
    fetch mujoco google-deepmind/mujoco/tar.gz/refs/tags/4.1.0 \
        9d99e3066fa5901b6cdaf98efd768779b1f6fff18d2f4765ee30f8e2f374b59e; \
    fetch filament google/filament/tar.gz/1c5c51c2e40759235a9c0adc0b435d5273830773 \
        384ef879de2e59d5ecfcc9f722df0af40672c61dea331784bd1465f60cd2cbce; \
    fetch absl abseil/abseil-cpp/tar.gz/2065f4ded0558c6f89fee67c8e5228feb4eb960e \
        7f4240fe135c0b0dcdd2efa664f1393b1da7e25031e17560515f452182aa0c5e; \
    fetch pybind pybind/pybind11/tar.gz/97bf890db679505a14dfe547a5e77bb2bd05dc90 \
        6368877d3f241f283e010d858af27a6934ac45f7cbb5c68d2518b11bf64a113f; \
    fetch imgui ocornut/imgui/tar.gz/b48d1afbe8ee8b238e2961dc363a949dd7304e23 \
        747c5a465a05c4ef5b4a09e2e0e3d0ce2bc76b31420f0f5af33df470907cf893

COPY validate/filament/mujoco.patch validate/filament/filament.patch /work/patches/
COPY --from=world-stage /rtb/.venv/lib/python3.12/site-packages/mujoco/libmujoco.so.4.1.0 /work/mj/libmujoco.so.4.1.0

RUN set -eu; \
    patch --batch -d mujoco -p1 < /work/patches/mujoco.patch; \
    patch --batch -d filament -p1 < /work/patches/filament.patch; \
    mkdir -p obj /stage/opt/rtb-filament /stage/rtb/.venv/lib/python3.12/site-packages/mujoco; \
    llvm=/usr/lib/llvm-18; \
    export PATH="${llvm}/bin:${PATH}" CC=clang-18 CXX=clang++-18; \
    PYTHONPATH=/work/mujoco/python/mujoco python3 mujoco/python/mujoco/codegen/generate_mjrf_bindings.py \
        > obj/render_filament_generated.cc.inc; \
    export CXXFLAGS="-Wno-error=deprecated-declarations -Wno-error=unknown-warning-option -stdlib=libc++ -isystem ${llvm}/include/c++/v1 -include cstring -include optional -Wno-unused-command-line-argument"; \
    export LDFLAGS="-fuse-ld=lld -L${llvm}/lib"; \
    cmake -GNinja -S filament -B native -DFILAMENT_SKIP_SDL2=ON -DFILAMENT_SKIP_SAMPLES=ON \
        -DFILAMENT_BUILD_TESTING=OFF -DFILAMENT_SUPPORTS_VULKAN=ON -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_CXX_FLAGS_RELEASE="-O2 -DNDEBUG" -DCMAKE_C_FLAGS_RELEASE="-O2 -DNDEBUG"; \
    ninja -C native -j "$(nproc)" filament ktxreader image; \
    inc=$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))'); \
    common="-std=c++20 -O2 -fPIC -fvisibility=hidden -DNDEBUG -Imujoco/src -Imujoco/include -Ifilament/libs/math/include"; \
    ${CXX} ${CXXFLAGS} ${common} -DEIGEN_MPL2_ONLY -I"${inc}" -Iabsl -I/usr/include/eigen3 \
        -Ipybind/include -Imujoco/python/mujoco -Iobj -c mujoco/python/mujoco/render_filament.cc -o obj/binding.o; \
    for file in mujoco/src/render/filament/mjrfilament.cc mujoco/src/render/filament/core/*.cc mujoco/src/render/filament/support/*.cc; do \
        case "$file" in *imgui*|*_test.cc) continue ;; esac; \
        ${CXX} ${CXXFLAGS} ${common} -DMJ_STATIC -ffunction-sections -fdata-sections \
            -Iimgui -Ifilament/filament/include -Ifilament/filament/backend/include \
            -Ifilament/libs/filabridge/include -Ifilament/libs/filaflat/include \
            -Ifilament/libs/utils/include -Ifilament/libs/image/include \
            -Ifilament/libs/ktxreader/include -Ifilament/libs/bluevk/include \
            -Ifilament/third_party/robin-map -Ifilament/third_party/vulkan/include \
            -c "$file" -o "obj/$(basename "${file%.cc}").o"; \
    done; \
    libs=$(find native -name '*.a' -type f); \
    ${CXX} ${CXXFLAGS} ${LDFLAGS} -shared -Wl,--gc-sections -Wl,--exclude-libs,ALL \
        -Wl,-rpath,'/opt/rtb-filament:$ORIGIN' obj/*.o -Wl,--start-group ${libs} -Wl,--end-group \
        /work/mj/libmujoco.so.4.1.0 -ldl -pthread \
        -o /stage/rtb/.venv/lib/python3.12/site-packages/mujoco/_render_filament.so; \
    strip --strip-unneeded /stage/rtb/.venv/lib/python3.12/site-packages/mujoco/_render_filament.so || true; \
    for lib in libc++.so.1 libc++abi.so.1 libunwind.so.1; do \
        cp -L "${llvm}/lib/${lib}" "/stage/opt/rtb-filament/${lib}"; \
    done

FROM world
COPY --from=filament-builder /stage/ /
RUN /rtb/.venv/bin/python -c 'import mujoco, mujoco.mjrf as mjrf, mujoco.studio.window; assert mujoco.__version__ == "4.1.0"; assert hasattr(mjrf.Context, "_rtb_checked_rgb")'
