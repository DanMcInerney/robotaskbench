#!/usr/bin/env bash
# Isolated Linux ARM64 experiment. All build products stay under runs/.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cache=
if [[ $# -gt 0 ]]; then cache=$(realpath "$1"); fi
cd "$here/../.."
py=$(uv run --frozen python -c 'import sys; print(sys.executable)')
mj=$("$py" -c 'import mujoco, pathlib; assert mujoco.__version__=="4.1.0"; print(pathlib.Path(mujoco.__file__).parent)')
inc=$("$py" -c 'import sysconfig; print(sysconfig.get_path("include"))')
mkdir -p runs
work=$(mktemp -d "$PWD/runs/filament.XXXXXXXX")
echo "Building into $work"
cd "$work"
mkdir deps obj module

# Optionally reuse the tarballs from a previous build.
function source_archive() {
    local name=$1 url=$2 digest=$3
    if [[ -n "$cache" && -f "$cache/$name.tar.gz" ]]; then
        cp "$cache/$name.tar.gz" .
    else
        curl --fail --silent --show-error --location --retry 2 \
            "https://codeload.github.com/$url" -o "$name.tar.gz"
    fi
    echo "$digest  $name.tar.gz" | sha256sum -c -
    mkdir "$name"
    tar -xzf "$name.tar.gz" --strip-components=1 -C "$name"
}
source_archive mujoco google-deepmind/mujoco/tar.gz/refs/tags/4.1.0 \
    9d99e3066fa5901b6cdaf98efd768779b1f6fff18d2f4765ee30f8e2f374b59e
source_archive filament google/filament/tar.gz/1c5c51c2e40759235a9c0adc0b435d5273830773 \
    384ef879de2e59d5ecfcc9f722df0af40672c61dea331784bd1465f60cd2cbce
source_archive absl abseil/abseil-cpp/tar.gz/2065f4ded0558c6f89fee67c8e5228feb4eb960e \
    7f4240fe135c0b0dcdd2efa664f1393b1da7e25031e17560515f452182aa0c5e
source_archive pybind pybind/pybind11/tar.gz/97bf890db679505a14dfe547a5e77bb2bd05dc90 \
    6368877d3f241f283e010d858af27a6934ac45f7cbb5c68d2518b11bf64a113f
source_archive imgui ocornut/imgui/tar.gz/b48d1afbe8ee8b238e2961dc363a949dd7304e23 \
    747c5a465a05c4ef5b4a09e2e0e3d0ce2bc76b31420f0f5af33df470907cf893
patch --batch -d mujoco -p1 < "$here/mujoco.patch"
patch --batch -d filament -p1 < "$here/filament.patch"

# The source release generates these bindings from the matching public C header.
PYTHONPATH="$work/mujoco/python/mujoco" uv run --no-project --python "$py" --with absl-py==2.5.1 \
    python mujoco/python/mujoco/codegen/generate_mjrf_bindings.py > obj/render_filament_generated.cc.inc

# Match the libc++ ABI of the Python bindings. Unpack locally without a system installation.
(
    cd deps
    apt-get download libc++-18-dev libc++abi-18-dev libc++1-18 libc++abi1-18 \
        libunwind-18-dev libunwind-18 libeigen3-dev lld-18
    for deb in *.deb; do dpkg-deb -x "$deb" .; done
)
llvm=$work/deps/usr/lib/llvm-18
export PATH="$llvm/bin:$PATH" LD_LIBRARY_PATH="$llvm/lib:$mj${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CC=clang-18 CXX=clang++-18
export CXXFLAGS="-Wno-error=deprecated-declarations -Wno-error=unknown-warning-option -stdlib=libc++ -isystem $llvm/include/c++/v1 -include cstring -include optional -Wno-unused-command-line-argument"
export LDFLAGS="-fuse-ld=lld -L$llvm/lib"
cmake -GNinja -S filament -B native -DFILAMENT_SKIP_SDL2=ON -DFILAMENT_SKIP_SAMPLES=ON \
    -DFILAMENT_BUILD_TESTING=OFF -DFILAMENT_SUPPORTS_VULKAN=ON -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_CXX_FLAGS_RELEASE="-O2 -DNDEBUG" -DCMAKE_C_FLAGS_RELEASE="-O2 -DNDEBUG"
ninja -C native -j 12 filament ktxreader image

# Only the Filament Python extension changes. Use the installed physics library and shaders.
common=(-std=c++20 -O2 -fPIC -fvisibility=hidden -DNDEBUG -Imujoco/src -Imujoco/include -Ifilament/libs/math/include)
"$CXX" $CXXFLAGS "${common[@]}" -DEIGEN_MPL2_ONLY -I"$inc" -Iabsl -Ideps/usr/include/eigen3 \
    -Ipybind/include -Imujoco/python/mujoco -Iobj -c mujoco/python/mujoco/render_filament.cc -o obj/binding.o
for file in mujoco/src/render/filament/{mjrfilament.cc,core/*.cc,support/*.cc}; do
    [[ $file == *imgui* || $file == *_test.cc ]] && continue
    "$CXX" $CXXFLAGS "${common[@]}" -DMJ_STATIC -ffunction-sections -fdata-sections \
        -Iimgui -Ifilament/filament/{,backend/}include \
        -Ifilament/libs/{filabridge,filaflat,utils,image,ktxreader,bluevk}/include \
        -Ifilament/third_party/{robin-map,vulkan/include} -c "$file" -o "obj/$(basename "${file%.cc}").o"
done
mapfile -t libs < <(find native -name '*.a' -type f)
"$CXX" $CXXFLAGS $LDFLAGS -shared -Wl,--gc-sections -Wl,--exclude-libs,ALL \
    -Wl,-rpath,"$llvm/lib:$mj" obj/*.o -Wl,--start-group "${libs[@]}" -Wl,--end-group \
    "$mj/libmujoco.so.4.1.0" -ldl -pthread -o module/_render_filament.so
"$py" -c 'import mujoco; mujoco.__path__.insert(0, "module"); import mujoco._render_filament as f; print(f.__file__)'
echo "Use --module $work/module"
