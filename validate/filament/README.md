# Measure camera throughput

Start with [the stock renderer](../../docs/workflows.md#shared-camera-test). For an optional comparison, build a local MuJoCo 4.1.0 Filament extension. The probe loads the extension in a child process and leaves the installed wheel unchanged.

## Reproduce on one GPU

Tested on Ubuntu 24.04 ARM64 with an NVIDIA GB10, NVIDIA driver 580.196.07 and Vulkan. Use an idle machine with the RTB checkout, uv, curl, patch, Clang 18, CMake, Ninja and X11/OpenGL development headers. The build downloads about 874 MiB of source archives and uses apt to download the libc++ 18, LLVM linker and Eigen packages into its own directory. It needs about 3 GiB of scratch space. Run from the repository root.

```sh
bash validate/filament/build.sh
```

The last line prints the module directory. Set the shell variable below to that path. For a rebuild, pass the previous build directory containing the tarballs as an optional argument to the build script. It verifies the archive hashes in either case.

```sh
module=runs/filament.XXXXXXXX/module
export OPENBLAS_NUM_THREADS=1
uv run --frozen python validate/filament/replay.py runs/comparison --module "$module"
uv run --frozen python validate/filament/probe.py runs/stock4 --worlds 4 --seconds 60
uv run --frozen python validate/filament/probe.py runs/patched4 --worlds 4 --seconds 60 --module "$module"
uv run --frozen python validate/filament/probe.py runs/patched11 --worlds 11 --seconds 60 --module "$module"
uv run --frozen python validate/filament/probe.py runs/one20 --worlds 20 --seconds 60 --module "$module"
uv run --frozen python validate/filament/probe.py runs/two20 --worlds 20 --renderers 2 --seconds 60 --module "$module"
```

Each command needs a fresh output directory. Run comparisons sequentially. Keep the build directory in place during tests because the extension links against its local runtime.

## Read the results

- The replay captures two ALOHA seeds and one Panda seed once, then draws the same poses on stock, prototype and stock again in separate processes. It measures warmed draw calls, saves example RGB views and compares raw channels and depth before sensor noise or compression. The second stock run measures natural variation. Outliers count color channels differing by more than 8 levels or depth samples differing by more than 1 mm. These are diagnostics. Inspect the images and differences before drawing conclusions about fidelity.
- The live probe runs one MuJoCo plant per process against one RTB renderer over a Unix socket by default. Each runs standard case 06, moves both arms once a second through developer controls, and steps in 5 ms increments paced by wall time. It retains the simulation timestep, three 640 × 480 RGB views, front depth, 10 Hz exposure schedule, sensor processing and compression. Only world starts are offset across the first 100 ms. Add `--burst` to start all at once.
- To test whether independent draws can overlap on the same GPU, set `--renderers` to a number between one and the number of worlds. The probe assigns worlds to processes round robin. Each process owns its own copy of the shared scene. Compare the same world count and start pattern in separate runs. Overloaded runs can fail the rate check and exit with status 1. Each run records the connected clients and loaded assets in `renderers.jsonl` before starting the clocks. Check the texture and mesh counts as missing assets can make the test easier.
- Each world saves its final front JPEG, depth PNG and camera report. The probe checks for a complete final exposure, full simulated duration, plant and camera health, and ten draws in every full second of exposure time. An additional frame at the final boundary is expected. Refusals count attempts while a prior exposure is busy. A request can succeed on a later physics step. Camera latency measures publication, and `maxlag` measures step completion relative to its scheduled start. Inspect both even if the process exits successfully.
- This isolates camera capacity. It omits solver containers, inference, robot network stacks, keeper admission and scoring. It cannot establish a production concurrency limit or score equivalence.

## Measure native clients in solver boxes

Run one experiment per host. Use a fresh, short cache path and unique image suffix for each comparison. Copy the visual assets from your populated RTB cache. An empty cache substitutes flat colours for detailed surfaces and can omit scene objects. Keep the cache while the keeper is running. The examples below run in subshells to keep the experimental settings local.

```sh
(
  set -e
  assets="${RTB_CACHE:-$HOME/.cache/rtb}/assets"
  export RTB_CACHE="$(mktemp -d)" RTB_SEAL_TAG="-stock-$$"
  cp -a "$assets" "$RTB_CACHE/"
  unset RTB_FILAMENT_IMAGE
  uv run --frozen python validate/filament/sealed.py runs/sealed-stock --worlds 1 2
)
(
  set -e
  assets="${RTB_CACHE:-$HOME/.cache/rtb}/assets"
  export RTB_CACHE="$(mktemp -d)" RTB_SEAL_TAG="-test-$$"
  cp -a "$assets" "$RTB_CACHE/"
  RTB_FILAMENT_IMAGE=$(uv run --frozen python validate/filament/image.py "$module")
  export RTB_FILAMENT_IMAGE
  uv run --frozen python validate/filament/sealed.py runs/sealed-test --worlds 1 2 4 6 7
)
```

The image builder uses the extension and its three runtime libraries from the local build. The new image inherits this tree's world layers and runs only as the shared GPU renderer. Use a trusted local build. Its full Docker image ID selects it for this shell, separates its socket and measured camera cost, and appears in the renderer status and the camera report. Editing the source tree requires rebuilding the renderer image. Unset `RTB_FILAMENT_IMAGE` to use the default.

Each world runs standard case 06 with field effects, replay recording, an offline solver box, and a ZeroMQ client that decodes every received RGB-D exposure, moves the grippers and closes early. The two official seeds alternate. Use `--seconds 60` for a longer sample. The clients share a startup barrier before the clocks start. There is no barrier during the trial.

The command stops when the keeper cannot admit the requested count, the cameras draw fewer than ten exposures in a whole simulated second, the clocks or verdicts are invalid, or clients overlap for less than the requested duration minus two seconds. Check the recorded client timestamps and longest gap separately. A camera may draw every exposure while the client misses some on the robot link. No model inference is included. Use these measurements for local capacity planning only.
