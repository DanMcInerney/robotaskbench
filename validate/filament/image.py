"""Build a local renderer image above the exact world image, leaving all other RTB images alone."""

import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

from rtb.install import images

DOCKERFILE = """\
ARG WORLD=scratch
FROM ${WORLD}
COPY lib/ /opt/rtb-filament/
ENV LD_LIBRARY_PATH=/opt/rtb-filament:${LD_LIBRARY_PATH}
RUN /rtb/.venv/bin/python -c 'import mujoco, shutil, pathlib; assert mujoco.__version__=="4.1.0"; \
    target = pathlib.Path(mujoco.__file__).parent / "_render_filament.so"; \
    shutil.move("/opt/rtb-filament/_render_filament.so", target)' && \
    /rtb/.venv/bin/python -c 'from rtb.render.filament import _load_mjrf; assert hasattr(_load_mjrf().Context, "_rtb_checked_rgb")'
"""


def build(module):
    images.ensure("world")
    world = images.ref("world")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        lib = folder / "lib"
        lib.mkdir()
        shutil.copyfile(module / "_render_filament.so", lib / "_render_filament.so")
        llvm = module.parent / "deps/usr/lib/llvm-18/lib"
        for name in ("libc++.so.1", "libc++abi.so.1", "libunwind.so.1"):
            shutil.copyfile(llvm / name, lib / name)
        (folder / "Dockerfile").write_text(DOCKERFILE)
        subprocess.run(["docker", "build", "--network=none", "--build-arg", f"WORLD={world}",
                        "--label", f"robotaskbench.filament={images.tree()}",
                        "--iidfile", str(folder / "image.id"), str(folder)], check=True)
        return (folder / "image.id").read_text().strip()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("module", type=Path)
    print(build(parser.parse_args().module.resolve(strict=True)))
