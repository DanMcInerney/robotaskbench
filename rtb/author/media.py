"""`rtb media inspect`: photos and videos as one sheet of labelled pictures and the colours by number, for a coding
agent that builds a world from them."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import imageio_ffmpeg
import numpy as np
from PIL import Image

from ..exits import Refused
from .see import tiled

PICTURES = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff")
VIDEOS = (".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v", ".gif")


def inspect_media(paths: Sequence[str | Path], out: str | Path, *, frames: int = 6) -> dict[str, Any]:
    """Folders are looked into. The sheet and the videos' frames go to `out`."""
    files = [f for p in map(Path, paths) for f in (sorted(p.iterdir()) if p.is_dir() else [p])
             if not p.is_dir() or f.suffix.lower() in PICTURES + VIDEOS]
    if not files:
        raise Refused("no photo or video there")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    said, tiles = [], {}
    for file in files:
        if file.suffix.lower() in VIDEOS:
            shots, facts = _frames(file, frames)
            facts["frames"] = [str(out / f"{file.stem}_{t:.2f}s.png") for t in shots]
            for (t, shot), path in zip(shots.items(), facts["frames"]):
                shot.save(path)
                tiles[f"{file.name} {t:.2f} s"] = shot
            picture = shots[sorted(shots)[len(shots) // 2]]
        elif file.suffix.lower() in PICTURES:
            with Image.open(file) as opened:
                picture = opened.convert("RGB")
            tiles[file.name], facts = picture, {"kind": "photo"}
        else:
            raise Refused(f"{file.name} is no photo or video: {', '.join(PICTURES + VIDEOS)}")
        said.append({"path": str(file), **facts, "width": picture.width, "height": picture.height, "colors": colors(picture)})
    tiled(tiles, 360, 270, columns=min(4, len(tiles))).save(sheet := out / "sheet.png")
    return {"ok": True, "sheet": str(sheet), "files": said}


def colors(picture: Image.Image, n: int = 5) -> list[dict[str, Any]]:
    """As a world's `color:` takes them, and how much of the picture each covers."""
    small = picture.resize((120, 90)).quantize(colors=n, method=Image.Quantize.MEDIANCUT)
    palette = np.array(small.getpalette()[:3 * n]).reshape(-1, 3) / 255
    return [{"color": [round(float(v), 3) for v in palette[k]], "share": round(count / (120 * 90), 3)}
            for count, k in sorted(small.getcolors(), reverse=True)]


def _frames(video: Path, n: int) -> tuple[dict[float, Image.Image], dict[str, Any]]:
    """By their time, evenly from the start to the end, with the video's length and rate."""
    def at(t: float) -> tuple[dict, Image.Image]:
        reader = imageio_ffmpeg.read_frames(str(video), input_params=["-ss", f"{t:.3f}"], output_params=["-frames:v", "1"])
        try:
            about = next(reader)
            return about, Image.frombytes("RGB", about["size"], next(reader))
        finally:
            reader.close()

    try:
        about, first = at(0.0)
        end = about["duration"] - 1.5 / about["fps"]
        times = [round(float(t), 2) for t in np.linspace(0.0, end, n)[1:]] if end > 0 else []
        return {0.0: first} | {t: at(t)[1] for t in times}, {"kind": "video", "duration_s": about["duration"], "fps": about["fps"]}
    except (OSError, RuntimeError, StopIteration) as e:
        raise Refused(f"{video.name} can't be read as a video: {e}") from None
