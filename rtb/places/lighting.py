"""The light in a world's picture: its lamps or sun, its sky, and the renderer's settings (lights/presets.yaml)."""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

from ..core import yamlfile
from ..core.paths import cache_root
from .schema import LightSpec, PlaceDefinition

HERE = Path(__file__).with_name("lights")
_DATA = yamlfile.load(HERE / "presets.yaml")
PRESETS: dict[str, dict] = _DATA["presets"]
SKY_PX = 256


def preset_of(place: PlaceDefinition) -> str:
    return place.lighting_preset or ("outdoor_sun" if place.outdoor else "daylight_room")


def light(spec: mujoco.MjSpec, place: PlaceDefinition, folder: Path, rng: np.random.Generator) -> None:
    """`folder`: the world file's, which its own `hdri` is beside."""
    name = preset_of(place)
    if name not in PRESETS:
        raise ValueError(f"place {place.name}: no lighting_preset {name!r}: one of {', '.join(PRESETS)}")
    preset, span = PRESETS[name], max(*place.size, 4.0)
    if place.outdoor == ("fill" in preset):
        raise ValueError(f"place {place.name}: {name} is the light {'in' if place.outdoor else 'out of'} doors")
    spec.stat.extent = max(8.0, 0.9 * span)
    spec.visual.quality.shadowsize = 4096
    grading = {f"cg.{k}": preset[k] for k in ("exposure", "contrast", "saturation", "temperature") if k in preset}
    settings = _DATA["filament"]
    for key, value in {**settings["always"], **settings["outdoors" if place.outdoor else "indoors"], **grading,
                       **(settings["far"] if place.outdoor and span >= 14 else {})}.items():
        setting = spec.add_text() if isinstance(value, str) else spec.add_numeric()
        setting.name = f"filament.{key}"
        setting.data = value if isinstance(value, str) else np.atleast_1d(np.asarray(value, float)).tolist()

    cube = _sky(name, place, folder)
    sky = spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, width=cube.shape[1], height=cube.shape[0], nchannel=3)
    sky.colorspace, sky.data = mujoco.mjtColorSpace.mjCOLORSPACE_SRGB, cube.tobytes()
    spec.worldbody.add_light(name="sky", type=mujoco.mjtLightType.mjLIGHT_IMAGE, texture="sky", intensity=preset["sky"])

    jitter = place.randomize.light_jitter if place.randomize else 0.0
    if place.outdoor:
        scale = rng.uniform(1 - jitter, 1 + jitter)
        spec.worldbody.add_light(name="sun", type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, pos=[0.6 * place.size[0], 0.5 * place.size[1], max(16.0, span)],
                                 dir=[-0.48, -0.35, -0.80], diffuse=[c * scale for c in preset["key_colour"]], intensity=preset["key"] * scale,
                                 bulbradius=preset["bulb_m"], castshadow=True)
        return
    lamps = place.lights or (_room_lamps(place) if len(place.rooms) > 1 else _lamp_and_window(place, preset))
    for i, lamp in enumerate(lamps):
        scale = rng.uniform(1 - jitter, 1 + jitter)
        way = np.array(lamp.dir if math.hypot(*lamp.dir[:2]) > 0.05 else (-0.22 if i % 2 == 0 else 0.18, -0.18, -0.95))  # straight down, faces face nothing
        bright = lamp.intensity or (preset["key"] if i == 0 else max(4200.0, preset["fill"])) * _hung(max(lamp.pos[2], 2.0))
        spec.worldbody.add_light(name=lamp.name, type=mujoco.mjtLightType.mjLIGHT_SPOT, pos=lamp.pos, dir=way / np.linalg.norm(way),
                                 diffuse=[c * scale for c in lamp.diffuse], intensity=bright * scale, range=max(14.0, 1.25 * span, 4.2 * lamp.pos[2]),
                                 cutoff=lamp.cutoff, softness=lamp.softness, bulbradius=lamp.bulbradius or preset["bulb_m"],
                                 castshadow=i < (1 if span <= 6.5 else 2))


def _hung(z: float) -> float:
    return (z / 2.6) ** 1.65


def _room_lamps(place: PlaceDefinition) -> list[LightSpec]:
    """A lamp under each room's ceiling, the largest room's first, since the first ones cast the shadows."""
    lamps = []
    for room in place.rooms:
        (x0, y0), (x1, y1) = np.min(room.vertices, 0), np.max(room.vertices, 0)
        z, area = room.height_m - 0.12, float((x1 - x0) * (y1 - y0))
        lamps.append((area, LightSpec(name=f"lamp_{room.name}", pos=((x0 + x1) / 2, (y0 + y1) / 2, z), diffuse=(1.0, 0.93, 0.85), cutoff=84.0,
                                      softness=0.58, intensity=float(np.clip(3800 * math.sqrt(area / 40) * _hung(z), 2600, 28000)))))
    return [lamp for _, lamp in sorted(lamps, key=lambda x: -x[0])]


def _lamp_and_window(place: PlaceDefinition, preset: dict) -> list[LightSpec]:
    (x, y), z = place.size, max(2.4, max((r.height_m for r in place.rooms), default=2.7) - 0.12)
    return [LightSpec(name="lamp", pos=(x / 2 + 0.35, y / 2 - 0.25, z), dir=(-0.18, 0.12, -0.97), diffuse=preset["key_colour"], intensity=preset["key"] * _hung(z)),
            LightSpec(name="window", pos=(0.15 * x, 0.8 * y, z - 0.2), dir=(0.35, -0.30, -0.88), diffuse=preset["fill_colour"], cutoff=88.0, softness=0.75,
                      bulbradius=0.14, intensity=preset["fill"] * _hung(z))]


def _sky(name: str, place: PlaceDefinition, folder: Path) -> np.ndarray:
    """The six faces, one under another."""
    from PIL import Image

    hdri = place.hdri or PRESETS[name].get("hdri")
    if hdri is None:
        return np.asarray(Image.open(HERE / f"{name}.png").convert("RGB"))
    photographs = cache_root() / "assets" / "polyhaven" / "hdris"
    found = [folder / hdri] if (folder / hdri).is_file() else sorted((photographs / hdri).glob("*.hdr"))
    if not found:
        raise ValueError(f"place {place.name}: no hdri {hdri!r}: neither a file beside the world nor one of worlds/assets.yaml's")
    return _faces(_radiance(found[0]), place)


def _faces(photograph: np.ndarray, place: PlaceDefinition) -> np.ndarray:
    """A photograph of all round as a cube's six faces, in the renderer's order: +x, -x, up, down, -y, +y."""
    side = np.linspace(-1 + 1 / SKY_PX, 1 - 1 / SKY_PX, SKY_PX, dtype=np.float32)
    u, v = np.meshgrid(side, side)
    one = np.ones_like(u)
    x, y, z = np.moveaxis(np.array([(one, -v, -u), (-one, -v, u), (u, one, v), (u, -one, -v), (u, -v, one), (-u, -v, -one)]), 1, 0)
    turn = math.radians(110 if place.outdoor else 0)
    tall, wide = photograph.shape[:2]
    column = (((np.arctan2(z, x) + turn) / (2 * np.pi) + 0.5) * (wide - 1)).astype(int) % wide
    row = ((0.5 - np.arcsin(y / np.sqrt(x * x + y * y + z * z)) / np.pi) * (tall - 1)).astype(int)
    seen = photograph[row, column] * (0.65 if place.outdoor else 0.72)
    return (255 * np.clip(seen / (1 + 0.65 * seen), 0, 1) ** (1 / 2.2)).astype(np.uint8).reshape(-1, SKY_PX, 3)


def _radiance(path: Path) -> np.ndarray:
    """A Radiance .hdr file's light: (height, width, 3), linear."""
    head, _, rest = path.read_bytes().partition(b"\n\n")
    size, _, packed = rest.partition(b"\n")
    tall, wide = (int(size.split()[i]) for i in (1, 3))
    data, at = np.frombuffer(packed, np.uint8), 0
    out = np.empty((tall, 4, wide), np.uint8)
    for row in out:
        at += 4  # each row says it is run-length packed, a channel after another
        for channel in row:
            x = 0
            while x < wide:
                n = int(data[at])
                run = n > 128
                n -= 128 * run
                channel[x:x + n] = data[at + 1] if run else data[at + 1:at + 1 + n]
                at, x = at + 1 + (1 if run else n), x + n
    return np.moveaxis(out[:, :3], 1, 2) * np.ldexp(np.float32(1), out[:, 3].astype(int) - 136)[..., None]
