"""A world's layout, read by both MuJoCo (collision) and Blender (the render scene), so the two always agree.

Pure Python with no imports beyond the standard library: Blender's own Python imports this file too.

A layout is the `layout:` block of a world's map file (worlds/<name>.yaml). All lengths are metres, angles in the file
are degrees, and walls are axis-aligned:

    height: 2.6                       # walls and ceiling
    door_height: 2.1
    thickness: {exterior: 0.2, interior: 0.1}
    rooms: {name: [x0, y0, x1, y1]}   # wall centre lines; also the map's regions and the lights' rooms
    walls: {exterior: [[x0, y0, x1, y1(, style)], ...], interior: [...]}   # centre lines
    wall_styles: {name: {height, thickness, extend, posts, wall, frame, door, glass}}   # optional (below)
    doors: {name: [x, y, width] | [x, y, width, state] | [x, y, width, state, height]}
                                      # cut from the wall they sit on, up to `height` (default door_height), and
                                      # never above the wall's top; state open (default),
                                      # closed (a wooden leaf: the front door), shutter (a metal roller shutter:
                                      # a loading dock) or steel (a lift's brushed steel doors)
    windows: [[x, y, width, sill, top], ...]                        # cut from the wall they sit on, glazed
    floors: [[x0, y0, x1, y1, texture(, z)], ...]                    # z: a few mm up, to paint over another
    signs: [[x, y, z, yaw, width, height, text, board, ink], ...]    # shop signs (render only): a board facing -y
                                                                     # at yaw 0, with the text in `ink`
    rugs: {name: [cx, cy, sx, sy, yaw, texture | [r, g, b]]}       # visual only for now; flat, no collision. A colour
                                                                    # in place of a texture makes a plain mat (a pad)
    mat: [cx, cy]                     # the world's one mat (Dock): a 1 x 1 m flat patch of saturated orange, drawn as
                                      # a rug named `mat` and given no body; the map derives a spot and a region of
                                      # that name from it (rtb/core/world.py)
    fixtures: [{kind: counter | upper | fridge | sink | bath | toilet | vanity | block | roof
                | copier, ...}]  # built from boxes
    items: [[asset, x, y, z | "on:<label>", yaw, label?, scale?], ...]   # prebuilt models (worlds/assets.yaml)
    lights: {watts_per_m2: 20, no_fixture: [room, ...]}   # a ceiling light per room; rooms with a lamp model
                                                           # of their own get no visible fixture; under an open
                                                           # sky, no room lights
    paint: {room: [r, g, b] | texture}   # each room's side of its walls: a colour, or a texture from the catalog
    choices: {name: {asset | fixture, at: [[x, y, yaw, spot], ...], near_m: 1.5}}   # a thing to find, at one
                                      # place per seed (choice_index): a model, or a fixture ({kind: copier}); the
                                      # map gets a spot `name` (at that place's `spot`) and a region `name` (near_m
                                      # around it); MuJoCo builds only that place, Blender builds them all and the
                                      # camera hides the rest
    sky: <hdri id>                    # optional; the catalog's HDRI to light and surround the world
    sky_yaw: 0                        # turns the sky (degrees, anticlockwise from above): where the sun and the
                                      # sky's own horizon (trees, houses) stand
    ceiling: true                     # false: open sky (outdoors), with no ceiling drawn and no ceiling lights
    lid: <m>                          # the invisible ceiling that collides (default: `height`), so a flyer cannot
                                      # leave; outdoors it sits high above everything
    ground: {texture: <id>}           # optional: the ground around and between the floors (default: plain green)

A wall line's fifth value names one of `wall_styles`, which overrides `height` and the kind's thickness and swaps
materials: `wall` for the wall pieces, `frame` for jambs and window frames, `door` for a closed door's leaf, `glass`
for the panes ("glass_dark": opaque, for a house seen from outside). `extend: true` runs a wall half a thickness past
both ends, as exterior walls do, and `extend: false` leaves an exterior wall's ends bare, so neighbouring fronts of a
street meet without overlapping. `posts: <m>` stands a post (in the `frame` material) at each end and about every that
many metres, as on a hoarding. So fronts and hoardings can stand in one world. A material is a name the builders know
(wall, frame, cabinet...), a texture in the catalog, or a plain colour "rgb:r,g,b" (a red door, road paint).

A model's yaw 0 faces -y (Poly Haven's convention); 90 faces +x, 180 faces +y, -90 faces -x. Its (x, y, z) is the
bottom centre of its bounding box (rtb/blender/bl_common.py: import_normalised).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

GLASS_T = 0.012
DOOR_STATES = {"open": None, "closed": "door_wood", "shutter": "shutter", "steel": "steel"}  # state: leaf material
LEAF_T = 0.045
FRAME_W = 0.045  # door jambs and window frames
POST_W = 0.09  # a hoarding's posts
MAT = "mat"  # the name of a world's mat: its rug, and the map's spot and region
MAT_M = 1.0  # a mat is this long on each side: the largest kit's footprint (0.6 m across) parks in it with room to spare
MAT_RGB = (0.85, 0.16, 0.0)  # saturated red-orange, the same in every world


@dataclass
class Box:
    """An axis-aligned box before `yaw` (radians, about its centre). `collide`: MuJoCo gets it; `visible`: Blender
    draws it. `shape` "round" draws an upright elliptic cylinder inside the box instead (MuJoCo keeps the box)."""

    name: str
    centre: tuple[float, float, float]
    half: tuple[float, float, float]
    material: str
    yaw: float = 0.0
    collide: bool = True
    visible: bool = True
    part: str = "fixture"
    shape: str = "box"
    choice: str | None = None  # a part of a per-seed fixture (layout.choices), and which of its places
    option: int = 0


@dataclass
class Placement:
    asset: str
    x: float
    y: float
    z: float
    yaw: float  # radians
    scale: float = 1.0
    label: str | None = None
    name: str = ""
    choice: str | None = None  # a per-seed thing's name (layout.choices), and which of its places this is
    option: int = 0


@dataclass
class Layout:
    height: float
    door_height: float
    thickness: dict
    rooms: dict
    walls: dict
    doors: dict = field(default_factory=dict)
    windows: list = field(default_factory=list)
    floors: list = field(default_factory=list)
    rugs: dict = field(default_factory=dict)
    fixtures: list = field(default_factory=list)
    items: list = field(default_factory=list)
    lights: dict = field(default_factory=dict)
    paint: dict = field(default_factory=dict)
    sky: str = "kloofendal_48d_partly_cloudy_puresky"  # the Poly Haven HDRI outside the windows (or overhead)
    sky_yaw: float = 0.0
    wall_styles: dict = field(default_factory=dict)
    ceiling: bool = True
    lid: float | None = None
    ground: dict | None = None
    choices: dict = field(default_factory=dict)
    signs: list = field(default_factory=list)
    mat: list | None = None

    def __post_init__(self):
        if self.mat is not None:
            if MAT in self.rugs:
                raise ValueError(f"layout: a rug named {MAT!r}; `mat` draws the world's mat")
            cx, cy = self.mat
            self.rugs = {**self.rugs, MAT: [cx, cy, MAT_M, MAT_M, 0, list(MAT_RGB)]}  # a new dict: the file's is shared

    @classmethod
    def from_dict(cls, d: dict) -> "Layout":
        known = set(cls.__dataclass_fields__)
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"layout: unknown keys {sorted(unknown)}")
        return cls(**d)

    def size(self) -> tuple[float, float, float, float]:
        xs = [v for w in self.walls["exterior"] for v in (w[0], w[2])]
        ys = [v for w in self.walls["exterior"] for v in (w[1], w[3])]
        return min(xs), min(ys), max(xs), max(ys)

    def lid_z(self) -> float:
        """Where the collision ceiling sits."""
        return float(self.height if self.lid is None else self.lid)

    def wall_style(self, kind: str, line) -> dict:
        """A wall's height, thickness, whether it runs past its ends, and its materials."""
        style = {"height": self.height, "thickness": self.thickness[kind], "extend": kind == "exterior",
                 "wall": "wall", "frame": "frame", "door": "door_wood", "glass": "glass", "posts": None}
        if len(line) > 4:
            if line[4] not in self.wall_styles:
                raise ValueError(f"layout: wall {list(line)} names an unknown style {line[4]!r}")
            extra = set(self.wall_styles[line[4]]) - set(style)
            if extra:
                raise ValueError(f"layout: wall style {line[4]!r}: unknown keys {sorted(extra)}")
            style.update(self.wall_styles[line[4]])
        return style


def mat_box(layout: Layout) -> tuple[float, float, float, float]:
    """The mat's extent on the floor, (x0, y0, x1, y1); the one owner of it. The layout must have a mat."""
    cx, cy = layout.mat
    return cx - MAT_M / 2, cy - MAT_M / 2, cx + MAT_M / 2, cy + MAT_M / 2


# ---------------------------------------------------------------------------------------------- walls
def _openings(layout: Layout, line: tuple, t: float, wall_h: float) -> list[tuple]:
    """Doors and windows on this wall: (a, b, kind, sill, top, state, name) along the wall's axis, sorted."""
    x0, y0, x1, y1 = line[:4]
    horizontal = abs(y1 - y0) < 1e-9
    lo, hi = (min(x0, x1), max(x0, x1)) if horizontal else (min(y0, y1), max(y0, y1))
    out = []
    for name, d in layout.doors.items():
        x, y, w = d[:3]
        state = d[3] if len(d) > 3 else "open"
        if state not in DOOR_STATES:
            raise ValueError(f"layout: door {name}: state {state!r} is not one of {sorted(DOOR_STATES)}")
        # no higher than the wall
        top = min(float(d[4]) if len(d) > 4 else layout.door_height, wall_h)
        along, across, line_at = (x, y, y0) if horizontal else (y, x, x0)
        if abs(across - line_at) <= t / 2 + 1e-6 and lo - 1e-6 <= along <= hi + 1e-6:
            out.append((along - w / 2, along + w / 2, "door", 0.0, top, state, name))
    for i, (x, y, w, sill, top) in enumerate(layout.windows):
        along, across, line_at = (x, y, y0) if horizontal else (y, x, x0)
        if abs(across - line_at) <= t / 2 + 1e-6 and lo - 1e-6 <= along <= hi + 1e-6:
            out.append((along - w / 2, along + w / 2, "window", sill, top, "open", f"window_{i}"))
    return sorted(out)


def wall_boxes(layout: Layout) -> list[Box]:
    """Every wall piece: full-height runs between openings, lintels over doors, sills and headers around windows,
    glass in windows, leaves in closed doors and shutters, and hoarding posts. Exterior walls (and styles with `extend`)
    run half a thickness past their ends to close corners."""
    boxes: list[Box] = []
    for kind in ("exterior", "interior"):
        for i, line in enumerate(layout.walls.get(kind, [])):
            st = layout.wall_style(kind, line)
            H, t = st["height"], st["thickness"]
            x0, y0, x1, y1 = line[:4]
            horizontal = abs(y1 - y0) < 1e-9
            lo, hi = (min(x0, x1), max(x0, x1)) if horizontal else (min(y0, y1), max(y0, y1))
            if st["extend"]:
                lo, hi = lo - t / 2, hi + t / 2
            at = y0 if horizontal else x0

            def piece(a, b, z0, z1, part, material=st["wall"], collide=True, thick=t, tag=""):
                if b - a < 1e-6 or z1 - z0 < 1e-6:
                    return
                c_along, h_along = (a + b) / 2, (b - a) / 2
                centre = (c_along, at, (z0 + z1) / 2) if horizontal else (at, c_along, (z0 + z1) / 2)
                half = (h_along, thick / 2, (z1 - z0) / 2) if horizontal else (thick / 2, h_along, (z1 - z0) / 2)
                boxes.append(Box(f"{kind}_{i}_{len(boxes)}{tag}", centre, half, material, collide=collide, part=part))

            cursor = lo
            for a, b, what, sill, top, state, name in _openings(layout, line, t, H):
                piece(cursor, a, 0.0, H, "wall")
                if what == "door":
                    piece(a, b, top, H, "lintel")
                    if DOOR_STATES[state]:  # a closed door takes the wall style's leaf
                        leaf = st["door"] if state == "closed" else DOOR_STATES[state]
                        piece(a, b, 0.0, top, "door", leaf, thick=LEAF_T, tag=f"_{name}")
                    # jambs inside the opening (they collide: the clear width is the opening less 2 x FRAME_W),
                    # and a head trim proud of the lintel on both faces (visual only; a gate has none)
                    piece(a, a + FRAME_W, 0.0, top, "frame", st["frame"], thick=t + 0.03, tag="_jamb")
                    piece(b - FRAME_W, b, 0.0, top, "frame", st["frame"], thick=t + 0.03, tag="_jamb")
                    if top < H:
                        piece(a, b, top, top + 0.07, "frame", st["frame"], collide=False, thick=t + 0.03,
                              tag="_head")
                else:
                    piece(a, b, 0.0, sill, "sill")
                    piece(a, b, top, H, "header")
                    piece(a, b, sill, top, "glass", st["glass"], thick=GLASS_T, tag=f"_{name}")
                    for a2, b2, z0, z1 in [(a, a + FRAME_W, sill, top), (b - FRAME_W, b, sill, top),
                                           (a, b, sill, sill + FRAME_W), (a, b, top - FRAME_W, top)] + (
                            [((a + b) / 2 - 0.025, (a + b) / 2 + 0.025, sill, top)] if b - a > 1.2 else []):
                        piece(a2, b2, z0, z1, "frame", st["frame"], collide=False, thick=0.07, tag="_frame")
                cursor = b
            piece(cursor, hi, 0.0, H, "wall")
            if st["posts"]:  # posts: at the ends and every `posts` metres, a little taller than the boards
                a0, a1 = (min(x0, x1), max(x0, x1)) if horizontal else (min(y0, y1), max(y0, y1))
                n = max(1, round((a1 - a0) / st["posts"]))
                gaps = [(a, b) for a, b, *_ in _openings(layout, line, t, H)]
                for k in range(n + 1):
                    c = a0 + (a1 - a0) * k / n
                    if not any(a - POST_W < c < b + POST_W for a, b in gaps):
                        piece(c - POST_W / 2, c + POST_W / 2, 0.0, H + 0.05, "post", st["frame"],
                              thick=t + 0.04, tag="_post")
    return boxes


# ---------------------------------------------------------------------------------------------- fixtures
def _rect_box(name, rect, z0, z1, material, **kw) -> Box:
    x0, y0, x1, y1 = rect
    return Box(name, ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2),
               ((x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2), material, **kw)


def _local_box(name, at, yaw, offset, half, material, **kw) -> Box:
    """A box at `offset` (x, y, z) in a fixture's own frame (front toward -y at yaw 0), placed at `at` with `yaw`."""
    c, s = math.cos(yaw), math.sin(yaw)
    ox, oy, oz = offset
    return Box(name, (at[0] + c * ox - s * oy, at[1] + s * ox + c * oy, oz), half, material, yaw=yaw, **kw)


def fixture_boxes(layout: Layout) -> list[Box]:
    """Every fixture's boxes, and those of each per-seed fixture (layout.choices) at every place it may take."""
    out: list[Box] = []
    every = [(f, f"{f['kind']}_{i}", None, 0) for i, f in enumerate(layout.fixtures)]
    every += [({**c["fixture"], "at": place[:2], "yaw": place[2]}, f"choice.{name}.{k}", name, k)
              for name, c in layout.choices.items() if "fixture" in c for k, place in enumerate(c["at"])]
    for f, n, choice, option in every:
        k, first = f["kind"], len(out)
        if k == "counter":  # base units, then a stone top that overhangs the front by 2 cm
            h, x0, y0, x1, y1 = f.get("height", 0.9), *f["rect"]
            out.append(_rect_box(n, (x0, y0, x1, y1), 0.0, h - 0.04, "cabinet"))
            out.append(_rect_box(n + "_top", (x0 - 0.02, y0 - 0.02, x1 + 0.02, y1 + 0.02), h - 0.04, h, "countertop"))
        elif k == "upper":
            out.append(_rect_box(n, f["rect"], f.get("z0", 1.45), f.get("z1", 2.2), "cabinet"))
        elif k == "fridge":
            out.append(_rect_box(n, f["rect"], 0.0, f.get("height", 1.85), "appliance"))
        elif k == "sink":  # a basin set into a counter top: visual only, the counter collides
            x, y = f["at"]
            sx, sy = f.get("size", (0.6, 0.42))
            top = f.get("top", 0.9)
            out.append(Box(n, (x, y, top + 0.002), (sx / 2, sy / 2, 0.004), "steel", collide=False))
            out.append(Box(n + "_tap", (x, y + sy / 2 + 0.04, top + 0.15), (0.015, 0.015, 0.15), "steel",
                           collide=False))
        elif k == "bath":  # a tub: floor and four sides
            x0, y0, x1, y1 = f["rect"]
            h, w = f.get("height", 0.55), 0.07
            out.append(_rect_box(n + "_base", (x0, y0, x1, y1), 0.0, 0.12, "ceramic"))
            for j, r in enumerate([(x0, y0, x1, y0 + w), (x0, y1 - w, x1, y1), (x0, y0, x0 + w, y1),
                                   (x1 - w, y0, x1, y1)]):
                out.append(_rect_box(f"{n}_side{j}", r, 0.0, h, "ceramic"))
        elif k == "toilet":
            at, yaw = f["at"], math.radians(f.get("yaw", 0))
            out.append(_local_box(n + "_bowl", at, yaw, (0, -0.05, 0.2), (0.19, 0.26, 0.2), "ceramic", shape="round"))
            out.append(_local_box(n + "_tank", at, yaw, (0, 0.27, 0.42), (0.2, 0.09, 0.22), "ceramic"))
            out.append(_local_box(n + "_seat", at, yaw, (0, -0.05, 0.415), (0.2, 0.26, 0.015), "ceramic_off",
                                  collide=False, shape="round"))
        elif k == "vanity":  # a cabinet with a basin top
            at, yaw = f["at"], math.radians(f.get("yaw", 0))
            sx, sy = f.get("size", (0.8, 0.5))
            out.append(_local_box(n, at, yaw, (0, 0, 0.41), (sx / 2, sy / 2, 0.41), "cabinet_white"))
            out.append(_local_box(n + "_top", at, yaw, (0, 0, 0.84), (sx / 2 + 0.01, sy / 2 + 0.01, 0.02),
                                  "ceramic"))
            out.append(_local_box(n + "_basin", at, yaw, (0, -0.02, 0.862), (sx / 2 - 0.12, sy / 2 - 0.1, 0.003),
                                  "ceramic_off", collide=False, shape="round"))
        elif k == "block":  # a plain box: a step, a plinth, a doorstep
            z0, z1 = f.get("z", (0.0, 1.0))
            out.append(_rect_box(n, f["rect"], z0, z1, f.get("material", "cabinet")))
        elif k == "roof":  # a flat roof slab; views from above leave it out (overhead_names)
            z, t = f["z"], f.get("thickness", 0.08)
            out.append(_rect_box(n, f["rect"], z, z + t, f.get("material", "roof"), part="roof"))
        elif k == "copier":  # an office copier: a cabinet body with paper drawers, an output bay with a printout,
            # a dark scanner lid and panel, a side tray
            at, yaw = f["at"], math.radians(f.get("yaw", 0))
            out.append(_local_box(n + "_body", at, yaw, (0, 0, 0.45), (0.32, 0.3, 0.45), "appliance"))
            out.append(_local_box(n + "_lid", at, yaw, (0, 0.02, 0.93), (0.31, 0.27, 0.03), "plastic_dark"))
            out.append(_local_box(n + "_panel", at, yaw, (0.16, -0.25, 0.97), (0.13, 0.06, 0.025), "plastic_dark",
                                  collide=False))
            out.append(_local_box(n + "_bay", at, yaw, (0, -0.302, 0.76), (0.3, 0.004, 0.08), "plastic_dark",
                                  collide=False))
            out.append(_local_box(n + "_printout", at, yaw, (0, -0.31, 0.7), (0.19, 0.012, 0.014), "ceramic",
                                  collide=False))
            for j, z in enumerate((0.2, 0.4, 0.6)):  # the drawers' seams and handles
                out.append(_local_box(f"{n}_seam{j}", at, yaw, (0, -0.302, z), (0.3, 0.004, 0.005), "plastic_dark",
                                      collide=False))
                out.append(_local_box(f"{n}_handle{j}", at, yaw, (0, -0.305, z - 0.04), (0.1, 0.006, 0.01),
                                      "plastic_dark", collide=False))
            out.append(_local_box(n + "_tray", at, yaw, (-0.42, 0, 0.62), (0.1, 0.17, 0.01), "appliance",
                                  collide=False))
            out.append(_local_box(n + "_paper", at, yaw, (-0.41, 0, 0.64), (0.08, 0.14, 0.012), "ceramic",
                                  collide=False))
            out.append(_local_box(n + "_screen", at, yaw, (0.12, -0.27, 0.998), (0.05, 0.03, 0.004), "plastic_blue",
                                  collide=False))
        else:
            raise ValueError(f"layout: unknown fixture kind {k!r}")
        for b in out[first:]:
            b.choice, b.option = choice, option
    return out


def overhead_names(layout: Layout) -> list[str]:
    """Render objects that a view from above leaves out: the ceiling, its lamps and any roofs."""
    return (["ceiling"] + [f"lamp_{room}" for room in layout.rooms]
            + [b.name for b in fixture_boxes(layout) if b.part == "roof"])


# ---------------------------------------------------------------------------------------------- items
def placements(layout: Layout, bbox: dict) -> list[Placement]:
    """Resolve items to placements. `bbox[asset]` is (sx, sy, sz) in the asset's normalised frame; "on:<label>" puts
    an item on top of the labelled item's bounding box."""
    out: list[Placement] = []
    tops: dict[str, float] = {}
    for i, item in enumerate(layout.items):
        asset, x, y, z, yaw = item[:5]
        label = item[5] if len(item) > 5 else None
        scale = float(item[6]) if len(item) > 6 else 1.0
        if asset not in bbox:
            raise KeyError(f"layout: no bounding box for asset {asset!r} (run `rtb assets`)")
        if isinstance(z, str):
            if not z.startswith("on:") or z[3:] not in tops:
                raise ValueError(f"layout item {i} ({asset}): z {z!r} must be a number or on:<earlier label>")
            z = tops[z[3:]]
        p = Placement(asset, float(x), float(y), float(z), math.radians(float(yaw)), scale, label, f"{asset}.{i:03d}")
        if label:
            tops[label] = p.z + bbox[asset][2] * scale
        out.append(p)
    for name, c in layout.choices.items():  # every place a per-seed thing may stand (see `chosen`)
        if "asset" not in c:
            continue  # a per-seed fixture: fixture_boxes
        if c["asset"] not in bbox:
            raise KeyError(f"layout: no bounding box for asset {c['asset']!r} (run `rtb assets`)")
        for k, (x, y, yaw, _spot) in enumerate(c["at"]):
            out.append(Placement(c["asset"], float(x), float(y), float(c.get("z", 0.0)), math.radians(float(yaw)),
                                 1.0, None, f"choice.{name}.{k}", name, k))
    return out


def choice_index(name: str, seed: int | None, n: int) -> int:
    """Which of a per-seed thing's n places a seed puts it at; the first without a seed. The same in every process."""
    return 0 if seed is None else random.Random(f"{name}:{seed}").randrange(n)


def chosen(layout: Layout, seed: int | None) -> dict[str, int]:
    return {name: choice_index(name, seed, len(c["at"])) for name, c in layout.choices.items()}


def unchosen(layout: Layout, places: list, seed: int | None) -> list:
    """The places of per-seed things that this seed leaves empty (placements, or fixture boxes): MuJoCo skips them
    and the camera hides them."""
    pick = chosen(layout, seed)
    return [p for p in places if p.choice is not None and p.option != pick[p.choice]]


def choice_region(layout: Layout, name: str, k: int) -> tuple[float, float, float, float]:
    """The region `near_m` around place k of a per-seed thing, inside the outer walls."""
    c = layout.choices[name]
    x, y, r = float(c["at"][k][0]), float(c["at"][k][1]), float(c.get("near_m", 1.5))
    x0, y0, x1, y1 = layout.size()
    return max(x0, x - r), max(y0, y - r), min(x1, x + r), min(y1, y + r)


def footprint(p: Placement, size: tuple) -> list[tuple[float, float]]:
    """The four corners of a placement's bounding box on the floor."""
    hx, hy = size[0] * p.scale / 2, size[1] * p.scale / 2
    c, s = math.cos(p.yaw), math.sin(p.yaw)
    return [(p.x + c * dx - s * dy, p.y + s * dx + c * dy) for dx, dy in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))]


def room_lights(layout: Layout) -> list[dict]:
    """One ceiling panel per room, sized and powered by the room's floor area; none under an open sky."""
    if not layout.ceiling:
        return []
    per_m2 = layout.lights.get("watts_per_m2", 20.0)
    out = []
    for name, (x0, y0, x1, y1) in layout.rooms.items():
        w, d = x1 - x0, y1 - y0
        out.append({"room": name, "at": ((x0 + x1) / 2, (y0 + y1) / 2, layout.height - 0.02),
                    "size": (max(0.4, w / 3), max(0.4, d / 3)), "watts": per_m2 * w * d,
                    "fixture": name not in layout.lights.get("no_fixture", [])})
    return out
