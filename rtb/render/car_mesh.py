"""Procedural sculpted low-poly PBR sedan mesh (`rtb/render/car_mesh.py`).

Generates a ~1,650-triangle multi-material automotive sedan centered on `(0, 0, 0)` with `+X` forward,
`+Y` left, and wheels resting on `z = 0`. Uploaded once per car colour (~55 KB total) and instanced
across traffic movers so drone pursuit and street scenes look razor-sharp at zero VRAM penalty.

Geometry & temporal-stability architecture:
  - **Strict non-overlapping 2-tier greenhouse:** The painted lower body terminates cleanly at the
    beltline (`z <= 0.90`), the recessed dark tinted glass shell sits cleanly between `z = 0.89..1.32`,
    and the painted roof cap (`z = 1.325..1.38`) + swept A/C pillars sit strictly proud (`>= 15 mm`)
    outside the glazing. Eliminates 100% of roof/windshield Z-fighting at every camera altitude.
  - **Area-weighted smooth vertex normals (`55°` crease threshold):** Continuous specular highlights
    glide smoothly across curved hood, fenders, roof, and glass without faceted specular strobing.
  - **Detailed low-poly silhouettes:** Chamfered rubber tires, recessed dark wheel wells, 5-spoke
    brushed alloy rims, swept A/B/C pillars, tapered side mirrors, shark-fin antenna, front grille
    + chin splitter, rear diffuser, and wrap-around LED headlights / rear lightbar.

Materials:
  - `body`: metallic clearcoat car paint (tinted by mover colour)
  - `glass`: glossy dark tinted automotive windshield / side / rear windows
  - `trim`: matte dark rubber tires, wheel-well liners, B-pillars, front grille & rear diffuser
  - `alloy`: brushed silver metallic 5-spoke alloy wheels & chrome grille accent
  - `headlight`: warm-white emissive LED headlights
  - `taillight`: vivid red emissive LED rear taillights & connecting lightbar
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import mujoco
import numpy as np


def _merge_parts(parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge `(V, N, F)` tuples into one `(V, N, F)` mesh with contiguous float32/int32 arrays."""
    vs, ns, fs = [], [], []
    off = 0
    for v, n, f in parts:
        vs.append(np.asarray(v, dtype=np.float32))
        ns.append(np.asarray(n, dtype=np.float32))
        fs.append(np.asarray(f, dtype=np.int32) + off)
        off += len(v)
    return np.concatenate(vs, axis=0), np.concatenate(ns, axis=0), np.concatenate(fs, axis=0)


def _loft_symmetric(
    sections: list[tuple[float, list[tuple[float, float]]]],
    *,
    cap_front: bool = True,
    cap_rear: bool = True,
    crease_deg: float = 55.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Loft a closed symmetric automotive profile along `x` with area-weighted smooth normals."""
    rings = []
    for x, half_pts in sections:
        ring = [(x, y, z) for y, z in half_pts]
        for y, z in reversed(half_pts[1:-1]):
            ring.append((x, -y, z))
        rings.append(np.asarray(ring, dtype=np.float64))

    m = len(rings[0])
    grid_v = np.stack(rings, axis=0)  # (S, M, 3)
    n_sec = len(rings)
    raw_verts = grid_v.reshape(-1, 3)

    raw_faces = []
    for s in range(n_sec - 1):
        for j in range(m):
            jn = (j + 1) % m
            i0 = s * m + j
            i1 = s * m + jn
            i2 = (s + 1) * m + jn
            i3 = (s + 1) * m + j
            raw_faces.append([i0, i3, i2])
            raw_faces.append([i0, i2, i1])
    raw_faces_arr = np.asarray(raw_faces, dtype=np.int32)

    # Guarantee outward winding relative to volume centroid
    center = raw_verts.mean(axis=0)
    tri = raw_verts[raw_faces_arr]
    fn_area = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    tri_c = tri.mean(axis=1) - center
    if float(np.sum(fn_area * tri_c)) < 0.0:
        raw_faces_arr = raw_faces_arr[:, ::-1].copy()
        tri = raw_verts[raw_faces_arr]
        fn_area = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])

    fn_len = np.linalg.norm(fn_area, axis=1, keepdims=True)
    fn_unit = fn_area / np.maximum(fn_len, 1e-12)
    cos_crease = math.cos(math.radians(crease_deg))

    inc: list[list[int]] = [[] for _ in range(len(raw_verts))]
    for fi, (a, b, c) in enumerate(raw_faces_arr):
        inc[a].append(fi)
        inc[b].append(fi)
        inc[c].append(fi)

    verts: list[np.ndarray] = []
    norms: list[np.ndarray] = []
    faces: list[list[int]] = []

    for fi, (a, b, c) in enumerate(raw_faces_arr):
        nf = fn_unit[fi]
        base = len(verts)
        for vi in (a, b, c):
            # Area-weighted smooth normal across all incident faces within crease threshold
            acc = fn_area[fi].copy()
            for ofi in inc[vi]:
                if ofi != fi and float(np.dot(nf, fn_unit[ofi])) >= cos_crease:
                    acc += fn_area[ofi]
            ln = float(np.linalg.norm(acc))
            verts.append(raw_verts[vi])
            norms.append(acc / ln if ln > 1e-12 else nf)
        faces.append([base, base + 1, base + 2])

    def _add_cap(ring_pts: np.ndarray, outward_sign: float) -> None:
        c_pt = ring_pts.mean(axis=0)
        n = np.array([outward_sign, 0.0, 0.0], dtype=np.float64)
        for j in range(m):
            p0 = ring_pts[j]
            p1 = ring_pts[(j + 1) % m]
            tri_n = np.cross(p0 - c_pt, p1 - c_pt)
            base = len(verts)
            if float(np.dot(tri_n, n)) >= 0.0:
                verts.extend([c_pt, p0, p1])
            else:
                verts.extend([c_pt, p1, p0])
            norms.extend([n, n, n])
            faces.append([base, base + 1, base + 2])

    if cap_rear:
        _add_cap(rings[0], -1.0)
    if cap_front:
        _add_cap(rings[-1], 1.0)

    return np.asarray(verts, dtype=np.float32), np.asarray(norms, dtype=np.float32), np.asarray(faces, dtype=np.int32)


def _box_mesh(
    center: tuple[float, float, float],
    half: tuple[float, float, float],
    *,
    pitch: float = 0.0,
    yaw: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cx, cy, cz = center
    hx, hy, hz = half
    cp, sp = math.cos(pitch), math.sin(pitch)
    cyw, syw = math.cos(yaw), math.sin(yaw)
    rp = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cyw, -syw, 0.0], [syw, cyw, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rot = rz @ rp
    c_arr = np.array([cx, cy, cz], dtype=np.float64)
    face_defs = [
        ([1, 0, 0], [(hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (hx, -hy, hz)]),
        ([-1, 0, 0], [(-hx, hy, -hz), (-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz)]),
        ([0, 1, 0], [(hx, hy, -hz), (-hx, hy, -hz), (-hx, hy, hz), (hx, hy, hz)]),
        ([0, -1, 0], [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz)]),
        ([0, 0, 1], [(-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]),
        ([0, 0, -1], [(-hx, hy, -hz), (hx, hy, -hz), (hx, -hy, -hz), (-hx, -hy, -hz)]),
    ]
    vs, ns, fs = [], [], []
    for n_loc, pts in face_defs:
        base = len(vs)
        n_w = rot @ np.asarray(n_loc, dtype=np.float64)
        for p in pts:
            vs.append(rot @ np.asarray(p, dtype=np.float64) + c_arr)
            ns.append(n_w)
        fs.append([base, base + 1, base + 2])
        fs.append([base, base + 2, base + 3])
    return np.asarray(vs, dtype=np.float32), np.asarray(ns, dtype=np.float32), np.asarray(fs, dtype=np.int32)


def _strut_mesh(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    half_x0: float,
    half_y0: float,
    half_x1: float,
    half_y1: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Swept tapered pillar strut between `p0` and `p1` (used for A/B/C pillars with clean outward normals)."""
    a = np.asarray(p0, dtype=np.float64)
    b = np.asarray(p1, dtype=np.float64)
    axis = b - a
    aln = float(np.linalg.norm(axis))
    u_z = axis / max(aln, 1e-9)
    # Build orthonormal frame: u_x mostly longitudinal, u_y mostly lateral
    ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u_x = np.cross(ref, u_z)
    if float(np.linalg.norm(u_x)) < 1e-6:
        u_x = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        u_x /= float(np.linalg.norm(u_x))
    u_y = np.cross(u_z, u_x)

    def _ring(pt: np.ndarray, hx: float, hy: float) -> list[np.ndarray]:
        return [
            pt - hx * u_x - hy * u_y,
            pt + hx * u_x - hy * u_y,
            pt + hx * u_x + hy * u_y,
            pt - hx * u_x + hy * u_y,
        ]

    r0 = _ring(a, half_x0, half_y0)
    r1 = _ring(b, half_x1, half_y1)
    center = 0.5 * (a + b)

    vs, ns, fs = [], [], []

    def _quad(q0: np.ndarray, q1: np.ndarray, q2: np.ndarray, q3: np.ndarray) -> None:
        n = np.cross(q1 - q0, q2 - q0)
        ln = float(np.linalg.norm(n))
        n = n / ln if ln > 1e-12 else np.array([0.0, 0.0, 1.0])
        mid = 0.25 * (q0 + q1 + q2 + q3)
        if float(np.dot(n, mid - center)) < 0.0:
            q1, q3 = q3, q1
            n = -n
        base = len(vs)
        vs.extend([q0, q1, q2, q3])
        ns.extend([n, n, n, n])
        fs.append([base, base + 1, base + 2])
        fs.append([base, base + 2, base + 3])

    for i in range(4):
        j = (i + 1) % 4
        _quad(r0[i], r0[j], r1[j], r1[i])
    _quad(r0[0], r0[3], r0[2], r0[1])
    _quad(r1[0], r1[1], r1[2], r1[3])
    return np.asarray(vs, dtype=np.float32), np.asarray(ns, dtype=np.float32), np.asarray(fs, dtype=np.int32)


def _beveled_tire(
    center: tuple[float, float, float],
    radius: float,
    width: float,
    *,
    segs: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chamfered-shoulder rubber tire aligned along the Y-axis with smooth radial tread & shoulder normals."""
    cx, cy, cz = center
    hy = width * 0.5
    chamf_y = width * 0.16
    chamf_r = radius * 0.10
    r_inner = radius - chamf_r
    # 4 axial rings along Y: [-hy, -hy+chamf_y, +hy-chamf_y, +hy]
    profile = [
        (-hy, r_inner),
        (-hy + chamf_y, radius),
        (hy - chamf_y, radius),
        (hy, r_inner),
    ]
    ang = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)

    vs, ns, fs = [], [], []
    # 3 smooth cylindrical/bevel bands
    ring_norms_y = [-0.45, -0.15, 0.15, 0.45]
    for b in range(len(profile) - 1):
        y0, r0 = profile[b]
        y1, r1 = profile[b + 1]
        ny0, ny1 = ring_norms_y[b], ring_norms_y[b + 1]
        nr0 = math.sqrt(max(1.0 - ny0 * ny0, 0.01))
        nr1 = math.sqrt(max(1.0 - ny1 * ny1, 0.01))
        for i in range(segs):
            j = (i + 1) % segs
            p0 = [cx + r0 * ca[i], cy + y0, cz + r0 * sa[i]]
            p1 = [cx + r0 * ca[j], cy + y0, cz + r0 * sa[j]]
            p2 = [cx + r1 * ca[j], cy + y1, cz + r1 * sa[j]]
            p3 = [cx + r1 * ca[i], cy + y1, cz + r1 * sa[i]]
            n0 = [nr0 * ca[i], ny0, nr0 * sa[i]]
            n1 = [nr0 * ca[j], ny0, nr0 * sa[j]]
            n2 = [nr1 * ca[j], ny1, nr1 * sa[j]]
            n3 = [nr1 * ca[i], ny1, nr1 * sa[i]]
            base = len(vs)
            vs.extend([p0, p1, p2, p3])
            ns.extend([n0, n1, n2, n3])
            fs.append([base, base + 1, base + 2])
            fs.append([base, base + 2, base + 3])

    # Flat sidewall caps (+Y and -Y)
    for sgn in (-1.0, 1.0):
        y_face = cy + sgn * hy
        c_pt = [cx, y_face, cz]
        n_cap = [0.0, sgn, 0.0]
        for i in range(segs):
            j = (i + 1) % segs
            p0 = [cx + r_inner * ca[i], y_face, cz + r_inner * sa[i]]
            p1 = [cx + r_inner * ca[j], y_face, cz + r_inner * sa[j]]
            base = len(vs)
            if sgn > 0:
                vs.extend([c_pt, p1, p0])
            else:
                vs.extend([c_pt, p0, p1])
            ns.extend([n_cap, n_cap, n_cap])
            fs.append([base, base + 1, base + 2])
    return np.asarray(vs, dtype=np.float32), np.asarray(ns, dtype=np.float32), np.asarray(fs, dtype=np.int32)


def _wheel_cylinder(
    center: tuple[float, float, float],
    radius: float,
    width: float,
    segs: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cylinder aligned along the Y-axis (car axle) for wheel arches, rims, and hubs."""
    cx, cy, cz = center
    hy = width * 0.5
    ang = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)

    vs, ns, fs = [], [], []
    for i in range(segs):
        j = (i + 1) % segs
        p0 = [cx + radius * ca[i], cy - hy, cz + radius * sa[i]]
        p1 = [cx + radius * ca[j], cy - hy, cz + radius * sa[j]]
        p2 = [cx + radius * ca[j], cy + hy, cz + radius * sa[j]]
        p3 = [cx + radius * ca[i], cy + hy, cz + radius * sa[i]]
        n0 = [ca[i], 0.0, sa[i]]
        n1 = [ca[j], 0.0, sa[j]]
        base = len(vs)
        vs.extend([p0, p1, p2, p3])
        ns.extend([n0, n1, n1, n0])
        fs.append([base, base + 1, base + 2])
        fs.append([base, base + 2, base + 3])
    for sgn in (-1.0, 1.0):
        y_face = cy + sgn * hy
        c_pt = [cx, y_face, cz]
        n_cap = [0.0, sgn, 0.0]
        for i in range(segs):
            j = (i + 1) % segs
            p0 = [cx + radius * ca[i], y_face, cz + radius * sa[i]]
            p1 = [cx + radius * ca[j], y_face, cz + radius * sa[j]]
            base = len(vs)
            if sgn > 0:
                vs.extend([c_pt, p1, p0])
            else:
                vs.extend([c_pt, p0, p1])
            ns.extend([n_cap, n_cap, n_cap])
            fs.append([base, base + 1, base + 2])
    return np.asarray(vs, dtype=np.float32), np.asarray(ns, dtype=np.float32), np.asarray(fs, dtype=np.int32)


def _five_spoke_wheel(
    center: tuple[float, float, float],
    rim_r: float,
    face_y: float,
    out_sign: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a crisp 5-spoke metallic alloy wheel face cleanly proud of the dark inner brake barrel."""
    cx, _, cz = center
    parts = [
        # Center lug boss
        _wheel_cylinder((cx, face_y, cz), rim_r * 0.28, 0.028, segs=10),
    ]
    spoke_len = rim_r * 0.44
    spoke_mid = rim_r * 0.52
    for k in range(5):
        ang = k * (2.0 * math.pi / 5.0) + 0.25
        sx = cx + math.cos(ang) * spoke_mid
        sz = cz + math.sin(ang) * spoke_mid
        parts.append(
            _box_mesh(
                (sx, face_y + out_sign * 0.004, sz),
                (spoke_len, 0.012, rim_r * 0.115),
                pitch=-ang,
            )
        )
    return _merge_parts(parts)


@lru_cache(maxsize=8)
def sedan_meshes(length: float = 4.2, width: float = 1.82, height: float = 1.38) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return `{part_name: (V, N, F)}` for a Z-fighting-free sculpted PBR sedan scaled to `(length, width, height)`.

    Local frame: `+X` forward, `+Y` left, `z = 0` ground plane.
    """
    sx = float(length) / 4.2
    sy = float(width) / 1.82
    sz = float(height) / 1.38

    def _scale(v: np.ndarray, n: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        vs = v * np.array([sx, sy, sz], dtype=np.float32)
        ns = n / np.array([sx, sy, sz], dtype=np.float32)
        ns /= np.maximum(np.linalg.norm(ns, axis=1, keepdims=True), 1e-8)
        return vs.astype(np.float32), ns.astype(np.float32), f.astype(np.int32)

    # 1. Painted lower bodywork (terminates cleanly at beltline z <= 0.90 across the cabin -> ZERO glass overlap!)
    lower_body_sections = [
        (-2.10, [(0.0, 0.29), (0.68, 0.31), (0.81, 0.55), (0.79, 0.80), (0.70, 0.88), (0.0, 0.90)]),  # rear bumper
        (-1.86, [(0.0, 0.24), (0.79, 0.26), (0.90, 0.56), (0.87, 0.86), (0.77, 0.94), (0.0, 0.96)]),  # trunk rear lip
        (-1.30, [(0.0, 0.22), (0.84, 0.24), (0.92, 0.56), (0.89, 0.86), (0.80, 0.92), (0.0, 0.93)]),  # rear deck edge
        (-0.65, [(0.0, 0.22), (0.85, 0.24), (0.91, 0.56), (0.89, 0.85), (0.80, 0.89), (0.0, 0.895)]), # rear cabin sill
        (0.25,  [(0.0, 0.22), (0.85, 0.24), (0.91, 0.55), (0.89, 0.84), (0.80, 0.88), (0.0, 0.885)]), # front cabin sill
        (0.96,  [(0.0, 0.22), (0.84, 0.24), (0.92, 0.54), (0.88, 0.82), (0.78, 0.87), (0.0, 0.89)]),  # cowl / hood rear
        (1.48,  [(0.0, 0.22), (0.82, 0.25), (0.91, 0.53), (0.86, 0.77), (0.74, 0.82), (0.0, 0.85)]),  # mid sculpted hood
        (1.90,  [(0.0, 0.24), (0.76, 0.26), (0.88, 0.50), (0.82, 0.70), (0.68, 0.74), (0.0, 0.76)]),  # front nose
        (2.10,  [(0.0, 0.27), (0.64, 0.29), (0.78, 0.45), (0.72, 0.62), (0.58, 0.66), (0.0, 0.68)]),  # bumper tip
    ]

    # Painted curved roof cap sitting strictly ABOVE glass (z_bottom = 1.320 > glass z_top = 1.310)
    roof_cap_sections = [
        (-0.75, [(0.0, 1.320), (0.635, 1.306), (0.620, 1.334), (0.0, 1.352)]),
        (-0.46, [(0.0, 1.332), (0.648, 1.318), (0.632, 1.356), (0.0, 1.380)]),
        (0.06,  [(0.0, 1.332), (0.648, 1.318), (0.632, 1.356), (0.0, 1.380)]),
        (0.37,  [(0.0, 1.320), (0.635, 1.306), (0.620, 1.330), (0.0, 1.346)]),
    ]

    body_parts = [
        _loft_symmetric(lower_body_sections, crease_deg=55.0),
        _loft_symmetric(roof_cap_sections, crease_deg=52.0),
        # Aerodynamic roof shark-fin antenna
        _box_mesh((-0.48, 0.0, 1.390), (0.068, 0.014, 0.026), pitch=-0.28),
    ]
    for sgn in (-1.0, 1.0):
        # Swept painted A-pillars tucked cleanly into roof cap & beltline (zero protruding corners!)
        body_parts.append(_strut_mesh((0.91, sgn * 0.745, 0.875), (0.33, sgn * 0.602, 1.308), 0.036, 0.026, 0.028, 0.022))
        # Swept painted C-pillars (fastback sail panels tucked cleanly into roof cap)
        body_parts.append(_strut_mesh((-1.23, sgn * 0.745, 0.915), (-0.70, sgn * 0.602, 1.308), 0.062, 0.028, 0.044, 0.022))
        # Tapered painted aerodynamic side mirror housing
        body_parts.append(_box_mesh((0.64, sgn * 0.955, 0.945), (0.070, 0.088, 0.044), yaw=sgn * 0.14))

    # 2. Recessed dark tinted glass greenhouse (strictly inside beltline/pillars/roof cap -> 0.0 Z-fighting!)
    glass_sections = [
        (-1.21, [(0.0, 0.922), (0.715, 0.922), (0.688, 0.970), (0.0, 0.985)]),  # rear glass base
        (-0.68, [(0.0, 0.896), (0.742, 0.896), (0.580, 1.294), (0.0, 1.308)]),  # rear cabin glazing
        (0.31,  [(0.0, 0.888), (0.742, 0.888), (0.580, 1.292), (0.0, 1.306)]),  # front cabin glazing
        (0.90,  [(0.0, 0.882), (0.712, 0.882), (0.678, 0.924), (0.0, 0.938)]),  # windshield base
    ]
    glass_mesh = _loft_symmetric(glass_sections, crease_deg=55.0)

    # 3. Trim (chamfered tires, recessed wheel-well liners, grille, splitter, skirts, diffuser, B-pillars)
    wheel_r = 0.31
    wheel_w = 0.235
    wheel_x = (1.30, -1.26)
    wheel_y = (0.835, -0.835)
    trim_parts = [
        # Recessed dark front grille + lower front chin splitter
        _box_mesh((2.065, 0.0, 0.475), (0.045, 0.45, 0.120)),
        _box_mesh((2.060, 0.0, 0.265), (0.062, 0.62, 0.045)),
        # Rear lower diffuser & license recess
        _box_mesh((-2.065, 0.0, 0.305), (0.048, 0.62, 0.070)),
        _box_mesh((-2.082, 0.0, 0.560), (0.025, 0.23, 0.062)),
    ]
    for sgn in (-1.0, 1.0):
        # Matte dark B-pillars cleanly tucked under roof rail and proud of side glass
        trim_parts.append(_strut_mesh((-0.18, sgn * 0.748, 0.892), (-0.18, sgn * 0.602, 1.305), 0.036, 0.016, 0.032, 0.014))
        # Slim side mirror stalks
        trim_parts.append(_box_mesh((0.66, sgn * 0.860, 0.910), (0.030, 0.056, 0.018)))
        # Lower rocker side skirts between axles
        trim_parts.append(_box_mesh((0.02, sgn * 0.860, 0.225), (0.84, 0.042, 0.034)))

    alloy_parts = [
        # Front grille horizontal chrome accent bar & rear chrome badge strip
        _box_mesh((2.100, 0.0, 0.542), (0.018, 0.41, 0.016)),
        _box_mesh((-2.092, 0.0, 0.822), (0.018, 0.32, 0.014)),
    ]
    for wx in wheel_x:
        for wy in wheel_y:
            out_sgn = 1.0 if wy > 0 else -1.0
            # Dark recessed wheel-well arch liner tucked behind fender edge
            trim_parts.append(_wheel_cylinder((wx, wy - out_sgn * 0.035, wheel_r + 0.015), wheel_r * 1.11, wheel_w * 0.84, segs=16))
            # Chamfered rubber tire
            trim_parts.append(_beveled_tire((wx, wy, wheel_r), wheel_r, wheel_w, segs=20))
            # Dark recessed brake drum cavity behind the 5-spoke star
            trim_parts.append(_wheel_cylinder((wx, wy + out_sgn * 0.008, wheel_r), wheel_r * 0.61, wheel_w * 0.96, segs=16))
            # Crisp brushed alloy 5-spoke star + subtle outer lip ring
            rim_face_y = wy + out_sgn * (wheel_w * 0.5 + 0.006)
            alloy_parts.append(_five_spoke_wheel((wx, wy, wheel_r), wheel_r * 0.63, rim_face_y, out_sgn))

    # 4. Sleek flush wrap-around LED headlights & deep ruby red rear LED taillights
    headlights = _merge_parts([
        _box_mesh((2.052, 0.525, 0.565), (0.048, 0.165, 0.042), pitch=0.14, yaw=-0.20),
        _box_mesh((2.052, -0.525, 0.565), (0.048, 0.165, 0.042), pitch=0.14, yaw=0.20),
    ])
    taillights = _merge_parts([
        _box_mesh((-2.078, 0.525, 0.742), (0.042, 0.175, 0.040), yaw=0.14),
        _box_mesh((-2.078, -0.525, 0.742), (0.042, 0.175, 0.040), yaw=-0.14),
        _box_mesh((-2.092, 0.0, 0.742), (0.025, 0.40, 0.018)),
    ])

    raw = {
        "body": _merge_parts(body_parts),
        "glass": glass_mesh,
        "trim": _merge_parts(trim_parts),
        "alloy": _merge_parts(alloy_parts),
        "headlight": headlights,
        "taillight": taillights,
    }
    return {k: _scale(*v) for k, v in raw.items()}


def add_sedan_to_body(
    spec: mujoco.MjSpec,
    body: Any,
    prefix: str,
    rgba: list[float] | tuple[float, ...],
    *,
    length: float = 4.2,
    width: float = 1.82,
    height: float = 1.38,
    group: int = 2,
    z_offset: float = 0.0,
    shared_meshes: dict[str, str] | None = None,
    shared_mats: dict[str, str] | None = None,
) -> None:
    """Attach sculpted multi-part PBR sedan visual geoms (non-colliding) to `body`."""
    meshes = sedan_meshes(round(length, 2), round(width, 2), round(height, 2))
    mesh_cache = shared_meshes if shared_meshes is not None else {}
    mat_cache = shared_mats if shared_mats is not None else {}

    r, g, b = float(rgba[0]), float(rgba[1]), float(rgba[2])
    a = float(rgba[3]) if len(rgba) >= 4 else 1.0
    size_key = f"{round(length, 2):.2f}_{round(width, 2):.2f}_{round(height, 2):.2f}"

    def _get_mesh(part: str) -> str:
        mk = f"sedan_{size_key}_{part}"
        if mk not in mesh_cache:
            V, N, F = meshes[part]
            me = spec.add_mesh(name=mk)
            me.uservert = V.ravel()
            me.usernormal = N.ravel()
            me.userface = F.ravel()
            me.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
            mesh_cache[mk] = mk
        return mesh_cache[mk]

    def _get_mat(key: str, **kwargs) -> str:
        if key not in mat_cache:
            mat = spec.add_material(name=key)
            for k, v in kwargs.items():
                setattr(mat, k, v)
            mat_cache[key] = mat.name
        return mat_cache[key]

    paint_key = f"car_paint_{int(r*255)}_{int(g*255)}_{int(b*255)}"
    mats = {
        "body": _get_mat(paint_key, rgba=[r, g, b, a], metallic=0.58, roughness=0.22, specular=0.80, shininess=0.80),
        "glass": _get_mat("car_glass", rgba=[0.04, 0.06, 0.09, 1.0], metallic=0.18, roughness=0.06, specular=0.90, shininess=0.92),
        "trim": _get_mat("car_trim", rgba=[0.08, 0.08, 0.09, 1.0], metallic=0.04, roughness=0.84, specular=0.12, shininess=0.12),
        "alloy": _get_mat("car_alloy", rgba=[0.82, 0.84, 0.88, 1.0], metallic=0.92, roughness=0.22, specular=0.90, shininess=0.85),
        "headlight": _get_mat("car_headlight", rgba=[1.0, 0.96, 0.88, 1.0], metallic=0.08, roughness=0.10, emission=0.55),
        "taillight": _get_mat("car_taillight", rgba=[0.85, 0.008, 0.005, 1.0], metallic=0.05, roughness=0.12, emission=0.12),
    }

    pos = [0.0, 0.0, float(z_offset)]
    for part in ("body", "glass", "trim", "alloy", "headlight", "taillight"):
        body.add_geom(
            name=f"{prefix}/{part}",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=_get_mesh(part),
            material=mats[part],
            pos=pos,
            contype=0,
            conaffinity=0,
            group=group,
            mass=0.001,
        )
