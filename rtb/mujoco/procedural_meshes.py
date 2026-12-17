"""Smooth-shaded, sculpted procedural 3D triangle meshes (`rtb/mujoco/procedural_meshes.py`).

Pure-NumPy generators producing watertight, vertex-normal-averaged 3D meshes (`V`, `N`, `F`) for
RTB's built-in everyday & tableware shapes (`fork`, `spoon`, `dinner_knife`, `plate`, `bowl`, `cup`),
replacing blocky primitive boxes with smooth curved silhouettes and authentic specular reflections
while leaving MuJoCo collision geometry untouched.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _smooth_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Compute area-weighted smooth vertex normals for triangle mesh `(V, F)`."""
    v = V.astype(np.float64)
    p0 = v[F[:, 0]]
    p1 = v[F[:, 1]]
    p2 = v[F[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    n = np.zeros_like(v)
    np.add.at(n, F[:, 0], fn)
    np.add.at(n, F[:, 1], fn)
    np.add.at(n, F[:, 2], fn)
    norms = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(norms > 1e-12, n / np.maximum(norms, 1e-12), np.array([0.0, 0.0, 1.0]))
    return n.astype(np.float32)


def _merge_meshes(parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Concatenate `(V, N, F)` mesh tuples into one indexed mesh."""
    vs, ns, fs = [], [], []
    off = 0
    for V, N, F in parts:
        vs.append(V.astype(np.float32))
        ns.append(N.astype(np.float32))
        fs.append(F.astype(np.int32) + off)
        off += len(V)
    return np.vstack(vs), np.vstack(ns), np.vstack(fs)


def _loft_rings(
    rings: list[np.ndarray],
    *,
    cap_start: bool = True,
    cap_end: bool = True,
    closed_u: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Loft a sequence of `(K, 3)` cross-section rings into a watertight smooth-shaded mesh `(V, N, F)`.

    Each ring is ordered counter-clockwise in `(y, z)` when looking along `+x` (so outward normals point away
    from the spine).
    """
    n_r = len(rings)
    k = len(rings[0])
    verts_list = [r.astype(np.float64) for r in rings]
    faces: list[list[int]] = []

    for i in range(n_r - 1):
        r0 = i * k
        r1 = (i + 1) * k
        lim = k if closed_u else k - 1
        for j in range(lim):
            jn = (j + 1) % k
            # Outward winding when ring winds +y -> +z -> -y -> -z advancing along +x:
            # (r0+j, r1+j, r1+jn) has cross(dx, d_theta) pointing outward!
            faces.append([r0 + j, r1 + j, r1 + jn])
            faces.append([r0 + j, r1 + jn, r0 + jn])

    V = np.vstack(verts_list)
    if cap_start:
        c0 = len(V)
        V = np.vstack([V, rings[0].mean(axis=0, keepdims=True)])
        for j in range(k):
            jn = (j + 1) % k
            faces.append([c0, jn, j])
    if cap_end:
        c1 = len(V)
        last = (n_r - 1) * k
        V = np.vstack([V, rings[-1].mean(axis=0, keepdims=True)])
        for j in range(k):
            jn = (j + 1) % k
            faces.append([c1, last + j, last + jn])

    F = np.asarray(faces, dtype=np.int32)
    # Verify outward orientation on closed shells using signed volume
    if cap_start and cap_end and closed_u:
        v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        vol6 = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))))
        if vol6 < 0.0:
            F = F[:, [0, 2, 1]]
    N = _smooth_normals(V, F)
    return V.astype(np.float32), N, F


def _superellipse_ring(
    x: float,
    yc: float,
    zc: float,
    ry: float,
    rz: float,
    *,
    k: int = 18,
    p: float = 2.4,
) -> np.ndarray:
    """Return `(k, 3)` points around a smooth rounded superellipse in the YZ plane at `x`."""
    theta = np.linspace(0.0, 2.0 * math.pi, k, endpoint=False)
    ct, st = np.cos(theta), np.sin(theta)
    exp = 2.0 / max(float(p), 0.5)
    y = yc + ry * np.sign(ct) * (np.abs(ct) ** exp)
    z = zc + rz * np.sign(st) * (np.abs(st) ** exp)
    return np.stack([np.full(k, x), y, z], axis=1)


def _sphere_cap(cx: float, cy: float, cz: float, rx: float, ry: float, rz: float, *, nu: int = 12, nv: int = 16) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth UV ellipsoid centered at `(cx, cy, cz)` with radii `(rx, ry, rz)`."""
    rings: list[np.ndarray] = []
    for i in range(1, nu):
        phi = -0.5 * math.pi + math.pi * (i / nu)
        cp, sp = math.cos(phi), math.sin(phi)
        th = np.linspace(0.0, 2.0 * math.pi, nv, endpoint=False)
        x = cx + rx * sp
        y = cy + ry * cp * np.cos(th)
        z = cz + rz * cp * np.sin(th)
        rings.append(np.stack([np.full(nv, x), y, z], axis=1))
    return _loft_rings(rings, cap_start=True, cap_end=True)


def add_procedural_mesh(
    spec: Any,
    body: Any,
    *,
    name: str,
    V: np.ndarray,
    N: np.ndarray,
    F: np.ndarray,
    material: str,
    group: int = 1,
) -> None:
    """Register `(V, N, F)` as a visual-only `mjGEOM_MESH` geom on `body`."""
    import mujoco

    me = spec.add_mesh(name=name)
    me.uservert = np.ascontiguousarray(V, dtype=np.float32).ravel()
    me.usernormal = np.ascontiguousarray(N, dtype=np.float32).ravel()
    me.userface = np.ascontiguousarray(F, dtype=np.int32).ravel()
    me.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    body.add_geom(
        name=name,
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname=name,
        material=material,
        contype=0,
        conaffinity=0,
        mass=0.0,
        group=group,
    )


# ------------------------------------------------------------------ Sculpted Laguiole / Classic Cutlery
def build_cutlery_handle_meshes(
    L: float,
    W: float,
    H: float,
    *,
    handle_frac: float = 0.45,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]], float]:
    """Build smooth sculpted Laguiole-style handle meshes: `scales` (resin/wood), `bolster` (chrome caps+tang), `rivets`.

    Returns `(meshes_dict, x_front)` where `x_front` is where the metallic neck/blade emerges along `+x`.
    """
    x0 = -L * 0.5
    h_len = L * handle_frac
    h_ry = min(W * 0.32, 0.0085)
    h_rz = H * 0.46

    cap_l = L * 0.042
    bol_l = L * 0.062
    body_x0 = x0 + cap_l
    body_x1 = x0 + h_len - bol_l
    body_l = max(0.015, body_x1 - body_x0)

    def _profile(t: float) -> tuple[float, float, float]:
        # Gentle ergonomic Laguiole belly swell + subtle upward curve near middle
        wy = 0.84 + 0.19 * math.sin(math.pi * (t ** 0.85)) - 0.10 * t
        wz = 0.84 + 0.17 * math.sin(math.pi * (t ** 0.90)) - 0.06 * t
        zc = 0.05 * H * math.sin(math.pi * t)
        return h_ry * wy, h_rz * wz, zc

    # 1. Smooth contoured handle scales (resin/wood grip)
    scale_rings: list[np.ndarray] = []
    n_st = 16
    for i in range(n_st + 1):
        t = i / n_st
        x = body_x0 + t * body_l
        ry, rz, zc = _profile(t)
        scale_rings.append(_superellipse_ring(x, 0.0, zc, ry, rz, k=20, p=2.4))
    scales_mesh = _loft_rings(scale_rings, cap_start=True, cap_end=True)

    # 2. Polished metallic pommel endcap + tapered front bolster ferrule + subtle dorsal full-tang spine
    metal_parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    # Rear rounded metallic pommel cap
    ry0, rz0, zc0 = _profile(0.0)
    pom_rings: list[np.ndarray] = []
    for i in range(9):
        u = i / 8.0
        # Dome profile from tip (x0) to join (body_x0)
        rad_s = math.sqrt(max(0.02, 1.0 - (1.0 - u) ** 2))
        x = x0 + u * cap_l
        pom_rings.append(_superellipse_ring(x, 0.0, zc0 * u, ry0 * 0.98 * rad_s, rz0 * 0.98 * rad_s, k=20, p=2.2))
    metal_parts.append(_loft_rings(pom_rings, cap_start=True, cap_end=True))

    # Front contoured tapered stainless bolster ferrule (flows smoothly into slim steel neck!)
    ry1, rz1, zc1 = _profile(1.0)
    bol_rings: list[np.ndarray] = []
    for i in range(10):
        u = i / 9.0
        x = body_x1 + u * bol_l
        # Smooth S-taper from handle end down to slim neck entry
        ease = 0.5 - 0.5 * math.cos(math.pi * u)
        ry = ry1 * (1.02 - 0.56 * ease)
        rz = rz1 * (1.02 - 0.54 * ease)
        zc = zc1 * (1.0 - ease) + (-H * 0.14) * ease
        bol_rings.append(_superellipse_ring(x, 0.0, zc, ry, rz, k=20, p=2.3))
    metal_parts.append(_loft_rings(bol_rings, cap_start=True, cap_end=True))

    # Subtle recessed stainless full-tang strip visible along top & bottom edges of handle
    tang_rings: list[np.ndarray] = []
    for i in range(n_st + 1):
        t = i / n_st
        x = body_x0 + t * body_l
        ry, rz, zc = _profile(t)
        tang_rings.append(_superellipse_ring(x, 0.0, zc, ry * 0.16, rz * 1.025, k=12, p=3.0))
    metal_parts.append(_loft_rings(tang_rings, cap_start=True, cap_end=True))
    bolster_mesh = _merge_meshes(metal_parts)

    # 3. Three smooth domed stainless rivet pins flush-seated on top & bottom of handle
    rivet_parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    riv_r = min(0.0019, h_ry * 0.24)
    for t_riv in (0.24, 0.50, 0.76):
        rx = body_x0 + t_riv * body_l
        _, rz, zc = _profile(t_riv)
        rivet_parts.append(_sphere_cap(rx, 0.0, zc + rz * 0.96, riv_r, riv_r, riv_r * 0.55, nu=8, nv=12))
        rivet_parts.append(_sphere_cap(rx, 0.0, zc - rz * 0.96, riv_r, riv_r, riv_r * 0.55, nu=8, nv=12))
    rivets_mesh = _merge_meshes(rivet_parts)

    return {"scales": scales_mesh, "bolster": bolster_mesh, "rivets": rivets_mesh}, x0 + h_len


def build_fork_head_mesh(x_start: float, L: float, W: float, H: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a continuous curved-arch stainless dinner fork neck, flared shoulder, and 4 smoothly tapered tines."""
    x_end = L * 0.5
    head_l = max(0.05, x_end - x_start)
    neck_l = head_l * 0.42
    sh_l = head_l * 0.18
    x_sh0 = x_start + neck_l
    x_tine0 = x_sh0 + sh_l
    tine_l = max(0.015, x_end - x_tine0)
    t_thick = max(0.0016, H * 0.14)

    def _arch_z(x: float) -> float:
        # Authentic subtle spoon/fork ergonomic S-arch along X (dips slightly at shoulder, curls gently up at tips)
        u = np.clip((x - x_start) / head_l, 0.0, 1.0)
        return -H * 0.14 - H * 0.14 * math.sin(math.pi * (u ** 0.85)) + H * 0.18 * (u ** 2.6)

    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    # 1. Continuous lofted tapered neck -> sculpted curved shoulder
    ns_rings: list[np.ndarray] = []
    n_ns = 18
    for i in range(n_ns + 1):
        u = i / n_ns
        x = x_start + u * (neck_l + sh_l)
        if x <= x_sh0:
            v = (x - x_start) / max(neck_l, 1e-5)
            # Slender hourglass neck (narrowest at middle, gently widening toward shoulder)
            ry = W * (0.14 - 0.035 * math.sin(math.pi * v) + 0.05 * (v ** 2))
            rz = t_thick * (1.25 - 0.35 * v)
        else:
            v = (x - x_sh0) / max(sh_l, 1e-5)
            ease = v * v * (3.0 - 2.0 * v)
            ry = W * (0.19 + 0.29 * ease)
            rz = t_thick * (0.90 - 0.12 * ease)
        # Concave cross-section curve across the shoulder width!
        zc = _arch_z(x)
        ring = _superellipse_ring(x, 0.0, zc, ry, rz, k=20, p=2.8)
        if x > x_sh0:
            v = (x - x_sh0) / max(sh_l, 1e-5)
            # Subtle upward bowl cup across Y on the shoulder
            ring[:, 2] += v * (H * 0.14) * ((ring[:, 1] / max(W * 0.5, 1e-5)) ** 2)
        ns_rings.append(ring)
    parts.append(_loft_rings(ns_rings, cap_start=True, cap_end=True))

    # 2. Four gracefully curved, smoothly tapered pointed stainless tines
    tine_ys = [-0.39 * W, -0.13 * W, 0.13 * W, 0.39 * W]
    for ty in tine_ys:
        t_rings: list[np.ndarray] = []
        n_t = 12
        # Outer tines gently curve slightly inward toward the very tips like real tableware
        outer_curve = -0.055 * ty
        y_cup_z = (H * 0.14) * ((ty / max(W * 0.5, 1e-5)) ** 2)
        for i in range(n_t + 1):
            u = i / n_t
            x = x_tine0 - 0.003 * (1.0 - u) + u * tine_l
            # Smooth width & thickness taper down to a sharp polished rounded point
            w_taper = (1.0 - 0.84 * (u ** 1.7))
            z_taper = (1.0 - 0.72 * (u ** 1.5))
            ry = max(0.00035, W * 0.052 * w_taper)
            rz = max(0.00030, t_thick * 0.72 * z_taper)
            yc = ty + outer_curve * (u ** 2.2)
            zc = _arch_z(x) + y_cup_z * (1.0 - 0.45 * u) + H * 0.09 * (u ** 2.0)
            t_rings.append(_superellipse_ring(x, yc, zc, ry, rz, k=12, p=2.2))
        parts.append(_loft_rings(t_rings, cap_start=True, cap_end=True))

    return _merge_meshes(parts)


def build_dinner_knife_blade_mesh(x_start: float, L: float, W: float, H: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a sleek, continuously swept steak/dinner knife blade with true beveled wedge cross-section."""
    x_end = L * 0.5
    blade_l = max(0.04, x_end - x_start)
    spine_rz = max(0.0012, H * 0.12)
    edge_rz = max(0.00022, spine_rz * 0.18)

    rings: list[np.ndarray] = []
    n_st = 28
    # Cross-section: 16 points around a true beveled knife blade profile (rounded thick spine at +y -> sharp bevel at -y)
    # Parameterized in normalized (ny in [-1, 1], nz in [-1, 1])
    k = 16
    s_vals = np.linspace(0.0, 2.0 * math.pi, k, endpoint=False)
    # Map angle to clean wedge cross-section: +y is thick rounded spine, -y is razor cutting edge!
    c = np.cos(s_vals)
    s = np.sin(s_vals)
    # Thickness factor along Y: thick at spine (c=+1), linear bevel taper toward cutting edge (c=-1)
    t_prof = 0.16 + 0.84 * (0.5 * (c + 1.0)) ** 0.72

    for i in range(n_st + 1):
        u = i / n_st
        x = x_start + u * blade_l
        # Authentic steak-knife silhouette: straight/gently-drooping dorsal spine (+y), curved sweeping belly (-y)
        if u < 0.06:
            # Smooth heel transition emerging from bolster
            t0 = u / 0.06
            y_spine = W * (0.24 + 0.14 * t0)
            y_edge = -W * (0.20 + 0.24 * t0)
        elif u < 0.68:
            t0 = (u - 0.06) / 0.62
            y_spine = W * (0.38 - 0.03 * t0)
            y_edge = -W * (0.44 - 0.06 * t0)
            # Fine authentic steak-knife micro-serration along the cutting edge
            y_edge += W * 0.007 * math.sin(2.0 * math.pi * 22.0 * t0)
        else:
            t0 = (u - 0.68) / 0.32
            # Smooth sweeping curve of belly & spine meeting at crisp tip
            y_spine = W * (0.35 - 0.17 * (t0 ** 1.8))
            y_edge = -W * (0.38 - 0.54 * (t0 ** 1.35))
            if u > 0.97:
                # Taper cleanly to a rounded tip point
                tip_s = (1.0 - u) / 0.03
                ym = 0.5 * (y_spine + y_edge)
                y_spine = ym + (y_spine - ym) * max(0.08, tip_s)
                y_edge = ym + (y_edge - ym) * max(0.08, tip_s)

        ymid = 0.5 * (y_spine + y_edge)
        half_w = max(0.0003, 0.5 * (y_spine - y_edge))
        thick = spine_rz * (1.0 - 0.62 * (u ** 1.4))
        zc = -H * 0.14 - H * 0.04 * math.sin(math.pi * u)

        ys = ymid + half_w * c
        zs = zc + np.maximum(edge_rz, thick * t_prof) * s
        rings.append(np.stack([np.full(k, x), ys, zs], axis=1))

    return _loft_rings(rings, cap_start=True, cap_end=True)


def build_spoon_head_mesh(x_start: float, L: float, W: float, H: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a continuous curved stainless spoon neck + true 3D doubly-curved concave teardrop spoon bowl!"""
    x_end = L * 0.5
    head_l = max(0.05, x_end - x_start)
    neck_l = head_l * 0.42
    bowl_x0 = x_start + neck_l
    bowl_l = max(0.035, x_end - bowl_x0)
    t_thick = max(0.0014, H * 0.13)
    bowl_depth = max(0.0055, H * 0.56)

    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    # 1. Slender arched stainless neck flowing from bolster into bowl heel
    neck_rings: list[np.ndarray] = []
    n_nk = 14
    for i in range(n_nk + 1):
        u = i / n_nk
        x = x_start + u * (neck_l + bowl_l * 0.08)
        ry = W * (0.115 - 0.025 * math.sin(math.pi * u) + 0.045 * (u ** 2))
        rz = t_thick * (1.25 - 0.35 * u)
        zc = -H * 0.12 - H * 0.18 * (u ** 1.3)
        neck_rings.append(_superellipse_ring(x, 0.0, zc, ry, rz, k=16, p=2.5))
    parts.append(_loft_rings(neck_rings, cap_start=True, cap_end=True))

    # 2. True 3D doubly-curved concave oval tablespoon bowl (upper concave well + lower convex shell + rolled rim!)
    # Parameterize bowl in (u in [0..1] along length, s in [-1..1] across width)
    nu, ns = 28, 20
    u_vals = np.linspace(0.0, 1.0, nu)
    s_vals = np.linspace(-1.0, 1.0, ns)

    def _bowl_width(u: float) -> float:
        # Classic smoothly rounded oval tablespoon silhouette: slender heel -> broad heart -> round tip!
        if u <= 0.0 or u >= 1.0:
            return 0.0005
        # Asymmetric smooth egg/oval curve (full rounded nose at u->1, gently tapered heel at u->0)
        return (W * 0.50) * (math.sin(math.pi * (u ** 0.86)) ** 0.50) * (0.76 + 0.24 * math.sin(0.5 * math.pi * min(1.0, u * 1.4)))

    def _bowl_z_rim(u: float) -> float:
        # Rim rises slightly from heel toward tip
        return -H * 0.24 + H * 0.30 * math.sin(math.pi * (u ** 0.85)) + H * 0.08 * u

    # Build closed cross-section rings around each longitudinal slice (top concave arc -> right rim -> bottom convex arc -> left rim)
    bowl_rings: list[np.ndarray] = []
    for i, u in enumerate(u_vals):
        # Clamp ends slightly inward so start/end rings are clean tiny loops
        u_eff = float(np.clip(u, 0.008, 0.992))
        x = bowl_x0 + u * bowl_l
        hw = _bowl_width(u_eff)
        z_rim = _bowl_z_rim(u_eff)
        # Concave depth peaks smoothly in the heart of the bowl and vanishes at heel/tip & rims
        u_cup = math.sin(math.pi * u_eff) ** 0.85
        d_local = bowl_depth * u_cup
        th = t_thick * (0.72 + 0.25 * (1.0 - u_eff))

        # Top concave surface (left -> right) + bottom convex surface (right -> left) = closed 2*(ns-1) ring!
        pts_top = []
        pts_bot = []
        for s in s_vals:
            y = hw * float(s)
            # Parabolic concave cup across width: 0 at edges (|s|=1), deepest at center (s=0)
            cup = max(0.0, 1.0 - float(s) * float(s)) ** 0.88
            z_center = z_rim - d_local * cup
            # Slight rim rounding at |s| -> 1
            edge_t = th * (0.55 + 0.45 * math.sqrt(max(0.0, 1.0 - 0.85 * float(s) * float(s))))
            pts_top.append((x, y, z_center + 0.5 * edge_t))
            pts_bot.append((x, y, z_center - 0.5 * edge_t))
        # Closed loop without duplicating endpoints at s=-1 and s=+1
        loop = pts_top + list(reversed(pts_bot[1:-1]))
        bowl_rings.append(np.asarray(loop, dtype=np.float64))

    parts.append(_loft_rings(bowl_rings, cap_start=True, cap_end=True))
    return _merge_meshes(parts)


# ------------------------------------------------------------------ Lathe-Revolved Ceramic Tableware (Plate, Bowl, Cup)
def _lathe_profile(profile_rz: list[tuple[float, float]], *, segs: int = 44) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Revolve a closed 2D `(radius, z)` contour around the Z-axis into a smooth watertight 3D ceramic mesh."""
    rings: list[np.ndarray] = []
    th = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)
    ct, st = np.cos(th), np.sin(th)
    for r, z in profile_rz:
        rr = max(float(r), 1e-4)
        rings.append(np.stack([rr * ct, rr * st, np.full(segs, float(z))], axis=1))
    return _loft_rings(rings, cap_start=True, cap_end=True)


def build_plate_mesh(diam: float, h: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth lathe-revolved porcelain dinner plate with foot ring, concave well, and gently flared lip."""
    r = diam * 0.5
    z0 = -h * 0.5
    t = max(0.003, h * 0.22)
    prof = [
        (0.002, z0 + t * 0.35),
        (r * 0.54, z0 + t * 0.35),
        (r * 0.56, z0),                  # ceramic foot ring resting on table
        (r * 0.62, z0),
        (r * 0.66, z0 + h * 0.22),
        (r * 0.84, z0 + h * 0.58),
        (r * 0.98, z0 + h * 0.86),
        (r * 1.00, z0 + h * 0.96),       # smooth rolled outer rim
        (r * 0.98, z0 + h * 1.00),
        (r * 0.80, z0 + h * 0.78),
        (r * 0.65, z0 + t * 1.30),       # curved well transition
        (r * 0.56, z0 + t * 1.05),
        (0.002, z0 + t * 1.00),          # flat center eating well
    ]
    return _lathe_profile(prof, segs=48)


def build_bowl_mesh(diam: float, h: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth lathe-revolved hollow ceramic bowl with footed base, curved outer wall, rolled rim, and deep concave well."""
    r = diam * 0.5
    z0 = -h * 0.5
    t = max(0.004, min(0.008, diam * 0.045))
    prof = [
        (0.002, z0 + t * 0.4),
        (r * 0.44, z0 + t * 0.4),
        (r * 0.48, z0),                  # foot ring
        (r * 0.54, z0),
        (r * 0.72, z0 + h * 0.22),
        (r * 0.88, z0 + h * 0.50),
        (r * 0.97, z0 + h * 0.78),
        (r * 1.00, z0 + h * 0.96),
        (r * 0.98, z0 + h * 1.00),       # rolled lip
        (r * 0.94, z0 + h * 0.96),
        (r * 0.89, z0 + h * 0.76),
        (r * 0.78, z0 + h * 0.48),
        (r * 0.60, z0 + h * 0.22),
        (r * 0.36, z0 + t * 1.35),
        (0.002, z0 + t * 1.15),          # deep hollow interior floor
    ]
    return _lathe_profile(prof, segs=48)


def build_cup_mesh(diam: float, h: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Smooth lathe-revolved hollow ceramic mug/cup with slightly tapered wall, rolled lip, and hollow interior."""
    r = diam * 0.5
    z0 = -h * 0.5
    t = max(0.0035, min(0.006, diam * 0.065))
    prof = [
        (0.002, z0 + t * 0.3),
        (r * 0.82, z0 + t * 0.3),
        (r * 0.88, z0),
        (r * 0.93, z0 + h * 0.05),
        (r * 0.96, z0 + h * 0.45),
        (r * 1.00, z0 + h * 0.95),
        (r * 0.98, z0 + h * 1.00),       # smooth rolled lip
        (r * 0.93, z0 + h * 0.97),
        (r * 0.90, z0 + h * 0.45),
        (r * 0.84, z0 + t * 1.6),
        (r * 0.76, z0 + t * 1.2),
        (0.002, z0 + t * 1.15),          # hollow bottom inside
    ]
    return _lathe_profile(prof, segs=44)


def build_christmas_tree_meshes(
    diam: float,
    h: float,
    *,
    seed: int = 7,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Build a sculpted multi-material evergreen Christmas tree (local z in [-h/2, +h/2]).

    Returns watertight smooth-normal sub-meshes:
      - `foliage`: layered scalloped drooping spruce/fir bough tiers
      - `trunk`: tapered rough bark trunk
      - `skirt`: pleated circular floor tree skirt resting flush at `-h/2`
      - `lights`: spirally distributed warm-white glowing fairy-light bulbs
      - `ornaments_red`: glossy crimson/burgundy metallic baubles
      - `ornaments_gold`: metallic gold baubles + sculpted multi-ray starburst topper at `+h/2`
    """
    rng = np.random.default_rng(seed)
    z0 = -h * 0.5
    r_max = diam * 0.5
    is_tall = h >= 1.75
    n_tiers = 9 if is_tall else 6
    trunk_h = min(0.18, h * 0.10)
    topper_h = min(0.18, h * 0.085)
    tree_z_lo = z0 + trunk_h * 0.72
    tree_z_hi = z0 + h - topper_h * 0.70

    # 1. Layered scalloped drooping pine-bough tiers (organic frond silhouettes, never a flat smooth cone!)
    foliage_parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    segs = 36
    thetas = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)
    for ti in range(n_tiers):
        frac = ti / max(1, n_tiers - 1)  # 0 at bottom tier, 1 at top crown
        tier_base_z = tree_z_lo + frac * (tree_z_hi - tree_z_lo) * 0.88
        tier_h = (tree_z_hi - tree_z_lo) * (0.28 - 0.12 * frac)
        tier_r = r_max * ((1.0 - frac * 0.80) ** 0.92) * (1.03 if ti % 2 == 0 else 0.95)
        n_boughs = max(7, int(round(13 - 5 * frac)))
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        phase2 = float(rng.uniform(0.0, 2.0 * math.pi))

        # 5-ring loft per tier: inner stem underside -> scalloped drooping outer skirt -> upper stepped boughs -> stem
        rings: list[np.ndarray] = []
        ring_specs = (
            (0.20, 0.04, 0.02),
            (0.88, -0.05, 0.16),
            (1.00, 0.02, 0.22),
            (0.68, 0.48, 0.14),
            (0.16, 1.00, 0.03),
        )
        for r_scale, z_scale, scallop in ring_specs:
            wave = (
                1.0
                + scallop * np.cos(n_boughs * thetas + phase)
                + (scallop * 0.42) * np.sin((n_boughs + 3) * thetas + phase2)
            )
            rr = np.maximum(0.008, tier_r * r_scale * wave)
            droop = -0.035 * tier_h * np.maximum(0.0, np.cos(n_boughs * thetas + phase)) * r_scale
            zz = tier_base_z + z_scale * tier_h + droop
            ring = np.stack([rr * np.cos(thetas), rr * np.sin(thetas), zz], axis=-1)
            rings.append(ring)
        foliage_parts.append(_loft_rings(rings, cap_start=True, cap_end=True))

    # Add a dense inner evergreen core so no sky/wall leaks between bough tiers
    core_prof = [
        (0.005, tree_z_lo + 0.02),
        (r_max * 0.46, tree_z_lo + 0.04),
        (r_max * 0.28, tree_z_lo + (tree_z_hi - tree_z_lo) * 0.50),
        (r_max * 0.08, tree_z_hi - 0.02),
        (0.004, tree_z_hi + 0.02),
    ]
    foliage_parts.append(_lathe_profile(core_prof, segs=20))
    foliage_mesh = _merge_meshes(foliage_parts)

    # 2. Tapered rough brown bark trunk
    trunk_r = max(0.025, r_max * 0.11)
    trunk_prof = [
        (0.004, z0 + 0.005),
        (trunk_r * 1.15, z0 + 0.005),
        (trunk_r * 0.92, tree_z_lo + 0.12),
        (trunk_r * 0.35, tree_z_hi - 0.06),
        (0.004, tree_z_hi - 0.04),
    ]
    trunk_mesh = _lathe_profile(trunk_prof, segs=18)

    # 3. Softly pleated circular floor tree skirt resting flush on floor (clearly visible around lower boughs)
    skirt_r = r_max * (1.16 if is_tall else 1.12)
    sk_rings: list[np.ndarray] = []
    sk_segs = 36
    sk_th = np.linspace(0.0, 2.0 * math.pi, sk_segs, endpoint=False)
    for r_f, z_off, pleat in (
        (0.14, 0.042, 0.004),
        (0.50, 0.028, 0.008),
        (0.84, 0.016, 0.009),
        (1.00, 0.007, 0.005),
        (1.00, 0.001, 0.000),
    ):
        rr = skirt_r * r_f * (1.0 + 0.03 * np.cos(10 * sk_th))
        zz = z0 + z_off + pleat * np.sin(10 * sk_th)
        sk_rings.append(np.stack([rr * np.cos(sk_th), rr * np.sin(sk_th), zz], axis=-1))
    skirt_mesh = _loft_rings(sk_rings, cap_start=True, cap_end=True)

    # Helper: radial envelope at height fraction u in [0, 1]
    def _env_r(u: float) -> float:
        return r_max * ((1.0 - u * 0.80) ** 0.88)

    # 4. Warm-white glowing fairy light bulbs spiraled densely across every bough tier
    light_parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    n_lights = 185 if is_tall else 105
    bulb_r = 0.018 if is_tall else 0.013
    golden_angle = 2.399963229728653
    for i in range(n_lights):
        u = (i + 0.35) / n_lights
        u_jit = float(np.clip(u + rng.uniform(-0.014, 0.014), 0.02, 0.98))
        ang = i * golden_angle + float(rng.uniform(-0.18, 0.18))
        rr = _env_r(u_jit) * float(rng.uniform(0.86, 1.05))
        zz = tree_z_lo + u_jit * (tree_z_hi - tree_z_lo)
        light_parts.append(_sphere_cap(rr * math.cos(ang), rr * math.sin(ang), zz, bulb_r, bulb_r, bulb_r, nu=5, nv=8))
    lights_mesh = _merge_meshes(light_parts)

    # 5. Glossy crimson/burgundy metallic baubles (denser on tall hero tree)
    red_parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    n_red = 42 if is_tall else 14
    orn_r = 0.032 if is_tall else 0.018
    for i in range(n_red):
        u = 0.06 + 0.84 * ((i + 0.3) / n_red)
        ang = i * golden_angle * 1.37 + 0.7
        rr = _env_r(u) * float(rng.uniform(0.86, 0.98))
        zz = tree_z_lo + u * (tree_z_hi - tree_z_lo)
        red_parts.append(_sphere_cap(rr * math.cos(ang), rr * math.sin(ang), zz, orn_r, orn_r, orn_r * 1.08, nu=6, nv=10))
    ornaments_red_mesh = _merge_meshes(red_parts)

    # 6. Glossy champagne-gold baubles + sculpted multi-ray gold starburst tree topper at +h/2
    gold_parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    n_gold = 28 if is_tall else 12
    g_r = 0.028 if is_tall else 0.016
    for i in range(n_gold):
        u = 0.08 + 0.82 * ((i + 0.6) / n_gold)
        ang = i * golden_angle * 1.71 + 2.1
        rr = _env_r(u) * float(rng.uniform(0.85, 0.98))
        zz = tree_z_lo + u * (tree_z_hi - tree_z_lo)
        gold_parts.append(_sphere_cap(rr * math.cos(ang), rr * math.sin(ang), zz, g_r, g_r, g_r, nu=6, nv=10))

    # Starburst topper crowning z_top_c = z0 + h - topper_h * 0.48 (extends cleanly to +h/2)
    z_star = z0 + h - topper_h * 0.52
    star_r = topper_h * 0.56
    gold_parts.append(_sphere_cap(0.0, 0.0, z_star, star_r * 0.22, star_r * 0.22, star_r * 0.22, nu=6, nv=10))
    # 12 slender tapered sunburst spikes radiating out in 3D from the topper core
    ray_dirs = [
        (0.0, 0.0, 1.0),
        (0.70, 0.0, 0.71), (-0.70, 0.0, 0.71), (0.0, 0.70, 0.71), (0.0, -0.70, 0.71),
        (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0),
        (0.55, 0.55, 0.63), (-0.55, 0.55, 0.63), (0.55, -0.55, 0.63), (-0.55, -0.55, 0.63),
    ]
    for dx, dy, dz in ray_dirs:
        dvec = np.array([dx, dy, dz], dtype=np.float64)
        dvec /= np.linalg.norm(dvec)
        ref = np.array([1.0, 0.0, 0.0]) if abs(dvec[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        u_ax = np.cross(dvec, ref); u_ax /= np.linalg.norm(u_ax)
        v_ax = np.cross(dvec, u_ax)
        ray_rings: list[np.ndarray] = []
        th_ray = np.linspace(0.0, 2.0 * math.pi, 6, endpoint=False)
        for frac_r, rad_r in ((0.0, star_r * 0.08), (0.65, star_r * 0.035), (1.0, star_r * 0.005)):
            c = np.array([0.0, 0.0, z_star]) + dvec * (frac_r * star_r)
            ring = c[None, :] + (np.cos(th_ray)[:, None] * u_ax + np.sin(th_ray)[:, None] * v_ax) * rad_r
            ray_rings.append(ring)
        gold_parts.append(_loft_rings(ray_rings, cap_start=True, cap_end=True))
    ornaments_gold_mesh = _merge_meshes(gold_parts)

    return {
        "foliage": foliage_mesh,
        "trunk": trunk_mesh,
        "skirt": skirt_mesh,
        "lights": lights_mesh,
        "ornaments_red": ornaments_red_mesh,
        "ornaments_gold": ornaments_gold_mesh,
    }
