"""Fewer triangles for the cameras' visual models, by a tolerance in metres: quadric-error edge collapse on the
exported arrays, in numpy (rtb/blender/visual.py runs it on Blender's export).

The scenes are Poly Haven's models at the detail a still render wants: the house's four potted plants are 386,000 of
its 1.2 million triangles, a set of encyclopedias 67,000. A robot's camera, 640 x 480 from the floor, shows a fraction
of that, and MuJoCo's renderer pays for every triangle.

**What a collapse is.** A vertex is moved onto a neighbour (the neighbour stays where it is, so no new position, normal
or UV is ever invented: every corner of the result is a corner the model had), the two triangles on the edge between
them go, and the rest of the vertex's triangles follow it. Garland and Heckbert's quadrics (each vertex keeps the
planes of every triangle merged into it, weighted by area) order the collapses and hold the mean error.

**What a collapse may not do** (`tol` metres, a vertex's own; each is checked on the collapse itself, not left to the
quadric's mean):
- move any corner of a surviving triangle further than `tol` from the plane that triangle had in the export, or turn
  the triangle more than TURN_DEG from the way it faced there. A chair leg's ring of 16 sides so becomes 8, then 4 and
  stops (a triangular leg's sides would face 49 degrees off), and no leg, frame or table edge thinner than a few `tol`
  folds flat or goes: what vertex clustering did to them at 4 cm (the probe of 28 November);
- cross a line the picture shows. An edge is *hard* where the surface ends, where two materials meet, where the
  texture's coordinates jump (a seam), where the normals differ by more than CREASE_DEG (a crease), or where more
  than two triangles meet. A vertex on no hard edge may go to any neighbour; a vertex on exactly two (somewhere along
  a border, a seam or a crease) may go only along that line, and only while the line's next edge stays within `tol`
  of the line it was in the export; a vertex on any other number (a corner, a junction) stays. Both sides of a seam
  move together, since the vertices of the two sides are welded by position first, so no crack opens;
- pinch the surface (the two vertices' common neighbours must be the edge's own triangles' third corners), or take a
  corner whose triangle has no neighbour across the collapsing edge with its texture coordinates (a second sheet
  touching the surface at that vertex).
- make an edge of a triangle it changes longer than EDGE_M. MuJoCo's classic renderer lights a triangle at its
  corners and blends between them, so a wall of a few large triangles shows a lamp's pool as its corners place it,
  and the same wall cut another way shows another (seen on 29 November: a wall of the house went from warm to grey
  in the picture when the decimator made its few triangles fewer). The scenes' large faces stay as exported; the
  detail no camera shows is in small triangles, which go.

**The corners that move** take the normal and UV their neighbour triangle on the collapsing edge has at the vertex
they arrive at: the one with the same corner at the vertex they left (the same side of a seam or crease).

**In batches.** Each round finds every vertex's cheapest allowed collapse, keeps those whose neighbourhoods (both
vertices' rings) no cheaper one touches, checks them, and applies them all at once; a refused collapse is not tried
again. A world's objects are one mesh here, welded only within an object, so a round is a few dozen numpy passes over
all of it: the depot's 4.5 million triangles take minutes, with no compiled dependency. Rounds end when one yields
almost nothing.

`simplify(...)` runs it to each of `scales` times the tolerance in turn and returns each stage's triangles (the
export takes one stage: rtb/blender/visual.py's `_decimated`).
"""

from __future__ import annotations

import math

import numpy as np

CREASE_DEG = 30.0  # normals further apart than this across an edge make it a crease, which no collapse crosses
TURN_DEG = 45.0  # a surviving triangle faces within this of the way it did in the export
EDGE_M = 0.1  # no edge of a triangle a collapse changes is made longer than this (the module's text: light)
EDGE_WEIGHT = 10.0  # a hard edge's planes in its vertices' quadrics, against a triangle's own
MAX_ROUNDS = 400
PASSES = 6  # a round's passes over the collapses wanted, each keeping those no cheaper one left is near
DONE_SHARE = 1e-3  # a round that removes less than this share of the triangles left ends its stage


def _quadrics(n: np.ndarray, d: np.ndarray, w: np.ndarray) -> np.ndarray:
    """The plane n.x + d = 0 as a quadric's 10 coefficients, times w."""
    a, b, c = n[:, 0], n[:, 1], n[:, 2]
    return w[:, None] * np.stack([a * a, a * b, a * c, a * d, b * b, b * c, b * d, c * c, c * d, d * d], 1)


def _error(q: np.ndarray, x: np.ndarray) -> np.ndarray:
    """The summed weighted squared distance of x from a quadric's planes."""
    X, Y, Z = x[:, 0], x[:, 1], x[:, 2]
    return (q[:, 0] * X * X + 2 * q[:, 1] * X * Y + 2 * q[:, 2] * X * Z + 2 * q[:, 3] * X + q[:, 4] * Y * Y
            + 2 * q[:, 5] * Y * Z + 2 * q[:, 6] * Y + q[:, 7] * Z * Z + 2 * q[:, 8] * Z + q[:, 9])


def _spans(start: np.ndarray, count: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For rows that each own `count` consecutive places from `start`: every place, and the row it belongs to."""
    count = count.astype(np.int64)
    row = np.repeat(np.arange(len(count)), count)
    ends = np.cumsum(count)
    within = np.arange(int(ends[-1]) if len(ends) else 0) - np.repeat(ends - count, count)
    return start.astype(np.int64)[row] + within, row


def _in(sorted_keys: np.ndarray, keys: np.ndarray) -> np.ndarray:
    if not len(sorted_keys):
        return np.zeros(len(keys), bool)
    at = np.minimum(np.searchsorted(sorted_keys, keys), len(sorted_keys) - 1)
    return sorted_keys[at] == keys


class _Mesh:
    def __init__(self, pos, tri, att, uvw, nrm, part, tol):
        self.pos = np.asarray(pos, np.float64)
        self.pos = self.pos - self.pos.mean(0)  # the quadrics' arithmetic near the origin
        self.tri = np.array(tri, np.int32)
        self.tri0 = self.tri.copy()
        self.att, self.uvw = np.array(att, np.int32), np.array(uvw, np.int32)
        self.nrm = np.asarray(nrm, np.float64)
        self.part = np.asarray(part, np.int32)
        self.tol = np.broadcast_to(np.asarray(tol, np.float64), (len(self.pos),))
        p = self.pos[self.tri]
        n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        area2 = np.linalg.norm(n, axis=1)
        self.alive = area2 > 1e-14  # a triangle with no area draws nothing
        self.n0 = n / np.maximum(area2, 1e-30)[:, None]
        self.d0 = -np.einsum("ij,ij->i", self.n0, p[:, 0])
        self.Q = np.zeros((len(self.pos), 10))
        self.w = np.zeros(len(self.pos))
        k = _quadrics(self.n0, self.d0, 0.5 * area2 * self.alive)
        for c in range(3):
            np.add.at(self.Q, self.tri[:, c], k)
            np.add.at(self.w, self.tri[:, c], 0.5 * area2 * self.alive)
        self.banned = np.zeros(0, np.int64)  # the collapses refused at this stage, as vertex * vertices + neighbour
        self.refused = 0  # how many the last round refused
        self._hard_planes()

    # ------------------------------------------------------------------------------------------ the mesh as it stands
    def _edges(self) -> dict:
        """The live triangles' edges: for each corner slot (3 a triangle: the edge from that corner to the next) its
        vertices, its undirected edge and whether that is hard; for each undirected edge its ends, how many triangles
        share it and whether it is hard or more than a surface (`odd`); for each vertex how many hard edges it is on."""
        n_p = len(self.pos)
        ti = np.flatnonzero(self.alive)
        tc = self.tri[ti]
        a, b = tc.ravel(), tc[:, [1, 2, 0]].ravel()
        key = np.minimum(a, b).astype(np.int64) * n_p + np.maximum(a, b)
        order = np.argsort(key, kind="stable")
        ks = key[order]
        first = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]]) if len(ks) else np.zeros(0, np.int64)
        count = np.diff(np.r_[first, len(ks)])
        ekey = ks[first]
        eu, ev = (ekey // n_p).astype(np.int32), (ekey % n_p).astype(np.int32)
        hard = np.ones(len(first), bool)
        two = np.flatnonzero(count == 2)
        h1, h2 = order[first[two]], order[first[two] + 1]
        opposite = a[h1] == b[h2]  # the two triangles run the edge opposite ways: one surface, not a fold
        odd = count > 2
        odd[two[~opposite]] = True
        two, h1, h2 = two[opposite], h1[opposite], h2[opposite]
        att_a, att_b = self.att[ti].ravel(), self.att[ti][:, [1, 2, 0]].ravel()
        uvw_a, uvw_b = self.uvw[ti].ravel(), self.uvw[ti][:, [1, 2, 0]].ravel()
        part = self.part[ti]
        seam = (part[h1 // 3] != part[h2 // 3]) | (uvw_a[h1] != uvw_b[h2]) | (uvw_b[h1] != uvw_a[h2])
        cos = math.cos(math.radians(CREASE_DEG))
        for x, y in ((att_a[h1], att_b[h2]), (att_b[h1], att_a[h2])):
            differ = np.flatnonzero((x != y) & ~seam)
            dots = np.einsum("ij,ij->i", self.nrm[x[differ]], self.nrm[y[differ]])
            seam[differ[dots < cos]] = True
        hard[two] = seam
        n_hard = np.bincount(eu[hard], minlength=n_p) + np.bincount(ev[hard], minlength=n_p)
        locked = np.zeros(n_p, bool)
        locked[eu[odd]] = True
        locked[ev[odd]] = True
        slot_edge = np.empty(len(a), np.int64)
        slot_edge[order] = np.repeat(np.arange(len(first)), count)
        return {"ti": ti, "tc": tc, "a": a, "b": b, "ekey": ekey, "eu": eu, "ev": ev, "count": count, "hard": hard,
                "odd": odd, "n_hard": n_hard, "locked": locked, "slot_edge": slot_edge, "att_a": att_a,
                "att_b": att_b, "uvw_a": uvw_a, "uvw_b": uvw_b}

    def _hard_planes(self) -> None:
        """Each hard edge's own plane (through it, square to its triangle) added to its two vertices' quadrics, so a
        border or seam costs to pull in as a surface costs to dent."""
        e = self._edges()
        slots = np.flatnonzero(e["hard"][e["slot_edge"]])
        t = e["ti"][slots // 3]
        x0, x1 = self.pos[e["a"][slots]], self.pos[e["b"][slots]]
        along = x1 - x0
        length = np.linalg.norm(along, axis=1)
        m = np.cross(along, self.n0[t])
        m /= np.maximum(np.linalg.norm(m, axis=1), 1e-30)[:, None]
        k = _quadrics(m, -np.einsum("ij,ij->i", m, x0), EDGE_WEIGHT * length * length)
        for v in (e["a"][slots], e["b"][slots]):
            np.add.at(self.Q, v, k)
            np.add.at(self.w, v, EDGE_WEIGHT * length * length)

    # ------------------------------------------------------------------------------------------ one round
    def round(self, scale: float) -> int:
        """Collapse what a round can; returns how many triangles went."""
        n_p = len(self.pos)
        e = self._edges()
        ti, tc, a = e["ti"], e["tc"], e["a"]
        if not len(ti):
            return 0
        free, line = (e["n_hard"] == 0) & ~e["locked"], (e["n_hard"] == 2) & ~e["locked"]
        # every allowed collapse p -> q, each way along each edge
        usable = ~e["odd"]
        p = np.concatenate([e["eu"][usable], e["ev"][usable]])
        q = np.concatenate([e["ev"][usable], e["eu"][usable]])
        hard = np.tile(e["hard"][usable], 2)
        ok = np.flatnonzero((free[p] & ~hard) | (line[p] & hard))
        ok = ok[~_in(self.banned, p[ok].astype(np.int64) * n_p + q[ok])]
        cp, cq = p[ok], q[ok]
        limit = (self.tol[cp] * scale) ** 2 * self.w[cp]
        cost = _error(self.Q[cp], self.pos[cq])
        keep = (cost <= limit) & (limit > 0)
        cp, cq = cp[keep], cq[keep]
        if not len(cp):
            return 0
        rank = cost[keep] / limit[keep] + 1e-3 * np.linalg.norm(self.pos[cp] - self.pos[cq], axis=1)
        best = np.full(n_p, np.inf)
        np.minimum.at(best, cp, rank)
        pick = np.full(n_p, -1, np.int64)
        mine = np.flatnonzero(rank == best[cp])
        pick[cp[mine]] = mine
        pick = pick[pick >= 0]
        cp, cq, rank = cp[pick], cq[pick], rank[pick]
        # the vertices' neighbours, and the corners at each vertex
        both_p = np.concatenate([e["eu"], e["ev"]])
        both_q = np.concatenate([e["ev"], e["eu"]])
        by_p = np.argsort(both_p, kind="stable")
        nbr = both_q[by_p]
        nbr_n = np.bincount(both_p, minlength=n_p)
        nbr_0 = np.cumsum(nbr_n) - nbr_n
        # no two collapses of a round touch each other's rings: the cheaper holds every vertex it claims
        order = np.argsort(rank, kind="stable")
        place = np.empty(len(order), np.int64)
        place[order] = np.arange(len(order))
        claims, who = [cp, cq], [np.arange(len(cp)), np.arange(len(cp))]
        for v in (cp, cq):
            at, row = _spans(nbr_0[v], nbr_n[v])
            claims.append(nbr[at])
            who.append(row)
        claims, who = np.concatenate(claims), np.concatenate(who)
        won = np.zeros(len(cp), bool)
        open_ = np.ones(len(cp), bool)  # neither kept nor touching one that is
        for _ in range(PASSES):  # each pass keeps the cheapest of those left in every neighbourhood
            c, w = claims[open_[who]], who[open_[who]]
            owner = np.full(n_p, len(cp), np.int64)
            np.minimum.at(owner, c, place[w])
            kept = open_ & (np.bincount(w[owner[c] != place[w]], minlength=len(cp)) == 0)
            won |= kept
            held = np.zeros(n_p, bool)
            held[claims[kept[who]]] = True
            open_ &= np.bincount(who[held[claims]], minlength=len(cp)) == 0
            if not open_.any():
                break
        cp, cq = cp[won], cq[won]
        n_c = len(cp)
        fine = np.ones(n_c, bool)
        # the surface is not pinched: the two vertices' common neighbours are the edge's own triangles' third corners
        at, row = _spans(nbr_0[cp], nbr_n[cp])
        r = nbr[at]
        shared = _in(e["ekey"], np.minimum(cq[row], r).astype(np.int64) * n_p + np.maximum(cq[row], r))
        common = np.bincount(row[shared], minlength=n_c)
        edge_at = np.searchsorted(e["ekey"], np.minimum(cp, cq).astype(np.int64) * n_p + np.maximum(cp, cq))
        fine &= common == e["count"][edge_at]
        # every corner at the vertices that would move
        by_v = np.argsort(a, kind="stable")
        cor_n = np.bincount(a, minlength=n_p)
        cor_0 = np.cumsum(cor_n) - cor_n
        at, row = _spans(cor_0[cp], cor_n[cp])
        slot = by_v[at]
        lt, k = slot // 3, slot % 3  # the triangle (among the live ones) and which of its corners
        t = ti[lt]
        v1, v2 = tc[lt, (k + 1) % 3], tc[lt, (k + 2) % 3]
        to = cq[row]
        dying = (v1 == to) | (v2 == to)
        tol = self.tol[cp[row]] * scale
        x0, x1, x2 = self.pos[to], self.pos[v1], self.pos[v2]
        nn = np.cross(x1 - x0, x2 - x0)
        size = np.linalg.norm(nn, axis=1)
        turned = np.einsum("ij,ij->i", nn, self.n0[t]) < math.cos(math.radians(TURN_DEG)) * size
        off = np.abs(np.einsum("ij,ij->i", self.n0[t], x0) + self.d0[t]) > tol
        long = np.maximum(np.linalg.norm(x1 - x0, axis=1), np.linalg.norm(x2 - x0, axis=1)) > EDGE_M
        bad = ~dying & (turned | off | long | (size < 1e-14))
        # a hard edge that stays (the line's next edge): its new end within tol of the line the edge was in the export
        for kk, other in ((k, v1), ((k + 2) % 3, v2)):
            s = np.flatnonzero(e["hard"][e["slot_edge"][3 * lt + kk]] & (other != to))  # a dying triangle's too: an
            # ear of a border cut off moves the border by as much
            o = self.pos[self.tri0[t[s], kk[s]]]
            along = self.pos[self.tri0[t[s], (kk[s] + 1) % 3]] - o
            away = np.linalg.norm(np.cross(x0[s] - o, along), axis=1) / np.maximum(np.linalg.norm(along, axis=1), 1e-30)
            bad[s[away > tol[s]]] = True
        # the corners that move take the normal and UV of the edge's own triangle on their side
        d = np.flatnonzero(dying)
        kq = np.where(v1[d] == to[d], (k[d] + 1) % 3, (k[d] + 2) % 3)
        big = int(max(self.att.max(), self.uvw.max())) + 1
        e_att, e_uvw = self.att[t[d], kq], self.uvw[t[d], kq]
        new_att, new_uvw = self.att[t, k].copy(), self.uvw[t, k].copy()
        found = np.zeros(len(t), bool)
        for mine in (self.uvw[t, k], self.att[t, k]):  # the same UV at the vertex left; better, the same normal too
            keys = row[d].astype(np.int64) * big + mine[d]
            srt = np.argsort(keys, kind="stable")
            ksorted = keys[srt]
            want = row.astype(np.int64) * big + mine
            at2 = np.minimum(np.searchsorted(ksorted, want), len(ksorted) - 1)
            hit = ksorted[at2] == want
            new_att[hit], new_uvw[hit] = e_att[srt[at2[hit]]], e_uvw[srt[at2[hit]]]
            found |= hit
        bad |= ~dying & ~found
        fine &= np.bincount(row[bad], minlength=n_c) == 0
        fine &= np.bincount(row[dying], minlength=n_c) > 0
        self.banned = np.union1d(self.banned, cp[~fine].astype(np.int64) * n_p + cq[~fine])
        self.refused = int((~fine).sum())
        go = fine[row]
        move = go & ~dying
        self.tri[t[move], k[move]] = to[move]
        self.att[t[move], k[move]] = new_att[move]
        self.uvw[t[move], k[move]] = new_uvw[move]
        gone = np.unique(t[go & dying])
        self.alive[gone] = False
        self.Q[cq[fine]] += self.Q[cp[fine]]
        self.w[cq[fine]] += self.w[cp[fine]]
        return len(gone)

    def stage(self, scale: float) -> int:
        """Rounds until three in a row each remove next to nothing, or one finds nothing left to try."""
        self.banned = np.zeros(0, np.int64)
        rounds = slow = 0
        while rounds < MAX_ROUNDS and slow < 3:
            rounds += 1
            self.refused = 0
            left = int(self.alive.sum())
            gone = self.round(scale)
            if gone == 0 and self.refused == 0:
                break
            slow = slow + 1 if gone < max(1.0, DONE_SHARE * left) else 0
        return rounds


def simplify(pos, tri, att, uvw, nrm, part, tol, scales=(1.0,)) -> list[dict]:
    """The mesh at each of `scales` times its tolerance, each stage going on from the one before.

    `pos` (n, 3): the vertices, welded (two triangles meet where they share a vertex's index); `tri` (m, 3): the
    triangles' vertices; `att` (m, 3): each corner's normal-and-UV (an index into `nrm`, and into whatever else the
    caller keeps by it); `uvw` (m, 3): each corner's UV alone (equal where two corners share the texture's
    coordinates); `part` (m,): each triangle's material group; `tol`: metres, one for all or one a vertex.
    Returns for each stage {"keep": the triangles left (indices into `tri`), "tri": their vertices, "att": their
    corners, "rounds"}."""
    mesh = _Mesh(pos, tri, att, uvw, nrm, part, tol)
    out = []
    for scale in scales:
        rounds = mesh.stage(float(scale))
        keep = np.flatnonzero(mesh.alive)
        out.append({"keep": keep, "tri": mesh.tri[keep].copy(), "att": mesh.att[keep].copy(), "rounds": rounds})
    return out
