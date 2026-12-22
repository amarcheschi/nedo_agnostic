"""Discrete cloth contact based on zhojyu/nedo@7fdfb8c energy/contact.py and kernels.py."""

from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy import sparse

from .gpu import shader
from .physics import dot
from .plan import DEFAULT_SETTINGS


def _fraction(num, den):
    return np.clip(num / np.maximum(den, 1e-20), 0, 1)


def triangle_weights(p, a, b, c):
    # Closest point is either inside the face or on one of its three segments.
    u, v = b - a, c - a
    n = np.cross(u, v)
    area = dot(n, n)
    s = dot(np.cross(p - a, v), n) / np.maximum(area, 1e-20)
    t = dot(np.cross(u, p - a), n) / np.maximum(area, 1e-20)
    w = np.hstack([1 - s - t, s, t])
    inside = (area > 1e-20) & (w.min(1, keepdims=True) >= 0)
    best = np.where(inside, -1.0, np.inf)
    for i, (x, y) in enumerate(((a, b), (b, c), (c, a))):
        d = y - x
        k = _fraction(dot(p - x, d), dot(d, d))
        delta = p - (x + k * d)
        dist = dot(delta, delta)
        candidate = np.roll(np.hstack((1 - k, k, np.zeros_like(k))), i, axis=1)
        w = np.where(dist < best, candidate, w)
        best = np.minimum(best, dist)
    return np.hstack([np.ones_like(s), -w])


def edge_weights(a, b, c, d):
    u, v, r = b - a, d - c, a - c
    uu, vv, uv = dot(u, u), dot(v, v), dot(u, v)
    ur, vr = dot(u, r), dot(v, r)
    axis = np.cross(u, v)
    det = dot(axis, axis)
    s = np.where(det > 1e-8 * uu * vv, _fraction(dot(np.cross(v, r), axis), det), 0)
    t = _fraction(uv * s + vr, vv)
    s = _fraction(uv * t - ur, uu)
    return np.hstack([1 - s, s, t - 1, -t])


def _ordered(rest, ids):
    # Nearby rest primitives share a tile. Deformation only affects culling efficiency.
    centers = rest[ids].mean(1)

    def split(idx):
        if len(idx) <= 32:
            return idx
        axis = np.ptp(centers[idx], axis=0).argmax()
        idx = idx[np.argsort(centers[idx, axis], kind="stable")]
        mid = ((len(idx) + 31) // 64) * 32
        return np.r_[split(idx[:mid]), split(idx[mid:])]

    return ids[split(np.arange(len(ids)))]


def _exclusions(mesh, faces, edges, rings):
    # Adapted from zhojyu/nedo collision/topology.py. Only collision detection
    # treats stitched endpoints as welded, not the mass or neural graph.
    n = len(mesh.rest)
    ratio = mesh.stitch_ratio
    end = (ratio == 0) | (ratio == 1)
    i, j, k = mesh.stitch_indices[end].T
    partners = np.where(ratio[end] == 0, j, k)
    links = sparse.csr_matrix((np.ones(len(i), bool), (i, partners)), shape=(n, n))
    _, groups = sparse.csgraph.connected_components(links, directed=False)
    inserted = defaultdict(set)
    for i, j, k in groups[mesh.stitch_indices[~end]]:
        inserted[min(j, k), max(j, k)].add(i)

    def incidence(items):
        values = groups[items]
        row = np.repeat(np.arange(len(items)), items.shape[1])
        col = values.ravel()
        if inserted:
            rows = []
            extra = []
            for index, vertices in enumerate(values):
                for a, b in combinations(vertices, 2):
                    for v in inserted.get((min(a, b), max(a, b)), ()):
                        rows.append(index)
                        extra.append(v)
            if extra:
                row = np.concatenate((row, rows))
                col = np.concatenate((col, extra))
        return sparse.csr_matrix(
            (np.ones(len(row), bool), (row, col)), shape=(len(items), n)
        )

    ev = incidence(edges)
    near = sparse.eye(n, dtype=bool, format="csr")
    if rings > 1:
        adjacent = ev.T @ ev
        for _ in range(rings - 1):
            near = near @ adjacent
    vt = (near[groups] @ incidence(faces).T).tocsr()
    ee = (ev @ near @ ev.T).tocsr()
    vt.sort_indices()
    ee.sort_indices()
    return vt, ee


class Contacts:
    def __init__(self, mesh, radius, settings=DEFAULT_SETTINGS):
        self.settings = settings
        if mesh.solid:
            raise ValueError("Self-collision requires a triangle cloth mesh")
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("Contact radius must be finite and positive")
        self.radius = float(radius)
        self.faces = _ordered(mesh.rest, mesh.elements)
        edges = self.faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
        self.edges = _ordered(mesh.rest, np.unique(np.sort(edges, axis=1), axis=0))
        self.vt, self.ee = _exclusions(mesh, self.faces, self.edges, settings.rings)

    def candidates(self, x, ee):
        lhs = self.edges if ee else np.arange(len(x))[:, None]
        rhs = self.edges if ee else self.faces
        lo, hi = x[rhs].min(1), x[rhs].max(1)
        # Bound peak memory independently of the number of query primitives.
        for start in range(0, len(lhs), 32):
            q = x[lhs[start : start + 32]]
            valid = (
                (lo <= q.max(1)[:, None] + self.radius)
                & (hi >= q.min(1)[:, None] - self.radius)
            ).all(2)
            i, j = valid.nonzero()
            i += start
            if ee:
                i, j = i[i < j], j[i < j]
            if not len(i):
                continue
            filtered = self.ee if ee else self.vt
            keep = ~np.asarray(filtered[i, j]).ravel()
            if keep.any():
                yield np.hstack([lhs[i[keep]], rhs[j[keep]]])

    def gradient(self, x, start, dt):
        out = np.zeros_like(x)
        for ee, weights in [(False, triangle_weights), (True, edge_weights)]:
            for ids in self.candidates(x, ee):
                p = x[ids]
                w = weights(*p.transpose(1, 0, 2))[:, :, None]
                sep = (w * (p - p[:, :1])).sum(1)
                length = np.sqrt(dot(sep, sep))
                normal = sep / np.maximum(length, 1e-20)
                load = (
                    self.settings.cloth_stiffness
                    * np.maximum(self.radius - length, 0) ** 2
                    / self.radius
                )
                load[length <= 1e-10] = 0
                relative = (w * (p - start[ids])).sum(1)
                slip = relative - dot(relative, normal) * normal
                distance = np.sqrt(dot(slip, slip))
                ratio = np.minimum(distance / (self.settings.friction_eps * dt), 1)
                g = load * (
                    self.settings.cloth_friction
                    * ratio
                    * (2 - ratio)
                    * slip
                    / np.maximum(distance, 1e-20)
                    - normal
                )
                np.add.at(out, ids, w * g[:, None])
        return out

    def install(self, gpu, dt, dat=False, *, coupled=False, body_self=False):
        nf, ne, n = len(self.faces), len(self.edges), self.vt.shape[0]
        # One 64-lane workgroup refits 256 primitives and their parent boxes.
        count = nf + ne
        # Avoid an extra refit dispatch for small scenes.
        upper = count > 4096
        levels = (1, 4, 32, 256) + ((2048, 16384) if upper else ())
        boxes = sum((count + size - 1) // size for size in levels)
        primitives = np.zeros((nf + ne, 4), "u4")
        primitives[:nf, :3] = self.faces
        primitives[nf:, :3] = self.edges[:, [0, 1, 1]]
        rows = np.r_[self.vt.indptr, self.ee.indptr[1:] + self.vt.nnz]
        exclusions = np.r_[
            rows + len(rows), self.vt.indices, self.ee.indices + nf
        ].astype("u4")
        gpu.buffers.extend(
            [
                gpu.upload(primitives),
                gpu.scratch(boxes * 32),
                gpu.scratch(n * 12),
                gpu.upload(exclusions),
            ]
        )
        constants = f"""
const UPPER = {str(upper).lower()};
const NF = {nf}u;
const NE = {ne}u;
const CLOTH_RADIUS: f32 = {self.radius};
const RADIUS: f32 = {max(self.radius, self.settings.body_radius) if coupled else self.radius};
const BODY_SELF = {str(body_self).lower()};
const DT: f32 = {dt};
"""
        commands = {
            "refit": (max(gpu.groups, (count + 255) // 256), [0, 9, 10, 11]),
        }
        if upper:
            commands["refit_upper"] = ((count + 16383) // 16384, [10])
        commands.update(
            {
                "contacts": ((n + ne + 63) // 64, [0, 9, 10, 11, 12]),
                "apply_contact": (gpu.groups, [0, 11]),
            }
        )
        source = (
            gpu.source
            + self.settings.constants
            + constants
            + shader("geometry")
            + shader("pairs")
        )
        gpu.add(source + shader("contact"), commands)
        if dat:
            gpu.add(
                source + shader("dat"),
                {
                    "dat_predict": (gpu.groups, [0]),
                    "dat_propose": (gpu.groups, [0, 1]),
                    "dat_refit": commands["refit"],
                    "dat_pairs": commands["contacts"],
                    "dat_accept_prediction": (gpu.groups, [0, 11]),
                    "dat_accept_update": (gpu.groups, [0, 1, 11]),
                },
            )
        return list(commands)
