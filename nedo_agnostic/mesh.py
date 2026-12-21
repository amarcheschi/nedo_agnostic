"""Rest geometry and beam scenes adapted from zhojyu/nedo@7fdfb8c (Apache-2.0)."""

from collections import defaultdict
from itertools import permutations

import numpy as np

from .network import adjacency


class Mesh:
    """Triangle cloth or positively oriented tetrahedra, in SI units."""

    def __init__(
        self,
        rest,
        elements,
        pinned=None,
        *,
        density=None,
        young=1e5,
        poisson=0.3,
        stretch=10.0,
        area=20.0,
        bending=0.001,
        stitch_indices=None,
        stitch_ratio=None,
        stitch_stiffness=100.0,
        component_id=None,
    ):
        r = self.rest = np.array(rest, "f")
        e = np.asarray(elements)
        if r.ndim != 2 or r.shape[1] != 3 or not np.isfinite(r).all():
            raise ValueError("Expected finite (n,3) vertices")
        if (
            e.ndim != 2
            or e.shape[1] not in (3, 4)
            or not e.size
            or e.dtype.kind not in "iu"
            or e.min() < 0
            or e.max() >= len(r)
        ):
            raise ValueError("Expected triangle or tet indices into rest")
        self.elements = e = e.astype("i4")
        self.pinned = (
            np.zeros(len(r), bool) if pinned is None else np.array(pinned, bool)
        )
        if self.pinned.shape != (len(r),):
            raise ValueError("Expected one pin flag per vertex")
        self.graph = adjacency(len(r), e)
        self.solid = e.shape[1] == 4
        self.component_id = (
            np.zeros(len(r), int) if component_id is None else np.asarray(component_id)
        )
        if (
            self.component_id.shape != (len(r),)
            or self.component_id.dtype.kind not in "iu"
        ):
            raise ValueError("Expected one integer component_id per vertex")
        self._set_stitches(stitch_indices, stitch_ratio, stitch_stiffness)
        if density is None:
            density = 1000 if self.solid else 0.2
        edges = r[e[:, 1:]] - r[e[:, :1]]
        dm = edges.transpose(0, 2, 1)
        self.hinges = np.empty((0, 4), "i4")
        if self.solid:
            if not 0 < poisson < 0.5:
                raise ValueError("Expected 0 < poisson < 0.5")
            size = np.linalg.det(dm.astype("d")).astype("f") / 6
            mu = np.asarray(young, "f") / (2 * (1 + poisson))
            bulk = 2 * mu * poisson / (1 - 2 * poisson)
        else:
            u, v = edges[:, 0], edges[:, 1]
            normal = np.cross(u, v)
            size = np.linalg.norm(normal, axis=1) / 2
            if np.any(size <= 1e-12):
                raise ValueError("Degenerate triangle")
            axis = u / np.linalg.norm(u, axis=1, keepdims=True)
            other = np.cross(normal / (2 * size[:, None]), axis)
            dm = np.stack([axis, other], axis=1) @ dm
            mu, bulk = stretch, area + stretch
            if bending:
                self.hinges = hinges(e)
        if (size <= 0).any() or np.any(np.asarray(density) <= 0):
            raise ValueError("Elements require positive orientation, size and density")
        self.inv = np.linalg.inv(dm.astype("d")).astype("f")
        self.size = size
        self.mu = np.broadcast_to(np.float32(mu), size.shape)
        self.bulk = np.broadcast_to(np.float32(bulk), size.shape)
        self.mass = np.zeros(len(r), "f")
        np.add.at(self.mass, e, (size * np.asarray(density, "f") / e.shape[1])[:, None])
        if (self.mass <= 0).any() or not np.isfinite(self.mass).all():
            raise ValueError("All vertices must have positive finite mass")
        h = self.hinges
        self.bend = bending * np.linalg.norm(r[h[:, 3]] - r[h[:, 2]], axis=1)

    def _set_stitches(self, indices, ratios, stiffness):
        if indices is None and ratios is None:
            indices, ratios = np.empty((0, 3), "i4"), np.empty(0, "f")
        ids = np.asarray(indices)
        ratio = np.asarray(ratios, "f")
        if (
            ids.ndim != 2
            or ids.shape[1] != 3
            or ids.dtype.kind not in "iu"
            or np.any(ids < 0)
            or np.any(ids >= len(self.rest))
            or (self.solid and ids.size)
        ):
            raise ValueError("Expected valid cloth stitch_indices (S,3)")
        if (
            ratio.shape != (len(ids),)
            or not np.isfinite(ratio).all()
            or np.any((ratio < 0) | (ratio > 1))
        ):
            raise ValueError("Expected one stitch_ratio in [0,1] per stitch")
        if (
            np.ndim(stiffness) != 0
            or not np.isfinite(stiffness)
            or not 0 < stiffness <= np.finfo("f").max
        ):
            raise ValueError("Expected a positive finite stitch_stiffness")
        self.stitch_indices = ids.astype("i4")
        self.stitch_ratio = ratio
        self.stitch_stiffness = float(stiffness)

    def stitch_gaps(self, x):
        i, j, k = self.stitch_indices.T
        return (x[i] - x[j]) - self.stitch_ratio[:, None] * (x[k] - x[j])

    def pack(self):
        # Element record: four indices, three padded inverse columns, material.
        n = len(self.elements)
        seam = n + len(self.hinges)
        data = np.zeros((seam + len(self.stitch_indices), 5, 4), "f")
        ids = data[:, 0].view("u4")
        ids[:n, : self.elements.shape[1]] = self.elements
        ids[n:seam] = self.hinges
        ids[seam:, :3] = self.stitch_indices
        dim = self.inv.shape[1]
        data[:n, 1 : 1 + dim, :dim] = self.inv.transpose(0, 2, 1)
        data[:n, 4] = np.stack([self.size, self.mu, self.bulk, np.full(n, dim)], axis=1)
        data[n:seam, 4, 0] = self.bend
        data[seam:, 4, 0] = self.stitch_stiffness
        data[seam:, 4, 1] = self.stitch_ratio
        data[seam:, 4, 3] = 1
        # Each corner writes its own gradient. Gather by incidence instead of
        # using nonportable floating point atomics.
        corners = np.arange(len(data) * 4)
        if not self.solid:
            hinge = (corners >= n * 4) & (corners < seam * 4)
            corners = corners[hinge | (corners % 4 != 3)]
        vert = ids.ravel()[corners]
        rows = np.r_[0, np.bincount(vert).cumsum()] + len(self.rest) + 1
        return data, np.r_[rows, corners[np.argsort(vert, kind="stable")]].astype("u4")


def hinges(faces):
    edges = defaultdict(list)
    for i, j, k in faces:
        for a, b, c in [(i, j, k), (j, k, i), (k, i, j)]:
            edges[min(a, b), max(a, b)].append(c)
    if any(len(v) > 2 for v in edges.values()):
        raise ValueError("Non-manifold cloth edge")
    return np.array(
        [v + list(key) for key, v in edges.items() if len(v) == 2], "i4"
    ).reshape(-1, 4)


def beam(vertical=True):
    shape = (17, 3, 3)
    rest = np.indices(shape).reshape(3, -1).T * 0.025
    cells = np.indices((16, 2, 2)).reshape(3, -1).T
    tets = []
    for order in permutations(range(3)):
        offsets = np.vstack(
            [np.zeros(3, int), np.eye(3, dtype=int)[list(order)].cumsum(0)]
        )
        tets.append(
            np.ravel_multi_index((cells[:, None] + offsets).transpose(2, 0, 1), shape)
        )
    tets = np.vstack(tets)
    flip = np.linalg.det(rest[tets[:, 1:]] - rest[tets[:, :1]]) < 0
    tets[flip] = tets[flip][:, [0, 2, 1, 3]]
    pins = rest[:, 0] == 0
    band = (rest[tets, 0].mean(1) / 0.05).astype(int) % 2
    if vertical:
        rest[:, [0, 1]] = rest[:, [1, 0]] * [1, -1]
        return Mesh(rest, tets, pins, density=np.where(band, 1000, 10))
    return Mesh(rest, tets, pins, young=np.where(band, 1e6, 1e4))


def cloth(side=9):
    ids = np.arange(side**2).reshape(side, side)
    i = ids[:-1, :-1].ravel()
    faces = np.vstack(
        [
            np.stack([i, i + 1, i + side], 1),
            np.stack([i + side, i + 1, i + side + 1], 1),
        ]
    )
    rest = np.zeros((side**2, 3), "f")
    rest[:, [0, 2]] = np.indices(ids.shape).reshape(2, -1).T * 0.04
    return Mesh(rest, faces, np.isin(ids.ravel(), [0, side - 1]))


def two_sheets(gap=0.0018):
    """Free patch above a fixed sheet; the default gap is inside the 2 mm shell."""
    base, patch = cloth(7), cloth(5)
    return Mesh(
        np.vstack([base.rest, patch.rest + np.array([0.047, gap, 0.053], "f")]),
        np.vstack([base.elements, patch.elements + len(base.rest)]),
        np.arange(len(base.rest) + len(patch.rest)) < len(base.rest),
    )


def panels():
    """Join a fine panel to a coarser one, including mid-edge stitches."""
    left, right = cloth(5), cloth(3)
    n = len(left.rest)
    rest = np.vstack((left.rest, right.rest * 2 + np.array([0.166, 0, 0], "f")))
    faces = np.vstack((left.elements, n + right.elements))
    ids = [[20 + i, n + min(i // 2, 1), n + min(i // 2, 1) + 1] for i in range(5)]
    return Mesh(
        rest,
        faces,
        np.isin(np.arange(len(rest)), [0, 4]),
        stitch_indices=ids,
        stitch_ratio=[0, 0.5, 0, 0.5, 1],
        component_id=(np.arange(len(rest)) >= n).astype(int),
    )
