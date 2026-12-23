"""Prescribed triangle motion, optionally sampled from timestamped poses."""

import numpy as np

from .gpu import shader
from .plan import DEFAULT_SETTINGS


class _ClipBounds:
    """Refit the same skip-linked tree once per source animation interval."""

    def __init__(self, buffer, packed, faces):
        self.buffer = buffer
        self.packed = packed
        self.vertices = faces[:, :3].ravel()
        links = packed[:, 8:11].view("u4")
        self.leaves = np.flatnonzero(links[:, 2])
        self.starts = 3 * links[self.leaves, 1]
        self.levels = []
        level = np.array([0])
        while len(parents := level[links[level, 2] == 0]):
            left = parents + 1
            right = links[left, 0]
            self.levels.append((parents, left, right))
            level = np.concatenate((left, right))
        self.interval = None

    def update(self, queue, positions, index):
        if index == self.interval:
            return
        a, b = positions[index : index + 2]
        # Round outward for float32 interpolation at intermediate steps.
        margin = 4 * np.finfo("f").eps * max(1.0, np.abs(a).max(), np.abs(b).max())
        for op, offset, adjust in ((np.minimum, 0, -margin), (np.maximum, 4, margin)):
            values = self.packed[:, offset : offset + 3]
            values[self.leaves] = (
                op.reduceat(op(a, b)[self.vertices], self.starts, axis=0) + adjust
            )
            for parents, left, right in reversed(self.levels):
                values[parents] = op(values[left], values[right])
        queue.write_buffer(self.buffer, 0, self.packed)
        self.interval = index


class Body:
    def __init__(self, positions, faces, timestamps=None):
        p = np.asarray(positions, dtype="f")
        if p.ndim == 2:
            p = p[None]
        if p.ndim != 3 or p.shape[2] != 3 or not p.size or not np.isfinite(p).all():
            raise ValueError("Expected finite (frames, vertices, 3) body positions")
        faces = np.asarray(faces)
        if (
            faces.ndim != 2
            or faces.shape[1] != 3
            or not faces.size
            or faces.dtype.kind not in "iu"
            or faces.min() < 0
            or faces.max() >= p.shape[1]
        ):
            raise ValueError("Expected body triangle indices into body positions")
        self.positions = p
        self.faces = faces.astype("u4")

        self.times = None
        if timestamps is not None:
            t = np.asarray(timestamps, "d")
            if (
                t.shape != (len(p),)
                or not np.isfinite(t).all()
                or np.any(np.diff(t) <= 0)
            ):
                raise ValueError(
                    "Expected one strictly increasing finite timestamp per body pose"
                )
            self.times = t - t[0]

    def pose(self, step, dt=None):
        if self.times is None:
            return self.positions[min(step, len(self.positions) - 1)]
        if dt is None:
            raise ValueError("Timestamped motion requires a timestep")
        time = step * dt
        if time >= self.times[-1]:
            return self.positions[-1]
        i = int(np.searchsorted(self.times, time, side="right")) - 1
        f = np.float32((time - self.times[i]) / (self.times[i + 1] - self.times[i]))
        return (1 - f) * self.positions[i] + f * self.positions[i + 1]

    def vertex_bounds(self):
        return self.positions.min(0), self.positions.max(0)

    def hierarchy(self):
        # Swept bounds enclose the entire clip, so traversal needs no per-frame
        # rebuild or GPU->CPU synchronization. Preorder skip links replace a stack.
        low, high = self.vertex_bounds()
        lo = low[self.faces].min(1)
        hi = high[self.faces].max(1)
        centers = (lo + hi) * 0.5
        tree, ordered = [], []

        def build(indices):
            slot = len(tree)
            tree.append(None)
            start, count = len(ordered), 0
            if len(indices) <= 8:
                ordered.extend(indices)
                count = len(indices)
            else:
                axis = np.ptp(centers[indices], axis=0).argmax()
                mid = len(indices) // 2
                ids = indices[np.argpartition(centers[indices, axis], mid)]
                build(ids[:mid])
                build(ids[mid:])
            tree[slot] = (
                lo[indices].min(0),
                hi[indices].max(0),
                len(tree),
                start,
                count,
            )

        build(np.arange(len(self.faces)))
        packed = np.zeros((len(tree), 12), "f")
        for i, (low, high, skip, start, count) in enumerate(tree):
            packed[i, :3], packed[i, 4:7] = low, high
            packed[i, 8:11].view("u4")[:] = skip, start, count
        return packed, np.pad(self.faces[ordered], ((0, 0), (0, 1)))

    def install(self, gpu, dt, attachments=None, settings=DEFAULT_SETTINGS):
        bounds, faces = self.hierarchy()
        offset = len(gpu.buffers)
        pose = gpu.upload(np.zeros((self.positions.shape[1], 2, 4), "f"))
        gpu.buffers.extend(
            [
                gpu.upload(bounds),
                gpu.upload(faces),
                pose,
                gpu.scratch(len(gpu.state) * 48),
            ]
        )
        bindings = range(offset, offset + 4)
        constants = f"const DT: f32 = {dt};\n"
        code = (
            shader("body")
            .replace("BIND_TREE", str(offset))
            .replace("BIND_FACES", str(offset + 1))
            .replace("BIND_POSE", str(offset + 2))
            .replace("BIND_PLANES", str(offset + 3))
        )
        source = gpu.source + settings.constants + constants + shader("geometry") + code
        gpu.add(
            source,
            {
                "body_query": (gpu.groups, [0, *bindings]),
                "body_project": (gpu.groups, [0, offset + 3]),
                "body_gradient": (gpu.groups, [0, offset + 3]),
            },
        )
        if attachments is not None:
            attachments.install(gpu, self, source, offset + 2)
        clip = None
        if self.times is not None and len(self.times) > 2:
            clip = _ClipBounds(gpu.buffers[offset], bounds, faces)
        return pose, clip

    def upload_step(self, gpu, buffer, step, dt=None):
        if self.times is not None:
            if step > 0 and (step - 1) * dt >= self.times[-1]:
                return
        elif step >= len(self.positions):
            return
        buffer, clip = buffer
        if clip is not None:
            # body_query finds the closest triangle in the pre-step pose only.
            index = min(
                np.searchsorted(self.times, step * dt, side="right") - 1,
                len(self.times) - 2,
            )
            clip.update(gpu.device.queue, self.positions, index)
        values = np.zeros((self.positions.shape[1], 2, 4), "f")
        values[:, 0, :3] = self.pose(step, dt)
        values[:, 1, :3] = self.pose(step + 1, dt)
        gpu.device.queue.write_buffer(buffer, 0, values)


def moving_platform(steps):
    # Grid winding points up. Oscillate vertically and slide in the x direction.
    i, j = np.indices((5, 5)).reshape(2, -1)
    rest = np.column_stack([i * 0.12 - 0.08, np.zeros_like(i), j * 0.12 - 0.08])
    k = np.arange(25).reshape(5, 5)[:-1, :-1].ravel()
    faces = np.vstack(
        [np.stack([k, k + 1, k + 5], 1), np.stack([k + 5, k + 1, k + 6], 1)]
    )
    phase = np.arange(steps + 1) * 0.05
    shift = np.column_stack(
        [0.002 * np.sin(phase), 0.002 * np.sin(phase) - 0.002, np.zeros_like(phase)]
    )
    return Body(rest + shift[:, None], faces)


class Attachments:
    """Soft constraints from cloth vertices to points in body triangle frames."""

    def __init__(self, cloth_ids, body_ids, barycentric, offsets, stiffness=100.0):
        ids = np.asarray(cloth_ids)
        tri = np.asarray(body_ids)
        bary = np.asarray(barycentric, "f")
        local = np.asarray(offsets, "f")
        if (
            ids.ndim != 1
            or not ids.size
            or tri.shape != (len(ids), 3)
            or any(a.dtype.kind not in "iu" or a.min() < 0 for a in (ids, tri))
        ):
            raise ValueError("Expected attachment indices (A,) and (A,3)")
        if any(
            a.shape != tri.shape or not np.isfinite(a).all() for a in (bary, local)
        ) or not np.allclose(bary.sum(1), 1, atol=1e-4):
            raise ValueError("Invalid attachment barycentric coordinates or offsets")
        if np.ndim(stiffness) != 0 or not 0 < stiffness <= np.finfo("f").max:
            raise ValueError("Expected positive finite attachment stiffness")
        self.cloth_ids = ids
        self.body_ids = tri
        self.barycentric = bary
        self.offsets = local
        self.stiffness = float(stiffness)

    def targets(self, pose):
        # Reference for diagnostics on saved frames only.
        def unit(v):
            return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)

        tri = pose[self.body_ids]
        u, v, w = tri.transpose(1, 0, 2)
        tangent = unit(v - u)
        normal = unit(np.cross(tangent, w - u))
        basis = np.stack([tangent, np.cross(normal, tangent), normal], axis=1)
        return (
            tri * self.barycentric[:, :, None] + basis * self.offsets[:, :, None]
        ).sum(1)

    def install(self, gpu, body, code, pose_binding, cloth_count=None):
        n = len(gpu.state)
        if (
            self.cloth_ids.max() >= (cloth_count or n)
            or self.body_ids.max() >= body.positions.shape[1]
        ):
            raise ValueError("Attachment vertex out of bounds")
        order = np.argsort(self.cloth_ids, kind="stable")
        rows = np.r_[
            0, np.bincount(self.cloth_ids.astype(int), minlength=n).cumsum()
        ].astype("u4")
        packed = np.zeros((len(order), 3, 4), "f")
        packed[:, 0, :3].view("u4")[:] = self.body_ids[order]
        packed[:, 1, :3] = self.barycentric[order]
        packed[:, 2, :3] = self.offsets[order]
        first = len(gpu.buffers)
        gpu.buffers.extend([gpu.upload(packed), gpu.upload(rows), gpu.scratch(n * 16)])
        src = (
            shader("attachment")
            .replace(
                "ANCHOR_POSITION", "nodes[NC+i].x" if cloth_count else "poses[i].after"
            )
            .replace("BIND_ANCHORS", str(first))
            .replace("BIND_ROWS", str(first + 1))
            .replace("BIND_GOALS", str(first + 2))
        )
        gpu.add(
            code + f"const ATTACHMENT_K: f32 = {self.stiffness};\n" + src,
            {
                "attachment_targets": (
                    gpu.groups,
                    [pose_binding, first, first + 1, first + 2],
                ),
                "attachment_gradient": (gpu.groups, [0, first + 2]),
            },
        )
