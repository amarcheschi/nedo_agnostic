"""Prescribed triangle motion, one pose per physics step (or a static pose)."""

import numpy as np

from .gpu import shader


class Body:
    def __init__(self, positions, faces):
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

    def pose(self, step):
        return self.positions[min(step, len(self.positions) - 1)]

    def hierarchy(self):
        # Swept bounds enclose the entire clip, so traversal needs no per-frame
        # rebuild or GPU->CPU synchronization. Preorder skip links replace a stack.
        lo = self.positions.min(0)[self.faces].min(1)
        hi = self.positions.max(0)[self.faces].max(1)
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

    def install(self, gpu, dt):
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
        gpu.add(
            gpu.source + constants + shader("geometry") + code,
            {
                "body_query": (gpu.groups, [0, *bindings]),
                "body_gradient": (gpu.groups, [0, offset + 3]),
            },
        )
        return pose

    def upload_step(self, gpu, buffer, step):
        if step >= len(self.positions):
            return
        values = np.zeros((self.positions.shape[1], 2, 4), "f")
        values[:, 0, :3] = self.pose(step)
        values[:, 1, :3] = self.pose(step + 1)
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
