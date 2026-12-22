# SPDX-License-Identifier: GPL-3.0-or-later
"""NeDO's metre/Y-up samples to Blender's scene-unit/Z-up mesh caches."""

import math
import struct

import numpy as np


def to_solver(vertices, scale):
    return np.asarray(vertices[:, [0, 2, 1]] * [scale, scale, -scale], dtype="f")


def to_scene(vertices, scale):
    return np.asarray(vertices[:, [0, 2, 1]] * [1, -1, 1] / scale, dtype="f")


def surfaces(path, include_body):
    with np.load(path, allow_pickle=False) as data:
        times = np.asarray(data["times"], dtype="d")
        if (
            times.ndim != 1
            or len(times) < 2
            or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0)
        ):
            raise ValueError("Expected increasing timestamps for at least two samples")
        for name, prefix in [("Garment", ""), ("Body", "body_")]:
            if prefix and (not include_body or "body_positions" not in data):
                continue
            frames = data[prefix + "positions"]
            if prefix and not frames.size:
                continue
            faces = data[prefix + "faces"]
            if (
                frames.ndim != 3
                or frames.shape[0] != len(times)
                or frames.shape[2] != 3
                or frames.dtype.kind not in "fiu"
                or not np.isfinite(frames).all()
            ):
                raise ValueError(f"Invalid {name} samples")
            if (
                faces.ndim != 2
                or faces.shape[1] != 3
                or not faces.size
                or faces.dtype.kind not in "iu"
                or faces.min() < 0
                or faces.max() >= frames.shape[1]
            ):
                raise ValueError(f"Invalid {name} triangle indices")
            yield name, frames, faces, times - times[0]


def write_mdd(path, frames, times, fps, scale, intervals=None):
    # FRAME playback uses uniform indices. The last NeDO stride can be short.
    if intervals is None:
        intervals = max(1, math.ceil(times[-1] * fps - 1e-6))
    if not 1 <= intervals <= 1048574:
        raise ValueError("Cache duration outside Blender frame limits")
    clock = np.arange(intervals + 1, dtype="d") / fps
    with path.open("xb") as out:
        out.write(struct.pack(">ii", len(clock), frames.shape[1]))
        clock.astype(">f4").tofile(out)
        for t in clock:
            right = min(len(times) - 1, np.searchsorted(times, t, side="right"))
            left = right - 1
            weight = np.float32(
                min(1, (t - times[left]) / (times[right] - times[left]))
            )
            points = (1 - weight) * frames[left] + weight * frames[right]
            to_scene(points, scale).astype(">f4").tofile(out)
    return intervals
