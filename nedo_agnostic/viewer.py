"""Embed numeric rollout data in a standalone WebGL viewer."""

import base64
import json
from pathlib import Path

import numpy as np


def _indices(values, limit, width):
    if (
        values.ndim != 2
        or values.shape[1] != width
        or (
            values.size
            and (
                values.dtype.kind not in "iu"
                or values.min() < 0
                or values.max() >= limit
            )
        )
    ):
        raise ValueError("Invalid rollout indices")
    return values.astype("<u4")


def _points(values, frames):
    x = np.asarray(values, "<f4")
    if (
        x.ndim != 3
        or x.shape[0] != frames
        or x.shape[2] != 3
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected finite (frames, vertices, 3) positions")
    return x


def _encode(x):
    return base64.b64encode(x.tobytes()).decode("ascii")


def _payload(data):
    times = np.asarray(data["times"], "d")
    if (
        times.ndim != 1
        or not len(times)
        or not np.isfinite(times).all()
        or (np.diff(times) <= 0).any()
    ):
        raise ValueError("Invalid rollout times")
    frames = len(times)
    empty = np.empty((frames, 0, 3), "f")
    x = _points(data["positions"], frames)
    n = x.shape[1]
    if not n:
        raise ValueError("No vertices")
    body = _points(data.get("body_positions", empty), frames)
    faces = _indices(data["faces"], n, 3)
    bf = _indices(data.get("body_faces", np.empty((0, 3))), body.shape[1], 3)
    components = data.get("component_id", np.zeros(n, int))
    if components.shape != (n,):
        raise ValueError("Expected one component per vertex")
    _, groups = np.unique(components, return_inverse=True)
    seams = _indices(data.get("stitch_indices", np.empty((0, 3))), n, 3)
    ratios = np.asarray(data.get("stitch_ratio", []), "<f4")
    if ratios.shape != (len(seams),) or not np.isfinite(ratios).all():
        raise ValueError("Invalid stitch ratios")
    pins = _indices(data.get("pin_vertex_ids", np.empty(0))[:, None], n, 1)
    targets = _points(data.get("attachment_targets", empty), frames)
    ids = _indices(data.get("cloth_vertex_ids", np.empty(0))[:, None], n, 1)
    if len(ids) != targets.shape[1]:
        raise ValueError("Missing attachment data")
    lo = x.min((0, 1)).astype("d")
    hi = x.max((0, 1)).astype("d")
    if (
        body.size
        and "metadata_json" in data
        and json.loads(data["metadata_json"].item()).get("example")
    ):
        lo = np.minimum(lo, body.min((0, 1)))
        hi = np.maximum(hi, body.max((0, 1)))
    return {
        "times": times.tolist(),
        "center": ((lo + hi) * 0.5).tolist(),
        "size": max(float(np.linalg.norm(hi - lo)), 1e-6),
        "positions": _encode(x),
        "faces": _encode(faces),
        "body": _encode(body),
        "bodyFaces": _encode(bf),
        "groups": _encode(groups.astype("<f4")),
        "pins": _encode(pins),
        "seams": _encode(seams),
        "ratios": _encode(ratios),
        "targets": _encode(targets),
        "ids": _encode(ids),
    }


def export_viewer(path):
    path = Path(path)
    if path.is_dir():
        path = path / "rollout.npz"
    if path.suffix.lower() != ".npz":
        raise ValueError("Expected a rollout.npz or its directory")
    with np.load(path, allow_pickle=False) as data:
        payload = json.dumps(_payload(data), allow_nan=False, separators=(",", ":"))
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf8")
    target = path.with_suffix(".html")
    target.write_text(template.replace("/*PAYLOAD*/", payload), encoding="utf8")
    print(f"Open {target} in a WebGL 2 browser")
    return target
