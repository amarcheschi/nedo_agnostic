"""FP32 CPU reference adapted from zhojyu/nedo@7fdfb8c nedo/nn/network.py (Apache-2.0)."""

from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.special import erf, expit

DEFAULT = Path(__file__).with_name("2026-12-05.npz")
# Order is also the GPU packing ABI. Matrices are transposed on upload so
# adjacent lanes read consecutive output channels for the same input.
LAYERS = {
    "input_encoder.0": (96, 9),
    "input_encoder.2": (96, 96),
    "blocks.0.norm1": (96,),
    "blocks.0.projection": (96, 96),
    "blocks.0.norm2": (96,),
    "blocks.0.mlp.0": (384, 96),
    "blocks.0.mlp.2": (96, 384),
    "output_norm": (96,),
    "direction_head.0": (96, 96),
    "direction_head.2": (3, 96),
    "scale_head.0": (96, 96),
    "scale_head.2": (3, 96),
}


def load_weights(path=DEFAULT):
    path = Path(path)
    if path.suffix == ".pt":
        import torch  # optional, only for conversion

        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if ckpt["config"]["network"] != {
            "width": 96,
            "depth": 1,
            "initial_scale": 1e-4,
        }:
            raise ValueError("Expected NeDO width=96 depth=1 initial_scale=1e-4")
        weights = {k: v.float().numpy() for k, v in ckpt["network"].items()}
    else:
        with np.load(path, allow_pickle=False) as data:
            weights = dict(data)
    expected = {
        name + "." + kind: dims
        for name, shape in LAYERS.items()
        for kind, dims in [("weight", shape), ("bias", shape[:1])]
    }
    if weights.keys() != expected.keys():
        raise ValueError("Unexpected checkpoint keys")
    for key, shape in expected.items():
        a = weights[key]
        if a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all():
            raise ValueError(f"Invalid tensor: {key}")
    return weights


def adjacency(n, elements):
    rows = [{i} for i in range(n)]
    for el in elements:
        for i, j in combinations(el, 2):
            rows[i].add(j)
            rows[j].add(i)
    lengths = np.array(list(map(len, rows)))
    return np.r_[0, lengths.cumsum()], np.array(
        [i for row in rows for i in sorted(row)]
    )


class Reference:
    def __init__(self, weights, graph, pinned):
        self.weights = weights
        self.rows, self.neighbors = graph
        self.pinned = pinned
        self.last_gradient = np.zeros((len(pinned), 3), np.float32)
        self.last_update = np.zeros_like(self.last_gradient)
        self.log_scale = np.full(3, np.log(1e-4), np.float32)

    def linear(self, name, x):
        return x @ self.weights[name + ".weight"].T + self.weights[name + ".bias"]

    def norm(self, name, x):
        centered = x - x.mean(1, keepdims=True)
        z = centered / np.sqrt((centered**2).mean(1, keepdims=True) + 1e-5)
        return z * self.weights[name + ".weight"] + self.weights[name + ".bias"]

    def head(self, name, x):
        h = self.linear(name + ".0", x)
        return self.linear(name + ".2", h * expit(h))

    def apply(self, x, gradient):
        g = gradient.copy()
        g[self.pinned] = 0
        peak = abs(g).max()
        count = max(1, 3 * int((~self.pinned).sum()))
        rms = max(
            np.finfo("f").tiny, peak * np.sqrt(((g / (peak or 1)) ** 2).sum() / count)
        )
        features = np.hstack(
            (
                g / rms,
                self.last_gradient / rms,
                self.last_update / np.exp(self.log_scale),
            )
        )
        h = self.linear("input_encoder.0", 10 * np.tanh(features / 10))
        h = self.linear("input_encoder.2", h * expit(h))
        values = self.norm("blocks.0.norm1", h)[self.neighbors]
        means = np.add.reduceat(values, self.rows[:-1], axis=0) / np.diff(self.rows)[
            :, None
        ].astype("f")
        h += self.linear("blocks.0.projection", means)
        z = self.linear("blocks.0.mlp.0", self.norm("blocks.0.norm2", h))
        h += self.linear("blocks.0.mlp.2", z * 0.5 * (1 + erf(z * np.float32(2**-0.5))))
        h = self.norm("output_norm", h)
        direction = np.tanh(self.head("direction_head", h))
        controller = self.head("scale_head", h.mean(0))
        self.log_scale = np.maximum(
            -20, self.log_scale + (2 * np.tanh(controller / 2) - 1)
        )
        proposal = x + np.exp(self.log_scale) * direction
        proposal[self.pinned] = x[self.pinned]
        self.last_gradient, self.last_update = g, proposal - x
        return proposal
