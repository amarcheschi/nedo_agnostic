"""Vectorized reference for NeDO energy gradients (zhojyu/nedo@7fdfb8c, Apache-2.0)."""

import numpy as np


def dot(x, y):
    return (x * y).sum(-1, keepdims=True)


def hinge_gradient(x, weight):
    i, j, k, l = x.transpose(1, 0, 2)
    a, b, c, d = k - i, l - i, l - j, k - j
    first, second, edge = np.cross(a, b), np.cross(c, d), l - k
    lengths = np.linalg.norm([first, second, edge], axis=2, keepdims=True)
    al, bl, el = np.maximum(lengths, 1e-6)
    n, m, t = first / al, second / bl, edge / el
    axis = np.cross(n, m)
    co, si = dot(n, m), dot(t, axis)
    scale = weight[:, None] * np.arctan2(si, co) / np.maximum(co**2 + si**2, 1e-20)
    scale[lengths.min(0) < 1e-6] = 0
    dc, ds = -si * scale, co * scale

    def proj(v, g):
        return g - v * dot(v, g)

    g1 = proj(n, dc * m + ds * np.cross(m, t)) / al
    g2 = proj(m, dc * n + ds * np.cross(t, n)) / bl
    ge = proj(t, ds * axis) / el
    ga, gb, gc, gd = np.cross(b, g1), np.cross(g1, a), np.cross(d, g2), np.cross(g2, c)
    return np.stack([-ga - gb, -gc - gd, ga + gd - ge, gb + gc + ge], axis=1)


def elastic(mesh, x):
    points = x[mesh.elements]
    f = mesh.inv.transpose(0, 2, 1) @ (points[:, 1:] - points[:, :1])
    u, v = f[:, 0], f[:, 1]
    normal = np.cross(u, v)
    mu, bulk = mesh.mu[:, None], mesh.bulk[:, None]
    if mesh.solid:
        cof = np.stack([np.cross(v, f[:, 2]), np.cross(f[:, 2], u), normal], axis=1)
        pressure = bulk * (dot(u, cof[:, 0]) - 1 - mu / bulk)
        stress = mu[:, :, None] * f + pressure[:, :, None] * cof
    else:
        ratio = np.maximum(np.sqrt(dot(normal, normal)), 1e-10)
        factor = (bulk * (ratio - 1) - mu) / ratio
        stress = np.stack(
            [
                mu * u + factor * np.cross(v, normal),
                mu * v + factor * np.cross(normal, u),
            ],
            axis=1,
        )
    h = mesh.inv @ (mesh.size[:, None, None] * stress)
    gradient = np.zeros_like(x)
    np.add.at(
        gradient, mesh.elements, np.concatenate([-h.sum(1, keepdims=True), h], axis=1)
    )
    if len(mesh.hinges):
        np.add.at(gradient, mesh.hinges, hinge_gradient(x[mesh.hinges], mesh.bend))
    if len(mesh.stitch_indices):
        i, j, k = mesh.stitch_indices.T
        r = mesh.stitch_ratio[:, None]
        force = mesh.stitch_stiffness * mesh.stitch_gaps(x)
        np.add.at(gradient, i, force)
        np.add.at(gradient, j, (r - 1) * force)
        np.add.at(gradient, k, -r * force)
    return gradient


def floor_gradient(x, start, floor, dt):
    depth = np.maximum(0, np.float32(floor + 0.002) - x[:, 1:2])
    load = 1000 * depth**2 / 0.002
    slip = x - start
    slip[:, 1] = 0
    distance = np.sqrt(dot(slip, slip))
    ratio = np.minimum(distance / (0.01 * dt), 1)
    g = 0.6 * load * ratio * (2 - ratio) * slip / np.maximum(distance, 1e-20)
    g[:, 1] = -load[:, 0]
    return g
