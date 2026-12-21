"""Garment placement and scene data adapted from zhojyu/nedo@7fdfb8c scene.py (Apache-2.0)."""

import math

import numpy as np

from .body import Attachments, Body
from .mesh import Mesh, panels


def place_panels(rest, positions, components):
    """Fit a proper rigid transform per pattern piece without baking in strain."""
    rest = np.asarray(rest, "d")
    if (
        rest.ndim != 2
        or rest.shape[1] != 3
        or positions.shape != rest.shape
        or components.shape != (len(rest),)
    ):
        raise ValueError("Invalid panel rest, placement or component dimensions")
    result = np.empty_like(rest)
    for component in np.unique(components):
        mask = components == component
        src = rest[mask]
        dst = positions[mask]
        centered = src - src.mean(0)
        left, _, right = np.linalg.svd(centered.T @ (dst - dst.mean(0)))
        if np.linalg.det(left @ right) < 0:
            right[-1] *= -1
        result[mask] = centered @ (left @ right) + dst.mean(0)
    return result


def fabric_options(plan):
    material = plan.get("material", {})
    fabric = {
        name: float(material[key])
        for key, name in [
            ("density", "density"),
            ("tri_ke", "stretch"),
            ("tri_ka", "area"),
            ("edge_ke", "bending"),
        ]
        if key in material
    }
    if any(not np.isfinite(v) or v < 0 for v in fabric.values()):
        raise ValueError("Invalid garment material")
    return fabric


def load_garment(path, plan=None):
    plan = plan or {}
    fabric = fabric_options(plan)
    with np.load(path, allow_pickle=False) as data:
        positions = (
            data["positions"] if "positions" in data else data.get("cloth_positions")
        )
        velocities = (
            data["velocities"] if "velocities" in data else data.get("cloth_velocities")
        )
        components = data.get("component_id")
        rest = data["rest"]
        stitches = data.get("stitch_indices")
        if stitches is not None and not stitches.size:
            stitches = None
        if (
            stitches is not None
            and "cloth_positions" in data
            and components is not None
        ):
            rest = place_panels(rest, positions, components)
        mesh = Mesh(
            rest,
            data["elements"] if "elements" in data else data["triangles"],
            data.get("pinned"),
            stitch_indices=stitches,
            stitch_ratio=data.get("stitch_ratio") if stitches is not None else None,
            stitch_stiffness=plan.get(
                "stitch_stiffness", data.get("stitch_stiffness", 100.0)
            ),
            **fabric,
            component_id=components,
        )
        anchors = None
        ids = data.get("cloth_vertex_ids")
        if (
            ids is not None
            and ids.size
            and plan.get("attachment_stiffness", 0 if plan else 100) != 0
        ):
            anchors = Attachments(
                ids,
                data["body_vertex_ids"],
                data["barycentric"],
                data["local_offset"],
                plan.get(
                    "attachment_stiffness", data.get("attachment_stiffness", 100.0)
                ),
            )
    return mesh, positions, velocities, anchors


def load_body(path, exclude_hands=False):
    with np.load(path, allow_pickle=False) as data:
        return Body(
            data["body_positions"] if "body_positions" in data else data["vertices"],
            data["body_triangles_without_hands"]
            if exclude_hands
            else data["body_faces"]
            if "body_faces" in data
            else data["body_triangles"],
            data.get("timestamps"),
        )


def attached_panels():
    mesh = panels()
    positions = mesh.rest[:, [2, 0, 1]] * [1, -1, 1]
    ids = np.arange(5)
    mesh.pinned[:] = False
    triangle = np.array(
        [[-0.5, -0.5, -0.003], [1, -0.5, -0.003], [-0.5, 1, -0.003]], "f"
    )
    times = np.linspace(0, 1, 31)
    poses = np.tile(triangle, (len(times), 1, 1))
    poses[:, :, 0] += 0.012 * np.sin(times[:, None] * 2 * np.pi)
    body = Body(poses, [[0, 1, 2]], times)
    uv = (positions[ids, :2] - triangle[0, :2]) / 1.5
    bary = np.column_stack((1 - uv.sum(1), uv))
    anchors = Attachments(
        ids,
        np.tile([0, 1, 2], (len(ids), 1)),
        bary,
        np.tile([0, 0, 0.003], (len(ids), 1)),
    )
    return mesh, positions, body, anchors


class Twist:
    """Counter-rotate the two end rings as in zhojyu/nedo examples/scenes.py."""

    def __init__(self, mesh, dt, turns_per_side, angular_velocity):
        if mesh.solid or not all(
            math.isfinite(v) and v > 0 for v in (dt, turns_per_side, angular_velocity)
        ):
            raise ValueError(
                "Twist requires cloth and positive timestep, turns and angular velocity"
            )
        y = mesh.rest[:, 1]
        mask = np.isclose(y, y.min()) | np.isclose(y, y.max())
        if mask.all() or not y.min() < 0 < y.max():
            raise ValueError(
                "Twist needs free vertices and ends on opposite sides of y=0"
            )
        mesh.pinned = mask
        self.initial = mesh.rest[mask]
        self.increment = angular_velocity * dt
        self.steps = round(math.tau * turns_per_side / self.increment) + 1

    def __call__(self, step):
        # Upstream holds the first step at rest and clamps at the last full step.
        angle = min(max(step - 1, 0), self.steps - 1) * self.increment
        c = math.cos(angle)
        x, y, z = self.initial.T
        s = np.sign(y) * math.sin(angle)
        return np.column_stack((c * x + s * z, y, c * z - s * x))


def twist_strip():
    rows, cols = 17, 7
    y, x = np.indices((rows, cols)).reshape(2, -1)
    rest = np.column_stack((x - cols // 2, y - rows // 2, np.zeros_like(x))) * 0.035
    a = np.arange(rows * cols).reshape(rows, cols)[:-1, :-1].ravel()
    faces = np.vstack(
        (
            np.column_stack((a, a + 1, a + cols)),
            np.column_stack((a + cols, a + 1, a + cols + 1)),
        )
    )
    return Mesh(rest, faces, density=0.4, stretch=50.0, area=50.0, bending=0.005)
