"""Layered cloth over a spinning collider, from zhojyu/nedo@7fdfb8c examples/scenes.py (Apache-2.0)."""

import math

import numpy as np
import trimesh

from .body import Body
from .mesh import Mesh
from .scene import fabric_options


def sphere_demo():
    return {
        "scene": {
            "type": "cloth_sphere",
            "resolution": 7,
            "layers": 2,
            "side": 0.65,
            "layer_gap": 0.008,
            "layer_rotation_step_degrees": 18.0,
            "height": 0.04,
            "sphere_radius": 0.16,
            "sphere_subdivisions": 2,
            "ground_side": 2.0,
            "ground_thickness": 0.1,
            "settle_seconds": 0.35,
            "rotation_seconds": 1.0,
            "hold_seconds": 0.15,
        },
        "material": {
            "density": 0.4,
            "tri_ke": 20.0,
            "tri_ka": 40.0,
            "edge_ke": 0.003,
            "cloth_friction": 0.6,
        },
        # A 108 mm cell spans a chord well inside the sphere at a 2 mm margin.
        "physics": {"dt": 1 / 240, "body_contact_radius": 0.032},
        "solver": {"iterations": 6, "dat": True},
        "save_stride": 3,
    }


def _rotation(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


class SpinningSphere(Body):
    def __init__(self, scene):
        radius = scene["sphere_radius"]
        ball = trimesh.creation.icosphere(
            subdivisions=scene["sphere_subdivisions"], radius=radius
        )
        ball.apply_translation([0, radius, 0])
        side, thickness = scene["ground_side"], scene["ground_thickness"]
        ground = trimesh.creation.box(extents=[side, thickness, side])
        for _ in range(3):
            ground = ground.subdivide()
        ground.apply_translation([0, -thickness / 2, 0])
        self.count = len(ball.vertices)
        self.settle = scene["settle_seconds"]
        self.rotation = scene["rotation_seconds"]
        duration = self.settle + self.rotation + scene["hold_seconds"]
        rest = np.vstack((ball.vertices, ground.vertices))
        faces = np.vstack((ball.faces, ground.faces + self.count))
        # The endpoints coincide; intermediate poses are evaluated analytically.
        super().__init__(
            np.broadcast_to(rest.astype("f"), (2, *rest.shape)), faces, [0, duration]
        )

    def pose(self, step, dt=None):
        if dt is None:
            raise ValueError("Sphere motion requires a timestep")
        f = (step * dt - self.settle) / self.rotation
        if f <= 0 or f >= 1:
            return self.positions[0]
        angle = math.tau * f**3 * (10 + f * (6 * f - 15))
        result = self.positions[0].copy()
        result[: self.count] = result[: self.count] @ _rotation(angle).T
        return result

    def vertex_bounds(self):
        # Endpoint bounds alone would cull rotated triangles during traversal.
        lo, hi = super().vertex_bounds()
        radial = np.linalg.norm(lo[: self.count, ::2].astype("d"), axis=1)
        extent = np.nextafter(radial.astype("f"), np.float32(np.inf))[:, None]
        lo[: self.count, ::2] = -extent
        hi[: self.count, ::2] = extent
        return lo, hi


def cloth_sphere(plan):
    scene = plan["scene"]
    n, layers, subdivisions = (
        scene["resolution"],
        scene["layers"],
        scene["sphere_subdivisions"],
    )
    if (
        not all(type(v) is int for v in (n, layers, subdivisions))
        or n < 2
        or layers < 1
        or not 0 <= subdivisions <= 6
    ):
        raise ValueError(
            "Expected resolution >= 2, layers >= 1 and sphere_subdivisions in [0,6]"
        )
    if n * n * layers > 65535:
        raise ValueError("Sphere cloth exceeds the 65535-vertex WebGPU dispatch limit")
    positive = (
        "side",
        "sphere_radius",
        "ground_side",
        "ground_thickness",
        "rotation_seconds",
    )
    for name in (*positive, "settle_seconds", "hold_seconds", "height", "layer_gap"):
        value = scene[name]
        if (
            not math.isfinite(value)
            or value < 0
            or (
                value == 0
                and (name in positive or (name == "layer_gap" and layers > 1))
            )
        ):
            raise ValueError(f"Invalid sphere scene {name}")
    u = np.linspace(-scene["side"] / 2, scene["side"] / 2, n)
    x, z = np.meshgrid(u, u, indexing="ij")
    y = np.full_like(x, 2 * scene["sphere_radius"] + scene["height"])
    base = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    angle = math.radians(scene.get("layer_rotation_step_degrees", 0.0))
    rest = np.vstack(
        [
            base @ _rotation(i * angle).T + [0, i * scene["layer_gap"], 0]
            for i in range(layers)
        ]
    )
    a = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
    b = a + n
    tri = np.column_stack((a, b + 1, b, a, a + 1, b + 1)).reshape(-1, 3)
    faces = np.vstack([tri + i * n * n for i in range(layers)])
    mesh = Mesh(
        rest,
        faces,
        component_id=np.repeat(np.arange(layers), n * n),
        **fabric_options(plan),
    )
    return mesh, SpinningSphere(scene)
