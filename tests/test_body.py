import tempfile
import unittest
from pathlib import Path

import numpy as np

from nedo_agnostic import Body, Mesh, Solver, cloth
from nedo_agnostic.__main__ import main
from nedo_agnostic.body import moving_platform


def cube(half=1.0):
    verts = [
        [x, y, z]
        for x in (-half, half)
        for y in (-half, half)
        for z in (-half, half)
    ]
    faces = [
        [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5],
        [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
        [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],
    ]
    return Body(np.array(verts, "f")[None], np.array(faces, "u4"))


def sheet(side, height, size=2.0):
    ids = np.arange(side * side).reshape(side, side)
    i = ids[:-1, :-1].ravel()
    faces = np.vstack(
        [
            np.stack([i, i + 1, i + side], 1),
            np.stack([i + side, i + 1, i + side + 1], 1),
        ]
    )
    u = np.linspace(-size / 2, size / 2, side)
    x, z = np.meshgrid(u, u)
    rest = np.column_stack([x.ravel(), np.full(side * side, height), z.ravel()])
    return Mesh(rest.astype("f"), faces)


class TestBody(unittest.TestCase):
    def test_swept_contact_and_slip(self):
        m = cloth(4)
        platform = moving_platform(1)
        platform.positions[1] = platform.positions[0] + [0.001, 0.001, 0]
        solver = Solver(m, body=platform, gravity=0)
        gpu = solver.gpu
        platform.upload_step(gpu, solver.pose_buffer, 0)
        gpu.run(["predict", "body_query", "body_gradient"])
        # 1 mm penetration at the advanced plane; full sliding friction.
        expected = np.tile([-0.3, -0.5, 0.0], (len(m.rest), 1))
        np.testing.assert_allclose(gpu.read()[:, 1, :3], expected, atol=3e-5)

    def test_export_and_hold_last(self):
        with tempfile.TemporaryDirectory() as root:
            b = moving_platform(1)
            src = Path(root) / "input.npz"
            np.savez(src, body_faces=b.faces, body_positions=b.positions)
            main(
                [
                    "--scene",
                    "cloth",
                    "--body",
                    str(src),
                    "--steps",
                    "4",
                    "--stride",
                    "2",
                    "--iterations",
                    "3",
                    "--self-collision",
                    "--output",
                    root,
                ]
            )
            with np.load(Path(root) / "rollout.npz") as data:
                np.testing.assert_array_equal(data["body_faces"], b.faces)
                np.testing.assert_array_equal(
                    data["body_positions"], b.positions[[0, 1, 1]]
                )
                self.assertTrue(np.isfinite(data["positions"]).all())
                self.assertTrue(np.any(data["positions"][1] != data["positions"][0]))

    def test_sheet_on_cube_corner_stays_on_top(self):
        # The sheet boundary lies exactly over the cube's top edges and corners.
        # A face normal flipped at a shared edge would pull it into the cube.
        solver = Solver(sheet(5, 1.05), body=cube(), iterations=5)
        for _ in range(10):
            solver.step(1)
        x = solver.positions()
        self.assertGreater(x[:, 1].min(), 1.0)
        self.assertLess(x[:, 1].max(), 1.06)

    def test_fast_drop_lands_on_cube(self):
        # A deep first crossing used to multiply the contact load until the
        # optimizer's step size ran away and the sheet passed through the cube.
        solver = Solver(sheet(9, 3.0), body=cube(), iterations=5)
        worst = 0.0
        for _ in range(400):
            solver.step(1)
            x = solver.positions()
            inside = (
                (np.abs(x[:, 0]) < 1.0 - 1e-4)
                & (np.abs(x[:, 1]) < 1.0 - 1e-4)
                & (np.abs(x[:, 2]) < 1.0 - 1e-4)
            )
            if inside.any():
                worst = max(worst, float((1.0 - np.abs(x[inside]).max(1)).max()))
        x = solver.positions()
        self.assertLess(worst, 0.01)
        self.assertAlmostEqual(float(x[:, 1].max()), 1.0, delta=0.02)
        self.assertGreater(float(x[:, 1].min()), 0.65)
        self.assertLess(float(np.abs(x).max()), 3.01)

    def test_dat_coarse_sheet_does_not_bridge_cube_edges(self):
        # A coarse triangle spanning a convex cube edge can stay outside at its
        # vertices while its middle cuts through the body. Vertex-only contact
        # lets that visible surface penetration dominate once DAT starts moving.
        mesh = sheet(9, 2.5, size=3.0)
        solver = Solver(
            mesh,
            body=cube(),
            dt=1 / 300,
            iterations=15,
            dat=True,
            self_collision=True,
        )
        for _ in range(300):
            solver.step(1)
        x = solver.positions()
        self.assertFalse((np.abs(x) < 1.0 - 1e-4).all(1).any())
        faces = mesh.elements
        n = 8
        points = np.concatenate(
            [
                (a / n) * x[faces[:, 0]]
                + (b / n) * x[faces[:, 1]]
                + ((n - a - b) / n) * x[faces[:, 2]]
                for a in range(n + 1)
                for b in range(n + 1 - a)
            ]
        )
        depth = 1.0 - np.abs(points).max(1)
        self.assertLess(float(depth.max()), 0.02)

    def test_dat_timestamped_body_with_fewer_vertices_than_cloth(self):
        # A timestamped body with fewer vertices than the garment must keep
        # refitting its own face hierarchy, not the garment's.
        base = cube()
        body = Body(
            np.stack([base.positions[0], base.positions[0]]),
            base.faces,
            [0, 1 / 300],
        )
        solver = Solver(
            sheet(4, 1.2, size=2.0),
            body=body,
            dt=1 / 300,
            iterations=4,
            dat=True,
            self_collision=True,
        )
        solver.step(2)
        self.assertTrue(np.isfinite(solver.positions()).all())

    def test_discrete_coarse_sheet_does_not_bridge_cube_edges(self):
        # Both with and without discrete self-contact, a coarse sheet falling
        # onto a cube must not cut through its edges and corners.
        for self_collision in (False, True):
            mesh = sheet(9, 2.5, size=3.0)
            solver = Solver(
                mesh,
                body=cube(),
                dt=1 / 150,
                iterations=5,
                self_collision=self_collision,
            )
            faces = mesh.elements
            n = 8
            worst = 0.0
            for step in range(250):
                solver.step(1)
                if step % 10 == 0:
                    x = solver.positions()
                    points = np.concatenate(
                        [
                            (a / n) * x[faces[:, 0]]
                            + (b / n) * x[faces[:, 1]]
                            + ((n - a - b) / n) * x[faces[:, 2]]
                            for a in range(n + 1)
                            for b in range(n + 1 - a)
                        ]
                    )
                    worst = max(worst, float((1.0 - np.abs(points).max(1)).max()))
            self.assertLess(worst, 0.002)

    def test_invalid_body(self):
        with self.assertRaises(ValueError):
            Body(np.eye(3), [[0, 1, 3]])
        with self.assertRaises(ValueError):
            Solver(cloth(), body=moving_platform(1), backend="cpu")
