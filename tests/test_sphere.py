import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from nedo_agnostic import Solver
from nedo_agnostic.__main__ import main
from nedo_agnostic.sphere import cloth_sphere, sphere_demo


class TestSphere(unittest.TestCase):
    def test_upstream_geometry(self):
        plan = sphere_demo()
        plan["scene"].update(
            resolution=51,
            layers=5,
            side=1.1,
            height=0.1,
            sphere_radius=0.2,
            sphere_subdivisions=4,
            ground_side=3.6,
            settle_seconds=2,
            rotation_seconds=2,
            hold_seconds=2,
        )
        mesh, body = cloth_sphere(plan)
        self.assertEqual(mesh.rest.shape, (13005, 3))
        self.assertEqual(mesh.elements.shape, (25000, 3))
        self.assertEqual(len(body.faces), 5120 + 12 * 4**3)
        np.testing.assert_allclose(mesh.mass.sum(), 0.4 * 5 * 1.1**2, rtol=1e-5)
        np.testing.assert_allclose(mesh.rest[::2601, 1], 0.5 + 0.008 * np.arange(5))
        np.testing.assert_array_equal(mesh.component_id, np.repeat(np.arange(5), 2601))
        self.assertEqual(body.times[-1], 6.0)

    def test_spin_bounds_and_stationary_floor(self):
        _, body = cloth_sphere(sphere_demo())
        dt = 1 / 240
        rest = body.pose(0, dt)
        lo, hi = body.vertex_bounds()
        for step in (0, 84, 136, 204, 281, 324, 360):
            x = body.pose(step, dt)
            self.assertTrue(((lo <= x) & (x <= hi)).all())
            np.testing.assert_array_equal(x[body.count :], rest[body.count :])
            if step <= 84 or step >= 324:
                np.testing.assert_allclose(x, rest, atol=1e-7)
        np.testing.assert_allclose(
            body.pose(204, dt)[: body.count],
            rest[: body.count] * [-1, 1, -1],
            atol=1e-7,
        )

    def test_rotating_contact(self):
        mesh, body = cloth_sphere(sphere_demo())
        dt = 1 / 240
        step = 204
        tri = body.faces[0]
        before, after = (body.pose(i, dt)[tri].mean(0) for i in [step, step + 1])
        tangent = after - before
        positions = mesh.rest.copy()
        positions[0] = before
        solver = Solver(mesh, body=body, positions=positions, gravity=0, dt=dt)
        gpu = solver.gpu
        body.upload_step(gpu, solver.pose_buffer, step, dt)
        gpu.run(["predict", "body_query", "body_gradient"])
        g = gpu.read()[0, 1, :3]
        self.assertLess(float(g @ tangent), 0.0)

    def test_plan_timing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.yaml"
            plan = sphere_demo()
            plan["scene"].update(
                resolution=3, settle_seconds=0, rotation_seconds=0.025, hold_seconds=0
            )
            plan["save_stride"] = 4
            path.write_text(yaml.safe_dump(plan))
            main(["--config", str(path), "--iterations", "2", "--output", directory])
            with np.load(path.with_name("rollout.npz")) as data:
                np.testing.assert_array_equal(data["saved_steps"], [0, 4, 6])
                self.assertTrue(json.loads(data["metadata_json"].item())["dat"])
                self.assertGreater(
                    np.abs(np.diff(data["body_positions"], axis=0)).max(), 0.1
                )
                self.assertLess(
                    data["positions"][-1, :, 1].mean(),
                    data["positions"][0, :, 1].mean(),
                )

    def test_scale_and_timing(self):
        with tempfile.TemporaryDirectory() as directory:
            main(
                [
                    "--scene",
                    "sphere",
                    "--layers",
                    "3",
                    "--resolution",
                    "6",
                    "--steps",
                    "2",
                    "--iterations",
                    "1",
                    "--output",
                    directory,
                ]
            )
            with np.load(Path(directory) / "rollout.npz") as data:
                self.assertEqual(data["positions"].shape, (2, 108, 3))
                info = json.loads(data["metadata_json"].item())
                self.assertGreater(info["simulation_seconds"], 0.0)
                self.assertGreater(info["solver_buffer_bytes"], 0)
                self.assertEqual(info["scene_parameters"]["layers"], 3)

    def test_invalid_geometry(self):
        for key, value in [
            ("rotation_seconds", 0),
            ("layers", 0),
            ("resolution", 1),
            ("sphere_radius", -1),
            ("layer_gap", 0),
        ]:
            plan = sphere_demo()
            plan["scene"][key] = value
            with self.assertRaises(ValueError):
                cloth_sphere(plan)
