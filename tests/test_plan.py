import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nedo_agnostic import Solver, cloth
from nedo_agnostic.__main__ import main
from nedo_agnostic.body import moving_platform
from nedo_agnostic.plan import ContactSettings, load_plan
from nedo_agnostic.scene import load_garment


class TestPlan(unittest.TestCase):
    def test_plan(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            mesh = cloth(3)
            np.savez(root / "garment.npz", rest=mesh.rest, triangles=mesh.elements)
            body = moving_platform(1)
            np.savez(
                root / "body.npz",
                vertices=body.positions,
                body_triangles=body.faces,
                timestamps=[1, 1.02],
            )
            (root / "base.yaml").write_text(
                "physics: {dt: 0.005}\nmaterial: {density: 0.4, tri_ke: 15}\nsolver: {dat: true, iterations: 12}"
            )
            plan = root / "example.yaml"
            plan.write_text(
                "base_config: base.yaml\nsequence: .\nsave_stride: 3\nmaterial: {friction: 0.8}\nsolver: {iterations: 5, filter_rings: 1, query_radius: 0.008}\nhold_seconds: 0.005"
            )
            loaded = load_garment(root / "garment.npz", load_plan(plan))[0]
            np.testing.assert_allclose(loaded.mass, 2 * mesh.mass)
            np.testing.assert_allclose(loaded.mu, 15)
            main(["--config", str(plan), "--output", d, "--iterations", "2"])
            with np.load(root / "rollout.npz") as data:
                np.testing.assert_array_equal(data["saved_steps"], [0, 3, 5])
                np.testing.assert_allclose(data["times"], [0, 0.015, 0.025])
                info = json.loads(data["metadata_json"].item())
                self.assertEqual(info["iterations"], 2)
                self.assertTrue(info["dat"])
                self.assertEqual(info["contact_settings"]["query_radius"], 0.008)
                self.assertEqual(info["contact_settings"]["cloth_friction"], 0.8)

    def test_body_contact_override(self):
        b = moving_platform(1)
        b.positions[:] = b.positions[0]
        s = Solver(
            cloth(3),
            body=b,
            settings=ContactSettings(body_radius=0.004, body_stiffness=2000),
        )
        b.upload_step(s.gpu, s.pose_buffer, 0)
        s.gpu.run(["predict", "body_query", "body_gradient"])
        np.testing.assert_allclose(s.gpu.read()[:, 1, 1], -2, atol=1e-5)
