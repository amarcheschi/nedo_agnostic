import tempfile
import unittest
from pathlib import Path

import numpy as np

from nedo_agnostic import Body, Solver, cloth
from nedo_agnostic.__main__ import main
from nedo_agnostic.body import moving_platform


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

    def test_invalid_body(self):
        with self.assertRaises(ValueError):
            Body(np.eye(3), [[0, 1, 3]])
        with self.assertRaises(ValueError):
            Solver(cloth(), body=moving_platform(1), backend="cpu")
