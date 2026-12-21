import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nedo_agnostic import Mesh, Solver, cloth
from nedo_agnostic.__main__ import main
from nedo_agnostic.gpu import device_for
from nedo_agnostic.mesh import two_sheets


class TestDAT(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = device_for()

    def test_impact(self):
        with tempfile.TemporaryDirectory() as out:
            args = [
                "--scene",
                "impact",
                "--steps",
                "6",
                "--iterations",
                "5",
                "--output",
                out,
            ]
            for dat in (False, True):
                main(args + (["--dat"] if dat else []))
                with np.load(Path(out) / "rollout.npz") as data:
                    info = json.loads(data["metadata_json"].item())
                    self.assertEqual(info["dat"], dat)
                    y = data["positions"][:, data["component_id"] == 1, 1]
                    if dat:
                        self.assertGreater(y.min(), 0)
                        self.assertLess(y.min(), 0.002)
                    else:
                        self.assertLess(y[1].max(), 0)

    def test_edge_crossing_prediction(self):
        # Only the interiors of the long edges can cross; all vertices are far away.
        m = Mesh(
            [
                [-1, 0, 0],
                [1, 0, 0],
                [0, 0, -1],
                [0, -1, 0.004],
                [0, 1, 0.004],
                [0, 0, 1],
            ],
            [[0, 1, 2], [3, 4, 5]],
        )
        v = np.zeros_like(m.rest)
        v[:2, 2] = 1.2
        v[3:5, 2] = -1.2
        solver = Solver(m, device=self.device, dat=True, velocities=v, gravity=0)
        gpu = solver.gpu
        gpu.run(solver.commands[: solver.commands.index("elasticity")])
        state = gpu.read()
        travel = 0.85 * (0.002 - 1e-6)
        np.testing.assert_allclose(state[:2, 0, 2], travel, atol=1e-7)
        np.testing.assert_allclose(state[3:5, 0, 2], 0.004 - travel, atol=1e-7)
        np.testing.assert_allclose(state[:2, 6, 2], 0.004, atol=1e-7)
        np.testing.assert_array_equal(state[:, 3, :3], 0)

    def test_accepted_update_and_free_motion(self):
        mesh = two_sheets(gap=0.004)
        gpu = Solver(mesh, device=self.device, dat=True).gpu
        free = ~mesh.pinned
        gpu.state[:, 8, 1] = -1
        gpu.state[:, 1, 0] = 0.25
        scale = np.array([np.log(0.008)] * 3 + [0], "f")
        for sign in (-1, 1):
            gpu.state[free, 8, 1] = sign
            gpu.device.queue.write_buffer(gpu.buffers[0], 0, gpu.state)
            gpu.device.queue.write_buffer(gpu.buffers[1], 0, scale)
            gpu.run(["dat_propose", "dat_refit", "dat_pairs", "dat_accept_update"])
            state = gpu.read()
            np.testing.assert_array_equal(state[:, 3, :3], state[:, 0, :3] - mesh.rest)
            np.testing.assert_array_equal(state[:, 2, 0], 0.25)
            np.testing.assert_array_equal(
                state[mesh.pinned, 0, :3], mesh.rest[mesh.pinned]
            )
            if sign > 0:
                np.testing.assert_allclose(state[free, 3, 1], 0.008, atol=1e-7)
            else:
                self.assertGreater(state[free, 0, 1].min(), 0)
                self.assertLess(state[free, 0, 1].max(), 0.004)

    def test_validation(self):
        with self.assertRaisesRegex(ValueError, "WebGPU"):
            Solver(cloth(), dat=True, backend="cpu")
        with self.assertRaisesRegex(ValueError, "velocities"):
            Solver(cloth(), velocities=[[0, np.nan, 0]])
