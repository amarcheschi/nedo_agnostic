import tempfile
import unittest
from pathlib import Path

import numpy as np

from nedo_agnostic import Mesh, Solver, beam, cloth
from nedo_agnostic.__main__ import main, surface
from nedo_agnostic.gpu import device_for
from nedo_agnostic.physics import elastic, floor_gradient


class TestGeometry(unittest.TestCase):
    def test_invalid_mesh(self):
        with self.assertRaises(ValueError):
            Mesh(np.zeros((3, 3)), [[0, 1, 2]])
        with self.assertRaises(ValueError):
            Mesh(np.eye(3), [[0, 1, 3]])
        with self.assertRaises(ValueError):
            Mesh(np.eye(3), [[0, 1, 2]], pinned=[True])

    def test_beam(self):
        m = beam()
        self.assertEqual(len(m.elements), 384)
        self.assertEqual(len(surface(m)), 272)
        self.assertAlmostEqual(float(m.mass.sum()), 0.505, places=5)
        np.testing.assert_allclose(elastic(m, m.rest), 0, atol=1e-4)

    def test_rollout(self):
        with tempfile.TemporaryDirectory() as d:
            mesh = cloth(3)
            src = Path(d) / "cloth.npz"
            np.savez(src, rest=mesh.rest, elements=mesh.elements, pinned=mesh.pinned)
            main(
                [
                    "--backend",
                    "cpu",
                    "--mesh",
                    str(src),
                    "--steps",
                    "4",
                    "--stride",
                    "2",
                    "--output",
                    d,
                ]
            )
            with np.load(Path(d) / "rollout.npz") as data:
                np.testing.assert_array_equal(data["faces"], mesh.elements)
                np.testing.assert_array_equal(data["saved_steps"], [0, 2, 4])
                np.testing.assert_allclose(data["times"], [0, 2 / 300, 4 / 300])
                self.assertLess(data["positions"][-1, -1, 1], 0)


class TestWebGPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = device_for()

    def test_trajectory(self):
        for mesh in [beam(), beam(False), cloth()]:
            with self.subTest(solid=mesh.solid):
                opts = {
                    "dt": 1 / 120 if mesh.solid else 1 / 300,
                    "damping": 8,
                    "iterations": 5,
                }
                gpu = Solver(mesh, device=self.device, **opts)
                cpu = Solver(mesh, backend="cpu", **opts)
                gpu.step(3)
                cpu.step(3)
                x = gpu.positions()
                np.testing.assert_allclose(x, cpu.positions(), atol=1e-5, rtol=0)
                np.testing.assert_array_equal(x[mesh.pinned], mesh.rest[mesh.pinned])
                self.assertLess((x - mesh.rest)[:, 1].min(), -1e-4)

    def test_gradients_and_floor(self):
        mesh = cloth(5)
        gpu = Solver(mesh, device=self.device, floor=0).gpu
        pos = mesh.rest.copy()
        pos[6] += [0.001, 0.015, 0.002]
        pos[7, 0] -= 0.003
        gpu.state[:, 0, :3] = gpu.state[:, 6, :3] = pos
        gpu.state[:, 7, :3] = mesh.rest
        gpu.device.queue.write_buffer(gpu.buffers[0], 0, gpu.state)
        gpu.run(["elasticity", "gradient"])
        expected = elastic(mesh, pos) + floor_gradient(pos, mesh.rest, 0, 1 / 300)
        expected[:, 1] += mesh.mass * 9.81
        np.testing.assert_allclose(gpu.read()[:, 1, :3], expected, atol=1e-5, rtol=1e-4)
