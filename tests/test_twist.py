import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nedo_agnostic import Solver
from nedo_agnostic.__main__ import main
from nedo_agnostic.scene import Twist, twist_strip


class TestTwist(unittest.TestCase):
    def test_schedule(self):
        mesh = twist_strip()
        motion = Twist(mesh, 1 / 300, 0.25, math.pi)
        self.assertEqual(motion.steps, 151)
        np.testing.assert_array_equal(motion(1), mesh.rest[mesh.pinned])
        final = motion(151)
        np.testing.assert_allclose(final[:, 0], 0, atol=1e-7)
        np.testing.assert_allclose(final[[0, 7], 2], [-0.105, 0.105], atol=1e-7)
        np.testing.assert_array_equal(motion(230), final)

    def test_prescribe_before_prediction(self):
        mesh = twist_strip()
        motion = Twist(mesh, 1 / 300, 0.25, math.pi)
        options = {"gravity": 0, "iterations": 4, "pin_motion": motion}
        gpu = Solver(mesh, **options)
        cpu = Solver(mesh, backend="cpu", **options)
        for count in (2, 4):
            gpu.step(count)
            cpu.step(count)
            state = gpu.gpu.read()
            for slot in (0, 6, 7):
                np.testing.assert_array_equal(
                    state[mesh.pinned, slot, :3], motion(gpu.step_index)
                )
            np.testing.assert_array_equal(state[mesh.pinned, 4, :3], 0)
            np.testing.assert_allclose(state[:, 0, :3], cpu.positions(), atol=3e-4)
        self.assertGreater(np.abs(cpu.positions()[~mesh.pinned, 2]).max(), 1e-6)

    def test_twist_sequence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            m = twist_strip()
            np.savez(
                root / "garment.npz",
                rest=m.rest,
                triangles=m.elements,
                cloth_positions=m.rest,
            )
            path = root / "twist.yaml"
            path.write_text(
                "sequence: .\nscene: {type: twist, turns_per_side: 0.005, angular_velocity: 3.14159265}\nphysics: {dt: 0.0033333333333333335, gravity: 0, body_contact_stiffness: 0}\nsolver: {iterations: 2, dat: true}\nsave_stride: 3"
            )
            main(["--config", str(path), "--output", directory, "--html"])
            with np.load(root / "rollout.npz") as data:
                np.testing.assert_array_equal(data["saved_steps"], [0, 3, 4])
                np.testing.assert_array_equal(
                    data["positions"][:, data["pin_vertex_ids"]], data["pin_targets"]
                )
            self.assertIn(
                "Moving pins", (root / "rollout.html").read_text(encoding="utf8")
            )

    def test_invalid_targets(self):
        m = twist_strip()
        with self.assertRaisesRegex(ValueError, "positive"):
            Twist(m, 1 / 300, 0.25, 0)
        motion = Twist(m, 1 / 300, 0.25, math.pi)
        s = Solver(m, backend="cpu", pin_motion=lambda step: motion(step)[:-1])
        with self.assertRaisesRegex(ValueError, "target"):
            s.step()
