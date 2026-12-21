import tempfile
import unittest
from pathlib import Path

import numpy as np

from nedo_agnostic import Attachments, Body, Solver, cloth
from nedo_agnostic.__main__ import main
from nedo_agnostic.scene import attached_panels, load_garment


class TestScene(unittest.TestCase):
    def test_rotation_and_shared_vertex(self):
        body = Body(
            [[[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 0, 0], [0, 1, 0], [-1, 0, 0]]],
            [[0, 1, 2]],
            [2, 3],
        )
        anchors = Attachments(
            [1, 1],
            [[0, 1, 2]] * 2,
            [[1, 0, 0], [0.5, 0.25, 0.25]],
            [[0.1, 0.2, 0.3], [0, 0, 0]],
            stiffness=2,
        )
        targets = np.array([[-0.2, 0.1, 0.3], [-0.25, 0.25, 0]])
        np.testing.assert_allclose(anchors.targets(body.pose(1, 1)), targets)
        m = cloth(3)
        s = Solver(m, body=body, attachments=anchors, dt=1)
        body.upload_step(s.gpu, s.pose_buffer, 0, 1)
        s.gpu.run(["attachment_targets", "attachment_gradient"])
        g = np.zeros_like(m.rest)
        g[1] = 2 * (m.rest[1] - targets).sum(0)
        np.testing.assert_allclose(s.gpu.read()[:, 1, :3], g, atol=1e-6)

    def test_timestamped_scene(self):
        mesh, x, body, a = attached_panels()
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            np.savez(
                path / "garment.npz",
                rest=mesh.rest,
                triangles=mesh.elements,
                cloth_positions=x,
                cloth_velocities=np.zeros_like(x),
                component_id=mesh.component_id,
                stitch_indices=mesh.stitch_indices,
                stitch_ratio=mesh.stitch_ratio,
                cloth_vertex_ids=a.cloth_ids,
                body_vertex_ids=a.body_ids,
                barycentric=a.barycentric,
                local_offset=a.offsets,
            )
            np.testing.assert_allclose(
                load_garment(path / "garment.npz")[0].rest, x, atol=1e-7
            )
            np.savez(
                path / "body.npz",
                vertices=body.positions[:2],
                body_triangles=body.faces,
                timestamps=[3, 3 + 4 / 300],
            )
            main(
                [
                    "--scene-dir",
                    root,
                    "--steps",
                    "8",
                    "--stride",
                    "2",
                    "--iterations",
                    "5",
                    "--dat",
                    "--output",
                    root,
                ]
            )
            with np.load(path / "rollout.npz") as result:
                poses = result["body_positions"]
                np.testing.assert_allclose(
                    poses[1], body.positions[:2].mean(0), atol=1e-7
                )
                np.testing.assert_array_equal(poses[-1], body.positions[1])
                np.testing.assert_array_equal(poses[-2], poses[-1])
                final = result["positions"][-1]
                error = final[a.cloth_ids] - a.targets(poses[-1])
                self.assertLess(np.linalg.norm(error, axis=1).max(), 0.001)
                self.assertLess(
                    np.linalg.norm(mesh.stitch_gaps(final), axis=1).max(), 0.001
                )
                np.testing.assert_allclose(
                    result["attachment_targets"][0], x[a.cloth_ids], atol=1e-7
                )

    def test_validation(self):
        _, _, body, anchors = attached_panels()
        with self.assertRaisesRegex(ValueError, "timestamp"):
            Body(body.positions[:2], body.faces, [1, 1])
        with self.assertRaisesRegex(ValueError, "require a body"):
            Solver(cloth(), attachments=anchors)
        with self.assertRaisesRegex(ValueError, "barycentric"):
            Attachments([1], [[0, 1, 2]], [[1, 1, 1]], [[0, 0, 0]])
