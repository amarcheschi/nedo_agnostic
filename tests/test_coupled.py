import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nedo_agnostic import Body, Mesh, Solver, cloth
from nedo_agnostic.__main__ import main
from nedo_agnostic.coupled import DeformableBody
from nedo_agnostic.network import Reference, load_weights
from nedo_agnostic.physics import elastic
from nedo_agnostic.plan import ContactSettings
from nedo_agnostic.scene import attached_panels


class TestCoupled(unittest.TestCase):
    def test_contact_reaction(self):
        m = cloth(3)
        tri = np.array(
            [[-0.1, -0.003, -0.1], [-0.1, -0.003, 0.4], [0.4, -0.003, -0.1]], "f"
        )
        b = Body(tri, [[0, 1, 2]])
        settings = ContactSettings(body_radius=0.004, body_stiffness=400)
        solver = Solver(
            m,
            body=b,
            coupling=DeformableBody(),
            gravity=0,
            dat=True,
            iterations=4,
            settings=settings,
        )
        gpu = solver.gpu
        gpu.run(["refit", "contacts", "apply_contact"])
        g = gpu.read()[:, 1, :3]
        # Only vertex/triangle contacts: beyond cloth radius but inside body radius.
        np.testing.assert_allclose(g[:9, 1], -0.1, atol=2e-6)
        np.testing.assert_allclose(g.sum(0), 0, atol=2e-6)
        gpu.device.queue.write_buffer(gpu.buffers[0], 0, gpu.state)
        solver.step(3)
        x = solver.positions(include_body=True)
        self.assertGreater(x[4, 1], 0)
        self.assertLess(x[9:, 1].mean(), tri[:, 1].mean())
        np.testing.assert_array_equal(x[:9][m.pinned], m.rest[m.pinned])

    def test_separate_optimizer_histories(self):
        a, b = cloth(3), cloth(4)
        body = Body(b.rest + [0, -0.1, 0], b.elements)
        gpu = Solver(a, body=body, coupling=DeformableBody(), dat=True).gpu
        weights = load_weights()
        refs = [
            Reference(weights, a.graph, a.pinned),
            Reference(weights, b.graph, np.zeros(16, bool)),
        ]
        x = np.zeros((25, 3), "f")
        gpu.state[:, 0, :3] = x
        rng = np.random.default_rng(21)
        for _ in range(3):
            g = rng.standard_normal(x.shape).astype("f")
            g[9:] *= 1000
            x = np.vstack([refs[0].apply(x[:9], g[:9]), refs[1].apply(x[9:], g[9:])])
            gpu.state[:, 1, :3] = g
            gpu.device.queue.write_buffer(gpu.buffers[0], 0, gpu.state)
            gpu.run(gpu.network)
            gpu.state[:] = gpu.read()
            np.testing.assert_allclose(gpu.state[:, 0, :3], x, atol=1e-7, rtol=1e-4)

    def test_animated_rest_shape(self):
        m = cloth(3)
        x = m.rest.copy()
        x[:, 1] = -0.1
        y = x.copy()
        y[4] += [0.001, 0.004, -0.002]
        b = Body([x, y], m.elements)
        cfg = DeformableBody()
        s = Solver(m, body=b, coupling=cfg, dat=True)
        b.upload_step(s.gpu, s.pose_buffer, 0, s.dt)
        s.gpu.run(["body_rest", "elasticity", "gradient", "body_spring"])
        ref = Mesh(y, m.elements, stretch=800, area=1600, bending=0)
        g = elastic(ref, x) + 100 * (x - y)
        np.testing.assert_allclose(s.gpu.read()[9:, 1, :3], g, atol=5e-5, rtol=1e-4)

    def test_rollout_uses_solved_body(self):
        m, _, b, anchors = attached_panels()
        with tempfile.TemporaryDirectory() as tmp:
            main(
                [
                    "--scene",
                    "attached",
                    "--coupled",
                    "--steps",
                    "4",
                    "--iterations",
                    "4",
                    "--output",
                    tmp,
                    "--html",
                ]
            )
            with np.load(Path(tmp) / "rollout.npz") as d:
                info = json.loads(d["metadata_json"].item())
                self.assertTrue(info["dat"])
                self.assertEqual(d["positions"].shape, (5, len(m.rest), 3))
                solved = d["body_positions"]
                expected = np.stack([b.pose(i, 1 / 300) for i in range(5)])
                np.testing.assert_allclose(d["body_targets"], expected)
                self.assertGreater(abs(solved - expected).max(), 1e-7)
                np.testing.assert_allclose(
                    d["attachment_targets"], [anchors.targets(p) for p in solved]
                )
