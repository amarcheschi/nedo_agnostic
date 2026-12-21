import tempfile
import unittest
from pathlib import Path

import numpy as np

from nedo_agnostic import Mesh, Solver
from nedo_agnostic.__main__ import main
from nedo_agnostic.contact import Contacts
from nedo_agnostic.mesh import panels
from nedo_agnostic.physics import elastic


class TestStitch(unittest.TestCase):
    def test_gradient_balance(self):
        mesh = panels()
        solver = Solver(mesh, gravity=0)
        gpu = solver.gpu
        gpu.run(["predict", "elasticity", "gradient"])
        g = gpu.read()[:, 1, :3]
        np.testing.assert_allclose(g, elastic(mesh, mesh.rest), atol=2e-6)
        np.testing.assert_allclose(g.sum(0), 0, atol=2e-6)
        np.testing.assert_allclose(g[20:25, 0], -0.6, atol=2e-6)
        np.testing.assert_allclose(g[25:28, 0], [0.9, 1.2, 0.9], atol=2e-6)

    def test_seam_exclusions(self):
        m = panels()
        c = Contacts(m, 0.002)
        # Vertex 21 sits midway along 25-26. Its neighbor 16 should not
        # repel the facing triangle, but distant vertices should still collide.
        face = np.flatnonzero((c.faces == 25).any(1) & (c.faces == 26).any(1))[0]
        self.assertTrue(c.vt[16, face])
        self.assertFalse(c.vt[0, face])

        def edge(a, b):
            return np.flatnonzero((c.edges == [a, b]).all(1))[0]

        self.assertTrue(c.ee[edge(15, 16), edge(25, 26)])
        self.assertFalse(c.ee[edge(0, 1), edge(25, 26)])

    def test_import_and_dat(self):
        m = panels()
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "garment.npz"
            np.savez(
                source,
                rest=m.rest,
                triangles=m.elements,
                cloth_positions=m.rest,
                pinned=m.pinned,
                component_id=m.component_id,
                stitch_indices=m.stitch_indices,
                stitch_ratio=m.stitch_ratio,
            )
            main(
                [
                    "--mesh",
                    str(source),
                    "--dat",
                    "--steps",
                    "6",
                    "--iterations",
                    "5",
                    "--output",
                    directory,
                ]
            )
            with np.load(Path(directory) / "rollout.npz") as out:
                for key in ("component_id", "stitch_indices", "stitch_ratio"):
                    np.testing.assert_array_equal(out[key], getattr(m, key))
                final = out["positions"][-1]
                np.testing.assert_array_equal(final[m.pinned], m.rest[m.pinned])
                self.assertLess(
                    np.linalg.norm(m.stitch_gaps(final), axis=1).max(), 0.001
                )

    def test_bad_stitches(self):
        m = panels()
        for ids, ratios in [
            ([[34, 0, 2]], [0.5]),
            ([[0, 1, 2]], None),
            ([[0, 1, 2]], [np.nan]),
            ([[0, 1, 2]], [1.01]),
        ]:
            with self.assertRaises(ValueError):
                Mesh(m.rest, m.elements, stitch_indices=ids, stitch_ratio=ratios)
