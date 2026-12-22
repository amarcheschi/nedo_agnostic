import io
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from nedo_agnostic import Body, Solver, cloth
from nedo_agnostic.__main__ import main
from nedo_agnostic.examples import ARCHIVE, prepare_example
from nedo_agnostic.viewer import _payload


class TestExamples(unittest.TestCase):
    def test_incomplete_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "--download"):
                prepare_example("jump", root)
            inner = io.BytesIO()
            with ZipFile(inner, "w") as z:
                z.writestr("nedo-examples/jump/body.npz", b"not the published data")
            with ZipFile(root / ARCHIVE, "w") as z:
                z.writestr(ARCHIVE, inner.getvalue())
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                prepare_example("jump", root)
            self.assertFalse((root / "jump").exists())

    def test_local_example(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "jump"
            root.mkdir()
            m = cloth(4)
            np.savez(
                root / "garment.npz",
                rest=m.rest,
                triangles=m.elements,
                cloth_positions=m.rest,
            )
            np.savez(
                root / "body.npz",
                vertices=np.array([m.rest - [0, y, 0] for y in (1, 0.9, 0.8)]),
                body_triangles=m.elements,
                timestamps=[0, 0.01, 0.02],
            )
            main(
                [
                    "--example",
                    "jump",
                    "--examples-dir",
                    tmp,
                    "--output",
                    tmp,
                    "--stride",
                    "3",
                ]
            )
            with np.load(Path(tmp) / "rollout.npz") as data:
                info = json.loads(data["metadata_json"].item())
                view = _payload(data)
                for points in (data["positions"], data["body_positions"]):
                    self.assertLessEqual(
                        np.linalg.norm(points - view["center"], axis=-1).max(),
                        view["size"] / 2 + 1e-6,
                    )
                self.assertEqual(info["example"], "jump")
                self.assertEqual(info["iterations"], 5)
                self.assertTrue(info["dat"])
                self.assertEqual(info["contact_settings"]["body_radius"], 0.008)
                np.testing.assert_array_equal(data["saved_steps"], [0, 3, 6])

    def test_refit_tracks_source_intervals(self):
        m = cloth(7)
        keyframes = np.array([m.rest + [x, 0, 0] for x in (0, 2, 5)], "f")
        body = Body(keyframes, m.elements, [0, 0.02, 0.04])
        s = Solver(m, body=body, dt=0.01)
        _, clip = s.pose_buffer
        for step in (0, 1, 2, 3, 4):
            body.upload_step(s.gpu, s.pose_buffer, step, 0.01)
            lo, hi = clip.packed[0, :3], clip.packed[0, 4:7]
            current = body.pose(step, 0.01)
            self.assertTrue(((lo <= current) & (current <= hi)).all())
            self.assertLess(hi[0] - lo[0], 4)
            self.assertEqual(clip.interval, min(step // 2, 1))
