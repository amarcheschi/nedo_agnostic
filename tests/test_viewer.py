import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nedo_agnostic.__main__ import main
from nedo_agnostic.viewer import export_viewer


class TestViewer(unittest.TestCase):
    def test_legacy_rollout(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            np.savez(
                root / "rollout.npz",
                positions=np.zeros((2, 3, 3)),
                faces=[[0, 1, 2]],
                times=[0, 0.1],
            )
            main(["--view", d])
            html = (root / "rollout.html").read_text(encoding="utf8")
            payload = json.loads(html.split("const data = ", 1)[1].split(";", 1)[0])
            self.assertEqual(payload["times"], [0, 0.1])
            self.assertEqual(payload["body"], "")
            self.assertNotIn("<script src=", html)

    def test_invalid_indices(self):
        with tempfile.TemporaryDirectory() as d:
            np.savez(
                Path(d) / "rollout.npz",
                positions=np.zeros((1, 3, 3)),
                faces=[[0, 1, 3]],
                times=[0],
            )
            with self.assertRaisesRegex(ValueError, "indices"):
                export_viewer(d)
