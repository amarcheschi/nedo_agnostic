import unittest

import numpy as np
import wgpu

from nedo_agnostic import Mesh, Solver, cloth
from nedo_agnostic.contact import Contacts
from nedo_agnostic.gpu import device_for
from nedo_agnostic.mesh import two_sheets


class TestContacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = device_for()

    def check_gradient(self, mesh, start=None, radius=0.002):
        solver = Solver(
            mesh, self_collision=True, device=self.device, contact_radius=radius
        )
        x = mesh.rest
        if start is None:
            start = x
        ref = solver.contacts.gradient(x, start, solver.dt)
        gpu = solver.gpu
        gpu.state[:, 7, :3] = start
        gpu.device.queue.write_buffer(gpu.buffers[0], 0, gpu.state)
        commands = solver.commands
        gpu.run(commands[commands.index("refit") : commands.index("apply_contact") + 1])
        actual = gpu.read()[:, 1, :3]
        np.testing.assert_allclose(actual, ref, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(actual.sum(0), 0, atol=1e-5)
        return actual

    def test_multi_group_contact(self):
        # 324 faces and 522 edges span multiple roots and a mixed face/edge block.
        base = cloth(10)
        count = len(base.rest)
        shifted = base.rest + np.array([0.008, 0.0018, 0.013], "f")
        m = Mesh(
            np.vstack((base.rest, shifted)),
            np.vstack((base.elements, base.elements + count)),
        )
        force = self.check_gradient(m)
        self.assertGreater(force[count:, 1].max() - force[count:, 1].min(), 0.001)

    def test_upper_bounds_contact_and_swept_refit(self):
        # More than 4096 primitives; the face/edge split is inside a 2048 block.
        base = cloth(30)
        patch = cloth(2)
        m = Mesh(
            np.vstack((base.rest, patch.rest + np.array([1.09, 0.001, 1.09], "f"))),
            np.vstack((base.elements, patch.elements + len(base.rest))),
        )
        force = self.check_gradient(m)
        self.assertTrue((force[-4:, 1] < 0).all())

        # Shift the whole scene away from the origin, then cross the base in
        # one proposal. Static or uninitialized upper bounds would miss it.
        solver = Solver(m, device=self.device, dat=True, iterations=1)
        gpu = solver.gpu
        gpu.state[:, 0, 1] = 1.0
        gpu.state[-4:, 0, 1] = 1.004
        gpu.state[-4:, 8, 1] = -0.008
        gpu.device.queue.write_buffer(gpu.buffers[0], 0, gpu.state)
        commands = solver.commands
        first = commands.index("dat_refit")
        last = commands.index("dat_accept_prediction")
        self.assertIn("refit_upper", commands[first:last])
        gpu.run(commands[first : last + 1])
        height = gpu.read()[-4:, 0, 1]
        self.assertTrue(((height > 1.0) & (height < 1.004)).all())

    def test_vertex_triangle_and_friction(self):
        m = Mesh(
            [
                [0, 0, 0],
                [1, 0, 0],
                [0, 1, 0],
                [0.25, 0.25, 0.001],
                [0.3, 0.25, 0.01],
                [0.25, 0.3, 0.01],
            ],
            [[0, 1, 2], [3, 4, 5]],
        )
        start = m.rest.copy()
        start[3, 0] -= 0.001
        g = self.check_gradient(m, start)
        np.testing.assert_allclose(g[3], [0.3, 0, -0.5], atol=1e-5)
        np.testing.assert_allclose(g[:3, 2], [0.25, 0.125, 0.125], atol=1e-5)

    def test_edge_edge(self):
        # Only the interior of each long edge is within the contact shell.
        m = Mesh(
            [
                [-1, 0, 0],
                [1, 0, 0],
                [0, 0, -1],
                [0, -1, 0.001],
                [0, 1, 0.001],
                [0, 0, 1],
            ],
            [[0, 1, 2], [3, 4, 5]],
        )
        g = self.check_gradient(m)
        np.testing.assert_allclose(g[:, 2], [0.25, 0.25, 0, -0.25, -0.25, 0], atol=1e-5)

    def test_topology_exclusions(self):
        m = cloth(2)
        # Even the opposite corner of this quad is one edge from the other face.
        np.testing.assert_array_equal(self.check_gradient(m, radius=0.1), 0)
        with self.assertRaises(ValueError):
            Contacts(m, 0)

    def test_d3d12_contact_pipeline(self):
        adapters = [
            a
            for a in wgpu.gpu.enumerate_adapters_sync()
            if a.info["backend_type"] == "D3D12"
        ]
        if not adapters:
            self.skipTest("No D3D12 adapter")
        solver = Solver(
            two_sheets(),
            device=device_for(adapters[0]),
            self_collision=True,
            iterations=5,
        )
        solver.step(6)
        self.assertTrue(np.isfinite(solver.positions()).all())

    def test_two_sheets(self):
        m = two_sheets()
        cpu = Solver(m, backend="cpu", iterations=5, self_collision=True)
        gpu = Solver(m, device=self.device, iterations=5, self_collision=True)
        cpu.step(3)
        gpu.step(3)
        result = gpu.positions()
        np.testing.assert_allclose(result, cpu.positions(), atol=1e-5)
        np.testing.assert_array_equal(result[m.pinned], m.rest[m.pinned])
        self.assertGreater(result[~m.pinned, 1].min(), 0.0018)
