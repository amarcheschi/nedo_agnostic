import unittest

import numpy as np
import wgpu

from nedo_agnostic.gpu import Compute, device_for
from nedo_agnostic.network import Reference, adjacency, load_weights


class TestNetwork(unittest.TestCase):
    def test_history(self):
        n = 103
        pinned = np.arange(n) % 7 == 0
        graph = adjacency(n, [[i, i + 1, i + 2] for i in range(n - 2)])
        weights = load_weights()
        cpu = Reference(weights, graph, pinned)
        x = np.zeros((n, 3), "f")
        gpu = Compute(device_for(), weights, graph, pinned, x)
        self.assertNotIn("control_partials", gpu.network)
        rng = np.random.default_rng(137)
        for magnitude in [1, 0.3, 0.1, 0]:
            g = magnitude * rng.normal(size=x.shape).astype("f")
            x = cpu.apply(x, g)
            gpu.state[:, 1, :3] = g
            gpu.device.queue.write_buffer(gpu.buffers[0], 0, gpu.state)
            gpu.run(gpu.network)
            gpu.state[:] = gpu.read()
            np.testing.assert_allclose(gpu.state[:, 0, :3], x, atol=3e-8, rtol=1e-4)
            np.testing.assert_array_equal(gpu.state[pinned, 0, :3], 0)

    def test_control_partials(self):
        device = device_for()
        weights = load_weights()
        rng = np.random.default_rng(43)
        for sizes in [(512,), (257, 139), (3, 513)]:
            with self.subTest(sizes=sizes):
                n = sum(sizes)
                pinned = np.arange(n) % 13 == 0
                x = np.zeros((n, 3), "f")
                graph = adjacency(n, [])
                gpu = Compute(device, weights, graph, pinned, x, cloth_count=sizes[0])
                self.assertEqual(
                    gpu.network[-3:], ["control_partials", "control", "update"]
                )
                refs = [
                    Reference(weights, adjacency(len(p), []), p)
                    for p in np.split(pinned, sizes[:-1])
                ]
                for _ in range(2):
                    g = rng.standard_normal(x.shape).astype("f")
                    g[sizes[0] :] *= 1000
                    x = np.vstack(
                        [
                            ref.apply(pos, grad)
                            for ref, pos, grad in zip(
                                refs,
                                np.split(x, sizes[:-1]),
                                np.split(g, sizes[:-1]),
                                strict=True,
                            )
                        ]
                    )
                    gpu.state[:, 1, :3] = g
                    device.queue.write_buffer(gpu.buffers[0], 0, gpu.state)
                    gpu.run(gpu.network)
                    gpu.state[:] = gpu.read()
                    scales = np.frombuffer(
                        device.queue.read_buffer(gpu.buffers[1]), "f"
                    ).reshape(-1, 4)[:, :3]
                    np.testing.assert_allclose(
                        scales, [r.log_scale for r in refs], atol=1e-5, rtol=0
                    )
                    np.testing.assert_allclose(
                        gpu.state[:, 0, :3], x, atol=1e-7, rtol=1e-4
                    )

    def test_profile_preserves_partial_tile_updates(self):
        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
        if "timestamp-query" not in adapter.features:
            self.skipTest("Adapter lacks timestamp-query")
        device = device_for(adapter, profile=True)
        n = 10
        graph = adjacency(n, [[0, 1, 2], [2, 3, 4], [3, 4, 5], [5, 6, 7], [7, 8, 9]])
        pinned = np.arange(n) == 1
        weights = load_weights()
        ref = Reference(weights, graph, pinned)
        x = np.zeros((n, 3), "f")
        gpu = Compute(device, weights, graph, pinned, x)
        self.assertEqual(gpu.kernels["encode"][2], 3)
        self.assertEqual(gpu.kernels["propagate"][2], 2)
        g = np.arange(n * 3, dtype="f").reshape(n, 3)
        gpu.state[:, 1, :3] = g
        device.queue.write_buffer(gpu.buffers[0], 0, gpu.state)
        gpu.enable_profiling()
        gpu.run(gpu.network * 2)
        gpu.run(gpu.network)
        for _ in range(3):
            x = ref.apply(x, g)
        np.testing.assert_allclose(gpu.read()[:, 0, :3], x, atol=3e-8, rtol=1e-4)
        self.assertEqual(set(gpu.profile_ticks), set(gpu.network))
        self.assertTrue(all(v >= 0 for v in gpu.profile_ticks.values()))

    def test_upstream_golden(self):
        # LearnedOptimizer.forward from zhojyu/nedo@7fdfb8c, 2026-12-05.pt,
        # PyTorch CPU; apply static pins to updates and history each iteration.
        graph = adjacency(5, [[0, 1, 2], [1, 2, 3], [2, 3, 4]])
        ref = Reference(load_weights(), graph, np.arange(5) == 0)
        x = np.zeros((5, 3), "f")
        for step in range(4):
            g = np.sin(np.arange(15).reshape(5, 3) + step).astype("f")
            x = ref.apply(x, g)
        np.testing.assert_allclose(
            x,
            [
                [0, 0, 0],
                [0.00179878948, 0.00074990059, -0.00087008229],
                [-0.00130412751, -0.00082413235, 0.00025146315],
                [0.00194148964, 0.00099775032, -0.00048155693],
                [-0.00164631009, -0.00108937116, 0.00008868583],
            ],
            atol=4e-8,
        )
