"""Resident, FP32 WebGPU solver. No vendor extensions or subgroup assumptions."""

from pathlib import Path

import numpy as np
import wgpu

from .network import LAYERS


def shader(name):
    return Path(__file__).with_name(name + ".wgsl").read_text(encoding="utf8")


def pack_weights(weights):
    offset, constants, arrays = 0, "", []
    for name in LAYERS:
        constants += f"const {name.replace('.', '_')} = {offset}u;\n"
        matrix, bias = weights[name + ".weight"], weights[name + ".bias"]
        arrays.extend([matrix.T.ravel(), bias])
        offset += matrix.size + bias.size
    return constants, np.concatenate(arrays)


def device_for(adapter=None):
    if adapter is None:
        adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    return adapter.request_device_sync()


class Compute:
    def __init__(self, device, weights, graph, pinned, x, mass=None, cloth_count=None):
        self.device = device
        n = len(x)
        if not 1 <= n <= device.limits["max-compute-workgroups-per-dimension"]:
            raise ValueError("Mesh exceeds adapter dispatch limits")
        self.state = np.zeros(
            (n, 9, 4), "f"
        )  # WGSL Vertex: vec3f fields have 16-byte alignment
        self.state[:, 0, :3] = x
        self.state[:, 0, 3] = pinned
        if mass is not None:
            self.state[:, 1, 3] = mass
        rows, neighbors = graph
        constants, packed = pack_weights(weights)
        nc = n if cloth_count is None else cloth_count
        parts = 1 if n == nc else 2
        self.source = (
            f"const N = {n}u; const NC = {nc}u;\n" + constants + shader("network")
        )
        self.buffers = [
            self.upload(self.state),
            self.upload(np.tile(np.array([np.log(1e-4)] * 3 + [0], "f"), parts)),
            self.upload(packed),
            self.upload(np.r_[rows + n + 1, neighbors].astype("u4")),
            self.scratch(n * 96 * 8),
            self.scratch(n * 96 * 4),
        ]
        self.groups = (n + 63) // 64
        self.kernels = {}
        self.add(
            self.source,
            {
                "rms": (parts, [0, 1]),
                "encode": (n, [0, 1, 2, 4]),
                "propagate": (n, [0, 2, 3, 4, 5]),
                "control": (parts, [1, 2, 5]),
                "update": (self.groups, [0, 1]),
            },
        )
        self.network = list(self.kernels)

    def upload(self, data):
        usage = wgpu.BufferUsage
        return self.device.create_buffer_with_data(
            data=np.ascontiguousarray(data),
            usage=usage.STORAGE | usage.COPY_SRC | usage.COPY_DST,
        )

    def scratch(self, size):
        return self.device.create_buffer(size=size, usage=wgpu.BufferUsage.STORAGE)

    def add(self, code, entries):
        module = self.device.create_shader_module(code=code)
        for name, (count, bindings) in entries.items():
            pipeline = self.device.create_compute_pipeline(
                layout="auto", compute={"module": module, "entry_point": name}
            )
            group = self.device.create_bind_group(
                layout=pipeline.get_bind_group_layout(0),
                entries=[
                    {"binding": i, "resource": {"buffer": self.buffers[i]}}
                    for i in bindings
                ],
            )
            self.kernels[name] = pipeline, group, count

    def run(self, commands):
        encoder = self.device.create_command_encoder()
        work = encoder.begin_compute_pass()
        for name in commands:
            pipeline, group, count = self.kernels[name]
            work.set_pipeline(pipeline)
            work.set_bind_group(0, group)
            work.dispatch_workgroups(count)
        work.end()
        self.device.queue.submit([encoder.finish()])

    def read(self):
        buf = self.device.queue.read_buffer(self.buffers[0])
        return np.frombuffer(buf, "f").reshape(self.state.shape)
