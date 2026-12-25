"""Adaptive time stepping adapted from zhojyu/nedo@7fdfb8c (Apache-2.0)."""

import math
from dataclasses import replace

import numpy as np

from .contact import Contacts
from .gpu import Compute, device_for, shader
from .network import DEFAULT, Reference, load_weights
from .physics import elastic, floor_gradient
from .plan import DEFAULT_SETTINGS


class Solver:
    def __init__(
        self,
        mesh,
        *,
        backend="webgpu",
        device=None,
        weights=DEFAULT,
        dt=1 / 300,
        damping=0.0,
        gravity=9.81,
        iterations=15,
        floor=None,
        self_collision=False,
        dat=False,
        velocities=None,
        contact_radius=0.002,
        settings=DEFAULT_SETTINGS,
        positions=None,
        body=None,
        attachments=None,
        pin_motion=None,
        coupling=None,
    ):
        if (
            not np.isfinite([dt, damping, gravity, floor or 0]).all()
            or dt <= 0
            or min(damping, gravity) < 0
        ):
            raise ValueError("Invalid timestep, damping, gravity or floor")
        if not isinstance(iterations, int) or iterations < 1:
            raise ValueError("iterations must be positive")
        if attachments is not None and body is None:
            raise ValueError("Attachments require a body")
        if body is not None and backend != "webgpu":
            raise ValueError("Moving mesh contact requires WebGPU")
        if dat and backend != "webgpu":
            raise ValueError("DAT requires WebGPU")
        if pin_motion is not None and (
            not callable(pin_motion) or not mesh.pinned.any()
        ):
            raise ValueError(
                "Moving pins require a target function and pinned vertices"
            )
        self.pin_motion = pin_motion
        self.body = body
        self.step_index = 0
        self.mesh = mesh
        self.dt = float(dt)
        self.damped_dt = dt * math.exp(-damping * dt)
        self.iterations = iterations
        self.gravity = float(gravity)
        self.floor = floor
        self.coupling = coupling
        nc = len(mesh.rest)
        if coupling:
            if not dat or body is None:
                raise ValueError("Coupled bodies require DAT and a body")
            settings = replace(
                settings,
                query_radius=settings.query_radius * coupling.query_radius_scale,
            )
            mesh = coupling.combine(mesh, body)
        self.contacts = (
            Contacts(mesh, contact_radius, settings) if self_collision or dat else None
        )
        weights = load_weights(weights)
        x = np.array(self.mesh.rest if positions is None else positions, "f")
        if x.shape != self.mesh.rest.shape or not np.isfinite(x).all():
            raise ValueError("Invalid initial positions")
        v = np.zeros_like(x) if velocities is None else np.array(velocities, "f")
        if v.shape != x.shape or not np.isfinite(v).all():
            raise ValueError("Invalid initial velocities")
        if coupling:
            x = np.vstack((x, body.positions[0]))
            v = np.vstack((v, np.zeros_like(body.positions[0])))
        v[mesh.pinned] = 0
        self.gpu = None
        if backend == "cpu":
            self.net = Reference(weights, mesh.graph, mesh.pinned)
            self.x = x
            self.v = self.prev_v = v
        elif backend == "webgpu":
            gpu = self.gpu = Compute(
                device or device_for(),
                weights,
                mesh.graph,
                mesh.pinned,
                x,
                mesh.mass,
                nc,
            )
            if velocities is not None:
                gpu.state[:, 4:6, :3] = v[:, None, :]
                gpu.device.queue.write_buffer(gpu.buffers[0], 0, gpu.state)
            elements, incidence = mesh.pack()
            gpu.buffers.extend(
                [
                    gpu.upload(elements),
                    gpu.upload(incidence),
                    gpu.scratch(len(elements) * 64),
                ]
            )
            constants = f"""
const DT: f32 = {self.dt};
const DAMPED_DT: f32 = {self.damped_dt};
const GRAVITY: f32 = {self.gravity};
const FLOOR_ON = {str(floor is not None).lower()};
const FLOOR_Y: f32 = {float(floor or 0)};
"""
            physics = gpu.source + constants + shader("physics")
            gpu.add(
                physics,
                {
                    "predict": (gpu.groups, [0]),
                    "elasticity": ((len(elements) + 63) // 64, [0, 6, 8]),
                    "gradient": (gpu.groups, [0, 7, 8]),
                    "finish": (gpu.groups, [0]),
                },
            )
            contacts = (
                self.contacts.install(
                    gpu,
                    self.dt,
                    dat,
                    coupled=bool(coupling),
                    body_self=bool(coupling and coupling.self_contact),
                )
                if self.contacts
                else []
            )
            prepare = ["predict"]
            network = gpu.network
            if dat:
                project = ["dat_refit"]
                if "refit_upper" in contacts:
                    project.append("refit_upper")
                project.append("dat_pairs")
                if not coupling:
                    prepare += ["dat_predict", *project, "dat_accept_prediction"]
                network = [*network[:-1], "dat_propose", *project, "dat_accept_update"]
            if coupling:
                self.pose_buffer = coupling.install(
                    gpu,
                    physics,
                    self.mesh,
                    body,
                    attachments,
                    prepare,
                    contacts,
                    project,
                )
            elif body is not None:
                self.pose_buffer = body.install(
                    gpu, self.dt, attachments, settings, mesh=self.mesh, dat=dat
                )
                prepare.append("body_query")
                prepare.append("body_project")
                contacts.append("body_gradient")
                # Under DAT each iteration can move the cloth up to MAX_STEP, so
                # re-query from the moved position and project every iteration to
                # follow curved surfaces instead of a stale start plane. Hard
                # sample projection also keeps coarse triangles off body edges
                # when DAT is disabled.
                if dat or body._surface_samples:
                    network = [*network, "body_query", "body_project"]
                if body._surface_samples:
                    contacts += ["body_samples", "body_sample_apply"]
                    network = [*network, "body_sample_corr", "body_sample_project"]
                if attachments is not None:
                    prepare.append("attachment_targets")
                    contacts.append("attachment_gradient")
            if pin_motion is not None:
                self.pin_data = np.zeros((np.count_nonzero(mesh.pinned), 4), "f")
                self.pin_data[:, 3].view("u4")[:] = np.flatnonzero(mesh.pinned)
                binding = len(gpu.buffers)
                self.pin_buffer = gpu.upload(self.pin_data)
                gpu.buffers.append(self.pin_buffer)
                gpu.add(
                    gpu.source + shader("pins").replace("BIND_PINS", str(binding)),
                    {"prescribe": ((len(self.pin_data) + 63) // 64, [0, binding])},
                )
                prepare.insert(0, "prescribe")
            iterate = ["elasticity", "gradient"] + contacts + network
            # Sample projection is a Jacobi pass over overlapping triangles, so
            # settle it after the last free move without further dynamics.
            # Non-DAT steps can translate cloth much farther than one DAT step,
            # so they need more Jacobi passes to clear corner/edge chords.
            cleanup = []
            if self.body is not None and getattr(self.body, "_surface_samples", 0):
                if dat:
                    cleanup = [
                        "body_sample_corr",
                        "body_sample_project",
                        "body_query",
                        "body_project",
                    ] * 4
                else:
                    cleanup = (
                        ["body_sample_corr", "body_sample_project"] * 20
                        + ["body_query", "body_project"]
                    )
            self.commands = prepare + iterate * iterations + cleanup + ["finish"]
        else:
            raise ValueError("Expected webgpu or cpu")

    def _cpu_step(self):
        inertial = self.x + self.damped_dt * self.v
        x = inertial.copy()
        x[:, 1] -= np.clip(
            (self.prev_v[:, 1] - self.v[:, 1]) * self.dt, 0, self.gravity * self.dt**2
        )
        mass = self.mesh.mass[:, None]
        for _ in range(self.iterations):
            g = mass * (x - inertial) / (self.dt**2)
            g[:, 1] += self.gravity * self.mesh.mass
            if self.floor is not None:
                g += floor_gradient(x, self.x, self.floor, self.dt)
            if self.contacts:
                g += self.contacts.gradient(x, self.x, self.dt)
            x = self.net.apply(x, g + elastic(self.mesh, x))
        self.prev_v, self.v = self.v, (x - self.x) / self.dt
        self.x = x

    def step(self, count=1):
        """Advance without downloading state. Call positions() when a frame is needed."""
        if not isinstance(count, int) or count < 1:
            raise ValueError("count must be positive")
        for _ in range(count):
            if self.pin_motion is not None:
                targets = np.asarray(self.pin_motion(self.step_index + 1), "f")
                if (
                    targets.shape != (np.count_nonzero(self.mesh.pinned), 3)
                    or not np.isfinite(targets).all()
                ):
                    raise ValueError("Expected one finite 3D target per pinned vertex")
                if self.gpu:
                    self.pin_data[:, :3] = targets
                    self.gpu.device.queue.write_buffer(
                        self.pin_buffer, 0, self.pin_data
                    )
                else:
                    self.x[self.mesh.pinned] = targets
            if self.gpu:
                if self.body is not None:
                    self.body.upload_step(
                        self.gpu, self.pose_buffer, self.step_index, self.dt
                    )
                self.gpu.run(self.commands)
            else:
                self._cpu_step()
            self.step_index += 1

    def positions(self, *, include_body=False):
        x = self.gpu.read()[:, 0, :3] if self.gpu else self.x
        if not np.isfinite(x).all():
            raise FloatingPointError(
                "Non-finite simulation; check material parameters and timestep"
            )
        return (x if include_body else x[: len(self.mesh.rest)]).copy()
