"""Animated surface coupling from zhojyu/nedo@7fdfb8c deformable_body.py (Apache-2.0)."""

import math
from copy import copy
from dataclasses import dataclass

import numpy as np

from .gpu import shader
from .network import adjacency


@dataclass(frozen=True)
class DeformableBody:
    target_stiffness: float = 100.0
    membrane_stiffness: float = 800.0
    regularization: str = "membrane"
    self_contact: bool = False
    query_radius_scale: float = 1.2
    init_substeps: int = 8

    def __post_init__(self):
        if self.regularization not in ("membrane", "laplacian", "none"):
            raise ValueError("Unknown body regularization")
        for v in (
            self.target_stiffness,
            self.membrane_stiffness,
            self.query_radius_scale,
        ):
            if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
                raise ValueError("Invalid body stiffness or query scale")
        if (
            not self.query_radius_scale
            or type(self.self_contact) is not bool
            or type(self.init_substeps) is not int
            or not 1 <= self.init_substeps <= 64
        ):
            raise ValueError("Invalid body settings")

    def combine(self, cloth, body):
        if body is None or cloth.solid:
            raise ValueError("Coupling requires cloth and a triangle body")
        x = body.positions[0]
        if len(np.unique(body.faces)) != len(x):
            raise ValueError(
                "Coupling requires all body vertices on the active surface"
            )
        # Retain cloth hinges/seams but give the body no inertia or bending.
        joint = copy(cloth)
        joint.rest = np.vstack((cloth.rest, x))
        joint.elements = np.vstack(
            (cloth.elements, body.faces.astype("i4") + len(cloth.rest))
        )
        joint.graph = adjacency(len(joint.rest), joint.elements)
        joint.pinned = np.r_[cloth.pinned, np.zeros(len(x), bool)]
        joint.mass = np.r_[cloth.mass, np.zeros(len(x), "f")]
        nf = len(body.faces)
        joint.inv = np.concatenate((cloth.inv, np.zeros((nf, 2, 2), "f")))
        k = self.membrane_stiffness if self.regularization == "membrane" else 0.0
        joint.size = np.r_[cloth.size, np.zeros(nf, "f")]
        joint.mu = np.r_[cloth.mu, np.full(nf, k, "f")]
        joint.bulk = np.r_[cloth.bulk, np.full(nf, 3 * k, "f")]
        return joint

    def install(
        self, gpu, source, cloth, body, attachments, prepare, contacts, project
    ):
        n = body.positions.shape[1]
        binding = len(gpu.buffers)
        pose = gpu.upload(np.zeros((n, 2, 4), "f"))
        gpu.buffers.append(pose)
        laplace = self.membrane_stiffness if self.regularization == "laplacian" else 0.0
        code = (
            source
            + f"""
const TARGET_K: f32 = {float(self.target_stiffness)};
const LAP_K: f32 = {float(laplace)};
const FIRST_FACE = {len(cloth.elements)}u;
const BODY_FACES = {len(body.faces)}u;
"""
            + shader("coupled").replace("BIND_POSE", str(binding))
        )
        groups = (n + 63) // 64
        gpu.add(
            code,
            {
                "body_rest": ((len(body.faces) + 63) // 64, [6, binding]),
                "joint_predict": (gpu.groups, [0, binding]),
                "joint_remaining": (gpu.groups, [0]),
                "body_spring": (groups, [0, 3, binding]),
            },
        )
        prepare += ["body_rest", "joint_predict"] + [
            "joint_remaining",
            *project,
            "dat_accept_prediction",
        ] * self.init_substeps
        contacts.append("body_spring")
        if attachments is not None:
            attachments.install(gpu, body, code, 0, cloth_count=len(cloth.rest))
            contacts.extend(["attachment_targets", "attachment_gradient"])
        return pose, None
