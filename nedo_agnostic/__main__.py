import argparse
import json
from pathlib import Path

import numpy as np
import wgpu

from . import Mesh, Solver, beam, cloth
from .body import Body, moving_platform
from .gpu import device_for
from .mesh import panels, two_sheets
from .network import DEFAULT


def surface(mesh):
    if not mesh.solid:
        return mesh.elements
    faces = mesh.elements[:, [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]].reshape(
        -1, 3
    )
    _, first, counts = np.unique(
        np.sort(faces, 1), axis=0, return_index=True, return_counts=True
    )
    return faces[first[counts == 1]]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Portable NeDO inference (static pins, optional ground and discrete cloth contact)"
    )
    parser.add_argument("--list-adapters", action="store_true")
    parser.add_argument("--adapter", type=int, help="Index from --list-adapters")
    parser.add_argument("--backend", choices=["webgpu", "cpu"], default="webgpu")
    scene = parser.add_mutually_exclusive_group()
    scene.add_argument(
        "--scene",
        choices=[
            "beam-mass-ratio",
            "beam-stiffness-ratio",
            "cloth",
            "two-sheets",
            "impact",
            "platform",
            "panels",
        ],
        default="beam-mass-ratio",
    )
    scene.add_argument(
        "--mesh",
        type=Path,
        help="NPZ containing rest (N,3), elements (M,3 or 4), optional pinned (N,) and positions/velocities (N,3), optional stitch_indices (S,3), stitch_ratio (S,)",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT,
        help="NeDO .npz or upstream .pt (requires torch)",
    )
    parser.add_argument(
        "--body",
        type=Path,
        help="WebGPU collider NPZ: body_faces (outward winding), body_positions (static or one pose per step, last held)",
    )
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Physics steps per saved frame; must divide steps",
    )
    parser.add_argument("--iterations", type=int, default=15)
    parser.add_argument(
        "--dt",
        type=float,
        help="Timestep in seconds (default 1/120 for beams, 1/300 otherwise)",
    )
    parser.add_argument(
        "--floor", type=float, help="Optional horizontal contact plane height (metres)"
    )
    parser.add_argument(
        "--self-collision",
        action="store_true",
        help="Enable discrete triangle cloth contact (automatic for two-sheets and impact)",
    )
    parser.add_argument(
        "--dat",
        action="store_true",
        help="Limit cloth motion with separating planes (WebGPU only; implies --self-collision)",
    )
    parser.add_argument(
        "--contact-radius",
        type=float,
        default=0.002,
        help="Cloth contact distance in metres",
    )
    parser.add_argument(
        "--compare-cpu",
        action="store_true",
        help="Report maximum vertex distance from a matching CPU simulation over saved frames",
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/demo"))
    args = parser.parse_args(argv)
    if args.list_adapters:
        for i, adapter in enumerate(wgpu.gpu.enumerate_adapters_sync()):
            print(i, adapter.summary)
        return
    if args.steps < 1 or args.stride < 1 or args.steps % args.stride:
        parser.error("steps and stride must be positive, and stride must divide steps")
    device = None
    if args.adapter is not None:
        adapters = wgpu.gpu.enumerate_adapters_sync()
        if args.backend != "webgpu" or not 0 <= args.adapter < len(adapters):
            parser.error("Choose a WebGPU index from --list-adapters")
        device = device_for(adapters[args.adapter])
    if args.compare_cpu and args.backend != "webgpu":
        parser.error("--compare-cpu requires the webgpu backend")
    is_beam = not args.mesh and args.scene.startswith("beam-")
    if args.dat and (args.backend != "webgpu" or args.compare_cpu):
        parser.error("--dat requires WebGPU without --compare-cpu")
    layers = args.scene in ("two-sheets", "impact")
    positions = velocities = None
    if args.mesh:
        with np.load(args.mesh, allow_pickle=False) as data:
            mesh = Mesh(
                data["rest"],
                data["elements"] if "elements" in data else data["triangles"],
                data.get("pinned"),
                stitch_indices=data.get("stitch_indices"),
                stitch_ratio=data.get("stitch_ratio"),
                stitch_stiffness=data.get("stitch_stiffness", 100.0),
                component_id=data.get("component_id"),
            )
            positions = (
                data["positions"]
                if "positions" in data
                else data.get("cloth_positions")
            )
            velocities = (
                data["velocities"]
                if "velocities" in data
                else data.get("cloth_velocities")
            )
    elif is_beam:
        mesh = beam(args.scene == "beam-mass-ratio")
    elif args.scene == "impact":
        mesh = two_sheets(gap=0.004)
        velocities = np.zeros_like(mesh.rest)
        velocities[~mesh.pinned, 1] = -2.4
    elif args.scene == "panels":
        mesh = panels()
    elif args.scene == "two-sheets":
        mesh = two_sheets()
    else:
        mesh = cloth()
    body = None
    if args.body or args.scene == "platform":
        if args.backend != "webgpu" or args.compare_cpu:
            parser.error(
                "Body collision uses WebGPU only. Omit --compare-cpu and --backend cpu."
            )
        if args.body:
            if args.scene == "platform":
                parser.error("Use either --body or --scene platform")
            with np.load(args.body, allow_pickle=False) as data:
                body = Body(data["body_positions"], data["body_faces"])
        else:
            body = moving_platform(args.steps)
    contact = args.self_collision or args.dat or layers
    if contact and (
        mesh.solid or not np.isfinite(args.contact_radius) or args.contact_radius <= 0
    ):
        parser.error("Self-collision needs a triangle mesh and positive finite radius")
    options = {
        "self_collision": contact,
        "contact_radius": args.contact_radius,
        "weights": args.weights,
        "iterations": args.iterations,
        "dt": args.dt if args.dt is not None else (1 / 120 if is_beam else 1 / 300),
        "damping": 8 if is_beam else 0,
        "floor": args.floor,
        "positions": positions,
        "velocities": velocities,
        "dat": args.dat,
    }
    solver = Solver(mesh, body=body, device=device, backend=args.backend, **options)
    reference = Solver(mesh, backend="cpu", **options) if args.compare_cpu else None
    max_error = 0.0
    backend = solver.gpu.device.adapter.summary if solver.gpu else "NumPy CPU"
    print(f"{backend}: {len(mesh.rest)} vertices, {args.steps} steps", flush=True)
    frames = [solver.positions()]
    for _ in range(args.steps // args.stride):
        solver.step(args.stride)
        frames.append(solver.positions())
        if reference:
            reference.step(args.stride)
            delta = frames[-1].astype("d") - reference.positions()
            max_error = max(max_error, float(np.linalg.norm(delta, axis=1).max()))
    if args.scene == "impact":
        minimum = min(frame[~mesh.pinned, 1].min() for frame in frames)
        print(f"Lowest saved patch height above base: {minimum * 1000:.4f} mm")
    if len(mesh.stitch_indices):
        initial, final = (
            np.linalg.norm(mesh.stitch_gaps(frame), axis=1).max() * 1000
            for frame in (frames[0], frames[-1])
        )
        print(f"Maximum stitch gap: {initial:.4f} -> {final:.4f} mm")
    if reference:
        print(f"Maximum vertex error vs CPU: {max_error:.6g} m")
    args.output.mkdir(parents=True, exist_ok=True)
    steps = np.arange(0, args.steps + 1, args.stride)
    path = args.output / "rollout.npz"
    np.savez(
        path,
        positions=frames,
        faces=surface(mesh),
        component_id=(~mesh.pinned).astype(int) if layers else mesh.component_id,
        stitch_indices=mesh.stitch_indices,
        stitch_ratio=mesh.stitch_ratio,
        stitch_stiffness=mesh.stitch_stiffness,
        body_positions=[body.pose(step) for step in steps]
        if body
        else np.empty((len(frames), 0, 3), "f"),
        body_faces=body.faces if body else np.empty((0, 3), int),
        times=steps * solver.dt,
        saved_steps=steps,
        dt=solver.dt * args.stride,
        metadata_json=json.dumps(
            {
                "backend": backend,
                "iterations": args.iterations,
                "dat": args.dat,
                "weights": args.weights.name,
                "self_collision": contact,
                "contact_radius": args.contact_radius if contact else None,
                "max_vertex_error_m": max_error if reference else None,
            }
        ),
    )
    (args.output / "plan.yaml").write_text("render: {direction: [1.0, 0.6, 1.4]}\n")
    print(f"Saved {len(frames)} frames to {path}")


if __name__ == "__main__":
    main()
