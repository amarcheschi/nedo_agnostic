import argparse
import json
from pathlib import Path

import numpy as np
import wgpu

from . import Mesh, Solver, beam, cloth
from .gpu import device_for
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
        description="Portable NeDO inference (static pins, optional ground; no self-collision)"
    )
    parser.add_argument("--list-adapters", action="store_true")
    parser.add_argument("--adapter", type=int, help="Index from --list-adapters")
    parser.add_argument("--backend", choices=["webgpu", "cpu"], default="webgpu")
    scene = parser.add_mutually_exclusive_group()
    scene.add_argument(
        "--scene",
        choices=["beam-mass-ratio", "beam-stiffness-ratio", "cloth"],
        default="beam-mass-ratio",
    )
    scene.add_argument(
        "--mesh",
        type=Path,
        help="NPZ containing rest (N,3), elements (M,3 or 4), optional pinned (N,) and positions (N,3)",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT,
        help="NeDO .npz or upstream .pt (requires torch)",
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
    is_beam = not args.mesh and args.scene != "cloth"
    positions = None
    if args.mesh:
        with np.load(args.mesh, allow_pickle=False) as data:
            mesh = Mesh(data["rest"], data["elements"], data.get("pinned"))
            positions = data.get("positions")
    elif is_beam:
        mesh = beam(args.scene == "beam-mass-ratio")
    else:
        mesh = cloth()
    solver = Solver(
        mesh,
        device=device,
        backend=args.backend,
        weights=args.weights,
        iterations=args.iterations,
        dt=args.dt if args.dt is not None else (1 / 120 if is_beam else 1 / 300),
        damping=8 if is_beam else 0,
        floor=args.floor,
        positions=positions,
    )
    backend = solver.gpu.device.adapter.summary if solver.gpu else "NumPy CPU"
    print(f"{backend}: {len(mesh.rest)} vertices, {args.steps} steps", flush=True)
    frames = [solver.positions()]
    for _ in range(args.steps // args.stride):
        solver.step(args.stride)
        frames.append(solver.positions())
    args.output.mkdir(parents=True, exist_ok=True)
    steps = np.arange(0, args.steps + 1, args.stride)
    path = args.output / "rollout.npz"
    np.savez(
        path,
        positions=frames,
        faces=surface(mesh),
        component_id=np.zeros(len(mesh.rest), int),
        body_positions=np.empty((len(frames), 0, 3), "f"),
        body_faces=np.empty((0, 3), int),
        times=steps * solver.dt,
        saved_steps=steps,
        dt=solver.dt * args.stride,
        metadata_json=json.dumps(
            {
                "backend": backend,
                "iterations": args.iterations,
                "weights": args.weights.name,
            }
        ),
    )
    (args.output / "plan.yaml").write_text("render: {direction: [1.0, 0.6, 1.4]}\n")
    print(f"Saved {len(frames)} frames to {path}")


if __name__ == "__main__":
    main()
