import argparse
import json
import time
from pathlib import Path

import numpy as np
import wgpu
import yaml

from . import Solver, beam, cloth
from .body import moving_platform
from .coupled import DeformableBody
from .examples import DIGESTS, PRESETS, prepare_example
from .gpu import device_for
from .mesh import panels, two_sheets
from .network import DEFAULT
from .plan import configure
from .scene import Twist, attached_panels, load_body, load_garment, twist_strip
from .viewer import export_viewer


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
        description="Portable NeDO inference (static or moving pins, optional ground and discrete cloth contact)"
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Report GPU time shares by kernel (adds synchronization overhead)",
    )
    parser.add_argument(
        "--progress",
        action="store_true",
        help="Print completed and total solver steps after each saved frame",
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
            "attached",
            "twist",
            "sphere",
        ],
        default="beam-mass-ratio",
    )
    scene.add_argument(
        "--example",
        choices=sorted(DIGESTS),
        help="Run an original NeDO garment with its prescribed motion",
    )
    parser.add_argument(
        "--coupled",
        action="store_true",
        help="Solve animated cloth and body together with joint DAT",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Fetch missing --example data from the official Dropbox (~309 MB, cached)",
    )
    parser.add_argument(
        "--examples-dir",
        type=Path,
        default=Path.home() / ".cache" / "nedo-agnostic" / "nedo-examples",
        help="Directory containing example folders or nedo-examples.zip",
    )
    scene.add_argument(
        "--config",
        type=Path,
        help="Upstream YAML plan for a garment, twist or cloth_sphere",
    )
    scene.add_argument(
        "--scene-dir",
        type=Path,
        help="Directory containing garment.npz and body.npz (WebGPU)",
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
        help="WebGPU collider NPZ: body_faces (outward winding), body_positions (static, timestamped or one pose per step, last held)",
    )
    parser.add_argument("--steps", type=int)
    parser.add_argument(
        "--stride",
        type=int,
        help="Physics steps per saved frame (always includes the final step)",
    )
    parser.add_argument(
        "--resolution", type=int, help="Sphere cloth vertices per side (at least 2)"
    )
    parser.add_argument(
        "--layers", type=int, help="Number of cloth layers for sphere scenes"
    )
    parser.add_argument("--iterations", type=int)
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
        action=argparse.BooleanOptionalAction,
        help="Limit cloth motion with separating planes (WebGPU only; implies --self-collision)",
    )
    parser.add_argument(
        "--contact-radius",
        type=float,
        help="Cloth contact distance in metres",
    )
    parser.add_argument(
        "--compare-cpu",
        action="store_true",
        help="Report maximum vertex distance from a matching CPU simulation over saved frames",
    )
    scene.add_argument(
        "--view",
        type=Path,
        help="Create offline HTML playback from a saved rollout NPZ or output directory; skips simulation",
    )
    parser.add_argument(
        "--html",
        action="store_true",
        help="Save an interactive rollout.html alongside the simulation",
    )
    parser.add_argument("--output", type=Path, default=Path("outputs/demo"))
    args = parser.parse_args(argv)
    if args.view:
        try:
            export_viewer(args.view)
        except (OSError, ValueError, KeyError) as exc:
            parser.error(str(exc))
        return
    if args.list_adapters:
        for i, adapter in enumerate(wgpu.gpu.enumerate_adapters_sync()):
            print(i, adapter.summary)
        return
    if args.download and not args.example:
        parser.error("--download requires --example")
    if args.example:
        args.config = PRESETS / f"{args.example}.yaml"
    try:
        plan, settings = configure(args)
        coupling = None
        if args.coupled or plan.get("deformable_body") is not None:
            coupling = DeformableBody(**plan.get("deformable_body", {}))
            if not args.dat:
                raise ValueError("Coupled bodies require --dat")
    except (TypeError, KeyError, ValueError, OSError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    if (
        type(args.stride) != int
        or args.stride < 1
        or type(args.iterations) != int
        or args.iterations < 1
    ):
        parser.error("iterations and stride must be positive integers")
    physics = plan.get("physics", {})
    device = None
    adapter = None
    if args.profile and args.backend != "webgpu":
        parser.error("--profile requires the webgpu backend")
    if args.adapter is not None:
        adapters = wgpu.gpu.enumerate_adapters_sync()
        if args.backend != "webgpu" or not 0 <= args.adapter < len(adapters):
            parser.error("Choose a WebGPU index from --list-adapters")
        adapter = adapters[args.adapter]
    if adapter is not None or args.profile:
        try:
            device = device_for(adapter, profile=args.profile)
        except ValueError as exc:
            parser.error(str(exc))
    if args.compare_cpu and args.backend != "webgpu":
        parser.error("--compare-cpu requires the webgpu backend")
    twist = plan.get("scene", {}).get("type") == "twist"
    if args.scene_dir:
        if args.body:
            parser.error("Do not combine --scene-dir and --body")
        args.mesh = args.scene_dir / "garment.npz"
        if plan.get("body") is not False and (
            not twist or settings.body_stiffness or plan.get("attachment_stiffness")
        ):
            args.body = args.scene_dir / "body.npz"
    if args.body and args.scene == "twist":
        parser.error(
            "The built-in twist has no body contact; use --config for custom motion"
        )
    if args.body and args.scene in ("attached", "platform", "sphere"):
        parser.error("The chosen scene already includes a body")
    if (args.body or args.scene in ("attached", "platform", "sphere")) and (
        args.backend != "webgpu" or args.compare_cpu
    ):
        parser.error("Body collision requires WebGPU without --compare-cpu")
    is_beam = not args.mesh and args.scene.startswith("beam-")
    if args.dat and (args.backend != "webgpu" or args.compare_cpu):
        parser.error("--dat requires WebGPU without --compare-cpu")
    layers = args.scene in ("two-sheets", "impact")
    positions = velocities = anchors = body = motion = None
    try:
        if args.example:
            prepare_example(args.example, args.examples_dir, args.download)
        if args.scene == "sphere":
            from .sphere import cloth_sphere

            mesh, body = cloth_sphere(plan)
        if args.body:
            body = load_body(args.body, plan.get("exclude_hand_contact", False))
        if args.mesh:
            mesh, positions, velocities, anchors = load_garment(args.mesh, plan)
        if twist:
            if not args.mesh:
                mesh = twist_strip()
            scene_options = plan["scene"]
            motion = Twist(
                mesh,
                args.dt,
                scene_options["turns_per_side"],
                scene_options["angular_velocity"],
            )
            if args.steps is None:
                args.steps = motion.steps + round(
                    plan.get("hold_seconds", 0.0) / args.dt
                )
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.error(str(exc))
    if args.steps is None:
        if body.times is None:
            parser.error("Missing timestamps; specify --steps")
        duration = body.times[-1] + plan.get("hold_seconds", 0.0)
        args.steps = int(np.floor(duration / args.dt + 1e-7))
    if type(args.steps) != int or args.steps < 1:
        parser.error(
            "Expected positive steps, or specify --steps for a static sequence"
        )
    if anchors is not None and body is None:
        parser.error("Garment attachments require --body or --scene-dir")
    if args.scene == "attached":
        mesh, positions, body, anchors = attached_panels()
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
    elif not args.mesh and not twist and args.scene != "sphere":
        mesh = cloth()
    if args.scene == "platform":
        body = moving_platform(args.steps)
    contact = args.self_collision or args.dat or layers
    if contact and (
        mesh.solid or not np.isfinite(args.contact_radius) or args.contact_radius <= 0
    ):
        parser.error("Self-collision needs a triangle mesh and positive finite radius")
    if coupling and (not body or mesh.solid):
        parser.error("Coupled motion requires cloth and an animated body")
    options = {
        "coupling": coupling,
        "self_collision": contact,
        "contact_radius": args.contact_radius,
        "weights": args.weights,
        "iterations": args.iterations,
        "dt": args.dt if args.dt is not None else (1 / 120 if is_beam else 1 / 300),
        "settings": settings,
        "gravity": physics.get("gravity", 9.81),
        "damping": physics.get("damping_rate", 8 if is_beam else 0),
        "floor": args.floor,
        "positions": positions,
        "pin_motion": motion,
        "velocities": velocities,
        "dat": args.dat,
    }
    solver = Solver(
        mesh,
        body=body,
        attachments=anchors,
        device=device,
        backend=args.backend,
        **options,
    )
    if args.profile:
        solver.gpu.enable_profiling()
    reference = Solver(mesh, backend="cpu", **options) if args.compare_cpu else None
    max_error = 0.0
    backend = solver.gpu.device.adapter.summary if solver.gpu else "NumPy CPU"
    print(f"{backend}: {len(mesh.rest)} vertices, {args.steps} steps", flush=True)
    if coupling:
        print(
            f"Coupled body: {body.positions.shape[1]} vertices, {coupling.regularization} regularization",
            flush=True,
        )
    frames = [solver.positions(include_body=True)]
    steps = np.append(np.arange(0, args.steps, args.stride), args.steps)
    elapsed = 0.0
    for step, count in zip(steps[1:], np.diff(steps), strict=True):
        started = time.perf_counter()
        solver.step(int(count))
        frames.append(solver.positions(include_body=True))
        # Frame download synchronizes submitted work; exclude optional CPU comparisons.
        elapsed += time.perf_counter() - started
        if args.progress:
            print(f"PROGRESS {step} {args.steps}", flush=True)
        if reference:
            reference.step(int(count))
            delta = frames[-1].astype("d") - reference.positions()
            max_error = max(max_error, float(np.linalg.norm(delta, axis=1).max()))
    buffer_bytes = sum(b.size for b in solver.gpu.buffers) if solver.gpu else 0
    print(
        f"Simulation: {elapsed:.3f} s, {args.steps / elapsed:.2f} steps/s, {elapsed * 1000 / args.steps:.3f} ms/step"
    )
    if solver.gpu:
        print(f"WebGPU solver buffers: {buffer_bytes / 2**20:.2f} MiB")
    if args.profile:
        ticks = solver.gpu.profile_ticks
        total = sum(ticks.values())
        print("GPU time by kernel (separate passes; benchmark without --profile):")
        if not total:
            print("  No measurable timestamp intervals")
        else:
            for name in sorted(ticks, key=ticks.get, reverse=True):
                print(f"  {ticks[name] / total:6.2%}  {name}")
    extra = {}
    if coupling:
        poses = [x[len(mesh.rest) :] for x in frames]
        frames = [x[: len(mesh.rest)] for x in frames]
        targets = [body.pose(step, solver.dt) for step in steps]
        max_delta = max(
            np.linalg.norm(x - y, axis=1).max()
            for x, y in zip(poses, targets, strict=True)
        )
        print(
            f"Maximum saved body displacement from animation: {1000 * max_delta:.4f} mm"
        )
        extra["body_targets"] = targets
    elif body:
        poses = [body.pose(step, solver.dt) for step in steps]
    else:
        poses = np.empty((len(frames), 0, 3), "f")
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
    path = args.output / "rollout.npz"
    if motion is not None:
        ids = np.flatnonzero(mesh.pinned)
        pin_targets = np.stack([motion(int(step)) for step in steps])
        pin_error = max(
            np.linalg.norm(frame[ids] - target, axis=1).max()
            for frame, target in zip(frames[1:], pin_targets[1:], strict=True)
        )
        print(f"Maximum moving pin error over saved steps: {pin_error * 1000:.6f} mm")
        extra.update(pin_vertex_ids=ids, pin_targets=pin_targets)
    if anchors is not None:
        targets = np.stack([anchors.targets(pose) for pose in poses])
        errors = np.linalg.norm(frames[-1][anchors.cloth_ids] - targets[-1], axis=1)
        print(f"Final maximum attachment error: {errors.max() * 1000:.4f} mm")
        extra.update(cloth_vertex_ids=anchors.cloth_ids, attachment_targets=targets)

    np.savez(
        path,
        positions=frames,
        faces=surface(mesh),
        component_id=(~mesh.pinned).astype(int) if layers else mesh.component_id,
        stitch_indices=mesh.stitch_indices,
        stitch_ratio=mesh.stitch_ratio,
        stitch_stiffness=mesh.stitch_stiffness,
        body_positions=poses,
        **extra,
        body_faces=body.faces if body else np.empty((0, 3), int),
        times=steps * solver.dt,
        saved_steps=steps,
        dt=solver.dt * args.stride,
        metadata_json=json.dumps(
            {
                "backend": backend,
                "simulation_seconds": elapsed,
                "solver_buffer_bytes": buffer_bytes,
                "scene_parameters": plan.get("scene"),
                "example": args.example,
                "deformable_body": vars(coupling) if coupling else None,
                "iterations": args.iterations,
                "dat": args.dat,
                "contact_settings": vars(settings),
                "weights": args.weights.name,
                "self_collision": contact,
                "contact_radius": args.contact_radius if contact else None,
                "max_vertex_error_m": max_error if reference else None,
            }
        ),
    )
    render = plan.get("render", {"direction": [1.0, 0.6, 1.4]})
    (args.output / "plan.yaml").write_text(
        yaml.safe_dump({"render": render}), encoding="utf8"
    )
    print(f"Saved {len(frames)} frames to {path}")
    if args.html:
        export_viewer(path)


if __name__ == "__main__":
    main()
