"""Prescribed garment plans, adapted from zhojyu/nedo@7fdfb8c infer.py (Apache-2.0)."""

import math
from dataclasses import dataclass

import yaml


@dataclass(frozen=True)
class ContactSettings:
    body_radius: float = 0.002
    body_stiffness: float = 1000
    cloth_stiffness: float = 1000
    friction: float = 0.6
    cloth_friction: float = 0.6
    friction_eps: float = 0.01
    query_radius: float = 0.02
    gamma: float = 0.85
    rings: int = 2

    def __post_init__(self):
        for name, value in vars(self).items():
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {name}")
        if (
            not 0 < self.gamma < 1
            or not min(self.body_radius, self.friction_eps, self.query_radius) > 0
        ):
            raise ValueError(
                "Expected positive radii and friction_eps, and 0 < dat_gamma < 1"
            )
        if type(self.rings) is not int or not 1 <= self.rings <= 8:
            raise ValueError("Expected filter_rings in [1,8]")

    @property
    def constants(self):
        return "".join(
            f"const {name.upper()}: f32 = {float(value)};\n"
            for name, value in vars(self).items()
            if name != "rings"
        )


DEFAULT_SETTINGS = ContactSettings()


def _read(path):
    data = yaml.safe_load(path.read_text(encoding="utf8"))
    if not isinstance(data, dict):
        raise TypeError(f"Expected YAML mapping in {path}")
    return data


def load_plan(path):
    plan = _read(path)
    scene = plan.get("scene")
    if "scene" in plan and (
        not isinstance(scene, dict)
        or scene.get("type") not in ("twist", "cloth_sphere")
    ):
        raise ValueError("Expected a garment sequence, twist or cloth_sphere plan")
    if not isinstance(plan.get("sequence"), str) and not (
        scene and scene["type"] == "cloth_sphere"
    ):
        raise ValueError("Missing garment sequence")
    if plan.get("deformable_body") or plan.get("joint_body"):
        raise ValueError(
            "Only prescribed motion is supported, not coupled body deformation"
        )
    base = _read(path.parent / plan["base_config"]) if "base_config" in plan else {}
    for section in ("material", "physics", "solver"):
        plan[section] = {**(base.get(section) or {}), **(plan.get(section) or {})}
    if plan["solver"].get("initialization", "adaptive") != "adaptive":
        raise ValueError("Only adaptive initialization is supported")
    return plan


def configure(args):
    plan = load_plan(args.config) if args.config else {}
    if args.scene == "sphere":
        from .sphere import sphere_demo

        plan = sphere_demo()
    if args.scene == "twist":
        plan = {
            "scene": {
                "type": "twist",
                "turns_per_side": 0.25,
                "angular_velocity": math.pi,
            },
            "physics": {
                "gravity": 0.0,
                "body_contact_stiffness": 0.0,
                "cloth_contact_radius": 0.0015,
            },
            "material": {"friction": 0.2},
            "solver": {"iterations": 8},
            "save_stride": 2,
        }
        args.dt = args.dt if args.dt is not None else 1 / 300
        args.self_collision = True
    material = plan.get("material", {})
    p = plan.get("physics", {})
    solver = plan.get("solver", {})
    if plan.get("scene", {}).get("type") == "cloth_sphere":
        args.scene = "sphere"
    elif args.config:
        root = args.examples_dir if args.example else args.config.parent
        args.scene_dir = root / plan["sequence"]
    for key in ("resolution", "layers"):
        value = getattr(args, key)
        if value is not None:
            if args.scene != "sphere":
                raise ValueError(f"--{key} requires a sphere scene")
            plan["scene"][key] = value
    if args.config or args.scene == "sphere":
        args.dt = args.dt if args.dt is not None else p.get("dt", 1 / 300)
        if not math.isfinite(args.dt) or args.dt <= 0:
            raise ValueError("Invalid plan timestep")
        args.steps = args.steps if args.steps is not None else plan.get("steps")
        args.self_collision = (
            p.get("cloth_contact_stiffness", 1000) > 0 or args.self_collision
        )
    elif args.steps is None and args.scene != "twist":
        args.steps = 12
    if args.stride is None:
        args.stride = plan.get("save_stride", 1)
    if args.iterations is None:
        args.iterations = solver.get("iterations", 30 if args.config else 15)
    if args.dat is None:
        args.dat = solver.get("dat", bool(args.config))
    if args.contact_radius is None:
        args.contact_radius = p.get("cloth_contact_radius", 0.002)
    friction = material.get("friction", 0.6)
    settings = ContactSettings(
        body_radius=p.get("body_contact_radius", 0.002),
        body_stiffness=p.get("body_contact_stiffness", 1000),
        cloth_stiffness=p.get("cloth_contact_stiffness", 1000),
        friction=friction,
        cloth_friction=material.get("cloth_friction", friction),
        friction_eps=p.get("friction_eps", 0.01),
        query_radius=solver.get("query_radius", 0.02),
        gamma=solver.get("dat_gamma", 0.85),
        rings=solver.get("filter_rings", 2),
    )
    return plan, settings
