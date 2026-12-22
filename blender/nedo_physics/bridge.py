# SPDX-License-Identifier: GPL-3.0-or-later
"""Main-thread Blender scene sampling and non-destructive cache playback."""

import json
import math
import tempfile
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector, geometry
from mathutils.bvhtree import BVHTree

from .cache import surfaces, to_scene, to_solver, write_mdd


def cache_dir(scene):
    path = scene.nedo.cache_dir
    if not path or (path.startswith("//") and not bpy.data.filepath):
        raise ValueError("Save the .blend or choose an absolute cache folder")
    root = Path(bpy.path.abspath(path))
    if not root.is_absolute():
        raise ValueError("Choose an absolute path or a // project folder")
    root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="nedo-", dir=root))


def fps(scene):
    return scene.render.fps / scene.render.fps_base


def _vertices(mesh, matrix, scale):
    coords = np.empty((len(mesh.vertices), 3), "f")
    mesh.vertices.foreach_get("co", coords.ravel())
    world = np.array(matrix)
    coords = coords @ world[:3, :3].T + world[:3, 3]
    if not np.isfinite(coords).all() or not len(coords):
        raise ValueError("Empty mesh or invalid coordinates")
    return to_solver(coords, scale)


def _faces(mesh, matrix):
    mesh.calc_loop_triangles()
    faces = np.empty((len(mesh.loop_triangles), 3), "i4")
    mesh.loop_triangles.foreach_get("vertices", faces.ravel())
    if not len(faces):
        raise ValueError("A simulation mesh must contain faces")
    if matrix.to_3x3().determinant() < 0:
        faces = faces[:, ::-1].copy()
    return faces


def _mask(obj, mesh, name):
    if not name:
        return np.zeros(len(mesh.vertices), bool)
    group = obj.vertex_groups.get(name)
    if group is None:
        raise ValueError(f"Unknown garment group: {name}")
    mask = np.array(
        [
            any(g.group == group.index and g.weight > 0 for g in v.groups)
            for v in mesh.vertices
        ]
    )
    if not mask.any():
        raise ValueError(f"No positive weights in {name}")
    return mask


def _attachments(rest, mask, points, faces):
    tree = BVHTree.FromPolygons(points.tolist(), faces.tolist(), all_triangles=True)
    ids = np.flatnonzero(mask)
    triangles, weights, offsets = [], [], []
    axes = [Vector(v) for v in np.eye(3)]
    for i in ids:
        hit, _, index, _ = tree.find_nearest(Vector(rest[i]))
        if index is None:
            raise ValueError("Cannot find a body triangle for attachment")
        tri = faces[index]
        a, b, c = [Vector(v) for v in points[tri]]
        x = (b - a).normalized()
        z = x.cross(c - a).normalized()
        if not z.length:
            raise ValueError("Degenerate body triangle at attachment")
        offset = Vector(rest[i]) - hit
        triangles.append(tri)
        weights.append(tuple(geometry.barycentric_transform(hit, a, b, c, *axes)))
        offsets.append([offset.dot(axis) for axis in (x, z.cross(x), z)])
    return {
        "cloth_vertex_ids": ids,
        "body_vertex_ids": triangles,
        "barycentric": weights,
        "local_offset": offsets,
    }


def _body(context, obj, folder):
    scene = context.scene
    count = scene.frame_end - scene.frame_start + 1
    for i in range(count):
        scene.frame_set(scene.frame_start + i)
        evaluated = obj.evaluated_get(context.evaluated_depsgraph_get())
        mesh = evaluated.data
        vertices = _vertices(
            mesh, evaluated.matrix_world, scene.unit_settings.scale_length
        )
        # Keep the initial triangulation: animated quads can flip their shortest diagonal.
        loops = np.empty(len(mesh.loops), "i4")
        mesh.loops.foreach_get("vertex_index", loops)
        if i == 0:
            faces = _faces(mesh, evaluated.matrix_world)
            order = loops
            poses = np.empty((count, *vertices.shape), "f")
        elif vertices.shape != poses[0].shape or not np.array_equal(loops, order):
            raise ValueError(f"Body topology changed at frame {scene.frame_current}")
        poses[i] = vertices
    np.savez(
        folder / "body.npz",
        body_positions=poses,
        body_faces=faces,
        timestamps=np.arange(count) / fps(scene),
    )
    return poses[0], faces


def export_scene(context, folder):
    scene = context.scene
    s = scene.nedo
    if context.mode != "OBJECT" or not s.garment or s.garment == s.body:
        raise ValueError("Choose a garment and a distinct optional body in Object Mode")
    if s.attach_group and not s.body:
        raise ValueError("Attachments require a body")
    if s.coupled and (not s.body or s.collision != "DAT"):
        raise ValueError("Deformable body requires a body and DAT")
    intervals = scene.frame_end - scene.frame_start
    if intervals < 1:
        raise ValueError("Choose at least two scene frames")
    frame, subframe = scene.frame_current, scene.frame_subframe
    template = None
    try:
        scene.frame_set(scene.frame_start)
        deps = context.evaluated_depsgraph_get()
        obj = s.garment.evaluated_get(deps)
        template = bpy.data.meshes.new_from_object(
            obj, preserve_all_data_layers=True, depsgraph=deps
        )
        rest = _vertices(template, obj.matrix_world, scene.unit_settings.scale_length)
        elements = _faces(template, obj.matrix_world)
        pins = _mask(obj, template, s.pin_group)
        anchors = _mask(obj, template, s.attach_group)
        if (pins & anchors).any():
            raise ValueError("Pins and attachments must not overlap")
        garment = {"rest": rest, "elements": elements, "pinned": pins}
        if s.body:
            initial, faces = _body(context, s.body, folder)
            if anchors.any():
                garment.update(_attachments(rest, anchors, initial, faces))
        np.savez(folder / "garment.npz", **garment)
        plan = {
            "sequence": ".",
            "body": bool(s.body),
            "steps": math.ceil(intervals * s.hz / fps(scene) - 1e-8),
            "save_stride": s.stride,
            "material": {
                "density": s.density,
                "tri_ke": s.stretch,
                "tri_ka": s.area,
                "edge_ke": s.bending,
                "friction": s.friction,
            },
            "physics": {
                "dt": 1 / s.hz,
                "gravity": s.gravity,
                "cloth_contact_stiffness": 0 if s.collision == "OFF" else 1000,
                "cloth_contact_radius": s.radius,
                "body_contact_radius": s.radius,
            },
            "solver": {"iterations": s.iterations, "dat": s.collision == "DAT"},
            "attachment_stiffness": s.stiffness,
        }
        if s.coupled:
            plan["deformable_body"] = {}
        (folder / "scene.yaml").write_text(json.dumps(plan, indent=2), encoding="utf8")
        return template
    except Exception:
        if template is not None:
            bpy.data.meshes.remove(template)
        raise
    finally:
        scene.frame_set(frame, subframe=subframe)


def import_rollout(
    scene, path, folder, *, include_body=True, template=None, intervals=None
):
    scale = scene.unit_settings.scale_length
    start = scene.frame_start
    results = []
    # Finish validating and writing both surfaces before modifying the scene.
    for name, frames, faces, times in surfaces(path, include_body):
        dest = folder / (name + ".mdd")
        duration = write_mdd(dest, frames, times, fps(scene), scale, intervals)
        results.append((name, dest, to_scene(frames[0], scale), faces))
    collection = bpy.data.collections.new("NeDO • " + folder.name)
    scene.collection.children.link(collection)
    try:
        for name, dest, vertices, faces in results:
            if name == "Garment" and template is not None:
                if len(template.vertices) != len(vertices):
                    raise ValueError("Cache does not match garment vertex count")
                mesh = template.copy()
                mesh.vertices.foreach_set("co", vertices.ravel())
            else:
                mesh = bpy.data.meshes.new("NeDO " + name)
                mesh.from_pydata(vertices.tolist(), [], faces.tolist())
            mesh.update()
            obj = bpy.data.objects.new("NeDO " + name, mesh)
            collection.objects.link(obj)
            obj["nedo_cache"] = str(dest)
            mod = obj.modifiers.new("NeDO Playback", "MESH_CACHE")
            mod.cache_format = "MDD"
            mod.filepath = (
                bpy.path.relpath(str(dest)) if bpy.data.filepath else str(dest)
            )
            mod.time_mode = "FRAME"
            mod.frame_start = start
            mod.interpolation = "LINEAR"
    except Exception:
        clear_result(collection)
        raise
    scene.nedo.result = collection
    scene.nedo.last_path = str(path)
    if intervals is None and scene.nedo.fit_range:
        scene.frame_end = start + duration
    scene.frame_set(start)
    return collection


def clear_result(collection):
    for obj in list(collection.objects):
        if "nedo_cache" in obj:
            mesh = obj.data
            collection.objects.unlink(obj)
            if not obj.users_collection:
                bpy.data.objects.remove(obj)
                if mesh.users == 0:
                    bpy.data.meshes.remove(mesh)
    if not collection.objects and not collection.children:
        bpy.data.collections.remove(collection)
