"""Run with the bpy wheel and an installed solver, not inside a working scene."""

import sys
import tempfile
import time
from pathlib import Path

import bpy

# isort: split
import addon_utils
import numpy as np


def check_bake(ext, scene, count):
    s = scene.nedo
    assert bpy.ops.nedo.bake() == {"FINISHED"}
    job = ext.jobs.active
    bpy.app.timers.unregister(ext.jobs.tick)
    limit = time.monotonic() + 120
    while ext.jobs.tick():
        assert time.monotonic() < limit
        time.sleep(0.1)
    log = (job.folder / "solver.log").read_text(encoding="utf8")
    print(log)
    assert "PROGRESS 4 4" in log and s.result and len(s.result.objects) == count, (
        s.status
    )
    obj = s.result.objects[0]
    assert obj.data.uv_layers and obj.data.materials[0] == s.garment.data.materials[0]
    with np.load(s.last_path) as data:
        for i in range(3):
            scene.frame_set(7 + i)
            evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
            points = np.array([v.co[:] for v in evaluated.data.vertices])
            expected = ext.cache.to_scene(
                data["positions"][i], scene.unit_settings.scale_length
            )
            np.testing.assert_allclose(points, expected, atol=1e-6)
        if count == 1:
            assert data["positions"][-1, 1, 1] < data["positions"][0, 1, 1]
    bpy.ops.nedo.clear()
    assert s.result is None and Path(s.last_path).exists()


def run(ext, root):
    scene = bpy.context.scene
    scene.render.fps = 150
    scene.frame_start, scene.frame_end = 7, 9
    scene.unit_settings.scale_length = 0.1
    s = scene.nedo
    s.cache_dir = root
    ext.preferences(bpy.context).python = sys.executable
    bpy.ops.nedo.devices()
    print("Adapters:", s.adapters)
    bpy.ops.mesh.primitive_plane_add(location=(1, 2, 1))
    s.garment = bpy.context.object
    s.garment.data.materials.append(bpy.data.materials.new("Fabric"))
    s.garment.vertex_groups.new(name="Pins").add([0], 1, "REPLACE")
    s.pin_group = "Pins"
    check_bake(ext, scene, 1)
    bpy.ops.mesh.primitive_plane_add(size=6, location=(1, 2, 0))
    s.body = bpy.context.object
    s.body.keyframe_insert("location", frame=7)
    s.body.location.x += 0.005
    s.body.keyframe_insert("location", frame=9)
    s.garment.vertex_groups.new(name="Anchors").add([2], 1, "REPLACE")
    s.attach_group = "Anchors"
    s.coupled = True
    check_bake(ext, scene, 2)
    assert bpy.ops.nedo.import_rollout(filepath=s.last_path) == {"FINISHED"}
    assert len(s.result.objects) == 2
    bpy.ops.nedo.clear()
    bpy.ops.nedo.bake()
    job = ext.jobs.active
    bpy.ops.nedo.cancel()
    assert job.process.poll() is not None and ext.jobs.active is None


if __name__ == "__main__":
    extension = addon_utils.enable("nedo_physics", default_set=True)
    try:
        with tempfile.TemporaryDirectory(prefix="NeDO cache ") as folder:
            run(extension, folder)
    finally:
        addon_utils.disable("nedo_physics", default_set=True)
    print("Blender smoke test passed:", bpy.app.version)
