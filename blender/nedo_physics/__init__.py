# SPDX-License-Identifier: GPL-3.0-or-later
"""NeDO Physics: Blender sidebar, settings and operators."""

from pathlib import Path

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from bpy_extras.io_utils import ImportHelper

from . import bridge, jobs


def preferences(context):
    return context.preferences.addons[__package__].preferences


class NEDO_Preferences(bpy.types.AddonPreferences):
    bl_idname = __package__
    python: StringProperty(
        name="Solver Python",
        subtype="FILE_PATH",
        description="Absolute path to the Python executable with nedo-agnostic installed",
    )

    def draw(self, context):
        self.layout.prop(self, "python")
        self.layout.label(text="Importing a rollout does not require external Python.")


def mesh_only(self, obj):
    return obj.type == "MESH"


class NEDO_Settings(bpy.types.PropertyGroup):
    garment: PointerProperty(type=bpy.types.Object, name="Garment", poll=mesh_only)
    body: PointerProperty(type=bpy.types.Object, name="Body", poll=mesh_only)
    pin_group: StringProperty(
        name="Fixed pins",
        description="Positive weights pin to the initial world position",
    )
    attach_group: StringProperty(
        name="Attachments", description="Positive weights follow nearby body triangles"
    )
    stiffness: FloatProperty(name="Attachment stiffness", min=0.001, default=1000)
    coupled: BoolProperty(
        name="Deformable body",
        description="Solve cloth and animated body together using DAT",
    )
    collision: EnumProperty(
        name="Self contact",
        items=[
            ("DAT", "DAT", "Limit swept motion and resolve cloth contacts"),
            ("DISCRETE", "Discrete", "Resolve cloth contacts only"),
            ("OFF", "Off", "Disable cloth self contact"),
        ],
        default="DAT",
    )
    radius: FloatProperty(
        name="Contact radius (m)", default=0.002, min=0.00001, max=0.02, precision=5
    )
    density: FloatProperty(name="Density (kg/m²)", default=0.2, min=0.0001)
    stretch: FloatProperty(name="Stretch", default=10, min=0)
    area: FloatProperty(name="Area", default=20, min=0)
    bending: FloatProperty(name="Bending", default=0.001, min=0, precision=5)
    friction: FloatProperty(name="Friction", default=0.6, min=0)
    gravity: FloatProperty(name="Gravity (m/s²)", default=9.81, min=0)
    floor: BoolProperty(name="Ground plane")
    height: FloatProperty(name="Height (m)", default=0)
    adapter: IntProperty(
        name="Adapter",
        default=-1,
        min=-1,
        description="-1 for automatic selection, or enter a listed index",
    )
    iterations: IntProperty(name="Iterations", default=5, min=1, max=500)
    hz: IntProperty(name="Physics Hz", default=300, min=1, max=5000)
    stride: IntProperty(name="Save every N steps", default=2, min=1)
    cache_dir: StringProperty(name="Cache", subtype="DIR_PATH", default="//nedo_cache/")
    fit_range: BoolProperty(name="Fit end frame to import", default=True)
    include_body: BoolProperty(name="Import body", default=True)
    result: PointerProperty(type=bpy.types.Collection)
    status: StringProperty(options={"SKIP_SAVE"})
    adapters: StringProperty(options={"SKIP_SAVE"})
    last_path: StringProperty(subtype="FILE_PATH")


class NEDO_OT_devices(bpy.types.Operator):
    bl_idname = "nedo.devices"
    bl_label = "List GPUs"

    def execute(self, context):
        try:
            context.scene.nedo.adapters = jobs.devices(preferences(context).python)
        except Exception as exc:  # noqa: BLE001 - report failures at the Blender callback boundary
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class Idle:
    @classmethod
    def poll(cls, context):
        return jobs.active is None and context.mode == "OBJECT"


class NEDO_OT_bake(Idle, bpy.types.Operator):
    bl_idname = "nedo.bake"
    bl_label = "Bake Simulation"
    bl_description = (
        "Sample the full scene range and start an external WebGPU simulation"
    )

    def execute(self, context):
        try:
            jobs.active = jobs.Bake(context, preferences(context).python)
            bpy.app.timers.register(jobs.tick, first_interval=0.25)
        except Exception as exc:  # noqa: BLE001 - report failures at the Blender callback boundary
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class NEDO_OT_cancel(bpy.types.Operator):
    bl_idname = "nedo.cancel"
    bl_label = "Cancel Bake"

    def execute(self, context):
        jobs.cancel()
        return {"FINISHED"}


class NEDO_OT_import(Idle, bpy.types.Operator, ImportHelper):
    bl_idname = "nedo.import_rollout"
    bl_label = "Import NeDO Rollout"
    bl_options = {"UNDO"}  # noqa: RUF012 - Blender RNA
    filename_ext = ".npz"
    filter_glob: StringProperty(default="*.npz", options={"HIDDEN"})

    def execute(self, context):
        scene = context.scene
        try:
            bridge.import_rollout(
                scene,
                Path(bpy.path.abspath(self.filepath)),
                bridge.cache_dir(scene),
                include_body=scene.nedo.include_body,
            )
            scene.nedo.status = "Rollout imported"
        except Exception as exc:  # noqa: BLE001 - report failures at the Blender callback boundary
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class NEDO_OT_clear(Idle, bpy.types.Operator):
    bl_idname = "nedo.clear"
    bl_label = "Remove Last Playback"
    bl_description = (
        "Remove the latest NeDO playback from this scene without deleting cache files"
    )
    bl_options = {"UNDO"}  # noqa: RUF012 - Blender RNA

    def execute(self, context):
        s = context.scene.nedo
        if s.result:
            bridge.clear_result(s.result)
            s.result = None
            s.status = "Removed playback • files kept"
        return {"FINISHED"}


class NEDO_PT_physics(bpy.types.Panel):
    bl_label = "NeDO Physics"
    bl_idname = "NEDO_PT_physics"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "NeDO"

    def draw(self, context):
        scene = context.scene
        s = scene.nedo
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        if jobs.active:
            job = jobs.active
            layout.progress(factor=job.progress, text=job.scene.nedo.status)
            layout.operator("nedo.cancel", icon="CANCEL")
            return
        layout.prop(s, "cache_dir")
        if s.status:
            layout.label(
                text=s.status, icon="ERROR" if s.status.startswith("Error") else "INFO"
            )
        if s.last_path:
            row = layout.row()
            row.enabled = False
            row.prop(s, "last_path", text="Last file")
        if s.result:
            layout.operator("nedo.clear", icon="TRASH")
        if context.mode != "OBJECT":
            layout.label(text="Switch to Object Mode", icon="INFO")
        box = layout.box()
        box.operator("nedo.import_rollout", text="Import rollout.npz", icon="IMPORT")
        box.prop(s, "include_body")
        box.prop(s, "fit_range")
        box = layout.box()
        box.label(text="Simulation", icon="PHYSICS")
        box.prop(s, "garment")
        box.prop(s, "body")
        if s.garment:
            box.prop_search(s, "pin_group", s.garment, "vertex_groups")
            box.prop_search(s, "attach_group", s.garment, "vertex_groups")
            if s.attach_group:
                box.prop(s, "stiffness")
        box.prop(s, "collision")
        box.prop(s, "coupled")
        header, panel = layout.panel("nedo_material", default_closed=True)
        header.label(text="Fabric & environment")
        if panel:
            for key in (
                "density",
                "stretch",
                "area",
                "bending",
                "friction",
                "radius",
                "gravity",
                "floor",
            ):
                panel.prop(s, key)
            if s.floor:
                panel.prop(s, "height")
        box = layout.box()
        box.label(
            text=f"Frames {scene.frame_start} – {scene.frame_end}  •  {bridge.fps(scene):g} fps",
            icon="TIME",
        )
        for key in ("iterations", "hz", "stride"):
            box.prop(s, key)
        if not preferences(context).python:
            box.label(text="Set Solver Python in add-on preferences", icon="INFO")
        box.prop(s, "adapter")
        box.operator("nedo.devices", icon="VIEWZOOM")
        for line in s.adapters.splitlines():
            box.label(text=line)
        row = layout.row()
        row.scale_y = 1.4
        row.enabled = bool(s.garment and preferences(context).python)
        row.operator("nedo.bake", icon="PLAY")


def menu_import(self, context):
    self.layout.operator("nedo.import_rollout", text="NeDO Rollout (.npz)")


_CLASSES = (
    NEDO_Preferences,
    NEDO_Settings,
    NEDO_OT_devices,
    NEDO_OT_bake,
    NEDO_OT_cancel,
    NEDO_OT_import,
    NEDO_OT_clear,
    NEDO_PT_physics,
)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.nedo = PointerProperty(type=NEDO_Settings)
    bpy.types.TOPBAR_MT_file_import.append(menu_import)
    bpy.app.handlers.load_pre.append(jobs.cancel)
    bpy.app.handlers.undo_pre.append(jobs.cancel)


def unregister():
    jobs.cancel()
    bpy.app.handlers.undo_pre.remove(jobs.cancel)
    bpy.app.handlers.load_pre.remove(jobs.cancel)
    bpy.types.TOPBAR_MT_file_import.remove(menu_import)
    del bpy.types.Scene.nedo
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
