"""Vis Mesh Animation (FBVS Bone Visibility & FMAA Material Visibility / _ftp Texture Pattern) helpers."""

import bpy
from bpy.props import StringProperty

from .export_model import find_target_armature


class JOOBITZ_OT_add_bone_vis_track(bpy.types.Operator):
    bl_idname = "joobitz.add_bone_vis_track"
    bl_label = "Add Bone Vis Track (FBVS)"
    bl_description = "Creates a keyframeable Bone Visibility track (exported to NSMBU DX FBVS) for the active bone"
    bl_options = {"REGISTER", "UNDO"}

    bone_name: StringProperty(name="Bone Name", default="")

    def execute(self, context):
        arm = find_target_armature(context)
        if not arm:
            self.report({"ERROR"}, "No Armature found")
            return {"CANCELLED"}
        name = self.bone_name
        if not name and context.active_pose_bone:
            name = context.active_pose_bone.name
        if not name and context.active_bone:
            name = context.active_bone.name
        if not name:
            self.report({"ERROR"}, "Select a bone in Pose or Edit mode first")
            return {"CANCELLED"}
        prop = f"joobitz_vis_{name}"
        arm[prop] = 1
        ui = arm.id_properties_ui(prop)
        ui.update(min=0, max=1, description=f"NSMBU DX Bone Visibility (FBVS) for {name}")
        self.report({"INFO"}, f"Added Bone Vis track for '{name}' (keyframe 0=Hidden, 1=Visible)")
        return {"FINISHED"}


class JOOBITZ_OT_add_mat_vis_track(bpy.types.Operator):
    bl_idname = "joobitz.add_mat_vis_track"
    bl_label = "Add Material Vis Track (FMAA _fvm)"
    bl_description = "Creates a keyframeable Material Visibility track (exported to NSMBU DX FMAA _fvm) for the active material"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = find_target_armature(context)
        if not arm:
            self.report({"ERROR"}, "No Armature found")
            return {"CANCELLED"}
        obj = context.active_object
        mat = obj.active_material if obj and obj.type == "MESH" else None
        if not mat:
            self.report({"ERROR"}, "Select a mesh with an active material")
            return {"CANCELLED"}
        prop = f"joobitz_matvis_{mat.name}"
        arm[prop] = 1
        ui = arm.id_properties_ui(prop)
        ui.update(min=0, max=1, description=f"NSMBU DX Material Visibility (FMAA _fvm) for {mat.name}")
        self.report({"INFO"}, f"Added Material Vis track for '{mat.name}' (keyframe 0=Hidden, 1=Visible)")
        return {"FINISHED"}


class JOOBITZ_OT_new_material(bpy.types.Operator):
    bl_idname = "joobitz.new_material"
    bl_label = "Add New NSMBU Material"
    bl_description = "Creates a brand-new NSMBU DX material (with optional Alpha Mask preset for eyelashes/hair)"
    bl_options = {"REGISTER", "UNDO"}

    mat_name: StringProperty(name="Name", default="mat_custom_alpha")
    alpha_mask: bpy.props.BoolProperty(name="Alpha Mask Preset", default=True)

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        obj = context.active_object
        if not obj or obj.type != "MESH":
            self.report({"ERROR"}, "Select a mesh object first")
            return {"CANCELLED"}
        mat = bpy.data.materials.new(name=self.mat_name)
        mat.use_nodes = True
        if self.alpha_mask:
            mat.joobitz_mat.render_mode = "mask"
            mat.joobitz_mat.alpha_test_ref = 0.5
        obj.data.materials.append(mat)
        self.report({"INFO"}, f"Added NSMBU material '{mat.name}' ({mat.joobitz_mat.render_mode})")
        return {"FINISHED"}


CLASSES = (
    JOOBITZ_OT_add_bone_vis_track,
    JOOBITZ_OT_add_mat_vis_track,
    JOOBITZ_OT_new_material,
)
