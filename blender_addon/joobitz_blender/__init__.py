bl_info = {
    "name": "Joobitz — NSMBU Deluxe Tools",
    "author": "Joobitz",
    "version": (0, 2, 2),
    "blender": (4, 2, 0),
    "location": "View3D > Sidebar > Joobitz",
    "description": "Standalone New Super Mario Bros. U Deluxe (.szs / .bfres) model, shader, skeletal, and visibility animation tools",
    "category": "Import-Export",
}

import sys

# Installing a new version over a running one makes Blender read only this file again. The other
# modules would stay the old ones until a restart, and keep saving files the old way.
for _name in [n for n in sys.modules if n.startswith(__name__ + ".")]:
    globals().pop(_name[len(__name__) + 1:], None)
    del sys.modules[_name]

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    StringProperty,
)

from . import bridge, export_anim, export_model, ik, import_anim, import_model, panels, updates, vis_anim


class JoobitzAddonPreferences(bpy.types.AddonPreferences):
    bl_idname = __name__

    studio_path: StringProperty(
        name="Joobitz Studio Path (Optional)",
        description="Optional path to joobitz.exe for the 'Open in Joobitz' shortcut",
        subtype="FILE_PATH",
        default="",
    )
    vanilla_models_dir: StringProperty(
        name="Vanilla Models Folder",
        description="Optional folder containing vanilla NSMBU DX .Nin_NX_NVN.szs models for reference skeletons",
        subtype="DIR_PATH",
        default="",
    )
    check_updates: BoolProperty(
        name="Check When Blender Starts",
        description="Look for a newer version of this add-on on GitHub. Needs Blender's Allow Online Access",
        default=True,
    )
    skipped_version: StringProperty(options={"HIDDEN"})

    def draw(self, context):
        layout = self.layout
        layout.label(text="Standalone Pure-Python NSMBU DX Backend (No external binaries required)", icon="CHECKMARK")
        layout.prop(self, "studio_path")
        layout.prop(self, "vanilla_models_dir")
        box = layout.box()
        updates.draw_status(box)
        box.prop(self, "check_updates")


class JoobitzModelListItem(bpy.types.PropertyGroup):
    name: StringProperty(name="Model Name")
    bone_count: IntProperty(name="Bones")
    shape_count: IntProperty(name="Shapes")


class JoobitzAnimListItem(bpy.types.PropertyGroup):
    name: StringProperty(name="Animation Name")
    frame_count: IntProperty(name="Frames")
    kind: StringProperty(name="Kind", default="FSKA")


class JoobitzSaveActionItem(bpy.types.PropertyGroup):
    name: StringProperty(name="Action")
    use: BoolProperty(name="Save", description="Include this action in the copy", default=True)
    status: StringProperty(name="Result")


class JoobitzSceneSettings(bpy.types.PropertyGroup):
    active_tab: EnumProperty(
        name="Tab",
        items=[
            ("MODEL", "Model", "Browse, import, edit, and replace NSMBU DX models", "MESH_DATA", 0),
            ("ANIM", "Anim", "Browse, load, replace, and save NSMBU DX animations", "ACTION", 1),
            ("VIS", "Vis & Mat", "Vis Mesh (FBVS / FMAA _fvm) and Material Alpha presets", "HIDE_OFF", 2),
            ("TOOLS", "Tools", "Weight tools, Export Doctor, and optional Studio link", "TOOL_SETTINGS", 3),
        ],
        default="MODEL",
    )
    template_szs: StringProperty(
        name="Model .szs",
        description="NSMBU DX model .Nin_NX_NVN.szs (for browsing/importing models and saving replacements)",
        subtype="FILE_PATH",
        default="",
    )
    model_items: CollectionProperty(type=JoobitzModelListItem)
    model_item_index: IntProperty(name="Selected Model", default=0)
    attach_head_on_import: BoolProperty(
        name="Attach Matching Head",
        description="When importing a *B_model (e.g. KB_model), also import its paired *H_model mounted on face_1",
        default=True,
    )

    ref_skeleton_szs: StringProperty(
        name="Reference Skeleton .szs",
        description="Optional separate vanilla .szs to align bone axes to (defaults to Model .szs)",
        subtype="FILE_PATH",
        default="",
    )
    target_anim_szs: StringProperty(
        name="Anim .szs",
        description="NSMBU DX animation .Nin_NX_NVN.szs to browse, load from, or replace animations inside",
        subtype="FILE_PATH",
        default="",
    )
    anim_model_szs: StringProperty(
        name="Plays On",
        description="Model .szs these animations play on in game. Its skeleton decides the bone axes that get saved",
        subtype="FILE_PATH",
        default="",
    )
    anim_loop: EnumProperty(
        name="Loop",
        items=[
            ("KEEP", "As in File", "Keep the loop setting of the animation being replaced"),
            ("ON", "On", "Save as a looping animation"),
            ("OFF", "Off", "Save as a one-shot animation"),
        ],
        default="KEEP",
    )
    anim_location: EnumProperty(
        name="Location",
        description="Which bones save where they move, besides how they turn",
        items=[
            ("ALL", "All Bones", "Save the location of every bone"),
            ("BODY", "Body Only", "Only the whole body moves. Limbs keep the length they have in game"),
            ("NONE", "None", "Export without location: bones only turn and scale, and the body stays in its rest place"),
        ],
        default="ALL",
    )
    anim_items: CollectionProperty(type=JoobitzAnimListItem)
    anim_item_index: IntProperty(name="Selected Animation", default=0)
    show_more_save: BoolProperty(
        name="More Save Options",
        description="Save to a copy instead of the opened archive",
        default=False,
    )
    save_items: CollectionProperty(type=JoobitzSaveActionItem)
    save_item_index: IntProperty(name="Action", default=0)
    anim_search: StringProperty(
        name="Filter",
        description="Filter animations in the list",
        default="",
    )

    align_skeleton: BoolProperty(
        name="Auto-Align Bone Axes",
        description="Automatically match local bone axes to the reference skeleton (replaces fix_skeleton.py)",
        default=True,
    )
    straighten_legs: BoolProperty(
        name="Straighten Legs",
        description="Straighten leg_l1/l2/ankle_l1 and leg_r1/r2/ankle_r1 along bone X axis without moving mesh",
        default=False,
    )
    use_pelvis_height: BoolProperty(
        name="Override Pelvis Height",
        description="Set skl_root Y height to match a specific slot (e.g. 6.64 for Toad)",
        default=False,
    )
    pelvis_height: FloatProperty(name="Pelvis Y", default=6.64, min=-100.0, max=100.0)
    lift_y: FloatProperty(name="Lift Y", default=0.0, min=-100.0, max=100.0)
    gimbal_nudge: FloatProperty(name="Gimbal Nudge (deg)", default=0.0, min=0.0, max=15.0)
    pack_textures: BoolProperty(
        name="Pack Textures into BNTX",
        description="Encode Blender material textures into embedded textures.bntx on save",
        default=True,
    )
    last_exported_path: StringProperty(name="Last Exported File", default="")


class JoobitzMeshProperties(bpy.types.PropertyGroup):
    skin_count: IntProperty(
        name="Skin Count",
        description="Max bone weights per vertex in NSMBU DX (0=Rigid, 1=Single-bone, 2-4=Smooth; -1=Auto)",
        default=-1,
        min=-1,
        max=4,
    )


class JoobitzMaterialProperties(bpy.types.PropertyGroup):
    render_mode: EnumProperty(
        name="Render Mode",
        items=[
            ("opaque", "Opaque", "Standard opaque Wii_UBER surface"),
            ("mask", "Alpha Mask", "Alpha-tested cutout (eyelashes, hair tips, foliage)"),
            ("translucent", "Translucent", "Alpha-blended translucent surface"),
        ],
        default="opaque",
    )
    alpha_test_ref: FloatProperty(name="Alpha Cutoff", default=0.5, min=0.0, max=1.0)
    shader_model: StringProperty(name="Wii_UBER Shader Model", default="")
    raw_material_json: StringProperty(name="Preserved NSMBU Material JSON", default="")


CLASSES = (
    JoobitzAddonPreferences,
    JoobitzModelListItem,
    JoobitzAnimListItem,
    JoobitzSaveActionItem,
    JoobitzSceneSettings,
    JoobitzMeshProperties,
    JoobitzMaterialProperties,
    *import_model.CLASSES,
    *export_model.CLASSES,
    *import_anim.CLASSES,
    *export_anim.CLASSES,
    *ik.CLASSES,
    *vis_anim.CLASSES,
    *updates.CLASSES,
    *panels.CLASSES,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.joobitz = bpy.props.PointerProperty(type=JoobitzSceneSettings)
    bpy.types.Object.joobitz_mesh = bpy.props.PointerProperty(type=JoobitzMeshProperties)
    bpy.types.Material.joobitz_mat = bpy.props.PointerProperty(type=JoobitzMaterialProperties)
    bpy.types.TOPBAR_MT_file_import.append(import_model.menu_func_import)
    bpy.types.TOPBAR_MT_file_export.append(export_model.menu_func_export)
    bpy.types.VIEW3D_HT_header.append(panels.draw_open_in_joobitz_header)
    updates.register()


def unregister():
    updates.unregister()
    bpy.types.VIEW3D_HT_header.remove(panels.draw_open_in_joobitz_header)
    bpy.types.TOPBAR_MT_file_export.remove(export_model.menu_func_export)
    bpy.types.TOPBAR_MT_file_import.remove(import_model.menu_func_import)
    del bpy.types.Material.joobitz_mat
    del bpy.types.Object.joobitz_mesh
    del bpy.types.Scene.joobitz
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
