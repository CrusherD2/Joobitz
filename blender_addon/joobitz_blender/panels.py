"""Clean, intuitive Joobitz Sidebar Hub (`N` > Joobitz) with Model & Animation Pickers,
one-click Load / Replace / Save workflows, and Material Properties Shader Panel."""

import os
import bpy

from . import bridge, export_anim, export_model, ik, import_anim, import_model, updates, vis_anim


class JOOBITZ_UL_model_list(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.label(text=item.name, icon="ARMATURE_DATA")
        sub = row.row()
        sub.alignment = "RIGHT"
        sub.label(text=f"{item.bone_count}b / {item.shape_count}s")


class JOOBITZ_UL_anim_list(bpy.types.UIList):
    def filter_items(self, context, data, propname):
        items = getattr(data, propname)
        filt = context.scene.joobitz.anim_search.strip().lower()
        if not filt:
            return [], []
        flags = [
            self.bitflag_filter_item if (filt in it.name.lower()) else 0
            for it in items
        ]
        return flags, []

    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        ic = "ACTION" if item.kind == "FSKA" else "HIDE_OFF"
        row.label(text=item.name, icon=ic)
        sub = row.row()
        sub.alignment = "RIGHT"
        sub.label(text=f"{item.frame_count}f")


class JOOBITZ_UL_save_actions(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.prop(item, "use", text=item.name)
        sub = row.row()
        sub.alignment = "RIGHT"
        sub.label(text=item.status)


class JOOBITZ_OT_open_in_studio(bpy.types.Operator):
    bl_idname = "joobitz.open_in_studio"
    bl_label = "Open in Joobitz"
    bl_description = "Launch Joobitz Studio with the last exported or template NSMBU DX file"

    def execute(self, context):
        settings = context.scene.joobitz
        target = settings.last_exported_path or settings.template_szs
        if target:
            target = bpy.path.abspath(target)
        try:
            bridge.launch_studio(target if target and os.path.isfile(target) else None)
            return {"FINISHED"}
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}


class JOOBITZ_OT_limit_weights_4(bpy.types.Operator):
    bl_idname = "joobitz.limit_weights_4"
    bl_label = "Limit Weights to 4 & Normalize"
    bl_description = "Limits vertex weights on selected/bound meshes to NSMBU DX max 4 bones per vertex"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        arm = export_model.find_target_armature(context)
        meshes = export_model.find_armature_meshes(context, arm) if arm else [o for o in context.selected_objects if o.type == "MESH"]
        count = 0
        for m in meshes:
            context.view_layer.objects.active = m
            bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=4)
            bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)
            count += 1
        self.report({"INFO"}, f"Limited & normalized weights to <=4 on {count} mesh(es)")
        return {"FINISHED"}


class JOOBITZ_OT_run_doctor(bpy.types.Operator):
    bl_idname = "joobitz.run_doctor"
    bl_label = "Run Export Doctor"
    bl_description = "Check model, weights, materials, UVs, and skeleton before NSMBU DX export"

    def execute(self, context):
        issues = export_model.run_export_doctor(context)
        summary = " | ".join(f"[{lvl}] {msg}" for lvl, msg in issues)
        level = "ERROR" if any(l == "ERROR" for l, _ in issues) else "INFO"
        self.report({level}, summary)
        return {"FINISHED"}


class JOOBITZ_PT_main_panel(bpy.types.Panel):
    bl_label = "Joobitz — NSMBU DX"
    bl_idname = "JOOBITZ_PT_main_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Joobitz"

    def draw(self, context):
        layout = self.layout
        settings = context.scene.joobitz

        updates.draw_news(layout)
        row = layout.row(align=True)
        row.prop(settings, "active_tab", expand=True)
        layout.separator()

        tab = settings.active_tab
        if tab == "MODEL":
            self._draw_model_tab(layout, context, settings)
        elif tab == "ANIM":
            self._draw_anim_tab(layout, context, settings)
        elif tab == "VIS":
            self._draw_vis_tab(layout, context)
        else:
            self._draw_tools_tab(layout, context, settings)

    def _draw_model_tab(self, layout, context, settings):
        box = layout.box()
        box.label(text="1. Browse & Import Model", icon="FILE_FOLDER")
        box.operator(import_model.JOOBITZ_OT_browse_model_szs.bl_idname, text="Open Model .szs...", icon="FILEBROWSER")

        if settings.template_szs:
            box.label(text=os.path.basename(bpy.path.abspath(settings.template_szs)), icon="FILE_ARCHIVE")

        if len(settings.model_items) > 0:
            box.template_list(
                "JOOBITZ_UL_model_list",
                "",
                settings,
                "model_items",
                settings,
                "model_item_index",
                rows=5,
            )
            box.prop(settings, "attach_head_on_import")
            box.operator(import_model.JOOBITZ_OT_import_selected_model.bl_idname, icon="IMPORT")

        # Save / Replace section
        ebox = layout.box()
        ebox.label(text="2. Replace / Save Model", icon="EXPORT")
        arm = export_model.find_target_armature(context)
        if arm:
            ebox.label(text=f"Active Rig: {arm.name} ({len(arm.data.bones)} bones)", icon="ARMATURE_DATA")
        else:
            ebox.label(text="Select an Armature to save", icon="INFO")
        ebox.prop(settings, "pack_textures")
        col = ebox.column(align=True)
        col.operator(export_model.JOOBITZ_OT_save_model_in_place.bl_idname, icon="FILE_TICK")
        col.operator(export_model.JOOBITZ_OT_export_model.bl_idname, text="Save As New .szs...", icon="EXPORT")

        sbox = layout.box()
        sbox.label(text="Skeleton Axis Fix (Auto)", icon="BONE_DATA")
        sbox.prop(settings, "align_skeleton")
        if settings.align_skeleton:
            sbox.prop(settings, "ref_skeleton_szs")
            sbox.prop(settings, "straighten_legs")
            row = sbox.row(align=True)
            row.prop(settings, "use_pelvis_height")
            if settings.use_pelvis_height:
                row.prop(settings, "pelvis_height")
            row = sbox.row(align=True)
            row.prop(settings, "lift_y")
            row.prop(settings, "gimbal_nudge")

        obj = context.active_object
        if obj and obj.type == "MESH":
            mbox = layout.box()
            mbox.label(text=f"Mesh: {obj.name}", icon="MESH_DATA")
            mbox.prop(obj.joobitz_mesh, "skin_count")

    def _draw_anim_tab(self, layout, context, settings):
        arm = export_model.find_target_armature(context)
        tbox = layout.box()
        if arm:
            bones = sum(not b.name.startswith("BL_") for b in arm.data.bones)
            tbox.label(text=f"Target Rig: {arm.name} ({bones} bones)", icon="ARMATURE_DATA")
            if arm.animation_data and arm.animation_data.action:
                act = arm.animation_data.action
                r0, r1 = int(round(act.frame_range[0])), int(round(act.frame_range[1]))
                tbox.label(text=f"Active Action: {act.name} ({max(1, r1 - r0)}f)", icon="ACTION")
        else:
            tbox.label(text="Select a Body Armature (e.g. KB_model) first!", icon="ERROR")

        box = layout.box()
        box.label(text="1. Browse Animation .szs", icon="ACTION")
        box.operator(import_anim.JOOBITZ_OT_browse_anim_szs.bl_idname, text="Open Anim .szs...", icon="FILEBROWSER")
        if settings.target_anim_szs:
            box.label(text=os.path.basename(bpy.path.abspath(settings.target_anim_szs)), icon="FILE_ARCHIVE")

        if len(settings.anim_items) > 0:
            box.prop(settings, "anim_search", text="", icon="VIEWZOOM")
            box.template_list(
                "JOOBITZ_UL_anim_list",
                "",
                settings,
                "anim_items",
                settings,
                "anim_item_index",
                rows=6,
            )
            box.operator(import_anim.JOOBITZ_OT_load_selected_anim.bl_idname, icon="PLAY")

        if arm:
            ik.draw(layout, context, arm)

        sbox = layout.box()
        sbox.label(text="2. Replace / Save Changes", icon="FILE_TICK")
        sbox.prop(settings, "anim_model_szs")
        sbox.prop(settings, "anim_loop")
        sbox.prop(settings, "anim_location")
        col = sbox.column(align=True)
        col.operator(export_anim.JOOBITZ_OT_replace_selected_anim.bl_idname, icon="FILE_REFRESH")
        opened = settings.show_more_save
        sbox.prop(settings, "show_more_save", emboss=False, icon="TRIA_DOWN" if opened else "TRIA_RIGHT")
        if opened:
            col = sbox.column(align=True)
            op = col.operator(export_anim.JOOBITZ_OT_export_anim.bl_idname, text="Save Copy As...", icon="EXPORT")
            op.only_ticked = False
            col.operator(export_anim.JOOBITZ_OT_pick_actions.bl_idname, icon="DOCUMENTS")

    def _draw_vis_tab(self, layout, context):
        vbox = layout.box()
        vbox.label(text="Vis Mesh Animations (FBVS / FMAA _fvm)", icon="HIDE_OFF")
        vbox.operator(vis_anim.JOOBITZ_OT_add_bone_vis_track.bl_idname, icon="BONE_DATA")
        vbox.operator(vis_anim.JOOBITZ_OT_add_mat_vis_track.bl_idname, icon="MATERIAL")

        arm = export_model.find_target_armature(context)
        if arm:
            vis_keys = [k for k in arm.keys() if k.startswith(("joobitz_vis_", "joobitz_matvis_"))]
            if vis_keys:
                tbox = layout.box()
                tbox.label(text="Active Vis Tracks (I to keyframe):", icon="KEY_HLT")
                for k in vis_keys:
                    tbox.prop(arm, f'["{k}"]', text=k.replace("joobitz_vis_", "Bone: ").replace("joobitz_matvis_", "Mat: "))

        mbox = layout.box()
        mbox.label(text="NSMBU Materials & Alpha", icon="MATERIAL")
        mbox.operator(vis_anim.JOOBITZ_OT_new_material.bl_idname, icon="ADD")
        obj = context.active_object
        if obj and obj.type == "MESH" and obj.active_material:
            mat = obj.active_material
            mbox.label(text=f"Material: {mat.name}")
            mbox.prop(mat.joobitz_mat, "render_mode")
            if mat.joobitz_mat.render_mode == "mask":
                mbox.prop(mat.joobitz_mat, "alpha_test_ref")
            mbox.prop(mat.joobitz_mat, "shader_model")

    def _draw_tools_tab(self, layout, context, settings):
        box = layout.box()
        box.label(text="Joobitz Studio Shortcut (Optional)", icon="WINDOW")
        box.operator(JOOBITZ_OT_open_in_studio.bl_idname, icon="FORWARD")

        dbox = layout.box()
        dbox.label(text="Model Prep & Export Doctor", icon="CHECKMARK")
        dbox.operator(JOOBITZ_OT_limit_weights_4.bl_idname, icon="GROUP_VERTEX")
        dbox.operator(JOOBITZ_OT_run_doctor.bl_idname, icon="VIEWZOOM")
        for lvl, msg in export_model.run_export_doctor(context):
            icon = "ERROR" if lvl == "ERROR" else ("INFO" if lvl == "WARNING" else "CHECKMARK")
            dbox.label(text=msg, icon=icon)

        if not updates.has_news():
            updates.draw_status(layout.box())


class JOOBITZ_PT_material_shader(bpy.types.Panel):
    bl_label = "Joobitz NSMBU Material & Shader"
    bl_idname = "JOOBITZ_PT_material_shader"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "material"

    @classmethod
    def poll(cls, context):
        return context.material is not None

    def draw(self, context):
        layout = self.layout
        jm = context.material.joobitz_mat
        layout.prop(jm, "render_mode")
        if jm.render_mode == "mask":
            layout.prop(jm, "alpha_test_ref")
        layout.prop(jm, "shader_model")


def draw_open_in_joobitz_header(self, context):
    layout = self.layout
    layout.separator()
    layout.operator(JOOBITZ_OT_open_in_studio.bl_idname, text="Open in Joobitz", icon="FORWARD")


CLASSES = (
    JOOBITZ_UL_model_list,
    JOOBITZ_UL_anim_list,
    JOOBITZ_UL_save_actions,
    JOOBITZ_OT_open_in_studio,
    JOOBITZ_OT_limit_weights_4,
    JOOBITZ_OT_run_doctor,
    JOOBITZ_PT_main_panel,
    JOOBITZ_PT_material_shader,
)
