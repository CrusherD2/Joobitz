"""Standalone NSMBU Deluxe Animation Browser & Selective Importer (FSKA / FBVS).

Pure Python — zero external executables required! Works on Blender 4.2+ and 5.0+ Action Slots.
"""

import os
from typing import Optional

import bpy
from bpy.props import StringProperty
from bpy_extras.io_utils import ImportHelper
from mathutils import Euler, Matrix, Quaternion, Vector

from . import bridge
from .export_model import find_target_armature
from .import_model import ZUP_TO_YUP_MAT
from .nsmbu import NsmbuPackage
from .nsmbu.bfres import eval_curve


def scan_anim_archive(context, filepath: str) -> int:
    """Scans an animation .szs / .bfres and populates `scene.joobitz.anim_items` without importing."""
    pkg = NsmbuPackage.open_file(filepath)
    s = context.scene.joobitz
    s.target_anim_szs = filepath
    s.anim_items.clear()
    for a in pkg.bfres.skeletal_anims:
        it = s.anim_items.add()
        it.name = a.name
        it.frame_count = int(a.frame_count)
        it.kind = "FSKA"
    for va in pkg.bfres.bone_vis_anims:
        it = s.anim_items.add()
        it.name = va.name
        it.frame_count = int(va.frame_count)
        it.kind = "FBVS"
    s.anim_item_index = 0
    return len(s.anim_items)


def import_nsmbu_animations(
    context,
    filepath: str,
    filter_name: str = "",
    exact_name: Optional[str] = None,
) -> int:
    arm = find_target_armature(context)
    if not arm:
        raise RuntimeError("Select a NSMBU DX Armature (e.g. KB_model) before loading an animation.")

    pkg = NsmbuPackage.open_file(filepath)
    context.scene.joobitz.target_anim_szs = filepath
    if not arm.animation_data:
        arm.animation_data_create()

    # Precompute rest local matrices in Y-up for PoseBone basis conversion!
    # Note: in Blender, `p.matrix_local^-1 @ c.matrix_local == rest_local_yup` because YUP_TO_ZUP cancels out!
    # Therefore `pb.matrix_basis == rest_local_yup^-1 @ anim_local_yup` directly (no extra Z-up conjugation!).
    rest_local_yup = {}
    for b in arm.data.bones:
        w = ZUP_TO_YUP_MAT @ (arm.matrix_world @ b.matrix_local)
        if b.parent:
            pw = ZUP_TO_YUP_MAT @ (arm.matrix_world @ b.parent.matrix_local)
            rest_local_yup[b.name] = pw.inverted_safe() @ w
        else:
            rest_local_yup[b.name] = w

    imported = 0
    matched_bones_total = 0

    for anim in pkg.bfres.skeletal_anims:
        aname = anim.name
        if exact_name is not None:
            if aname != exact_name:
                continue
        elif filter_name and filter_name.lower() not in aname.lower():
            continue

        # Replace existing Action of same name if re-loading, or create new
        act = bpy.data.actions.new(name=aname)
        act.use_fake_user = True
        act["joobitz_loop"] = bool(anim.looping)
        act["joobitz_frame_count"] = int(anim.frame_count)
        arm.animation_data.action = act

        fcurves = bridge.get_action_fcurves(act, arm, create=True)
        fc = max(1, int(anim.frame_count))

        for ba in anim.bones:
            pb = arm.pose.bones.get(ba.name)
            if not pb:
                continue
            matched_bones_total += 1
            pb.rotation_mode = "XYZ"

            rest_m = rest_local_yup.get(ba.name, Matrix.Identity(4))
            rest_inv = rest_m.inverted_safe()
            rest_t = rest_m.to_translation()
            rest_r = rest_m.to_euler("XYZ")
            rest_s = rest_m.to_scale()

            dp_loc = f'pose.bones["{ba.name}"].location'
            dp_rot = f'pose.bones["{ba.name}"].rotation_euler'
            dp_scl = f'pose.bones["{ba.name}"].scale'
            loc_fc = [fcurves.new(data_path=dp_loc, index=i) for i in range(3)]
            rot_fc = [fcurves.new(data_path=dp_rot, index=i) for i in range(3)]
            scl_fc = [fcurves.new(data_path=dp_scl, index=i) for i in range(3)]

            prev_eul = None
            for f in range(fc + 1):
                t = list(ba.base_translation) if ba.base_translation is not None else [rest_t.x, rest_t.y, rest_t.z]
                s = list(ba.base_scale) if ba.base_scale is not None else [rest_s.x, rest_s.y, rest_s.z]
                if anim.rotation_mode == "Euler":
                    r = list(ba.base_rotation[:3]) if ba.base_rotation is not None else [rest_r.x, rest_r.y, rest_r.z]
                else:
                    r = list(ba.base_rotation[:4]) if ba.base_rotation is not None else [0.0, 0.0, 0.0, 1.0]

                for c in ba.curves:
                    v = eval_curve(c, float(f))
                    off = c.target_offset
                    if off == 0x04: s[0] = v
                    elif off == 0x08: s[1] = v
                    elif off == 0x0C: s[2] = v
                    elif off == 0x10: t[0] = v
                    elif off == 0x14: t[1] = v
                    elif off == 0x18: t[2] = v
                    elif off == 0x20: r[0] = v
                    elif off == 0x24: r[1] = v
                    elif off == 0x28: r[2] = v
                    elif off == 0x2C and len(r) > 3: r[3] = v

                if anim.rotation_mode == "Euler":
                    rmat = Euler((r[0], r[1], r[2]), "XYZ").to_matrix().to_4x4()
                else:
                    rmat = Quaternion((r[3], r[0], r[1], r[2])).normalized().to_matrix().to_4x4()

                anim_local_yup = Matrix.Translation(Vector(t)) @ rmat @ Matrix.Diagonal((s[0], s[1], s[2], 1.0))
                basis = rest_inv @ anim_local_yup
                bt_loc = basis.to_translation()
                bt_rot = basis.to_euler("XYZ", prev_eul) if prev_eul is not None else basis.to_euler("XYZ")
                prev_eul = bt_rot
                bt_scl = basis.to_scale()

                bl_frame = float(f + 1)
                for i in range(3):
                    loc_fc[i].keyframe_points.insert(bl_frame, bt_loc[i], options={"FAST"})
                    rot_fc[i].keyframe_points.insert(bl_frame, bt_rot[i], options={"FAST"})
                    scl_fc[i].keyframe_points.insert(bl_frame, bt_scl[i], options={"FAST"})

            for c in loc_fc + rot_fc + scl_fc:
                c.update()

        context.scene.frame_start = 1
        context.scene.frame_end = max(1, fc + 1)
        context.scene.frame_set(1)
        imported += 1

    # Import matching Bone Visibility Animations (FBVS)
    for va in pkg.bfres.bone_vis_anims:
        if exact_name is not None and va.name != exact_name:
            continue
        if exact_name is None and filter_name and filter_name.lower() not in va.name.lower():
            continue
        act = bpy.data.actions.new(name=f"VIS_{va.name}")
        act.use_fake_user = True
        act["joobitz_vis_anim"] = True
        act["joobitz_frame_count"] = int(va.frame_count)
        arm.animation_data.action = act
        fcurves = bridge.get_action_fcurves(act, arm, create=True)
        for idx, bname in enumerate(va.bone_names):
            prop_name = f"joobitz_vis_{bname}"
            base_v = 1 if (idx < len(va.base_values) and va.base_values[idx]) else 0
            arm[prop_name] = base_v
            fc_prop = fcurves.new(data_path=f'["{prop_name}"]')
            matched = [c for c in va.curves if c.target_offset == idx]
            if matched:
                for fr, kv in zip(matched[0].frames, matched[0].keys):
                    kp = fc_prop.keyframe_points.insert(float(fr) + 1.0, 1.0 if kv[0] >= 0.5 else 0.0)
                    kp.interpolation = "CONSTANT"
            else:
                kp = fc_prop.keyframe_points.insert(1.0, float(base_v))
                kp.interpolation = "CONSTANT"
            fc_prop.update()
        imported += 1

    if imported > 0 and matched_bones_total == 0 and exact_name is not None:
        raise RuntimeError(
            f"Loaded '{exact_name}', but 0 bones matched Armature '{arm.name}'. "
            f"Select the body Armature (e.g. KB_model) instead of a head model!"
        )

    return imported


class JOOBITZ_OT_browse_anim_szs(bpy.types.Operator, ImportHelper):
    bl_idname = "joobitz.browse_anim_szs"
    bl_label = "Open Anim .szs"
    bl_description = "Open an NSMBU DX animation .szs / .bfres and list its animations"

    filename_ext = ".szs"
    filter_glob: StringProperty(default="*.szs;*.bfres", options={"HIDDEN"})

    def execute(self, context):
        try:
            cnt = scan_anim_archive(context, self.filepath)
            self.report({"INFO"}, f"Found {cnt} animation(s) in {os.path.basename(self.filepath)} — pick one and click Load")
            return {"FINISHED"}
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}


class JOOBITZ_OT_load_selected_anim(bpy.types.Operator):
    bl_idname = "joobitz.load_selected_anim"
    bl_label = "Load onto Selected Model"
    bl_description = "Load only the selected animation from the list onto the active Armature"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        s = context.scene.joobitz
        ap = bpy.path.abspath(s.target_anim_szs)
        if not ap or not os.path.isfile(ap):
            self.report({"ERROR"}, "Open an Anim .szs archive first.")
            return {"CANCELLED"}
        if not s.anim_items or s.anim_item_index >= len(s.anim_items):
            self.report({"ERROR"}, "Select an animation from the list.")
            return {"CANCELLED"}
        chosen = s.anim_items[s.anim_item_index].name
        try:
            import_nsmbu_animations(context, ap, exact_name=chosen)
            self.report({"INFO"}, f"Loaded '{chosen}' onto '{find_target_armature(context).name}' — press Spacebar to play!")
            return {"FINISHED"}
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}


class JOOBITZ_OT_import_anim(bpy.types.Operator, ImportHelper):
    bl_idname = "joobitz.import_anim"
    bl_label = "Open NSMBU DX Anim .szs"
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".szs"
    filter_glob: StringProperty(default="*.szs;*.bfres", options={"HIDDEN"})

    def execute(self, context):
        try:
            cnt = scan_anim_archive(context, self.filepath)
            context.scene.joobitz.active_tab = "ANIM"
            self.report({"INFO"}, f"Listed {cnt} animation(s) from {os.path.basename(self.filepath)} — select one and click Load")
            return {"FINISHED"}
        except Exception as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}


CLASSES = (
    JOOBITZ_OT_browse_anim_szs,
    JOOBITZ_OT_load_selected_anim,
    JOOBITZ_OT_import_anim,
)
