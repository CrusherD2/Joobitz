"""Standalone NSMBU Deluxe Animation Browser & Selective Importer (FSKA / FBVS).

Pure Python — zero external executables required! Works on Blender 4.2+ and 5.0+ Action Slots.
"""

import os
from typing import Optional

import bpy
from bpy.props import StringProperty
from bpy_extras.io_utils import ImportHelper
from mathutils import Euler, Matrix, Quaternion, Vector

from . import bridge, ik
from .export_model import find_target_armature
from .nsmbu import NsmbuPackage
from .nsmbu.bfres import eval_curve
from .retarget import RigMap, find_game_skeleton, sibling_model_path


def scan_anim_archive(context, filepath: str) -> int:
    """Scans an animation .szs / .bfres and populates `scene.joobitz.anim_items` without importing."""
    pkg = NsmbuPackage.open_file(filepath)
    s = context.scene.joobitz
    sibling = sibling_model_path(filepath)
    if sibling and (not s.anim_model_szs or bpy.path.abspath(s.target_anim_szs) != filepath):
        s.anim_model_szs = sibling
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


_TARGETS = {0x04: ("s", 0), 0x08: ("s", 1), 0x0C: ("s", 2), 0x10: ("t", 0), 0x14: ("t", 1), 0x18: ("t", 2),
            0x20: ("r", 0), 0x24: ("r", 1), 0x28: ("r", 2), 0x2C: ("r", 3)}


def _anim_local(ba, rotation_mode: str, rest: Matrix, frame: float) -> Matrix:
    """A bone's local matrix at `frame`; anything the animation leaves out comes from `rest`."""
    euler = rotation_mode == "Euler"
    v = {"t": list(ba.base_translation or rest.to_translation()), "s": list(ba.base_scale or rest.to_scale())}
    if ba.base_rotation is not None:
        v["r"] = list(ba.base_rotation[:4])
    elif euler:
        v["r"] = list(rest.to_euler("XYZ")) + [0.0]
    else:
        q = rest.to_quaternion()
        v["r"] = [q.x, q.y, q.z, q.w]
    for c in ba.curves:
        if c.target_offset in _TARGETS:
            key, i = _TARGETS[c.target_offset]
            v[key][i] = eval_curve(c, frame)
    r = v["r"]
    rot = Euler(r[:3], "XYZ").to_matrix() if euler else Quaternion((r[3], r[0], r[1], r[2])).normalized().to_matrix()
    return Matrix.Translation(Vector(v["t"])) @ rot.to_4x4() @ Matrix.Diagonal((*v["s"], 1.0))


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
        game = find_game_skeleton(context, arm, filepath, aname)
        rig = RigMap(arm, game)
        rest_local = {
            n: rig.game_inv[rig.game_parent[n]] @ rig.game_world[n] if rig.game_parent[n] else rig.game_world[n]
            for n in rig.names
        }
        tracks = [ba for ba in anim.bones if ba.name in rest_local]
        matched_bones_total += sum(ba.name in arm.pose.bones for ba in tracks)

        curves = {}
        for n in rig.shared:
            arm.pose.bones[n].rotation_mode = "XYZ"
            curves[n] = [
                [fcurves.new(data_path=f'pose.bones["{n}"].{prop}', index=i) for i in range(3)]
                for prop in ("location", "rotation_euler", "scale")
            ]
        prev = {}
        for f in range(fc + 1):
            local = {ba.name: _anim_local(ba, anim.rotation_mode, rest_local[ba.name], float(f)) for ba in tracks}
            for ba in tracks:
                parent = local.get(rig.game_parent[ba.name])
                if ba.segment_scale_compensate and parent is not None:
                    ps = parent.to_scale()
                    if any(abs(v - 1.0) > 1e-6 and abs(v) > 1e-6 for v in ps):
                        local[ba.name] = Matrix.Diagonal((1 / ps.x, 1 / ps.y, 1 / ps.z, 1.0)) @ local[ba.name]
            for n, basis in rig.game_to_pose(local).items():
                eul = basis.to_euler("XYZ", prev[n]) if n in prev else basis.to_euler("XYZ")
                prev[n] = eul
                for fcs, values in zip(curves[n], (basis.to_translation(), eul, basis.to_scale())):
                    for i in range(3):
                        fcs[i].keyframe_points.insert(f + 1.0, values[i], options={"FAST"})
        for groups in curves.values():
            for fcs in groups:
                for c in fcs:
                    c.update()

        ik.match(context, arm, ik.rigged(arm))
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
